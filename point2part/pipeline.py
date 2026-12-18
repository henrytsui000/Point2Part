"""Mesh + point prompts -> one part label per input face."""
import numpy as np
import torch
import trimesh
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from .model import N_SURFACE, Point2Part

PALETTE = np.array([[ 77,121,167],[242,142, 43],[225, 87, 89],[118,183,178],[ 89,161, 79],[237,201, 72],[176,122,161],[255,157,167],
                    [156,117, 95],[186,176,172],[ 31,119,180],[255,187,120],[152,223,138],[214, 39, 40],[148,103,189],[ 23,190,207]], np.uint8)


def load_mesh(path):
    """Face order and vertices are kept exactly as in the file, so labels index the file's faces."""
    return trimesh.load(path, force="mesh", process=False)


def mesh_components(mesh, crease=2.0):
    """Connected component id per face; edges sharper than `crease` radians separate components."""
    nf = len(mesh.faces)
    m = mesh.copy()
    m.merge_vertices()
    assert len(m.faces) == nf, "merging vertices changed the number of faces"
    e = np.asarray(m.face_adjacency)[np.asarray(m.face_adjacency_angles) <= crease]
    n, comp = connected_components(coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), shape=(nf, nf)), directed=False)
    return n, comp


def pad_prompts(points):
    """[[x, y, z], ...] (one point per part) or [[[x, y, z], ...], ...] (several per part) -> (N, K, 3).
    A part with fewer points repeats its own."""
    parts = [np.asarray(p, np.float64).reshape(-1, 3) for p in points]
    if not parts or any(len(p) == 0 for p in parts):
        raise ValueError("provide at least one point for every part")
    K = max(len(p) for p in parts)
    return np.stack([p[np.arange(K) % len(p)] for p in parts])


def _batch_prompts(prompts):
    """Pad across meshes only. Keep each mesh's original within-part padding."""
    counts = [p.size(0) for p in prompts]
    widths = [p.size(1) for p in prompts]
    n, k = max(counts), max(widths)
    device = prompts[0].device
    slots = points = None
    if min(counts) != n:
        slots = torch.arange(n, device=device) < torch.tensor(counts, device=device)[:, None]
    if min(widths) != k:
        points = torch.arange(k, device=device) < torch.tensor(widths, device=device)[:, None, None]
    padded = [torch.nn.functional.pad(p, (0, 0, 0, k - p.size(1), 0, n - p.size(0)))
              for p in prompts]
    return torch.stack(padded), slots, points


def _prompt_faces(mesh, points):
    """Nearest surface triangle for each XYZ prompt, without a spatial-index dependency."""
    triangles = np.asarray(mesh.triangles)
    a, b, c = triangles.transpose(1, 2, 0)
    lower = np.minimum(np.minimum(a, b), c)
    upper = np.maximum(np.maximum(a, b), c)

    def closest(point, radius):
        keep = np.ones(len(triangles), dtype=bool)
        for lo, hi, x in zip(lower, upper, point):
            keep &= (lo <= x + radius) & (hi >= x - radius)
        ids = np.flatnonzero(keep)
        if not len(ids):
            return -1, np.inf
        surface = trimesh.triangles.closest_point(
            triangles[ids], np.broadcast_to(point, (len(ids), 3))
        )
        d2 = np.square(surface - point).sum(axis=1)
        best = d2.argmin()
        return ids[best], d2[best]

    faces = []
    for point in points:
        # Most clicks lie on a face. Off-surface prompts need a wider search.
        face, d2 = closest(point, 1e-6)
        if d2 > 1e-12:
            # The closest vertex of any subset bounds the true surface distance.
            bound = np.sqrt(np.square(a.T - point).sum(axis=1).min())
            face, _ = closest(point, bound + 1e-9)
        faces.append(face)
    return np.asarray(faces)


def _adaptive_labels(mesh, prob, prompts):
    """Pool except where different prompt groups share a connected component."""
    if len(prompts) == 1:
        return np.zeros(len(mesh.faces), dtype=np.int32)
    n, comp = mesh_components(mesh)
    if n == 1:
        return prob.argmax(-1).cpu().numpy().astype(np.int32)

    # Count each group once per component, even with repeated or padded points.
    faces = _prompt_faces(mesh, prompts.reshape(-1, 3))
    groups = np.repeat(np.arange(len(prompts)), prompts.shape[1])
    hits = np.unique(np.column_stack((comp[faces], groups)), axis=0)
    mixed = np.bincount(hits[:, 0], minlength=n) > 1

    index = torch.as_tensor(comp, dtype=torch.long, device=prob.device)
    scores = torch.zeros(n, prob.shape[1], device=prob.device, dtype=torch.float32)
    scores.index_add_(0, index, prob.float())
    labels = scores.argmax(-1)[index]
    if mixed.any():
        mask = torch.as_tensor(mixed[comp], device=prob.device)
        labels = torch.where(mask, prob.argmax(-1), labels)
    return labels.cpu().numpy().astype(np.int32)


class Segmenter:
    def __init__(self, checkpoint=None, vae_dir=None, device="cuda", fp16=True, *, model=None):
        if model is not None and (checkpoint is not None or vae_dir is not None):
            raise ValueError("Pass either model or checkpoint/vae_dir")
        self.model = model if model is not None else Point2Part.from_checkpoint(checkpoint, vae_dir, device)
        self.device = next(self.model.parameters()).device
        self.fp16 = fp16 and self.device.type == "cuda"

    def encode_shape(self, mesh, seed=0, offset=0.015):
        mesh = trimesh.Trimesh(np.asarray(mesh.vertices, np.float64), np.asarray(mesh.faces), process=False)
        if not len(mesh.faces):
            raise ValueError("mesh must have at least one face")
        v = mesh.vertices
        center = (v.min(0) + v.max(0)) / 2
        scale = 0.95 / max((v.max(0) - v.min(0)).max() / 2, 1e-9)
        mesh.vertices = (v - center) * scale

        def tensor(x):
            return torch.from_numpy(np.asarray(x, np.float32)).to(self.device)

        surf, fid = trimesh.sample.sample_surface(mesh, N_SURFACE, seed=0)
        queries = tensor(mesh.triangles_center) - offset * tensor(mesh.face_normals)
        # The VAE samples its point set randomly. Seed it separately for each mesh.
        torch.manual_seed(seed)
        with torch.autocast(self.device.type, dtype=torch.float16, enabled=self.fp16):
            latent = self.model.encode_surface(tensor(surf), tensor(mesh.face_normals[fid]))
        return mesh, latent, queries, center, scale

    def _encode(self, mesh, points, seed, offset):
        mesh, latent, queries, center, scale = self.encode_shape(mesh, seed, offset)
        prompts = (pad_prompts(points) - center) * scale
        xyz = torch.as_tensor(prompts, device=self.device, dtype=torch.float32)
        return mesh, latent, xyz, queries, prompts

    def __call__(self, mesh, points, seed=0, offset=0.015, *, chunk=8192):
        """Return one int32 part index per face, in the original mesh order."""
        return self.batch([mesh], [points], [seed], offset, chunk=chunk)[0]

    @torch.inference_mode()
    def batch(self, meshes, points, seeds=None, offset=0.015, *, chunk=8192):
        """Segment lists of meshes and prompt groups. Output follows input order."""
        size = len(meshes)
        seeds = [0] * size if seeds is None else seeds
        if len(points) != size or len(seeds) != size:
            raise ValueError("meshes, points and seeds must have the same length")
        if chunk < 1:
            raise ValueError("chunk must be positive")
        if not size:
            return []

        items = [self._encode(m, p, s, offset) for m, p, s in zip(meshes, points, seeds)]
        # Longest first so finished meshes can drop out without copying the KV cache.
        order = sorted(range(size), key=lambda i: len(items[i][3]), reverse=True)
        meshes, latents, prompts, queries, locations = zip(*(items[i] for i in order))
        parts = [len(p) for p in prompts]
        pieces = [[] for _ in items]
        with torch.autocast(self.device.type, dtype=torch.float16, enabled=self.fp16):
            xyz, slots, k_mask = _batch_prompts(prompts)
            kv, tokens = self.model.build_kv_cache(
                torch.stack(latents), self.model.encode_prompts(xyz), slots, k_mask
            )
            for start in range(0, len(queries[0]), chunk):
                blocks = [q[start:start + chunk] for q in queries if len(q) > start]
                active = len(blocks)
                mask = None if slots is None else slots[:active]
                # Queries do not attend to each other. Discard padded rows after decoding.
                xyz = torch.nn.utils.rnn.pad_sequence(blocks, batch_first=True)
                logits = self.model.query_parts(kv[:active], tokens[:active], xyz, mask)
                for i, block in enumerate(blocks):
                    pieces[i].append(logits[i, :len(block), :parts[i]])

        labels = [None] * size
        for i, original in enumerate(order):
            prob = torch.cat(pieces[i]).float().softmax(-1)
            labels[original] = _adaptive_labels(meshes[i], prob, locations[i])
        return labels


def colored(mesh, labels):
    """Copy of the mesh with one colour per part."""
    out = trimesh.Trimesh(mesh.vertices[mesh.faces].reshape(-1, 3), np.arange(len(mesh.faces) * 3).reshape(-1, 3), process=False)
    rgba = np.c_[PALETTE[labels % len(PALETTE)], np.full(len(labels), 255, np.uint8)]
    out.visual = trimesh.visual.ColorVisuals(out, vertex_colors=np.repeat(rgba, 3, 0))
    return out
