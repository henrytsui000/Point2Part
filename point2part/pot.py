"""Prepare PartObjaverse-Tiny using the original meshes and instance annotations."""
import argparse
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from .pipeline import load_mesh

REPO = "yhyang-myron/PartObjaverse-Tiny"
REVISION = "86509c37429a4df292d7f22f4d00f5cd7993a5a2"


def sample_prompts(mesh, labels, uid, k, seed):
    """Uniform surface samples per GT instance. Sampling is independent of model RNG."""
    if len(mesh.faces) != len(labels):
        raise ValueError(f"{uid}: mesh and annotation face counts differ")
    prompts = []
    areas = np.asarray(mesh.area_faces)
    triangles = np.asarray(mesh.triangles)
    for label in np.unique(labels[labels >= 0]):
        ids = np.flatnonzero(labels == label)
        w = areas[ids]
        if not np.isfinite(w).all() or w.sum() <= 0:
            raise ValueError(f"{uid}: no usable surface for instance {label}")
        rng = np.random.default_rng([seed, int(uid, 16), int(label)])
        cdf = np.cumsum(w, dtype=np.float64)
        samples = rng.random((k, 3))
        face = ids[np.searchsorted(cdf, samples[:, 0] * cdf[-1], side="right")]
        u, v = np.sqrt(samples[:, 1]), samples[:, 2]
        bary = np.column_stack((1 - u, u * (1 - v), u * v))
        pts = np.einsum("ij,ijk->ik", bary, triangles[face])
        prompts.append((pts[0] if k == 1 else pts).tolist())
    if not prompts:
        raise ValueError(f"{uid}: no labeled instances")
    return prompts


def download(kind):
    from huggingface_hub import hf_hub_download
    return Path(hf_hub_download(
        REPO, f"PartObjaverse-Tiny_{kind}.zip", repo_type="dataset",
        revision=REVISION, token=False,
    ))


def members(archive, ext):
    result = {}
    for name in archive.namelist():
        path = Path(name)
        if path.suffix.lower() != ext or "__MACOSX" in path.parts or path.name.startswith("."):
            continue
        uid = path.stem
        if len(uid) != 32 or not all(c in "0123456789abcdef" for c in uid) or uid in result:
            raise ValueError(f"Unexpected POT member {name}")
        result[uid] = name
    if len(result) != 200:
        raise ValueError(f"Expected 200 {ext} files, got {len(result)}")
    return result


def prepare(out, seed):
    """Read the two upstream archives without unpacking arbitrary ZIP paths."""
    import io
    from tempfile import TemporaryDirectory

    if out.exists():
        raise FileExistsError(f"{out} already exists. Choose a new --out directory.")
    if seed < 0:
        raise ValueError("Use a nonnegative prompt seed")
    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out.parent) as folder:
        work = Path(folder) / "pot"
        for sub in ("meshes", "gt", "prompts/1-point", "prompts/4-points"):
            (work / sub).mkdir(parents=True)
        with ZipFile(download("instance_gt")) as labels, ZipFile(download("mesh")) as meshes:
            ann, glbs = members(labels, ".npy"), members(meshes, ".glb")
            if ann.keys() != glbs.keys():
                raise ValueError("Mesh IDs and annotation IDs differ")
            for i, uid in enumerate(sorted(glbs), 1):
                path = work / "meshes" / f"{uid}.glb"
                path.write_bytes(meshes.read(glbs[uid]))
                gt = np.load(io.BytesIO(labels.read(ann[uid])), allow_pickle=False)
                if gt.ndim != 1 or gt.dtype.kind not in "iu":
                    raise ValueError(f"{uid}: expected one integer per face")
                mesh = load_mesh(path)
                groups = sample_prompts(mesh, gt, uid, 4, seed)
                np.save(work / "gt" / f"{uid}.npy", gt)
                for setting, pts in (("1-point", [g[0] for g in groups]), ("4-points", groups)):
                    (work / "prompts" / setting / f"{uid}.json").write_text(json.dumps(pts, allow_nan=False))
                if i % 25 == 0:
                    print(f"Prepared {i}/200", flush=True)
        info = dict(dataset=REPO, revision=REVISION, prompt_seed=seed, sampling="uniform surface per GT instance")
        (work / "protocol.json").write_text(json.dumps(info, indent=2) + "\n")
        work.rename(out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("pot"))
    parser.add_argument("--seed", type=int, default=0, help="Prompt sampling seed, independent of model sampling")
    args = parser.parse_args()
    prepare(args.out, args.seed)
