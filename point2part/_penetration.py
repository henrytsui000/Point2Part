"""Penetration between part meshes: sample points on each part, push them slightly inward,
and count how many lie inside another part (igl signed distance, fast winding number).

  pen        % of points inside another part
  pen_worst  the worst pair
  pen_parts  % of parts that enter any other part"""
import multiprocessing as mp
import os
import sys

import igl
import numpy as np
import trimesh

N_PER_PART = 2000
INWARD = 0.01          # fraction of the object's max extent
# drop probe points that tunnelled out of their own part (see penetration())
REQUIRE_OWN = os.environ.get("PEN_ALLOW_TUNNEL", "") != "1"
MAX_FACES = 20000      # parts above this are decimated before the winding number


def _shrink(m):
    """Decimate a part before the inside test. PartCrafter emits parts of up to
    ~1M faces; the winding number over every ordered pair then takes minutes and
    exhausts memory. 20k faces is far more than enough to decide containment."""
    if len(m.faces) <= MAX_FACES:
        return m
    try:
        return m.simplify_quadric_decimation(face_count=MAX_FACES)
    except Exception:
        try:
            import pymeshlab
            ms = pymeshlab.MeshSet()
            ms.add_mesh(pymeshlab.Mesh(np.asarray(m.vertices, np.float64),
                                       np.asarray(m.faces, np.int32)))
            ms.meshing_decimation_quadric_edge_collapse(targetfacenum=MAX_FACES)
            c = ms.current_mesh()
            return trimesh.Trimesh(c.vertex_matrix(), c.face_matrix(), process=False)
        except Exception:
            return m


def penetration(parts, seed=0):
    live = [(k, _shrink(m)) for k, m in parts.items()
            if m is not None and hasattr(m, "faces") and len(m.faces) > 0]
    live = [(k, m) for k, m in live if m is not None and len(m.faces) > 0]
    if len(live) < 2:
        return dict(pen=0.0, pen_worst=0.0, pen_parts=0.0, n_parts=len(live))

    allv = np.concatenate([np.asarray(m.vertices) for _, m in live])
    scale = float((allv.max(0) - allv.min(0)).max()) + 1e-9
    eps = INWARD * scale
    rng = np.random.default_rng(seed)

    samples = {}
    for k, m in live:
        pts, fid = trimesh.sample.sample_surface(m, N_PER_PART, seed=seed)
        # push inward so surface contact is not counted as interpenetration
        samples[k] = (np.asarray(pts) - m.face_normals[fid] * eps).astype(np.float64)

    # The push is eps = 0.01 of the object's extent, which is 4.6 voxels for anything
    # extracted at 512^3. Wherever a part is locally thinner than that, the probe goes
    # straight THROUGH it and lands in whatever is behind -- which is the neighbour.
    # Measured on three assets: of 9,476 flagged points, 99.98% were no longer inside
    # the part they were sampled from. A point that has left part j cannot be evidence
    # that j penetrates k, so it is dropped. Two touching cube halves already scored
    # 0.000, so contact was never the issue and this does not change that case; what
    # it removes is a bias against methods that emit thin parts.
    own = {}
    if REQUIRE_OWN:
        for k, m in live:
            try:
                S, _, _, _ = igl.signed_distance(
                    samples[k], np.asarray(m.vertices, np.float64),
                    np.asarray(m.faces, np.int64),
                    sign_type=igl.SIGNED_DISTANCE_TYPE_FAST_WINDING_NUMBER)
                own[k] = S < 0
            except Exception:
                own[k] = np.ones(len(samples[k]), bool)

    tot = hit = 0
    worst = 0.0
    penetrating = set()
    for j, _ in live:
        pj = samples[j]
        for k, mk in live:
            if k == j:
                continue
            V = np.asarray(mk.vertices, np.float64)
            F = np.asarray(mk.faces, np.int64)
            try:
                S, _, _, _ = igl.signed_distance(
                    pj, V, F, sign_type=igl.SIGNED_DISTANCE_TYPE_FAST_WINDING_NUMBER)
            except Exception:
                continue
            ins = S < 0
            if REQUIRE_OWN and j in own:
                ins &= own[j]
            n_in = int(ins.sum())
            hit += n_in
            tot += len(pj)
            frac = n_in / len(pj)
            worst = max(worst, frac)
            if n_in > 0:
                penetrating.add(j)

    return dict(pen=hit / max(tot, 1) * 100,
                pen_worst=worst * 100,
                pen_parts=len(penetrating) / len(live) * 100,
                n_parts=len(live))


def _worker(parts, q):
    try:
        q.put(penetration(parts))
    except Exception:
        q.put(None)


def _safe_penetration(parts, timeout=int(os.environ.get("PEN_TIMEOUT", 120))):
    # a silent timeout drops the LARGEST assets from every method's mean; raise it for a fill pass
    KEYS = ["pen", "pen_worst", "pen_parts", "n_parts"]
    # spawn, not fork: this runs INSIDE a scoring pool worker, and a worker has
    # background threads holding locks. A forked child inherits those locks already
    # held and never returns -- 46 processes sat at 0% CPU for hours and the run had
    # to be killed with its results still in memory. spawn starts clean; the extra
    # interpreter costs ~1s against pen's own ~18s.
    ctx = mp.get_context("spawn")
    q = ctx.Queue()
    proc = ctx.Process(target=_worker, args=(parts, q))
    proc.start()
    try:
        try:
            m = q.get(timeout=timeout)
        except Exception:
            # say so: a silent NaN here drops the largest assets from the mean
            print(f"  penetration: timed out after {timeout}s on a {len(parts)}-part asset "
                  f"(PEN_TIMEOUT to raise)", file=sys.stderr, flush=True)
            raise
    except Exception:
        m = None
    proc.join(5)
    if proc.is_alive():
        proc.terminate(); proc.join()
    return m if m else {k: np.nan for k in KEYS}
