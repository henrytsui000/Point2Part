"""Score predictions on PartObjaverse-Tiny (200 meshes).

  python -m point2part.evaluate --data data --pred out                    per-face labels: out/<id>_labels.npy
  python -m point2part.evaluate --data data --pred out --kind parts       part meshes:     out/<id>_parts.glb   (add --icp for image input)

Prints mIoU, part CD and part F1; with --kind parts also whole CD, penetration and watertightness."""
import argparse
import multiprocessing as mp
import multiprocessing.pool
import os
from itertools import permutations
from pathlib import Path

import numpy as np
import pandas as pd
import trimesh
from scipy.optimize import linear_sum_assignment
from scipy.spatial import cKDTree

NO_SOLID, ALL_PARTS_PEN = False, True
N_PTS = 10000
N_PART_PTS = 4000
F1_THRESHOLDS = [0.01, 0.025, 0.05, 0.1, 0.2]
GEO_KEYS = (["CD"] + [f"F1@{t}" for t in F1_THRESHOLDS]
            + ["part_CD"] + [f"part_F1@{t}" for t in F1_THRESHOLDS]
            + ["n_pred_parts", "count_err"])
# pen*: surface points of part j pushed inward and tested inside part k (a proxy);
# pen_vol*: fraction of j's interior volume inside any other part (the real overlap).
SOLID_KEYS = ["pen", "pen_worst", "pen_parts", "pen_vol", "pen_vol_worst",
              "watertight", "open_edge"]
SEG_KEYS = ["miou", "miou_hung", "prec50", "rec50", "f1_50"]
ALL_KEYS = SEG_KEYS + GEO_KEYS + SOLID_KEYS


def normalize_to_unit_bbox(pts):
    mn, mx = pts.min(0), pts.max(0)
    center = (mn + mx) / 2
    scale = (mx - mn).max() + 1e-8
    return (pts - center) / scale, center, scale


def apply_norm(pts, center, scale):
    return (pts - center) / max(scale, 1e-8)


def bbox_norm_params(mesh):
    """Normalisation from mesh bounds, not a surface sample: sampled bboxes vary run
    to run and desynchronise the pred and GT frames."""
    mn, mx = np.asarray(mesh.bounds, dtype=np.float64)
    center = (mn + mx) / 2
    scale = float((mx - mn).max()) + 1e-8
    return center, scale


def chamfer_and_f1(p, q, thresholds=F1_THRESHOLDS):
    if p is None or q is None or len(p) == 0 or len(q) == 0:
        return {"CD": np.nan, **{f"F1@{t}": np.nan for t in thresholds}}
    dp, _ = cKDTree(q).query(p)
    dq, _ = cKDTree(p).query(q)
    out = {"CD": float((dp.mean() + dq.mean()) / 2)}
    for t in thresholds:
        prec = (dp < t).mean(); rec = (dq < t).mean()
        out[f"F1@{t}"] = float(2 * prec * rec / (prec + rec + 1e-9))
    return out


def apply_icp_mat(pts, M):
    h = np.concatenate([pts, np.ones((len(pts), 1), dtype=np.float32)], axis=1)
    return (h @ M.T)[:, :3]


def multi_start_icp(pred_pts, gt_pts, max_iter=30):
    initials = []
    for perm in permutations([0, 1, 2]):
        for signs in [(1, 1, 1), (1, 1, -1), (1, -1, 1), (-1, 1, 1),
                      (-1, -1, 1), (-1, 1, -1), (1, -1, -1), (-1, -1, -1)]:
            R = np.zeros((4, 4)); R[3, 3] = 1.0
            for i, (p, s) in enumerate(zip(perm, signs)):
                R[i, p] = s
            if np.linalg.det(R[:3, :3]) > 0:
                initials.append(R)
    best_cost, best_M = np.inf, np.eye(4)
    for init in initials:
        try:
            M, _, cost = trimesh.registration.icp(
                pred_pts, gt_pts, initial=init, max_iterations=max_iter,
                scale=False, reflection=False)
            if cost < best_cost:
                best_cost, best_M = cost, M
        except Exception:
            continue
    return best_M


def sample_surface(mesh, n=N_PTS, seed=None):
    """Surface samples seeded per asset: unseeded trimesh draws from the global numpy
    RNG, so a score would depend on scoring order and the worker-pool split."""
    if mesh is None or not hasattr(mesh, "faces") or len(mesh.faces) == 0 or mesh.area < 1e-12:
        return None
    pts, _ = trimesh.sample.sample_surface(mesh, n, seed=seed)
    return np.asarray(pts, dtype=np.float32)


def _iou_matrix(pred, gt):
    """IoU matrix (pred x gt) via a joint histogram; nested loops are unusable on
    million-face meshes."""
    pids = np.array([p for p in np.unique(pred) if p >= 0])
    gids = np.array([g for g in np.unique(gt) if g >= 0])
    if len(pids) == 0 or len(gids) == 0:
        return np.zeros((len(pids), len(gids))), list(pids), list(gids)
    pi = np.searchsorted(pids, pred)
    gi = np.searchsorted(gids, gt)
    valid = (pred >= 0) & (gt >= 0)
    inter = np.bincount(pi[valid] * len(gids) + gi[valid],
                        minlength=len(pids) * len(gids)).reshape(len(pids), len(gids))
    psz = np.bincount(pi[pred >= 0], minlength=len(pids))[:, None]
    gsz = np.bincount(gi[gt >= 0], minlength=len(gids))[None, :]
    union = psz + gsz - inter
    M = np.where(union > 0, inter / np.maximum(union, 1), 0.0)
    return M, list(pids), list(gids)


def seg_metrics(pred, gt):
    """Official greedy mIoU + Hungarian mIoU + instance prec/rec at IoU 0.5."""
    if pred is None or len(pred) != len(gt):
        return {k: np.nan for k in SEG_KEYS}
    M, pids, gids = _iou_matrix(pred, gt)
    if M.size == 0:
        return {k: np.nan for k in SEG_KEYS}
    miou = float(M.max(axis=0).mean() * 100)                       # official POT: best pred per GT part
    r, c = linear_sum_assignment(-M)
    miou_hung = float(M[r, c].sum() / max(len(gids), 1) * 100)
    hit = M[r, c] > 0.5
    prec50 = float(hit.sum() / max(len(pids), 1) * 100)
    rec50 = float(hit.sum() / max(len(gids), 1) * 100)
    f1_50 = float(2 * prec50 * rec50 / (prec50 + rec50 + 1e-9))
    return {"miou": miou, "miou_hung": miou_hung,
            "prec50": prec50, "rec50": rec50, "f1_50": f1_50}


def split_by_labels(whole, labels):
    parts = {}
    for lab in np.unique(labels):
        if lab < 0:
            continue
        fidx = np.where(labels == lab)[0]
        if len(fidx) == 0:
            continue
        sub = whole.submesh([fidx], append=True)
        if sub is not None and hasattr(sub, "faces") and len(sub.faces) > 0:
            parts[int(lab)] = sub
    return parts


def parts_to_face_labels(face_centroids_t, parts_mesh_t):
    """Assign each face centroid to the part whose surface is closest (exact igl
    point-triangle distance; both args in the same normalised, ICP-aligned frame).
    Sampled-point NN lost up to 30 mIoU on the GT-vs-GT self-test; igl gives 100.0."""
    if not parts_mesh_t:
        return None
    import igl
    keys = list(parts_mesh_t)
    D = np.full((len(keys), len(face_centroids_t)), np.inf)
    q = np.asarray(face_centroids_t, dtype=np.float64)
    for i, pid in enumerate(keys):
        V, F = parts_mesh_t[pid]
        if len(F) == 0:
            continue
        d2, _, _ = igl.point_mesh_squared_distance(q, V, F)
        D[i] = d2
    return np.asarray(keys, dtype=np.int32)[D.argmin(0)]


def solidity(parts):
    """Interpenetration + watertightness of the predicted parts."""
    out = {k: np.nan for k in SOLID_KEYS}
    live = [m for m in parts.values()
            if m is not None and hasattr(m, "faces") and len(m.faces) > 0]
    if not live:
        return out
    wt, oe = [], []
    for m in live:
        wt.append(1.0 if m.is_watertight else 0.0)
        try:
            # a boundary edge is referenced by a single face
            cnt = np.bincount(m.faces_unique_edges.reshape(-1),
                              minlength=len(m.edges_unique))
            oe.append(float((cnt < 2).mean()))
        except Exception:
            oe.append(np.nan)
    out["watertight"] = float(np.mean(wt) * 100)
    out["open_edge"] = float(np.nanmean(oe) * 100) if oe else np.nan

    # Restricting to closed parts flatters methods that emit open shells (HoloPart +
    # P3-SAM is 33.6% watertight); the generalised winding number is defined on open meshes.
    closed = live if ALL_PARTS_PEN else [m for m, w in zip(live, wt) if w > 0]
    if len(closed) >= 2:
        try:
            from ._penetration import _safe_penetration
            pen = _safe_penetration({i: m for i, m in enumerate(closed)})
            for k in ("pen", "pen_worst", "pen_parts"):
                out[k] = pen.get(k, np.nan)
        except Exception as e:
            # never swallow this: a silent failure blanks pen/penP for every GEN row
            print(f"    _safe_penetration: {type(e).__name__}: {e}", flush=True)
        out.update(volume_overlap(closed))
    return out


def volume_overlap(closed, n_pts=1500, seed=0):
    """Fraction of each part's VOLUME inside another part: rejection-sample the bbox,
    keep winding-number-inside points (a uniform interior sample), test them against
    the other parts. Returns the mean over parts and the single worst part."""
    import igl
    rng = np.random.default_rng(seed)
    # decimate first, as penetration.py does: undecimated 10^5-face parts took ~2 min/asset
    from ._penetration import _shrink
    sm = [_shrink(m) for m in closed]
    sm = [m for m in sm if m is not None and len(m.faces) > 0]
    if len(sm) < 2:
        return {}
    closed = sm
    V = [(np.asarray(m.vertices, np.float64), np.asarray(m.faces, np.int64))
         for m in closed]
    B = [m.bounds for m in closed]
    # disjoint bboxes cannot overlap; all-pairs winding builds did <5 assets in 10 min
    def bbox_hit(a, b):
        return bool(np.all(B[a][0] <= B[b][1]) and np.all(B[b][0] <= B[a][1]))
    fracs = []
    for j, m in enumerate(closed):
        lo, hi = m.bounds
        q = rng.uniform(lo, hi, size=(n_pts, 3))
        try:
            w = igl.fast_winding_number(V[j][0], V[j][1], q)
        except Exception:
            continue
        ins = q[w > 0.5]
        if len(ins) < 50:                 # too few to estimate anything stable
            continue
        other = np.zeros(len(ins), bool)
        for k in range(len(closed)):
            if k == j or not bbox_hit(j, k):     # own-part guard: never test a part against itself
                continue
            try:
                other |= igl.fast_winding_number(V[k][0], V[k][1], ins) > 0.5
            except Exception:
                pass
        fracs.append(float(other.mean()))
    if not fracs:
        return {}
    return {"pen_vol": float(np.mean(fracs) * 100),
            "pen_vol_worst": float(np.max(fracs) * 100)}


def evaluate(pred_whole, pred_parts, gt_whole, gt_parts, gt_labels,
             use_icp=False, pred_labels=None, kind="GEN", seed=0):
    """pred_labels: if the method natively emits per-face labels on the staged
    mesh, pass them (skips the projection). Otherwise labels are projected."""
    res = {k: np.nan for k in ALL_KEYS}

    pw = sample_surface(pred_whole, seed=seed)
    gw = sample_surface(gt_whole, seed=seed)
    if pw is None or gw is None:
        return res
    pc, ps = bbox_norm_params(pred_whole)
    gc, gs = bbox_norm_params(gt_whole)
    pw_n = apply_norm(pw, pc, ps)
    gw_n = apply_norm(gw, gc, gs)
    M = multi_start_icp(pw_n, gw_n) if use_icp else np.eye(4)
    res.update(chamfer_and_f1(apply_icp_mat(pw_n, M), gw_n))

    pps = {k: sample_surface(m, N_PART_PTS, seed=seed) for k, m in pred_parts.items()}
    gps = {k: sample_surface(m, N_PART_PTS, seed=seed) for k, m in gt_parts.items()}
    pps = {k: v for k, v in pps.items() if v is not None}
    gps = {k: v for k, v in gps.items() if v is not None}
    pps_t = {k: apply_icp_mat(apply_norm(v, pc, ps), M) for k, v in pps.items()}
    gps_t = {k: apply_norm(v, gc, gs) for k, v in gps.items()}

    res["n_pred_parts"] = len(pps_t)
    res["count_err"] = abs(len(pps_t) - len(gps_t))

    if not NO_SOLID and kind != "SEG":
        # SEG parts are disjoint open submeshes: solidity is n/a and 78% of scoring time
        res.update(solidity(pred_parts))

    if pps_t and gps_t:
        pk, gk = list(pps_t), list(gps_t)
        cost = np.zeros((len(pk), len(gk)))
        for i, p in enumerate(pk):
            for j, g in enumerate(gk):
                cost[i, j] = chamfer_and_f1(pps_t[p], gps_t[g], thresholds=[])["CD"]
        r_idx, c_idx = linear_sum_assignment(cost)
        acc = {"CD": [], **{f"F1@{t}": [] for t in F1_THRESHOLDS}}
        for r, c in zip(r_idx, c_idx):
            m = chamfer_and_f1(pps_t[pk[r]], gps_t[gk[c]])
            for k in acc:
                acc[k].append(m[k])
        res["part_CD"] = float(np.mean(acc["CD"]))
        for t in F1_THRESHOLDS:
            res[f"part_F1@{t}"] = float(np.mean(acc[f"F1@{t}"]))

    if pred_labels is None and pred_parts:
        fc = apply_norm(np.asarray(gt_whole.triangles.mean(axis=1), dtype=np.float64), gc, gs)
        meshes_t = {}
        for pid, m in pred_parts.items():
            if not hasattr(m, "faces") or len(m.faces) == 0:
                continue
            V = apply_icp_mat(apply_norm(np.asarray(m.vertices, dtype=np.float32), pc, ps), M)
            meshes_t[pid] = (np.asarray(V, dtype=np.float64),
                             np.asarray(m.faces, dtype=np.int32))
        pred_labels = parts_to_face_labels(fc, meshes_t)
    res.update(seg_metrics(pred_labels, gt_labels))
    return res


class _NoDaemonProcess(mp.get_context("fork").Process):
    """Pool worker that may start the penetration check in its own process."""
    daemon = property(lambda s: False, lambda s, v: None)


class _NoDaemonContext(type(mp.get_context("fork"))):
    Process = _NoDaemonProcess


class _Pool(mp.pool.Pool):
    def __init__(self, n):
        super().__init__(n, context=_NoDaemonContext())


def load(path):
    # Scoring only uses geometry. Avoid copying full-resolution textures into every part.
    mesh = trimesh.load(path, force="mesh", process=False, skip_materials=True)
    mesh.visual = None
    return mesh


def score(job):
    uid, a = job
    row = {"id": uid}
    whole, gt = load(a.data / "meshes" / f"{uid}.glb"), np.load(a.data / "gt" / f"{uid}.npy")
    gt_parts = split_by_labels(whole, gt)
    seed = int(uid[:8], 16) & 0x7FFFFFFF
    f = a.pred / f"{uid}_{'labels.npy' if a.kind == 'labels' else 'parts.glb'}"
    if not f.exists():
        return row
    if a.kind == "labels":
        lab = np.load(f)
        assert len(lab) == len(whole.faces), f"{f.name}: {len(lab)} labels for {len(whole.faces)} faces"
        m = evaluate(whole, split_by_labels(whole, lab), whole, gt_parts, gt, pred_labels=lab, kind="SEG", seed=seed)
    else:
        s = trimesh.load(f, process=False)
        geo = list(s.geometry.values()) if isinstance(s, trimesh.Scene) else [s]
        parts = dict(enumerate(g for g in geo if hasattr(g, "faces") and len(g.faces) > 0))
        if not parts:
            return row
        m = evaluate(trimesh.util.concatenate(list(parts.values())), parts, whole, gt_parts, gt, use_icp=a.icp, kind="GEN", seed=seed)
    return row | m


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pred", required=True, type=Path)
    ap.add_argument("--kind", choices=["labels", "parts"], default="labels")
    ap.add_argument("--icp", action="store_true", help="align each prediction to the input shape first")
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--ids", nargs="*", help="score only these ids")
    ap.add_argument("--csv", type=Path, help="write per-mesh scores here")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 8) // 2))
    a = ap.parse_args()
    if not (a.data / "gt").is_dir() or not (a.data / "meshes").is_dir():
        ap.error("--data must contain gt/ and meshes/")
    ids = a.ids or sorted(p.stem for p in (a.data / "gt").glob("*.npy"))
    with _Pool(a.workers) as pool:
        d = pd.DataFrame(pool.map(score, [(u, a) for u in ids], chunksize=1))
    if "miou" not in d:
        raise SystemExit(f"no predictions found in {a.pred}")
    n = int(d.miou.notna().sum())
    print(f"scored {n} of {len(ids)} meshes" + ("" if n == len(ids) else "  (missing ones are left out of the means)"))
    out = [("mIoU", "miou", 1), ("pCD x100", "part_CD", 100), ("pF1@.01", "part_F1@0.01", 100), ("pF1@.05", "part_F1@0.05", 100)]
    if a.kind == "parts":
        out += [("CD x100", "CD", 100), ("pen %", "pen", 1), ("watertight %", "watertight", 1)]
    for name, k, s in out:
        print(f"{name:<14}{d[k].mean() * s:8.2f}")
    if a.csv:
        d.to_csv(a.csv, index=False)


if __name__ == "__main__":
    main()
