#!/usr/bin/env python3
"""Point2Part mesh segmentation.

  one mesh     python segment.py --mesh examples/rocket.glb --points examples/rocket.json --out out
  a folder     python segment.py --mesh meshes/ --points points/ --out out      (meshes/a.glb goes with points/a.json)

Writes <out>/<name>_labels.npy (one part index per face, in file order) and <out>/<name>_colored.glb (coloured)."""
import argparse
import json
import time
from pathlib import Path

import numpy as np

from point2part import Segmenter, colored, load_mesh


def mesh_seed(name):
    try:
        return int(name[:8], 16) & 0x7FFFFFFF if len(name) == 32 else 0
    except ValueError:
        return 0


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mesh", required=True, type=Path, help="mesh file or folder (.glb .obj .ply .stl .off)")
    ap.add_argument("--points", required=True, type=Path, help="prompt file or folder (.json)")
    ap.add_argument("--out", type=Path, default=Path("out"))
    ap.add_argument("--checkpoint", type=Path, help="local .pt or .safetensors file (overrides POINT2PART_REPO)")
    ap.add_argument("--vae_dir", default=None, help="local hunyuan3d-vae-v2-1 folder; downloaded if not given")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--seed", type=int, default=None, help="default: taken from the mesh name if it is a hex id (as in the paper), else 0")
    ap.add_argument("--batch-size", type=int, default=1, help="meshes per batch (default: 1)")
    a = ap.parse_args()
    if a.batch_size < 1:
        ap.error("--batch-size must be positive")

    if a.mesh.is_dir():
        meshes = sorted(p for p in a.mesh.iterdir() if p.suffix.lower() in {".glb", ".obj", ".ply", ".stl", ".off"})
        jobs = [(m, a.points / f"{m.stem}.json") for m in meshes]
        for m, p in jobs:
            if not p.exists():
                print(f"{m.name}: no {p.name}, skipped")
        jobs = [(m, p) for m, p in jobs if p.exists()]
    else:
        jobs = [(a.mesh, a.points)]
    a.out.mkdir(parents=True, exist_ok=True)
    seg = Segmenter(a.checkpoint, a.vae_dir, a.device)
    for start in range(0, len(jobs), a.batch_size):
        group = jobs[start:start + a.batch_size]
        meshes = [load_mesh(m) for m, _ in group]
        prompts = [json.loads(p.read_text()) for _, p in group]
        seeds = [mesh_seed(m.stem) if a.seed is None else a.seed for m, _ in group]
        t0 = time.perf_counter()
        results = seg.batch(meshes, prompts, seeds)
        dt = time.perf_counter() - t0
        for (m, _), mesh, points, labels in zip(group, meshes, prompts, results):
            np.save(a.out / f"{m.stem}_labels.npy", labels)
            colored(mesh, labels).export(a.out / f"{m.stem}_colored.glb")
            print(f"{m.name}: {len(points)} prompts, {len(np.unique(labels))} parts, {len(labels)} faces")
        print(f"{len(group)} mesh(es) in {dt:.3f} s")


if __name__ == "__main__":
    main()
