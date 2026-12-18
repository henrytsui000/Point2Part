<div align="center">

# Point2Part<br>Unified 3D Partitioning from Point Prompts

**ICLR 2027**

**[Hao-Tang Tsui](https://henrytsui000.github.io/mypage/)** ·
**[Yu-Rou Tuan](https://lucytuan.github.io/)** ·
**[Nicolás Ugrinovic](https://nicolasugrinovic.github.io/)** ·
**[Takaaki Shiratori](https://sites.google.com/view/takaaki-shiratori/home)** ·
**[Xiaoxuan Ma](https://shirleymaxx.github.io/)** ·
**[Kris Kitani](https://kriskitani.github.io/)**

Carnegie Mellon University

<br>

<a href="https://henrytsui000.github.io/Point2Part/" target="_blank" rel="noopener noreferrer"><img src="https://img.shields.io/badge/Project_Page-green" alt="Project Page"></a>
<a href="https://arxiv.org/abs/2609.38180" target="_blank" rel="noopener noreferrer"><img src="https://img.shields.io/badge/arXiv-2609.38180-b31b1b" alt="arXiv"></a>
<a href="https://huggingface.co/spaces/henry000/Point2Part" target="_blank" rel="noopener noreferrer"><img src="https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-Demo-blue" alt="Hugging Face Demo"></a>
<a href="https://huggingface.co/henry000/Point2Part" target="_blank" rel="noopener noreferrer"><img src="https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-Weights-blue" alt="Hugging Face Weights"></a>

</div>

<br>

<p align="center">
  <img alt="Point2Part teaser" src="assets/teaser.png" width="100%">
</p>

<div align="center">

### Point to the parts you want.

Place one or more points on each part you want. Point2Part predicts all parts together so they cover the whole shape without overlapping volumes.

[Updates](#updates) · [Quick Start](#quick-start) · [Use your own mesh](#your-own-meshes) · [Evaluation](#evaluation-on-partobjaverse-tiny)

</div>

## Controllable Decomposition

Change the prompts to divide the same mesh into two, four or six parts.

<p align="center">
  <img src="assets/controllable.gif" alt="The same robotic arm divided into two, four and six parts" width="92%">
</p>

## Unified Tasks

<p align="center">
  <img src="assets/unified_tasks.gif" alt="Examples of the three Point2Part tasks" width="92%">
</p>

---

## Quick Start

Download [model.safetensors](https://huggingface.co/henry000/Point2Part/resolve/main/model.safetensors) to `checkpoints/` or use a local `checkpoints/point2part.pt`.

```bash
pip install -e .
python segment.py --mesh examples/rocket.glb --points examples/rocket.json
# Open `out/rocket_colored.glb` to view the result.
```


### Python API

```python
import json
from pathlib import Path
from point2part import Point2Part, load_mesh

model = Point2Part.from_pretrained()
mesh = load_mesh("examples/rocket.glb")
prompts = json.loads(Path("examples/rocket.json").read_text())
labels = model.segment(mesh, prompts)  # one label per face
```

### Your own meshes

Give one JSON entry per part in the mesh's original coordinates. Here the first part has one prompt and the second has two.

```json
[
  [0.1, 0.56, 0.1],
  [[-0.42, 0.1, -0.36], [0.42, 0.1, -0.36]]
]
```

## Evaluation on [PartObjaverse-Tiny](https://huggingface.co/datasets/yhyang-myron/PartObjaverse-Tiny)

| Method | Points per part | mIoU (%) ↑ | pCD × 100 ↓ | pF1@0.01 (%) ↑ | pF1@0.05 (%) ↑ |
|:--|--:|--:|--:|--:|--:|
| Point2Part | 1 | 70.36 | 2.16 | 77.62 | 86.81 |
| Point2Part | 4 | 78.72 | 1.05 | 86.59 | 94.06 |

```bash
pip install -e '.[eval]'
python -m point2part.pot --seed 0
for setting in 1-point 4-points; do
    python segment.py --mesh pot/meshes --points "pot/prompts/$setting" --out "pot/predictions/$setting"
    python -m point2part.evaluate --data pot --pred "pot/predictions/$setting" --workers 4
done
```

## Updates

- [x] Get accepted to ICLR 2027
- [x] Release mesh-to-part segmentation
- [ ] Release mesh-to-part generation
- [ ] Release image-to-part generation

---

## Acknowledgements

This work builds on [Hunyuan3D 2.1](https://github.com/Tencent-Hunyuan/Hunyuan3D-2.1),
[TripoSG](https://github.com/VAST-AI-Research/TripoSG) and
[HY3D-Bench](https://github.com/Tencent-Hunyuan/HY3D-Bench). We thank the authors for
releasing their work.

The shape autoencoder code is adapted from Tencent Hunyuan3D-2.1. See its [license](point2part/hunyuan_vae/LICENSE) and [notice](point2part/hunyuan_vae/Notice.txt).

---

## Citation

If you find Point2Part useful, please consider citing:

```bibtex
@inproceedings{tsui2026point2part,
  title   = {Point2Part: Unified 3D Partitioning from Point Prompts},
  author  = {Tsui, Hao-Tang and Tuan, Yu-Rou and Ugrinovic, Nicol{\'a}s and
             Shiratori, Takaaki and Ma, Xiaoxuan and Kitani, Kris},
  booktitle = {International Conference on Learning Representations},
  year    = {2027}
}
```
