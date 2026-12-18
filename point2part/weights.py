"""Load local .pt files or a Point2Part safetensors file from the Hub."""
import json
import os
from pathlib import Path

import torch

BLOCKS = ("prompt_mlp", "prompt_encoder", "prompt_pool", "part_decoder")


def resolve_checkpoint(source=None, *, revision=None, cache_dir=None,
                       local_files_only=False, token=None):
    """Resolve a checkpoint file, directory or Hub ID without loading tensor data."""
    if source is None:
        source = os.getenv("POINT2PART_REPO") or Path(__file__).resolve().parents[1] / "checkpoints"
        revision = revision or os.getenv("POINT2PART_REVISION") or None

    path = Path(source).expanduser()
    if path.is_file():
        return path
    if path.is_dir():
        for name in ("model.safetensors", "point2part.pt"):
            if (path / name).is_file():
                return path / name
        raise FileNotFoundError(f"No model.safetensors or point2part.pt in {path}")
    if (isinstance(source, os.PathLike) or source.startswith((".", "/", "~"))
            or path.suffix in {".pt", ".safetensors", ".pth", ".ckpt"}):
        raise FileNotFoundError(f"{path} missing. Pass a checkpoint or set POINT2PART_REPO.")

    from huggingface_hub import hf_hub_download
    return Path(hf_hub_download(
        source, "model.safetensors", revision=revision, cache_dir=cache_dir,
        local_files_only=local_files_only, token=token,
    ))


def load_weights(path):
    path = Path(path)
    if path.suffix != ".safetensors":
        return torch.load(path, map_location="cpu", weights_only=True)

    from safetensors import safe_open
    with safe_open(str(path), framework="pt", device="cpu") as f:
        state = {name: {} for name in BLOCKS}
        for key in f.keys():
            block, name = key.split(".", 1)
            state[block][name] = f.get_tensor(key)
        state["config"] = json.loads(f.metadata()["config"])
    return state
