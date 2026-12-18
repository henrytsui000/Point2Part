"""Point2Part: frozen Hunyuan3D-2.1 ShapeVAE + prompt encoder + part decoder."""
import os
from pathlib import Path

import torch
import torch.nn as nn
import yaml

from .hunyuan_vae import ShapeVAE
from .weights import BLOCKS, load_weights, resolve_checkpoint
from .layers import AttnPool, PartDecoder, PromptEncoderBlock, PromptMLP

HY3D_REPO, HY3D_SUB = "tencent/Hunyuan3D-2.1", "hunyuan3d-vae-v2-1"
HY3D_REVISION = "0b94677654c57bb9a6b6845cd7b704ccf551d327"
N_SURFACE = 20480


def load_shape_vae(vae_dir=None, *, cache_dir=None, local_files_only=False):
    """ShapeVAE from a local folder (config.yaml + model.fp16.ckpt), else downloaded from Hugging Face."""
    if vae_dir is None:
        from huggingface_hub import hf_hub_download
        cfg, ckpt = (
            hf_hub_download(HY3D_REPO, f"{HY3D_SUB}/{f}", revision=HY3D_REVISION,
                            token=False, cache_dir=cache_dir, local_files_only=local_files_only)
            for f in ("config.yaml", "model.fp16.ckpt")
        )
    else:
        cfg, ckpt = (os.path.join(vae_dir, f) for f in ("config.yaml", "model.fp16.ckpt"))
    with open(cfg) as f:
        vae = ShapeVAE(**yaml.safe_load(f)["params"])
    vae.load_state_dict(torch.load(ckpt, map_location="cpu", weights_only=True))
    return vae.float()


class Point2Part(nn.Module):
    def __init__(self, vae, dim=1024, n_refine=2, n_part_layers=3, part_ffn_mult=4, n_slots=32):
        super().__init__()
        vae.encoder.pc_size = N_SURFACE
        vae.encoder.pc_sharpedge_size = 0
        vae.encoder.downsample_ratio = N_SURFACE // vae.latent_shape[0]
        self.vae = vae
        self.prompt_mlp = PromptMLP(vae.fourier_embedder.out_dim, dim)
        self.prompt_encoder = nn.ModuleList([PromptEncoderBlock(dim) for _ in range(n_refine)])
        self.prompt_pool = AttnPool(dim)
        self.part_decoder = PartDecoder(dim, n_part_layers, ffn_mult=part_ffn_mult, n_slots=n_slots)

    @classmethod
    def from_pretrained(cls, pretrained_model_name_or_path=None, *, device=None,
                        vae_dir=None, revision=None, cache_dir=None,
                        local_files_only=False, token=None):
        """Load from a Hub ID, a local directory or a single checkpoint file.

        With no source, use POINT2PART_REPO or this checkout's checkpoints/.
        The separate shape VAE uses its own pinned revision and no Hub token.
        """
        path = resolve_checkpoint(
            pretrained_model_name_or_path, revision=revision, cache_dir=cache_dir,
            local_files_only=local_files_only, token=token,
        )
        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        ck = load_weights(path)
        vae = load_shape_vae(vae_dir, cache_dir=cache_dir, local_files_only=local_files_only)
        model = cls(vae, **ck["config"])
        for name in BLOCKS:
            getattr(model, name).load_state_dict(ck[name])
        return model.to(device).eval().requires_grad_(False)

    @classmethod
    def from_checkpoint(cls, path, vae_dir=None, device="cuda"):
        """Compatibility entry point for local checkpoints and the demo."""
        source = Path(path) if path is not None else None
        return cls.from_pretrained(source, vae_dir=vae_dir, device=device)

    def segment(self, mesh, prompts, *, seed=0, offset=0.015, chunk=8192, fp16=True):
        """Return an int32 array of part indices in input face order."""
        from .pipeline import Segmenter
        return Segmenter(model=self, fp16=fp16)(mesh, prompts, seed, offset, chunk=chunk)

    def segment_batch(self, meshes, prompts, *, seeds=None, offset=0.015, chunk=8192, fp16=True):
        """Segment multiple meshes using the same loaded weights."""
        from .pipeline import Segmenter
        return Segmenter(model=self, fp16=fp16).batch(meshes, prompts, seeds, offset, chunk=chunk)

    def encode_surface(self, points, normals):
        """Surface points and normals (S, 3) -> shape latent (4096, 64)."""
        pad = torch.zeros_like(points[:, :1])
        return self.vae.encode(torch.cat([points, normals, pad], -1)[None], sample_posterior=False).squeeze(0)

    def encode_prompts(self, prompts):
        """(..., N, K, 3) points to (..., N, K, D) prompt tokens."""
        return self.prompt_mlp(self.vae.fourier_embedder(prompts))

    def build_kv_cache(self, latent, tokens, slot_mask=None, k_mask=None):
        """Decode shape features and ground the prompts once for all query chunks."""
        single = latent.ndim == 2
        kv = self.vae.decode(latent.unsqueeze(0) if single else latent)
        if single:
            kv = kv.squeeze(0)
        return kv, self.ground_prompts(kv, tokens, slot_mask, k_mask)

    def ground_prompts(self, kv, tokens, slot_mask=None, k_mask=None):
        """Reuse decoded shape features across interactive edits."""
        for block in self.prompt_encoder:
            pool = self.prompt_pool if tokens.ndim == kv.ndim + 1 else None
            tokens = block(kv, tokens, mask=slot_mask, pool=pool, k_mask=k_mask)
        return tokens

    def query_parts(self, kv, part_tokens, queries, slot_mask=None):
        """(..., Q, 3) positions to (..., Q, N) logits."""
        features = self.vae.geo_decoder.query_proj(self.vae.fourier_embedder(queries))
        return self.part_decoder(features, part_tokens, kv, slot_mask)

    def query_whole(self, kv, queries):
        """Query points (Q, 3) -> whole-shape field (Q,), negative inside."""
        return -self.vae.geo_decoder(queries=queries[None], latents=kv[None]).reshape(-1)
