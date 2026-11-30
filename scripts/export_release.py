"""
Converts STDev development checkpoints (safetensors with `vae` / `architecture` / `model_config` metadata) into
released Steppe model files: release metadata, weights in bfloat16 (inference dtype; translator linear base and
residual statistics stay float32), release file names. Also writes the `config.json` catalog of the model repository.

Usage:
    python scripts/export_release.py --release wan_2_1 --source-dir ../STDev/models/latent_upscale_models --output-dir ../Steppe-Wan2.1
    python scripts/export_release.py --release flux_2 --source-dir ../STDev/models/latent_upscale_models --output-dir ../Steppe-Flux.2
    python scripts/export_release.py --release h3_to_flux_2 --source-dir ../STDev/models/latent_upscale_models --output-dir ../Steppe-H3-to-Flux.2
"""

import argparse
import glob
import json
import os
import sys
from dataclasses import replace
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from steppe import catalog  # noqa: E402
from steppe.flux_transformer import UNSUPPORTED_CONFIG_DEFAULTS  # noqa: E402
from steppe.model import make_release_metadata, parse_model_info, read_metadata  # noqa: E402
from steppe.translator_transformer import FLOAT32_BUFFERS  # noqa: E402

WAN_2_1_RELEASES = (
    {
        "source_pattern": "wan_2_1_wan_distill_v1_ema_step*.safetensors",
        "file_name": "steppe_wan_2_1_200M_1step.safetensors",
        "title": "Steppe Wan 2.1 200M 1-step",
        "description": "Single step generative 2x latent upscaler for Wan 2.1 VAE latents (images and videos), distilled from the 200M base model.",
        "recommended": {"hff": 0.9, "guidance": 1.0},
    },
    {
        "source_pattern": "wan_2_1_wan_pretrain_v1_ema_step*.safetensors",
        "file_name": "steppe_wan_2_1_200M_base.safetensors",
        "title": "Steppe Wan 2.1 200M base",
        "description": "Multi step (rectified flow) generative 2x latent upscaler for Wan 2.1 VAE latents (images and videos), classifier free guidance on the high frequency feature.",
        "recommended": {"hff": 0.9, "guidance": 1.0, "steps": 20, "shift": 4.0},
    },
    {
        "source_pattern": "wan_2_1_wan_small_s20m_ema_step*.safetensors",
        "file_name": "steppe_wan_2_1_20M_1step.safetensors",
        "title": "Steppe Wan 2.1 20M 1-step",
        "description": "Lite single step generative 2x latent upscaler for Wan 2.1 VAE latents (images and videos).",
        "recommended": {"hff": 0.9, "guidance": 1.0},
    },
)

# FLUX.2: raw weights (better than EMA after the LR decay, see the STDev reports)
FLUX_2_RELEASES = (
    {
        "source_pattern": "flux_2_flux_distill_v1_raw_step*.safetensors",
        "file_name": "steppe_flux_2_200M_1step.safetensors",
        "title": "Steppe FLUX.2 200M 1-step",
        "description": "Single step generative 2x latent upscaler for FLUX.2 VAE latents (images), distilled from the 200M base model.",
        "recommended": {"hff": 0.9, "guidance": 1.0},
    },
    {
        "source_pattern": "flux_2_flux_pretrain_v1_raw_step*.safetensors",
        "file_name": "steppe_flux_2_200M_base.safetensors",
        "title": "Steppe FLUX.2 200M base",
        "description": "Multi step (rectified flow) generative 2x latent upscaler for FLUX.2 VAE latents (images), classifier free guidance on the high frequency feature.",
        "recommended": {"hff": 0.9, "guidance": 1.0, "steps": 30, "shift": 2.0},
    },
    {
        "source_pattern": "flux_2_flux_small_s20m_raw_step*.safetensors",
        "file_name": "steppe_flux_2_20M_1step.safetensors",
        "title": "Steppe FLUX.2 20M 1-step",
        "description": "Lite single step generative 2x latent upscaler for FLUX.2 VAE latents (images).",
        "recommended": {"hff": 0.9, "guidance": 1.0},
    },
)

# MiniMax-H3-Image -> FLUX.2 translator: multi-resolution fine-tune (fixes the colour glitches of h3_translator_v1 /
# h3_distill_v1, STDev CONTEXT block 26), EMA weights (slightly better than raw, also the distillation teacher), and
# its 1-step student (raw)
H3_TO_FLUX_2_RELEASES = (
    {
        "source_pattern": "h3_image_h3_distill_multires_raw_step*.safetensors",
        "file_name": "steppe_h3_to_flux_2_200M_1step.safetensors",
        "title": "Steppe MiniMax-H3-Image to FLUX.2 translator 200M 1-step",
        "description": "Single step generative latent translator: MiniMax-H3-Image VAE latents to FLUX.2 VAE latents of the same image (decoded by a FLUX.2 VAE), distilled from the 200M base model.",
        "recommended": {"hff": None, "guidance": 1.0},
    },
    {
        "source_pattern": "h3_image_h3_translator_v1_multires_ema_step*.safetensors",
        "file_name": "steppe_h3_to_flux_2_200M_base.safetensors",
        "title": "Steppe MiniMax-H3-Image to FLUX.2 translator 200M base",
        "description": "Multi step (rectified flow) generative latent translator: MiniMax-H3-Image VAE latents to FLUX.2 VAE latents of the same image (decoded by a FLUX.2 VAE), classifier free guidance on the high frequency feature.",
        "recommended": {"hff": None, "guidance": 1.0, "steps": 30, "shift": 2.0},
    },
)

RELEASES = {"wan_2_1": WAN_2_1_RELEASES, "flux_2": FLUX_2_RELEASES, "h3_to_flux_2": H3_TO_FLUX_2_RELEASES}


def newest(directory: Path, pattern: str) -> Path:
    paths = sorted(glob.glob(str(directory / pattern)))
    if not paths:
        raise FileNotFoundError(f"no {pattern} in {directory}")
    return Path(paths[-1])


def export(source: Path, release: dict, output_directory: Path, version: str) -> dict:
    metadata = read_metadata(str(source))
    info = parse_model_info(str(source), metadata)
    assert info is not None, f"{source} has no development metadata"
    config = {key: value for key, value in info.config.items() if UNSUPPORTED_CONFIG_DEFAULTS.get(key, object()) != value}
    info = replace(info, name=Path(release["file_name"]).stem, version=version, config=config)
    keep_float32 = FLOAT32_BUFFERS if info.is_translator else ()
    tensors = {
        name: tensor.to(torch.float32 if name in keep_float32 else torch.bfloat16).contiguous()
        for name, tensor in load_file(str(source)).items()
    }
    release_metadata = make_release_metadata(info, release["title"], release["description"])
    release_metadata["steppe.source"] = f"{metadata.get('run', '?')} step {metadata.get('step', '?')} {metadata.get('weights', '')}".strip()
    output_path = output_directory / release["file_name"]
    save_file(tensors, str(output_path), metadata=release_metadata)
    parameters = sum(tensor.numel() for tensor in tensors.values())
    print(f"{source.name} -> {output_path} ({parameters / 1e6:.1f}M parameters, {os.path.getsize(output_path) / 1e6:.0f} MB)")
    entry = {
        "version": version,
        "kind": info.kind,
        "latent_space": info.latent_space,
        "parameters": parameters,
        "description": release["description"],
        "recommended_settings": release["recommended"],
    }
    if info.is_translator:
        entry["source_latent_space"] = info.source_latent_space
    return entry


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--release", "--latent-space", dest="release", choices=sorted(RELEASES), default="wan_2_1")
    parser.add_argument("--source-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--version", default="1.0")
    arguments = parser.parse_args()

    arguments.output_dir.mkdir(parents=True, exist_ok=True)
    releases = RELEASES[arguments.release]
    entries = [catalog.CATALOG_BY_FILE_NAME[release["file_name"]] for release in releases]
    assert len({(entry.repository, entry.latent_space, entry.source_latent_space) for entry in entries}) == 1, entries
    models = {}
    for release, entry in zip(releases, entries):
        source = newest(arguments.source_dir, release["source_pattern"])
        models[release["file_name"]] = export(source, release, arguments.output_dir, arguments.version)
        assert models[release["file_name"]]["latent_space"] == entry.latent_space, release["file_name"]
    repository_catalog = {
        "format": "steppe-catalog",
        "format_version": 1,
        "project": "Steppe",
        "latent_space": entries[0].latent_space,
        **({"source_latent_space": entries[0].source_latent_space} if entries[0].source_latent_space else {}),
        "default_model": releases[0]["file_name"],
        "implementation": "https://github.com/TensorForger/ComfyUI-Steppe",
        "models": models,
    }
    catalog_path = arguments.output_dir / catalog.CATALOG_FILE_NAME
    catalog_path.write_text(json.dumps(repository_catalog, indent=2) + "\n", encoding="utf-8")
    print(f"catalog -> {catalog_path}")


if __name__ == "__main__":
    main()
