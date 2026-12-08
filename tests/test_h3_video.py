"""Exercise the local H3 checkpoints through the ComfyUI nodes on a CUDA GPU.

Usage: python tests/test_h3_video.py --comfyui /path/to/ComfyUI
"""

import argparse
import sys
from contextlib import nullcontext
from pathlib import Path
from unittest.mock import patch

import torch
from test_comfyui import import_node_pack


@torch.inference_mode()
def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--comfyui", type=Path, required=True)
    args = parser.parse_args()
    sys.path.insert(0, str(args.comfyui.resolve()))
    mappings = import_node_pack().NODE_CLASS_MAPPINGS
    loader = mappings["SteppeLoadUpscaler"]()
    advanced = mappings["SteppeUpscaleLatentAdvanced"]()
    # Installed weights can hide a missing release catalog entry. Check the menus as on first use.
    with patch("folder_paths.get_filename_list", return_value=[]):
        names = loader.INPUT_TYPES()["required"]["model_name"][0]
        translator_names = mappings["SteppeLoadTranslator"].INPUT_TYPES()["required"]["model_name"][0]
    source = torch.randn((1, 24, 12, 7, 9), generator=torch.Generator().manual_seed(42))

    for variant, steps, shift in (("base", 30, 2.0), ("4step", 4, 1.0)):
        name = f"steppe_h3_video_259M_{variant}.safetensors"
        assert name in names and name not in translator_names
        (model,) = loader.load(name, "auto")
        sigmas = []

        def record_sigma(module: torch.nn.Module, inputs: tuple) -> None:
            sigmas.append(inputs[1].item())
            assert not inputs[4].any(), "HFF -1 should select the null embedding"

        hook = model.upscaler.model.register_forward_pre_hook(record_sigma)
        for spatial, temporal, window in ((True, True, 0), (False, True, 7), (True, False, 7)):
            sigmas.clear()
            (result,) = advanced.upscale(
                model, {"samples": source}, spatial, temporal, -1, 1, 0, 5, -1, 0, -1, window, 2
            )
            expected_shape = (1, 24, 22 if temporal else 12, 14 if spatial else 7, 18 if spatial else 9)
            assert tuple(result["samples"].shape) == expected_shape
            assert torch.isfinite(result["samples"]).all()
            grid = torch.linspace(1, 0, steps + 1)[:-1]
            expected_sigmas = shift * grid / (1 + (shift - 1) * grid)
            torch.testing.assert_close(torch.tensor(sigmas), expected_sigmas.repeat(2 if window else 1))
        hook.remove()
        print(f"{name}: passed spatial, temporal and joint upscaling, including windowed sampling")

    # A padded rectangular grid exercises interior seams, the shifted corner that wraps both axes, rows whose
    # feed-forward waits for the next band, and the first/last temporal phases. Every memory plan must match the
    # whole grid pass: offloaded minimal tiles ("tiled" with no workspace) and device bands of 8 x 8 tiles.
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    network_module = sys.modules[type(model.upscaler.model).__module__]
    tiled_loader = loader.INPUT_TYPES()["optional"]["h3_tiling"][1]
    assert tiled_loader["default"] == "auto"
    banded = network_module.TilePlan(offload=False, band_rows=8, tile_columns=8, feed_forward_frames=3)
    upscaler_node = mappings["SteppeUpscaleLatent"]()
    for variant in ("base", "4step"):
        name = f"steppe_h3_video_259M_{variant}.safetensors"
        outputs = {}
        for tiling in ("full", "tiled", "banded"):
            (loaded,) = loader.load(name, "float32", h3_tiling="auto" if tiling == "banded" else tiling)
            network = loaded.upscaler.model
            plan_patch = patch.object(network, "plan", lambda *args: banded) if tiling == "banded" else nullcontext()
            with plan_patch, patch.object(network_module, "TILED_WORKSPACE_BYTES", 0):
                for spatial, temporal in ((True, True), (False, True), (True, False)):
                    (result,) = upscaler_node.upscale(loaded, {"samples": source}, spatial, temporal, 0.9, 1.8, 2, 5)
                    key = (spatial, temporal)
                    if tiling == "full":
                        outputs[key] = result["samples"].cpu()
                    else:
                        torch.testing.assert_close(result["samples"].cpu(), outputs[key], rtol=0.001, atol=0.0003)
        print(f"{name}: FP32 tiled/banded/full parity in all three upscale modes")


if __name__ == "__main__":
    main()
