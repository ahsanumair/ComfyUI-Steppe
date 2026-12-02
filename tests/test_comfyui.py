"""
End to end test of the nodes inside a ComfyUI installation (no server): VAE encode of an image, Steppe upscaling
with every released model of the VAE's latent space, VAE decode, PNGs in tests/output; a check that a model of
another latent space rejects the latent with a clear error; for Wan 2.1 also a long video latent for memory and
speed. For a MiniMax-H3-Image VAE: every released translator, decoded by the target VAE (--target-vae) and compared
with the native H3 decode (PSNR to the input), plus translation followed by a 2x Steppe upscale. Run with the
ComfyUI Python environment.

Usage:
    python tests/test_comfyui.py --comfyui ~/comfyui --models-dir ../Steppe-Wan2.1 ../Steppe-Flux.2 --image photo.jpg
    python tests/test_comfyui.py --comfyui ~/comfyui --models-dir ../Steppe-Flux.2 ../Steppe-Wan2.1 --image photo.jpg --vae flux2-vae.safetensors
    python tests/test_comfyui.py --comfyui ~/comfyui --models-dir ../Steppe-H3-to-Flux.2 ../Steppe-Flux.2 --image photo.jpg --vae minimax_h3_image_vae_fp16.safetensors --size 1024
"""

import argparse
import importlib.util
import sys
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
OUTPUT_DIRECTORY = REPOSITORY_ROOT / "tests" / "output"


def import_node_pack():
    spec = importlib.util.spec_from_file_location(
        "ComfyUI_Steppe", REPOSITORY_ROOT / "__init__.py", submodule_search_locations=[str(REPOSITORY_ROOT)]
    )
    module = importlib.util.module_from_spec(spec)
    sys.modules["ComfyUI_Steppe"] = module
    spec.loader.exec_module(module)
    return module


def load_image(path: Path, size: int) -> torch.Tensor:
    """
    returns:
        image: [1, H, W, 3], pixel_values: [0...1], center crop resized to size x size
    """
    image = Image.open(path).convert("RGB")
    side = min(image.size)
    left, top = (image.width - side) // 2, (image.height - side) // 2
    image = image.crop((left, top, left + side, top + side)).resize((size, size), Image.BICUBIC)
    return torch.from_numpy(np.asarray(image).astype(np.float32) / 255.0)[None]


def save_image(image: torch.Tensor, name: str) -> None:
    OUTPUT_DIRECTORY.mkdir(parents=True, exist_ok=True)
    array = (image[0].clamp(0, 1).cpu().numpy() * 255.0).round().astype(np.uint8)
    Image.fromarray(array).save(OUTPUT_DIRECTORY / name)
    print(f"  saved tests/output/{name}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--comfyui", type=Path, required=True)
    parser.add_argument(
        "--models-dir", type=Path, nargs="+", required=True, help="model folders, the first one is the download target"
    )
    parser.add_argument("--image", type=Path, required=True)
    parser.add_argument("--vae", default="wan_2.1_vae.safetensors")
    parser.add_argument("--size", type=int, default=512)
    parser.add_argument("--target-vae", default="flux2-vae_small.safetensors", help="decoder of translated latents")
    arguments = parser.parse_args()

    sys.path.insert(0, str(arguments.comfyui))
    import comfy.model_management
    import folder_paths
    import nodes as comfy_nodes

    for directory in reversed(arguments.models_dir):
        folder_paths.add_model_folder_path("latent_upscale_models", str(directory.resolve()), is_default=True)
    pack = import_node_pack()
    steppe_nodes = sys.modules["ComfyUI_Steppe.nodes"]
    mappings = pack.NODE_CLASS_MAPPINGS

    model_names = mappings["SteppeLoadUpscaler"].INPUT_TYPES()["required"]["model_name"][0]
    print(f"model list: {model_names}")
    (vae,) = comfy_nodes.VAELoader().load_vae(arguments.vae)
    image = load_image(arguments.image, arguments.size)
    save_image(image, "input.png")
    (latent,) = comfy_nodes.VAEEncode().encode(vae, image)
    print(f"encoded latent {tuple(latent['samples'].shape)}")
    (decoded,) = comfy_nodes.VAEDecode().decode(vae, latent)
    bicubic = torch.nn.functional.interpolate(decoded.reshape(1, *decoded.shape[-3:]).movedim(-1, 1), scale_factor=2, mode="bicubic").movedim(1, -1)
    save_image(bicubic, "decode_bicubic.png")
    (measured,) = mappings["SteppeMeasureHFF"]().measure(image)
    print(f"hff of the input image: {measured}")

    upscale = mappings["SteppeUpscaleLatent"]()
    catalog = steppe_nodes.catalog.CATALOG_BY_FILE_NAME
    space_name = next(
        name
        for name, space in steppe_nodes.LATENT_SPACES.items()
        if steppe_nodes.matches_latent_space(latent["samples"], space)
    )
    if any(entry.source_latent_space == space_name for entry in catalog.values()):
        check_translators(mappings, steppe_nodes, comfy_nodes, vae, latent, image, space_name, arguments.target_vae)
        return
    released = [name for name in model_names if name in catalog and catalog[name].latent_space == space_name]
    print(f"latent space {space_name}: {released}")
    for model_name in released:
        (upscaler,) = mappings["SteppeLoadUpscaler"]().load(model_name, "auto")
        single_step = upscaler.upscaler.is_single_step
        for hff, guidance in ((0.9, 2.0), (-1.0, 1.0)) if single_step else ((0.9, 1.0), (0.9, 4.0)):
            torch.cuda.synchronize()
            start = time.perf_counter()
            (upscaled,) = upscale.upscale(upscaler, latent, True, False, hff, guidance, 0, 0)
            torch.cuda.synchronize()
            elapsed = time.perf_counter() - start
            (decoded,) = comfy_nodes.VAEDecode().decode(vae, upscaled)
            print(f"{model_name} hff {hff} guidance {guidance}: latent {tuple(upscaled['samples'].shape)}, upscale {elapsed * 1000:.0f} ms")
            save_image(decoded.reshape(1, *decoded.shape[-3:]), f"{Path(model_name).stem}_hff{hff}_g{guidance}.png")

    check_compile(mappings, upscale, latent, released[0])

    other = next(name for name in catalog if catalog[name].latent_space != space_name and catalog[name].task == "upscale")
    (wrong,) = mappings["SteppeLoadUpscaler"]().load(other, "auto")
    try:
        upscale.upscale(wrong, latent, True, False, 0.9, 1.0, 0, 0)
        raise AssertionError(f"{other} accepted a {space_name} latent")
    except ValueError as error:
        print(f"wrong VAE rejected: {error}")
    del wrong
    if space_name != "wan_2_1":
        return

    (upscaler,) = mappings["SteppeLoadUpscaler"]().load("steppe_wan_2_1_200M_1step.safetensors", "auto")
    video ={"samples": torch.randn(1, 16, 21, 60, 104) * 1.5}
    advanced = mappings["SteppeUpscaleLatentAdvanced"]()
    for spatial, temporal, window in ((True, True, 0), (True, True, 9), (False, True, 0)):
        comfy.model_management.soft_empty_cache()
        torch.cuda.reset_peak_memory_stats()
        start = time.perf_counter()
        (upscaled,) = advanced.upscale(upscaler, video, spatial, temporal, 0.9, 2.0, 20, 0, -1.0, 4.0, -1.0, window, 2)
        torch.cuda.synchronize()
        elapsed = time.perf_counter() - start
        peak = torch.cuda.max_memory_allocated() / 2**30
        print(f"video 81 frames 480x832, spatial {spatial} temporal {temporal} window {window}: {tuple(upscaled['samples'].shape)}, {elapsed:.1f} s, peak {peak:.1f} GiB")
    del steppe_nodes


def check_compile(mappings, upscale, latent: dict, model_name: str) -> None:
    """
    Loader `compile` input: same result as eager up to bfloat16 rounding; a failing compiler falls back to eager.
    """
    import comfy.model_management
    import torch._dynamo

    from ComfyUI_Steppe.steppe import acceleration

    (eager,) = mappings["SteppeLoadUpscaler"]().load(model_name, "auto", False)
    (reference,) = upscale.upscale(eager, latent, True, False, 0.9, 1.0, 0, 0)
    (compiled,) = mappings["SteppeLoadUpscaler"]().load(model_name, "auto", True)
    assert acceleration.is_compiled(compiled.upscaler.model)
    timings = []
    for _ in range(2):  # warm-up with compilation, then compiled
        torch.cuda.synchronize()
        start = time.perf_counter()
        (result,) = upscale.upscale(compiled, latent, True, False, 0.9, 1.0, 0, 0)
        torch.cuda.synchronize()
        timings.append(time.perf_counter() - start)
    difference = ((result["samples"] - reference["samples"]).abs().mean() / reference["samples"].abs().mean()).item()
    assert difference < 0.03, difference
    print(f"compile {model_name}: first {timings[0]:.1f} s, then {timings[1] * 1000:.0f} ms, relative difference {difference:.4f}")

    torch._dynamo.reset()
    original = acceleration.torch.compile
    acceleration.torch.compile = lambda function, dynamic=None: original(function, backend=failing_backend)
    try:
        (broken,) = mappings["SteppeLoadUpscaler"]().load(model_name, "auto", True)
        (result,) = upscale.upscale(broken, latent, True, False, 0.9, 1.0, 0, 0)
    finally:
        acceleration.torch.compile = original
        torch._dynamo.reset()
    assert not broken.upscaler.model._steppe_compile_state.enabled
    assert torch.allclose(result["samples"], reference["samples"]), "eager fallback must match eager"
    print("compile failure falls back to eager")
    del eager, compiled, broken
    comfy.model_management.unload_all_models()
    comfy.model_management.soft_empty_cache()


def failing_backend(graph, example_inputs):
    raise RuntimeError("simulated compiler failure")


def psnr(image: torch.Tensor, reference: torch.Tensor) -> float:
    mse = torch.mean((image.reshape(reference.shape).float().clamp(0, 1) - reference.float()) ** 2).item()
    return 10 * np.log10(1.0 / mse)


def check_translators(mappings, steppe_nodes, comfy_nodes, vae, latent, image, space_name: str, target_vae: str) -> None:
    catalog = steppe_nodes.catalog.CATALOG_BY_FILE_NAME
    translator_names = mappings["SteppeLoadTranslator"].INPUT_TYPES()["required"]["model_name"][0]
    print(f"translator list: {translator_names}")
    upscaler_names = mappings["SteppeLoadUpscaler"].INPUT_TYPES()["required"]["model_name"][0]
    assert not set(translator_names) & set(upscaler_names), "translators listed by the upscaler loader"
    (native,) = comfy_nodes.VAEDecode().decode(vae, latent)
    print(f"native {space_name} decode: PSNR {psnr(native, image):.2f}")
    save_image(native.reshape(1, *native.shape[-3:]), f"{space_name}_native.png")
    (decoder,) = comfy_nodes.VAELoader().load_vae(target_vae)
    simple, advanced = mappings["SteppeTranslateLatent"](), mappings["SteppeTranslateLatentAdvanced"]()
    released = [name for name in translator_names if name in catalog and catalog[name].source_latent_space == space_name]
    translated = None
    for model_name in released:
        (translator,) = mappings["SteppeLoadTranslator"]().load(model_name, "auto")
        runs = [("default", lambda: simple.translate(translator, latent, -1.0, 1.0, 0, 0))]
        if translator.translator.is_single_step:
            runs.append(("hff 0.9 guidance 2", lambda: simple.translate(translator, latent, 0.9, 2.0, 0, 0)))
        else:
            runs.append(("advanced 10 steps", lambda: advanced.translate(translator, latent, -1.0, 1.0, 10, 0, -1.0, 2.0, 1.0)))
        for label, run in runs:
            torch.cuda.synchronize()
            start = time.perf_counter()
            (output,) = run()
            torch.cuda.synchronize()
            elapsed = time.perf_counter() - start
            (decoded,) = comfy_nodes.VAEDecode().decode(decoder, output)
            print(f"{model_name} {label}: latent {tuple(output['samples'].shape)}, translate {elapsed * 1000:.0f} ms, PSNR {psnr(decoded, image):.2f}")
            save_image(decoded.reshape(1, *decoded.shape[-3:]), f"{Path(model_name).stem}_{label.replace(' ', '_')}.png")
        if translator.translator.is_single_step:
            translated = output if translated is None else translated
        try:
            simple.translate(translator, translated or output, -1.0, 1.0, 0, 0)
            raise AssertionError("a translator accepted a FLUX.2 latent")
        except ValueError as error:
            print(f"target latent rejected: {error}")
    upscaler_name = "steppe_flux_2_200M_1step.safetensors"
    if translated is not None and upscaler_name in upscaler_names:
        (upscaler,) = mappings["SteppeLoadUpscaler"]().load(upscaler_name, "auto")
        try:
            mappings["SteppeUpscaleLatent"]().upscale(upscaler, latent, True, False, 0.9, 1.0, 0, 0)
            raise AssertionError("the FLUX.2 upscaler accepted an H3 latent")
        except ValueError as error:
            print(f"H3 latent rejected by the upscaler: {error}")
        (upscaled,) = mappings["SteppeUpscaleLatent"]().upscale(upscaler, translated, True, False, 0.9, 1.0, 0, 0)
        (decoded,) = comfy_nodes.VAEDecode().decode(decoder, upscaled)
        print(f"translate + {upscaler_name}: latent {tuple(upscaled['samples'].shape)}")
        save_image(decoded.reshape(1, *decoded.shape[-3:]), "translate_then_upscale_2x.png")


if __name__ == "__main__":
    with torch.inference_mode():
        main()
