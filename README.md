# ComfyUI-Steppe

[![Steppe: MOSS-Image 960x1280 upscaled 4x to 3840x5120 in latent space, bicubic vs Steppe zooms](https://raw.githubusercontent.com/tensorforger/tensorforger/main/assets/steppe_flux2/flux2_compare_cat.jpg)](https://raw.githubusercontent.com/tensorforger/tensorforger/main/assets/steppe_flux2/flux2_compare_cat.png)

> [!TIP]
> ### 🌾 Try it in your browser: [Steppe demo on Hugging Face](https://huggingface.co/spaces/TensorForger/Steppe)
> Upload an image and get a 2x or 4x Steppe upscale. Nothing to install.
>
> [![Open in Hugging Face Spaces](https://huggingface.co/datasets/huggingface/badges/resolve/main/open-in-hf-spaces-xl-dark.svg)](https://huggingface.co/spaces/TensorForger/Steppe)

> [!NOTE]
> ### New in 1.4.0 · MiniMax-H3 video
> Upscale resolution, frame rate, or both using the base or four-step model. The loader downloads the selected weights on first use. [H3 video setup and example](#minimax-h3-video-in-140)

> ### Faster H3 video in 1.4.1
> H3 video upscaling is about 4x faster: the 2x space and frame rate upscale of the example workflow takes 3.3 s
> instead of 13.5 s on an RTX 5090. **h3_tiling = auto** now fits each pass to the free VRAM and keeps the
> activations in system RAM only when they do not fit. **compile** now works for H3 video models.
> [Memory and speed](#minimax-h3-video-in-140)

**Steppe** is a family of *generative latent upscalers*: small generative models trained only for upscaling, which
run directly on VAE latents. The upscaled latent is **decoded straight by the VAE**: no second sampling pass of the
base model, no hires fix, no prompt.

- **2x resolution** of images and videos, e.g. 512 → 1024 or 1024 → 2048, and chained 2x → 2x.
- **2x frame rate** of videos (latent frame interpolation), also combined with 2x resolution.
- **One step**: about 45 ms for a 1024 px image with the default model. Most of the time goes to the VAE decode.
- **Sharpness control** through the high frequency feature (hff).
- Works with Wan 2.1, FLUX.2 and MiniMax-H3 video latents (see [Supported models](#supported-models)), all in the same loader and upscale nodes.
- Experimental **latent translator**: MiniMax-H3-Image latents → FLUX.2 latents of the same image, decoded by a FLUX.2
  VAE (see [Latent translator](#latent-translator-experimental)).

https://github.com/user-attachments/assets/5ac3da99-5d0a-496e-b78e-5911f3075968

*Wan 2.1 1.3B, 640x512 at 16 fps → Steppe 1280x1024 at 32 fps (2x resolution and 2x frame rate in one pass).*

## Supported models

Steppe models are trained per VAE: one model family serves every generative model that uses that VAE.

| generative models | VAE | Steppe models on Hugging Face | upscales |
|---|---|---|---|
| [Wan 2.1](https://huggingface.co/Wan-AI/Wan2.1-T2V-14B), [Wan 2.2 14B](https://huggingface.co/Wan-AI/Wan2.2-T2V-A14B), [Qwen-Image](https://huggingface.co/Qwen/Qwen-Image), [Qwen-Image-Edit](https://huggingface.co/Qwen/Qwen-Image-Edit), [Krea 2](https://huggingface.co/Comfy-Org/Krea-2) | Wan 2.1 VAE (`wan_2.1_vae`, `qwen_image_vae`) | [TensorForger/Steppe-Wan2.1](https://huggingface.co/TensorForger/Steppe-Wan2.1) | images and videos: 2x resolution, 2x frame rate |
| [FLUX.2 [dev]](https://huggingface.co/black-forest-labs/FLUX.2-dev), [FLUX.2 [klein] 4B](https://huggingface.co/black-forest-labs/FLUX.2-klein-4B) / [9B](https://huggingface.co/black-forest-labs/FLUX.2-klein-9B), [MOSS-Image](https://huggingface.co/OpenMOSS-Team/MOSS-Image-SFT) | FLUX.2 VAE (`flux2-vae`, `flux2-vae_small`) | [TensorForger/Steppe-Flux.2](https://huggingface.co/TensorForger/Steppe-Flux.2) | images: 2x resolution |
| [MiniMax-H3 video](https://huggingface.co/MiniMaxAI/MiniMax-H3) | MiniMax-H3 video VAE (24 channels) | [TensorForger/Steppe-H3-Video](https://huggingface.co/TensorForger/Steppe-H3-Video) | videos: 2x resolution, 2x frame rate, or both |

The model cards include galleries, benchmarks and training details. The nodes download the selected weights on first use.

### MiniMax-H3 video in 1.4.0

Select `steppe_h3_video_259M_4step.safetensors` or `steppe_h3_video_259M_base.safetensors` in **Load Steppe Upscaler**.
On first use, the loader downloads the selected file into `ComfyUI/models/latent_upscale_models/`. Connect the
24-channel latents from the H3 **video** VAE to **Steppe Upscale Latent**, then decode with the same VAE.
For MiniMax-H3 sampler output with audio, connect the video output of **Separate AV Latent**.

Enable **spatial** to double height and width, **temporal** to double the playback frame rate, or both.
When temporal is enabled, save at twice the input fps. H3 uses groups of 17 pixel frames. A 22-frame
input produces 39 frames (7 → 12 latents), and a 39-frame input produces 73 (12 → 22 latents).

Leave **steps** at 0 for the model default. The base uses 30 Euler steps at shift 2. The distilled model
defaults to four uniform Euler steps and also supports one, two or three. The benchmark uses null HFF,
guidance 1 and noise scale 1. Set HFF to `-1` for null conditioning.

**Memory and speed.** **h3_tiling** in **Load Steppe Upscaler** sets how the network uses VRAM. Every setting gives
the same result, and every attention tile sees all frames of the clip or temporal window.

- **auto** (default) plans each pass for the free VRAM: the whole latent grid at once when it fits, otherwise bands of
  rows over all frames (within a few percent of the whole grid speed). Only when the intermediate features do not fit
  in VRAM do they move to system RAM, which is slower (PCIe transfers).
- **tiled**: lowest VRAM. The intermediate features stay in system RAM and small tiles run on the GPU.
- **full**: the whole grid at once, most VRAM.

| Four-step H3 video upscale, RTX 5090 | full | auto, 8 GB free | auto, 4 GB free | tiled |
|---|---:|---:|---:|---:|
| 384 × 544, 124 frames → 768 × 1088, 243 frames | 3.3 s, 4.9 GiB | 3.3 s, 4.9 GiB | 3.5 s, 2.6 GiB | 4.6 s, 1.1 GiB |
| Second spatial pass → 1536 × 2176, 243 frames | 12.7 s, 17.1 GiB | 13.6 s, 5.4 GiB | 13.4 s, 3.0 GiB | 16.9 s, 1.9 GiB |

Time and peak PyTorch GPU allocation with BF16 weights, batch one and seeded test latents, including the upscaler
weights and sampler; the 8 and 4 GB columns limit the memory that auto plans for. VAE encoding and decoding are separate.
1.4.0 took 13.3 s and 51 s for these upscales in auto (5.0 s and 30 s in full). **compile** makes the network about
20% faster.

### Latent translator (experimental)

A Steppe translator turns the latents of one VAE into the latents of the same image for another VAE, at the same
resolution, with the same kind of generative model as the upscalers. The result is decoded by the target VAE.

| source VAE | target VAE | Steppe models on Hugging Face | why |
|---|---|---|---|
| MiniMax-H3-Image VAE (`minimax_h3_image_vae`) | FLUX.2 VAE (best with `flux2-vae_small`) | [TensorForger/Steppe-H3-to-Flux.2](https://huggingface.co/TensorForger/Steppe-H3-to-Flux.2) | the FLUX.2 decoder keeps fine detail (small faces, text, textures) that the H3 decoders lose: Axis-V1 1k patch FID 1.53 vs 2.44 for the MiniMax-H3 VAE and 2.01 for P-H3-Image (1-step model); the FLUX.2 upscalers can follow it |

`KSampler (MiniMax-H3-Image) → Steppe Translate Latent → VAE Decode (FLUX.2 VAE)`. The 1-step translation plus the
FLUX.2 small decode takes 97 ms at 1024 px, about 2x the native H3 decoder (46 ms) and half of P-H3-Image (194 ms).
P-H3-Image and ostris stay closer to the input on whole-image FID, PSNR and color; the full benchmark is on the
[model card](https://huggingface.co/TensorForger/Steppe-H3-to-Flux.2#benchmark).

The translator models are distributed under the MiniMax-H3-Image Community License Agreement (they were trained on
H3-Image latents), not MIT; see the model card. The nodes themselves stay MIT.

## Installation

- **ComfyUI-Manager:** search for "Steppe" and install.
- **Comfy CLI:** `comfy node install steppe`
- **Manual:**
  ```bash
  cd ComfyUI/custom_nodes
  git clone https://github.com/TensorForger/ComfyUI-Steppe
  pip install -r ComfyUI-Steppe/requirements.txt
  ```

The nodes download models into `ComfyUI/models/latent_upscale_models` on first use. You can also download them
yourself from Hugging Face ([Wan 2.1](https://huggingface.co/TensorForger/Steppe-Wan2.1),
[FLUX.2](https://huggingface.co/TensorForger/Steppe-Flux.2), [H3 video](https://huggingface.co/TensorForger/Steppe-H3-Video)) into that folder.

## Models

Pick the models of the VAE your workflow uses: `steppe_wan_2_1_*` for the Wan 2.1 VAE, `steppe_flux_2_*` for the
FLUX.2 VAE, and `steppe_h3_video_*` for the H3 video VAE. A model of the wrong VAE stops with an error that names the right one.

| file | steps | size | use |
|---|---|---|---|
| `steppe_wan_2_1_200M_1step.safetensors` | 1 | 445 MB | Wan 2.1 VAE **default**: the quality of the base model in one step |
| `steppe_wan_2_1_200M_base.safetensors` | 1-200 (20) | 444 MB | most control and research: steps, CFG on hff; same quality as 1-step |
| `steppe_wan_2_1_20M_1step.safetensors` | 1 | 39 MB | lite: very large outputs (2048 → 4096), real time |
| `steppe_flux_2_200M_1step.safetensors` | 1 | 385 MB | FLUX.2 VAE **default**: the quality of the base model in one step |
| `steppe_flux_2_200M_base.safetensors` | 1-200 (30) | 384 MB | most control and research: steps, CFG on hff; same quality as 1-step |
| `steppe_flux_2_20M_1step.safetensors` | 1 | 40 MB | lite: very large outputs, real time (with a tiny decoder) |
| `steppe_h3_video_259M_4step.safetensors` | 1–4 (4) | 520 MB | H3 video **default** for spatial and temporal upscaling |
| `steppe_h3_video_259M_base.safetensors` | 1–200 (30) | 519 MB | H3 video base model, best benchmark quality |
| `steppe_h3_to_flux_2_200M_1step.safetensors` | 1 | 385 MB | MiniMax-H3-Image → FLUX.2 translator **default** (Load Steppe Translator) |
| `steppe_h3_to_flux_2_200M_base.safetensors` | 1-200 (30) | 384 MB | translator base model: best quality (patch FID 1.49), steps, CFG on hff |

The FLUX.2 models upscale images only (no `temporal`).

## Nodes

| node | what it does |
|---|---|
| **Load Steppe Upscaler** | Loads a model and downloads released models if missing. `dtype`: auto (bfloat16 where supported) or float32. `compile`: `torch.compile` the network, about 20% faster after a few seconds of compilation on the first run and on new resolutions; needs Triton, falls back to normal mode otherwise. `h3_tiling` (H3 video models): auto, tiled (lowest VRAM) or full, see [Memory and speed](#minimax-h3-video-in-140). |
| **Steppe Upscale Latent** | Upscales a `LATENT`: `spatial` 2x resolution, `temporal` 2x frame rate (Wan 2.1 and H3 video), `hff`, `guidance`, `steps` (0 = recommended), `seed`. |
| **Steppe Upscale Latent (Advanced)** | Adds `negative_hff`, `shift`, `noise_scale` and temporal windows for long videos. |
| **Steppe Measure HFF** | The hff value of an image, e.g. to match the sharpness of a reference. |
| **Load Steppe Translator** | Loads a latent translator (`steppe_h3_to_flux_2_*`) and downloads released models if missing. `dtype` and `compile` as in the upscaler loader. |
| **Steppe Translate Latent** | Translates a `LATENT` of the source VAE (MiniMax-H3-Image) into a `LATENT` of the target VAE (FLUX.2): `hff` (-1 = off, default), `guidance`, `steps` (base model only, 0 = recommended), `seed`. Decode with the target VAE, or upscale it with a Steppe model of the target VAE first. |
| **Steppe Translate Latent (Advanced)** | Adds `negative_hff`, `shift`, `noise_scale`. |

Basic graph: `KSampler → Steppe Upscale Latent → VAE Decode`. Images and videos use the same node.

## Example workflows

In `example_workflows/` (also listed in ComfyUI's template browser under custom nodes):

- `krea_2_steppe_image_upscale_4x.json`: Krea 2 Turbo at 960x1280, two chained Steppe nodes, 3840x5120 output.
- `wan_2.1_steppe_video_upscale_spatiotemporal.json`: Wan 2.1 T2V 1.3B at 640x512, 65 frames at 16 fps, Steppe 2x
  resolution and 2x frame rate: 1280x1024, 129 frames at 32 fps.
- [h3_video_steppe_upscale_spatiotemporal.json](example_workflows/h3_video_steppe_upscale_spatiotemporal.json): MiniMax-H3 video at 384x544 and 16 fps, upscaled to 768x1088 and 32 fps with the four-step model.
- `flux_2_klein_steppe_image_upscale_4x.json`: FLUX.2 [klein] 4B at 896x512, two chained Steppe nodes, 3584x2048
  output.
- `moss_image_steppe_image_upscale_4x.json`: MOSS-Image at 960x1280, two chained Steppe nodes, 3840x5120 output.

The model links and folders are in the note inside each workflow. The image workflows compare the results with the
Image Comparer of [rgthree-comfy](https://github.com/rgthree/rgthree-comfy).

### Parameters

- **hff** (high frequency feature, `0...1`, default `-1`) is the target amount of fine detail and sharpness. `-1`
  selects null HFF. Wan and FLUX.2 also support explicit sharpness settings such as `0.9`. The values are absolute: Steppe Measure HFF on a photo at the target
  resolution gives a value that matches it.
- **guidance**:
  - 1-step models: distilled guidance, trained on 1-3 (FLUX.2: 1-2). The default `1` turns it off and is safe and
    stable; `2` also works well. It is a model input, so it costs nothing.
  - Base models: classifier free guidance between `hff` and `negative_hff` (default: no hff). On Wan 2.1 the effect
    is subtle, so use 4-8 for a visible change; FLUX.2 reacts much more strongly to hff. Guidance above 1 costs two
    passes per step.
- **steps** / **shift** (base models): `0` uses the recommended values, 20 steps / shift 4 for Wan 2.1 and 30 steps /
  shift 2 for FLUX.2 and H3 video. The H3 distilled model uses 4 steps / shift 1.
- **temporal**: for Wan, T latent frames become 1 + 2 (T - 1), i.e. 81 → 161 pixel frames. H3 video maps T to 2T − 2.
- **temporal_window** (Advanced): 0 processes the whole clip. H3 aligns windows to five-latent chunks. Windows of
  about 8-16 source latent frames keep each piece close to the training clip length.

### Tips

- **Chained upscaling** 512 → 1024 → 2048 (4x): use two Steppe nodes. The 1-step model is as good as the base model
  here, too. The 20M model is fast enough for the 2048 → 4096 step.
- **Any aspect ratio** works; inputs from 512x512 pixels up are tested.
- **Base model**: same quality as the 1-step model for general use; it is for control and research (steps, CFG on
  hff, negative hff, shift, noise scale).
- **Decoding large outputs**: use `VAE Decode (Tiled)` for 2048 px images and upscaled videos.
- **Video**: 81 frames at 480x832 → 960x1664 at 2x frame rate takes 3.2 s and 1.8 GB peak VRAM with the 1-step model
  (RTX 5090), plus the VAE decode.
- **Low VRAM**: the Wan and FLUX.2 networks run in bands of rows and long videos in chunks of frames, with the same result as in
  one piece. A 4096 px output (2048 → 4096) needs about 1.2 GB VRAM with the 200M models (weights included), an
  8192 px output about 2.6 GB. The VAE decode needs much more: use `VAE Decode (Tiled)`.
- **Not supported**: the Wan 2.2 5B (TI2V) VAE (48 channels), and FLUX.1, SD3 and SDXL latents. 16 channel FLUX.1 /
  SD3 latents pass the Wan 2.1 channel check but give wrong results.

## How it works

Latent upscalers made for hires fix only stretch the latent, so the base model has to denoise it again at the high
resolution. Steppe is a generative model itself: a window transformer on the full resolution latent grid generates
the missing detail with rectified flow. The distilled Wan and FLUX.2 models use one step, and the distilled H3 video model defaults to four. Details on the model cards:
[Wan 2.1](https://huggingface.co/TensorForger/Steppe-Wan2.1#how-it-works),
[FLUX.2](https://huggingface.co/TensorForger/Steppe-Flux.2#how-it-works),
[MiniMax-H3 video](https://huggingface.co/TensorForger/Steppe-H3-Video#how-it-works).

## Benchmark

1000 photos (Axis-V1), 512 → 1024 from the latent only (no prompt). Patch FID on native 256 px tiles (lower is
better); latency at batch 1 on an RTX 5090, VAE decode included.

| VAE | Steppe 200M 1-step | Steppe 20M 1-step | best other 2x solution | bicubic after decode |
|---|---|---|---|---|
| Wan 2.1 | **4.36**, 179 ms | 5.85, 141 ms | 6.33, 29 ms (Wan2.1-VAE-upscale2x decoder) | 14.13, 30 ms |
| FLUX.2 | **1.75**, 172 ms | 2.20, 131 ms | 4.28, 128 ms (FlowUpscaler, our previous model) | 8.12, 25 ms |

Full tables with FID, color shift, VRAM and plots:
[Steppe-Wan2.1](https://huggingface.co/TensorForger/Steppe-Wan2.1#benchmark),
[Steppe-Flux.2](https://huggingface.co/TensorForger/Steppe-Flux.2#benchmark). Benchmark images:
[Axis-V1](https://huggingface.co/datasets/refine-axis/axis-v1_1k) by refine-axis (CC BY 4.0).

## Python

The `steppe` package is pure PyTorch and does not need ComfyUI:

```bash
pip install "steppe[standalone] @ git+https://github.com/TensorForger/ComfyUI-Steppe"
```

```python
from steppe import TranslateSettings, UpscaleSettings, compile_network, load_translator, load_upscaler

upscaler = load_upscaler("steppe_wan_2_1_200M_1step.safetensors")  # downloads from Hugging Face
upscaler.model.to("cuda")
compile_network(upscaler.model)  # optional: torch.compile, about 20% faster after a warm-up
# raw (unnormalized) Wan 2.1 VAE latents, [B, 16, T, H, W] or [B, 16, H, W]
upscaled = upscaler.upscale(latents, UpscaleSettings(spatial=True, temporal=False, hff=0.9, guidance=1.0))

flux_upscaler = load_upscaler("steppe_flux_2_200M_1step.safetensors")
flux_upscaler.model.to("cuda")
# FLUX.2 latents as ComfyUI and the diffusers FLUX.2 pipelines use them: 2x2 packed and batch norm normalized,
# [B, 128, H / 16, W / 16]
flux_upscaled = flux_upscaler.upscale(flux_latents, UpscaleSettings(hff=0.9, guidance=1.0))

translator = load_translator("steppe_h3_to_flux_2_200M_1step.safetensors")
translator.model.to("cuda")
# MiniMax-H3-Image latents as ComfyUI uses them, [B, 24, 1, H / 16, W / 16] -> FLUX.2 latents [B, 128, H / 16, W / 16]
flux_latents = translator.translate(h3_latents, TranslateSettings())
```

## Related

- [comfyui-flow-upscaler](https://github.com/tensorforger/comfyui-flow-upscaler): the ancestor of Steppe, a FLUX.2
  latent upscaler.
- [LUA: latent upscale adapters](https://arxiv.org/abs/2511.10629): single pass regression upscalers. Steppe is
  generative instead.

## License

MIT (see `LICENSE`). Steppe works on latents of the Wan 2.1 VAE (Apache-2.0, Wan Team, Alibaba Group) and of the
FLUX.2 VAE (Apache-2.0, Black Forest Labs); see `NOTICE`.
The H3 → FLUX.2 translator models (downloaded from
[Steppe-H3-to-Flux.2](https://huggingface.co/TensorForger/Steppe-H3-to-Flux.2), not part of this repository) are
distributed under the MiniMax-H3-Image Community License Agreement.
The H3 video upscaler weights use the [MiniMax H3 Community License Agreement](https://huggingface.co/TensorForger/Steppe-H3-Video/blob/main/LICENSE).
