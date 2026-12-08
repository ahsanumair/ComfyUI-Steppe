"""
MiniMax-H3 video latent upscaler (2x space + 2x frame rate): the AR8 recipe window transformer (run_0016) with the
pretrain conditioning (noise level + Immerkaer hff with a learned null) and configurable size.

Window transformer on the full resolution target latent grid, frames folded into the batch: DiT adaLN-zero blocks,
shifted 8x8 windows with axial RoPE and QK-norm, a bidirectional gated depthwise temporal convolution in every block,
a full 3D window attention (8x8 over all frames) in every `spatiotemporal_every`-th block, GELU MLP with a depthwise
3x3 convolution; learned source path (residual blocks per source frame, pixel shuffle 2x, time interpolation +
zero initialized correction), chunk phase embedding. Rectified flow on the per channel normalized residual over the
aligned source (time interpolation by H3 latent time centers + bilinear 2x); the residual statistics are buffers.

Latents are normalized H3 video latents [B, 24, T, H, W] (16x spatial compression, 5 + 17n pixel frames -> 2 + 5n
latents). Three upscale modes (UPSCALE_MODES), told apart by the source / target shapes (as in the Wan 2.1 model):
- spatiotemporal: [B, 24, T_s, h, w] at 12 fps -> [B, 24, T_t, 2h, 2w] at 24 fps,
- spatial: [B, 24, T, h, w] -> [B, 24, T, 2h, 2w] (same frames),
- temporal: [B, 24, T_s, H, W] at 12 fps -> [B, 24, T_t, H, W] at 24 fps,
with output frame k at input time k / 2 (T_s = 7 -> T_t = 12 for 22 -> 39 frames, 12 -> 22 for 39 -> 73). The mode
enters as a learned embedding of the condition and selects its own residual statistics; the source path skips the
spatial upsampling / the time interpolation when the mode does not need it.
"""

import math
from collections.abc import Iterator
from dataclasses import dataclass
from functools import lru_cache

import torch
import torch.nn as nn
import torch.nn.functional as functional

from .wan_transformer import PlainResidualBlock, make_group_norm, make_projection, window_merge, window_partition

LATENT_CHANNELS = 24
SOURCE_FRAME_STEP = 2
H3_CHUNK_FRAMES = 17
H3_LATENTS_PER_CHUNK = 5
H3_TOKEN_DROP = 3
FREQUENCY_DIM = 256
SIGMA_SCALE = 1000.0
HFF_SCALE = 1000.0
WINDOW_SIZE = 8
TILE_TOKENS = 8192
# Larger residual streams live in system RAM while their active spatial tiles run on the accelerator.
MAX_DEVICE_STREAM_BYTES = 256 * 1024**2
ROPE_BASE = 100.0
TEMPORAL_OFFSETS = (-1, 0, 1)
UPSCALE_MODES = ("spatiotemporal", "spatial", "temporal")


def upscale_mode_index(source_size: tuple[int, ...], target_size: tuple[int, ...]) -> int:
    """
    args:
        source_size, target_size: (T, H, W) latent sizes (trailing dims of [B, C, T, H, W] work as well)
    returns:
        index into UPSCALE_MODES
    """
    source_frames, source_height, source_width = source_size[-3:]
    target_frames, target_height, target_width = target_size[-3:]
    is_spatial = (target_height, target_width) != (source_height, source_width)
    is_temporal = target_frames != source_frames
    if is_spatial:
        assert (target_height, target_width) == (2 * source_height, 2 * source_width), (source_size, target_size)
    if not is_spatial and not is_temporal:
        raise ValueError(f"source {source_size} and target {target_size} have the same shape")
    return UPSCALE_MODES.index("spatiotemporal" if is_spatial and is_temporal else "spatial" if is_spatial else "temporal")


@dataclass(frozen=True)
class H3VideoConfig:
    width: int
    depth: int
    head_dim: int = 64
    mlp_ratio: int = 4
    condition_dim: int = 512
    source_encoder_blocks: int = 2
    spatiotemporal_every: int = 4


def latent_time_centers(num_pixel_frames: int, frame_step: float) -> list[float]:
    """
    Mean time of the pixel frames each H3 latent covers (frames past the end are the repeated last frame).

    returns:
        centers: 2 + 5n values for num_pixel_frames = 5 + 17n, in units of output frames (frame index * frame_step)
    """
    num_chunks = math.ceil(num_pixel_frames / H3_CHUNK_FRAMES)
    centers = []
    for chunk in range(num_chunks):
        start = chunk * H3_CHUNK_FRAMES
        groups = [[start]] + [list(range(start + 1 + 4 * group, start + 5 + 4 * group)) for group in range(4)]
        for frames in groups:
            clamped = [min(frame, num_pixel_frames - 1) for frame in frames]
            centers.append(sum(clamped) / len(clamped) * frame_step)
    return centers[: len(centers) - H3_TOKEN_DROP]


def pixel_frames_of(num_latent_frames: int) -> int:
    return 5 + H3_CHUNK_FRAMES * ((num_latent_frames - 2) // H3_LATENTS_PER_CHUNK)


@lru_cache(maxsize=32)
def temporal_interpolation(source_frames: int, target_frames: int) -> tuple[list[int], list[int], list[float]]:
    """
    For every target latent: the source latents before / after its time and the linear weight of the second one.

    returns:
        first_indices, second_indices, second_weights: [target_frames] each
    """
    source_times = latent_time_centers(pixel_frames_of(source_frames), SOURCE_FRAME_STEP)
    target_times = latent_time_centers(pixel_frames_of(target_frames), 1.0)
    first_indices, second_indices, weights = [], [], []
    for time_value in target_times:
        second = next(
            (index for index, source_time in enumerate(source_times) if source_time >= time_value),
            len(source_times) - 1,
        )
        first = max(0, second - 1) if source_times[second] > time_value else second
        span = source_times[second] - source_times[first]
        weight = 0.0 if span == 0 else (time_value - source_times[first]) / span
        first_indices.append(first)
        second_indices.append(second)
        weights.append(min(max(weight, 0.0), 1.0))
    return first_indices, second_indices, weights


def resample_time(features: torch.Tensor, target_frames: int) -> torch.Tensor:
    """
    args:
        features: [B, C, T_source, H, W]
    returns:
        features: [B, C, T_target, H, W], linear interpolation between the source latents around each target time
    """
    first, second, weights = temporal_interpolation(features.shape[2], target_frames)
    weight = torch.tensor(weights, device=features.device, dtype=features.dtype)[None, None, :, None, None]
    return features[:, :, first] * (1 - weight) + features[:, :, second] * weight


def align_source(latents_source: torch.Tensor, target_size: tuple[int, int, int]) -> torch.Tensor:
    """
    Time interpolation by H3 latent time centers (temporal modes) and bilinear 2x (spatial modes).

    args:
        latents_source: [B, C, T_source, h, w]
        target_size: (T_target, H, W), H = 2h or h
    returns:
        latents_aligned: [B, C, T_target, H, W]
    """
    target_frames, target_height, target_width = target_size
    resampled = latents_source
    if target_frames != latents_source.shape[2]:
        resampled = resample_time(latents_source, target_frames)
    if (target_height, target_width) == tuple(resampled.shape[3:]):
        return resampled
    batch_size, channels, frames, height, width = resampled.shape
    folded = resampled.permute(0, 2, 1, 3, 4).reshape(batch_size * frames, channels, height, width)
    upsampled = functional.interpolate(folded, scale_factor=2, mode="bilinear", align_corners=False)
    return upsampled.reshape(batch_size, frames, channels, 2 * height, 2 * width).permute(0, 2, 1, 3, 4)


def sinusoidal_embedding(values: torch.Tensor, scale: float) -> torch.Tensor:
    """
    args:
        values: [N]
    returns:
        embedding: [N, FREQUENCY_DIM], dtype: torch.float32
    """
    half_dim = FREQUENCY_DIM // 2
    exponents = torch.arange(half_dim, device=values.device, dtype=torch.float32) / half_dim
    frequencies = torch.exp(-math.log(10000.0) * exponents)
    angles = values.float()[:, None] * scale * frequencies[None, :]
    return torch.cat([angles.sin(), angles.cos()], dim=1)


class ConditioningEncoder(nn.Module):
    """
    RMS normalized sum of MLP embeddings of the noise level and of the hff (dropped hff uses a learned null embedding)
    and a learned embedding of the upscale mode.
    """

    def __init__(self, condition_dim: int) -> None:
        super().__init__()
        self.sigma_projection = make_projection(condition_dim)
        self.hff_projection = make_projection(condition_dim)
        self.guidance_projection: nn.Sequential | None = None
        self.null_hff = nn.Parameter(torch.zeros(condition_dim))
        self.mode_embedding = nn.Embedding(len(UPSCALE_MODES), condition_dim)

    def forward(
        self, sigmas: torch.Tensor, hff: torch.Tensor, hff_mask: torch.Tensor, modes: torch.Tensor,
        guidance: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """
        args:
            sigmas: [B], values: [0...1], 1 is pure noise
            hff: [B], values: [0...1] (any value where hff_mask is False)
            hff_mask: [B], dtype: torch.bool, False = null hff
            modes: [B], dtype: torch.long, index into UPSCALE_MODES
        returns:
            condition: [B, condition_dim]
        """
        weight_dtype = self.sigma_projection[0].weight.dtype
        sigma_embedding = self.sigma_projection(sinusoidal_embedding(sigmas, SIGMA_SCALE).to(weight_dtype))
        hff_embedding = self.hff_projection(sinusoidal_embedding(hff.nan_to_num(0.0), HFF_SCALE).to(weight_dtype))
        hff_embedding = torch.where(hff_mask[:, None], hff_embedding, self.null_hff.to(hff_embedding.dtype)[None])
        condition = sigma_embedding + hff_embedding + self.mode_embedding(modes).to(hff_embedding.dtype)
        if self.guidance_projection is not None:
            scales = torch.ones_like(sigmas) if guidance is None else guidance
            condition = condition + self.guidance_projection(sinusoidal_embedding(scales - 1, 500.0).to(weight_dtype))
        return functional.rms_norm(condition, (condition.shape[-1],))


class SourceEncoder(nn.Module):
    """
    Learned upsampling of the source latents: residual blocks per source frame, pixel shuffle 2x (spatial modes),
    linear resampling to the target latent times plus a zero initialized correction from the two source frames around
    each target time (temporal modes).
    """

    def __init__(self, channels: int, blocks: int) -> None:
        super().__init__()
        self.input_conv = nn.Conv2d(LATENT_CHANNELS, channels, 3, padding=1)
        self.blocks = nn.Sequential(*(PlainResidualBlock(channels) for _ in range(blocks)))
        self.upsample_norm = make_group_norm(channels)
        self.upsample = nn.Conv2d(channels, 4 * channels, 3, padding=1)
        self.temporal_correction = nn.Conv2d(2 * channels, channels, 1)
        self.output = nn.Conv2d(channels, channels, 1)

    def encode_frames(self, frames: torch.Tensor, spatial: bool) -> torch.Tensor:
        """Encode whole [N,C,h,w] source frames so GroupNorm sees their full spatial extent."""
        features = self.blocks(self.input_conv(frames))
        if spatial:
            features = functional.pixel_shuffle(self.upsample(functional.silu(self.upsample_norm(features))), 2)
        return features

    def output_frames(
        self, source: torch.Tensor, target_size: tuple[int, int, int]
    ) -> Iterator[torch.Tensor]:
        """Yield [1,D,H,W] per target frame for one [1,C,T,h,w] source, retaining two encoded neighbors."""
        target_frames, height, width = target_size
        spatial = (height, width) != tuple(source.shape[-2:])

        @lru_cache(maxsize=2)
        def encoded(index: int) -> torch.Tensor:
            return self.encode_frames(source[:, :, index], spatial)

        if target_frames == source.shape[2]:
            for index in range(target_frames):
                yield self.output(encoded(index))
            return
        first, second, weights = temporal_interpolation(source.shape[2], target_frames)
        weights = source.new_tensor(weights)
        for index, (left, right) in enumerate(zip(first, second)):
            before, after = encoded(left), encoded(right)
            weight = weights[index]
            interpolated = before * (1 - weight) + after * weight
            yield self.output(interpolated + self.temporal_correction(torch.cat((before, after), dim=1)))

    def forward(self, latents_source: torch.Tensor, target_size: tuple[int, int, int]) -> torch.Tensor:
        """
        args:
            latents_source: [B, C, T_source, h, w]
            target_size: (T_target, H, W), H = 2h (spatial modes) or h
        returns:
            features: [B * T_target, D, H, W]
        """
        batch_size, channels, source_frames, height, width = latents_source.shape
        target_frames, target_height, target_width = target_size
        folded = latents_source.permute(0, 2, 1, 3, 4).reshape(batch_size * source_frames, channels, height, width)
        features = self.encode_frames(folded, (target_height, target_width) != (height, width))
        dim = features.shape[1]
        if target_frames == source_frames:
            output = self.output(features)
        else:
            features = features.reshape(batch_size, source_frames, dim, target_height, target_width)
            features = features.permute(0, 2, 1, 3, 4)
            first, second, _ = temporal_interpolation(source_frames, target_frames)
            interpolated = resample_time(features, target_frames)  # [B, D, T_target, H, W]
            pair = torch.cat([features[:, :, first], features[:, :, second]], dim=1)  # [B, 2D, T_target, H, W]
            pair = pair.permute(0, 2, 1, 3, 4).reshape(batch_size * target_frames, 2 * dim, target_height, target_width)
            interpolated = interpolated.permute(0, 2, 1, 3, 4).reshape(
                batch_size * target_frames, dim, target_height, target_width
            )
            output = self.output(interpolated + self.temporal_correction(pair))
        return output


def axial_rope_tables(coordinates: torch.Tensor, head_dim: int) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Axial rotary tables: the head_dim / 2 rotation pairs are split equally between the coordinate axes (the remainder
    is not rotated).

    args:
        coordinates: [L, A], float
    returns:
        cosine, sine: [L, head_dim / 2]
    """
    pairs = head_dim // 2
    axes = coordinates.shape[1]
    per_axis = pairs // axes
    frequencies = ROPE_BASE ** (-torch.arange(per_axis, dtype=torch.float32) / per_axis)
    angles = torch.cat([coordinates[:, axis : axis + 1] * frequencies[None] for axis in range(axes)], dim=1)
    angles = functional.pad(angles, (0, pairs - angles.shape[1]))
    return angles.cos(), angles.sin()


def apply_rope(features: torch.Tensor, cosine: torch.Tensor, sine: torch.Tensor) -> torch.Tensor:
    """
    args:
        features: [N, heads, L, Dh]
        cosine, sine: [L, Dh / 2]
    returns:
        features: [N, heads, L, Dh]
    """
    cosine = cosine.to(features.dtype)
    sine = sine.to(features.dtype)
    even, odd = features[..., 0::2], features[..., 1::2]
    return torch.stack([even * cosine - odd * sine, even * sine + odd * cosine], dim=-1).flatten(-2)


def window_grid(size: int) -> torch.Tensor:
    """
    returns:
        coordinates: [size * size, 2] (row, column), float
    """
    grid = torch.meshgrid(torch.arange(size), torch.arange(size), indexing="ij")
    return torch.stack(grid, dim=-1).reshape(-1, 2).float()


class TemporalConvolution(nn.Module):
    """
    Bidirectional gated depthwise temporal convolution (zero padding): out_t = W_o (silu(g_t) * sum_o w_o v_{t+o}).
    """

    def __init__(self, dim: int) -> None:
        super().__init__()
        self.input = nn.Linear(dim, 2 * dim)
        self.weight = nn.Parameter(torch.empty(len(TEMPORAL_OFFSETS), dim))
        self.output = nn.Linear(dim, dim)

    def forward(self, tokens: torch.Tensor, num_frames: int) -> torch.Tensor:
        """
        args:
            tokens: [B * T, H, W, D]
        returns:
            mixed: [B * T, H, W, D]
        """
        count, height, width, dim = tokens.shape
        projected = self.input(tokens).reshape(count // num_frames, num_frames, height, width, 2 * dim)
        gate, value = projected.chunk(2, dim=-1)
        before = max(0, -min(TEMPORAL_OFFSETS))
        after = max(0, max(TEMPORAL_OFFSETS))
        padded = functional.pad(value, (0, 0, 0, 0, 0, 0, before, after))
        mixed = sum(
            self.weight[index] * padded[:, before + offset : before + offset + num_frames]
            for index, offset in enumerate(TEMPORAL_OFFSETS)
        )
        return self.output((functional.silu(gate) * mixed).reshape(count, height, width, dim))


class SpatiotemporalWindowAttention(nn.Module):
    """
    Full 3D window attention: a (shifted) WINDOW_SIZE window over all frames of the clip (bidirectional), 3-axis RoPE
    (frame, row, column), QK-norm.
    """

    def __init__(self, dim: int, head_dim: int) -> None:
        super().__init__()
        self.head_dim = head_dim
        self.heads = dim // head_dim
        self.qkv = nn.Linear(dim, 3 * dim)
        self.output = nn.Linear(dim, dim)
        self.query_norm = nn.RMSNorm(head_dim, eps=1e-6)
        self.key_norm = nn.RMSNorm(head_dim, eps=1e-6)

    def rotary_tables(self, frames: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
        grid = window_grid(WINDOW_SIZE)
        time = torch.arange(frames).repeat_interleave(len(grid))[:, None]
        coordinates = torch.cat((time, grid.repeat(frames, 1)), dim=1)
        cosine, sine = axial_rope_tables(coordinates, self.head_dim)
        return cosine.to(device), sine.to(device)

    def forward(
        self, tokens: torch.Tensor, num_frames: int, shifted: bool,
        rotary: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> torch.Tensor:
        """
        args:
            tokens: [B * T, H, W, D]
        returns:
            attended: [B * T, H, W, D]
        """
        window = WINDOW_SIZE
        shift = window // 2 if shifted else 0
        count, height, width, dim = tokens.shape
        batch_size = count // num_frames
        if shift:
            tokens = torch.roll(tokens, (-shift, -shift), dims=(1, 2))
        windows = window_partition(self.qkv(tokens))  # [B * T, windows, t, 3D]
        num_windows = windows.shape[1]
        windows = windows.reshape(batch_size, num_frames, num_windows, window**2, 3 * dim).transpose(1, 2)
        qkv = windows.reshape(batch_size * num_windows, num_frames * window**2, 3, self.heads, self.head_dim)
        query, key, value = qkv.permute(2, 0, 3, 1, 4)
        cosine, sine = rotary if rotary is not None else self.rotary_tables(num_frames, tokens.device)
        query = apply_rope(self.query_norm(query), cosine, sine)
        key = apply_rope(self.key_norm(key), cosine, sine)
        # Bound score allocations on backends that materialize the attention matrix. Splitting
        # queries preserves the entire sequence of keys and values for each output.
        length = query.shape[2]
        query_chunk = max(1, (64 * 1024**2) // (4 * query.shape[0] * self.heads * length))
        if rotary is not None and query_chunk < length and not (
            query.is_cuda and torch.backends.cuda.can_use_flash_attention(
                torch.backends.cuda.SDPAParams(query, key, value, None, 0.0, False, False)
            )
        ):
            attended = torch.empty_like(query)
            for first in range(0, length, query_chunk):
                part = slice(first, first + query_chunk)
                attended[:, :, part] = functional.scaled_dot_product_attention(query[:, :, part], key, value)
        else:
            attended = functional.scaled_dot_product_attention(query, key, value)
        attended = attended.transpose(1, 2).reshape(batch_size, num_windows, num_frames, window**2, dim)
        attended = attended.transpose(1, 2).reshape(count, num_windows, window**2, dim)
        attended = window_merge(self.output(attended), height, width)
        if shift:
            attended = torch.roll(attended, (shift, shift), dims=(1, 2))
        return attended


class TransformerBlock(nn.Module):
    """
    DiT block with adaLN-zero: (shifted, mask-free) window self-attention with axial RoPE and QK-norm, the temporal
    convolution, optionally a full spatiotemporal window attention, GELU MLP with a depthwise 3x3 convolution.
    """

    def __init__(self, config: H3VideoConfig, shifted: bool, spatiotemporal: bool) -> None:
        super().__init__()
        dim = config.width
        hidden = config.mlp_ratio * dim
        self.head_dim = config.head_dim
        self.heads = dim // config.head_dim
        self.shift = WINDOW_SIZE // 2 if shifted else 0
        self.num_sublayers = 4 if spatiotemporal else 3
        self.modulation = nn.Sequential(nn.SiLU(), nn.Linear(config.condition_dim, 3 * self.num_sublayers * dim))
        self.norm = nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6)
        self.qkv = nn.Linear(dim, 3 * dim)
        self.attention_output = nn.Linear(dim, dim)
        self.query_norm = nn.RMSNorm(config.head_dim, eps=1e-6)
        self.key_norm = nn.RMSNorm(config.head_dim, eps=1e-6)
        cosine, sine = axial_rope_tables(window_grid(WINDOW_SIZE), config.head_dim)
        self.register_buffer("rope_cos", cosine, persistent=False)
        self.register_buffer("rope_sin", sine, persistent=False)
        self.temporal = TemporalConvolution(dim)
        self.spatiotemporal = SpatiotemporalWindowAttention(dim, config.head_dim) if spatiotemporal else None
        self.feed_forward_input = nn.Linear(dim, hidden)
        self.feed_forward_conv = nn.Conv2d(hidden, hidden, 3, padding=1, groups=hidden)
        self.feed_forward_output = nn.Linear(hidden, dim)

    def _attention(self, tokens: torch.Tensor, shift: int) -> torch.Tensor:
        """
        args:
            tokens: [N, H, W, D]
        returns:
            attended: [N, H, W, D]
        """
        count, height, width, dim = tokens.shape
        if shift:
            tokens = torch.roll(tokens, (-shift, -shift), dims=(1, 2))
        windows = window_partition(self.qkv(tokens))
        num_windows, window_tokens = windows.shape[1], windows.shape[2]
        qkv = windows.reshape(count * num_windows, window_tokens, 3, self.heads, self.head_dim).permute(2, 0, 3, 1, 4)
        query = apply_rope(self.query_norm(qkv[0]), self.rope_cos, self.rope_sin)
        key = apply_rope(self.key_norm(qkv[1]), self.rope_cos, self.rope_sin)
        attended = functional.scaled_dot_product_attention(query, key, qkv[2])
        attended = attended.permute(0, 2, 1, 3).reshape(count, num_windows, window_tokens, dim)
        attended = window_merge(self.attention_output(attended), height, width)
        if shift:
            attended = torch.roll(attended, (shift, shift), dims=(1, 2))
        return attended

    def _feed_forward(self, tokens: torch.Tensor) -> torch.Tensor:
        hidden = self.feed_forward_input(tokens).permute(0, 3, 1, 2)
        hidden = self.feed_forward_conv(hidden).permute(0, 2, 3, 1)
        return self.feed_forward_output(functional.gelu(hidden, approximate="tanh"))

    def _mix(
        self, tokens: torch.Tensor, modulation: tuple[torch.Tensor, ...], num_frames: int, shift: int,
        rotary: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> torch.Tensor:
        shift_a, scale_a, gate_a, shift_t, scale_t, gate_t = modulation[:6]
        tokens = tokens + gate_a * self._attention(self.norm(tokens) * (1 + scale_a) + shift_a, shift)
        tokens = tokens + gate_t * self.temporal(self.norm(tokens) * (1 + scale_t) + shift_t, num_frames)
        if self.spatiotemporal is not None:
            shift_s, scale_s, gate_s = modulation[9:]
            normed = self.norm(tokens) * (1 + scale_s) + shift_s
            tokens = tokens + gate_s * self.spatiotemporal(normed, num_frames, bool(shift), rotary)
        return tokens

    def forward(self, tokens: torch.Tensor, condition: torch.Tensor, num_frames: int) -> torch.Tensor:
        modulation = self.modulation(condition)[:, None, None, :].chunk(3 * self.num_sublayers, dim=-1)
        shift_f, scale_f, gate_f = modulation[6:9]
        tokens = self._mix(tokens, modulation, num_frames, self.shift)
        return tokens + gate_f * self._feed_forward(self.norm(tokens) * (1 + scale_f) + shift_f)

    def forward_tiled(self, tokens: torch.Tensor, condition: torch.Tensor, num_frames: int) -> None:
        """Update [B*T,H,W,D] in place; each attention tile contains whole windows across all T frames."""
        count, height, width, _ = tokens.shape
        device = condition.device
        modulation = self.modulation(condition)[:, None, None, :].chunk(3 * self.num_sublayers, dim=-1)
        side = max(1, math.isqrt(TILE_TOKENS // count) // WINDOW_SIZE) * WINDOW_SIZE
        rotary = self.spatiotemporal.rotary_tables(num_frames, device) if self.spatiotemporal is not None else None
        for y in range(0, height, side):
            for x in range(0, width, side):
                y0, y1 = y + self.shift, min(y + side, height) + self.shift
                x0, x1 = x + self.shift, min(x + side, width) + self.shift
                if y1 <= height and x1 <= width:
                    region = (slice(None), slice(y0, y1), slice(x0, x1))
                else:
                    # These windows wrap at the edge of the global grid exactly as in torch.roll.
                    rows = torch.arange(y0, y1, device=tokens.device) % height
                    cols = torch.arange(x0, x1, device=tokens.device) % width
                    region = (slice(None), rows[:, None], cols[None, :])
                tile = tokens[region].to(device)
                tokens[region] = self._mix(tile, modulation, num_frames, 0, rotary).to(tokens.device)
                del tile

        # The 3x3 feed-forward convolution is frame-local. Stage its output separately so every
        # band reads the original halo on both sides, including where attention tiles meet.
        shift, scale, gate = modulation[6:9]
        frame_chunk = max(1, TILE_TOKENS // (height * width))
        for first in range(0, count, frame_chunk):
            part = slice(first, first + frame_chunk)
            frames = tokens[part]
            output = torch.empty_like(frames)
            band = max(1, TILE_TOKENS // (len(frames) * width))
            for start in range(0, height, band):
                end = min(start + band, height)
                top, bottom = max(0, start - 1), min(height, end + 1)
                patch = frames[:, top:bottom].to(device)
                hidden = self._feed_forward(self.norm(patch) * (1 + scale[part]) + shift[part])
                core = slice(start - top, end - top)
                output[:, start:end].copy_(patch[:, core] + gate[part] * hidden[:, core])
            frames.copy_(output)


class H3VideoUpscalerTransformer(nn.Module):
    """
    The upscaler: 3x3 convolution stem on [noisy residual, aligned source] + learned source path + chunk phase
    embedding, `depth` blocks alternating regular and shifted windows, and an adaLN output head.
    """

    supports_temporal = True

    def __init__(self, config: H3VideoConfig, guided: bool) -> None:
        super().__init__()
        self.config = config
        self.guided = guided
        self.tiling = "auto"
        dim = config.width
        self.conditioning = ConditioningEncoder(config.condition_dim)
        if guided:
            self.conditioning.guidance_projection = make_projection(config.condition_dim)
        self.phase_embedding = nn.Embedding(H3_LATENTS_PER_CHUNK, dim)
        self.input_conv = nn.Conv2d(2 * LATENT_CHANNELS, dim, 3, padding=1)
        self.source_encoder = SourceEncoder(dim, config.source_encoder_blocks)
        every = config.spatiotemporal_every
        self.blocks = nn.ModuleList(
            TransformerBlock(config, shifted=index % 2 == 1, spatiotemporal=every > 0 and index % every == every - 1)
            for index in range(config.depth)
        )
        self.output_modulation = nn.Sequential(nn.SiLU(), nn.Linear(config.condition_dim, 2 * dim))
        self.output_norm = nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6)
        self.output = nn.Linear(dim, LATENT_CHANNELS)
        shape = (len(UPSCALE_MODES), LATENT_CHANNELS)
        self.register_buffer("residual_mean", torch.empty(shape))
        self.register_buffer("residual_std", torch.empty(shape))

    @property
    def dtype(self) -> torch.dtype:
        return self.input_conv.weight.dtype

    def uses_tiles(self, tokens: int) -> bool:
        return self.tiling == "tiled" or (self.tiling == "auto" and tokens > TILE_TOKENS)

    def activation_bytes(self, frames: int, height: int, width: int) -> int:
        tokens = frames * height * width
        feature_bytes = self.config.width * self.input_conv.weight.element_size()
        expansion = 3 + 3 * self.config.mlp_ratio
        if not self.uses_tiles(tokens):
            return tokens * feature_bytes * expansion
        stream = tokens * feature_bytes
        resident = stream if stream <= MAX_DEVICE_STREAM_BYTES else 0
        # Whole-frame source encoder, a full-time attention window, or a feed-forward band with its halo.
        tile_tokens = max(TILE_TOKENS, frames * WINDOW_SIZE**2)
        workspace = max(10 * height * width, expansion * (tile_tokens + 2 * width))
        return resident + workspace * feature_bytes + tokens * LATENT_CHANNELS * 24

    def residual_statistics(
        self, source_shape: tuple[int, ...], target_shape: tuple[int, ...]
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        returns:
            mean, std: [1, C, 1, 1, 1] of the upscale mode of these shapes
        """
        mode = upscale_mode_index(tuple(source_shape), tuple(target_shape))
        view = (1, LATENT_CHANNELS, 1, 1, 1)
        return self.residual_mean[mode].view(view), self.residual_std[mode].view(view)

    def from_residual(self, residual: torch.Tensor, latents_source: torch.Tensor) -> torch.Tensor:
        target_size = tuple(residual.shape[2:])
        aligned = align_source(latents_source.float(), target_size)
        mean, std = self.residual_statistics(latents_source.shape, target_size)
        return aligned + mean + std * residual.float()

    def forward(
        self,
        noisy_residual: torch.Tensor,
        sigmas: torch.Tensor,
        latents_source: torch.Tensor,
        hff: torch.Tensor,
        hff_mask: torch.Tensor,
        guidance: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """
        args:
            guidance: optional [B] distilled HFF guidance scale, default 1
            noisy_residual: [B, C, T, H, W] (flow space), H and W divisible by WINDOW_SIZE
            sigmas: [B], values: [0...1], 1 is pure noise
            latents_source: [B, C, T_source, h, w]; the shapes select the upscale mode (h = H / 2 spatial modes, h = H
                temporal; T_source = T spatial, (T + 2) / 2 in temporal modes)
            hff: [B], values: [0...1]
            hff_mask: [B], dtype: torch.bool, False = null hff
        returns:
            velocity: [B, C, T, H, W] (noise - residual)
        """
        batch_size, channels, num_frames, height, width = noisy_residual.shape
        target_size = (num_frames, height, width)
        mode = upscale_mode_index(tuple(latents_source.shape), target_size)
        modes = torch.full((batch_size,), mode, dtype=torch.long, device=noisy_residual.device)
        condition = self.conditioning(sigmas, hff, hff_mask, modes, guidance).repeat_interleave(num_frames, dim=0)  # [B * T, D_c]
        latents_source = latents_source.to(noisy_residual.dtype)
        stacked = torch.cat([noisy_residual, align_source(latents_source, target_size)], dim=1)  # [B, 2C, T, H, W]
        folded = stacked.permute(0, 2, 1, 3, 4).reshape(batch_size * num_frames, 2 * channels, height, width)
        phases = torch.arange(num_frames, device=folded.device) % H3_LATENTS_PER_CHUNK
        phase = self.phase_embedding(phases.repeat(batch_size))[:, None, None, :]
        shift, scale = self.output_modulation(condition)[:, None, None, :].chunk(2, dim=-1)
        if self.uses_tiles(batch_size * num_frames * height * width):
            stream_shape = (batch_size * num_frames, height, width, self.config.width)
            stream_bytes = math.prod(stream_shape) * folded.element_size()
            storage = "cpu" if stream_bytes > MAX_DEVICE_STREAM_BYTES else folded.device
            tokens = folded.new_empty(stream_shape, device=storage)
            for batch in range(batch_size):
                source = latents_source[batch : batch + 1]
                for frame, encoded in enumerate(self.source_encoder.output_frames(source, target_size)):
                    index = batch * num_frames + frame
                    features = self.input_conv(folded[index : index + 1]) + encoded
                    tokens[index : index + 1].copy_(features.permute(0, 2, 3, 1) + phase[index : index + 1])
            del features, encoded
            for block in self.blocks:
                block.forward_tiled(tokens, condition, num_frames)
            velocity = folded.new_empty((batch_size * num_frames, height, width, channels))
            frame_chunk = max(1, TILE_TOKENS // (height * width))
            for first in range(0, len(tokens), frame_chunk):
                part = slice(first, first + frame_chunk)
                modulated = self.output_norm(tokens[part].to(folded.device)) * (1 + scale[part]) + shift[part]
                velocity[part] = self.output(modulated)
        else:
            features = self.input_conv(folded) + self.source_encoder(latents_source, target_size)
            tokens = features.permute(0, 2, 3, 1) + phase
            for block in self.blocks:
                tokens = block(tokens, condition, num_frames)
            velocity = self.output(self.output_norm(tokens) * (1 + scale) + shift)
        return velocity.reshape(batch_size, num_frames, height, width, channels).permute(0, 4, 1, 2, 3)
