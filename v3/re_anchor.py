"""Re-anchor for chunk continuation (Experimental).

Every chunk after the first continues from frames the chunk before it made.
It takes on their look and adds a little of its own, so over many chunks the
contrast, saturation and colour walk away from where the video began
(Issue #13). Re-anchor measures the look of the first frames a run carries
forward, the end of its first chunk, and at every later join pulls the
carried frames part of the way back to that look before the next chunk
continues from them.

Only the copy the next chunk continues from is changed. The frames a chunk
keeps, the State, the sound, the plans and every length are the same as
without it, so the correction shows as the next chunk's own frames starting
from the corrected look.

What is matched is global and nothing else: the mean and the spread of luma
and of two chroma differences over the carried frames. No blur, warp, resize
or per-pixel map, so where things are in the picture does not move. The
carried frames are decoded with the connected Video VAE, adjusted, and
encoded again: one decode for the anchor, then one decode and one encode
for each later join.

PROVENANCE

The appearance arithmetic is ``soft_match_rgb_appearance`` from this
package's own Issue #13 R2.7 diagnostic
(``tools/gpu_diagnostic_node/soft_reanchor.py``), unchanged: a global
Y/U/V mean and standard-deviation match, scales held to 0.5-2.0, blended at
a strength. That diagnostic corrected one join (Group 4) against a stored
copy of the first carried frames. New here: every join after the first is
corrected, the anchor is kept as its six numbers instead of its frames, a
join already at the anchor is left untouched, and the per-run scope and
Run identity suffix.
"""

from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
import hashlib
import math
from typing import Any, Iterator

import torch


RE_ANCHOR_TYPE = "H3_CONTINUUM_RE_ANCHOR"
RE_ANCHOR_CONTRACT_VERSION = 1
STRENGTH_DEFAULT = 0.5
STRENGTH_MIN = 0.0
STRENGTH_MAX = 1.0
# The diagnostic's own bounds on how far a spread may be stretched or squeezed.
SCALE_MIN = 0.5
SCALE_MAX = 2.0
# A correction smaller than half an 8-bit level is not worth a VAE round trip.
QUIET_DELTA_RMS = 0.5 / 255.0
_EPSILON = 1.0e-6

_ACTIVE: ContextVar["ReAnchor | None"] = ContextVar(
    "h3_continuum_re_anchor", default=None,
)


class ReAnchorError(ValueError):
    """A Re-anchor bundle, the carried frames or the Video VAE cannot be used."""


@dataclass(frozen=True, slots=True)
class ReAnchor:
    """The bundle the helper node hands the Sampler."""

    enabled: bool = False
    strength: float = STRENGTH_DEFAULT


@dataclass(frozen=True, slots=True)
class Appearance:
    """The global look of some frames: six numbers, no picture."""

    luma_mean: float
    luma_std: float
    chroma_u_mean: float
    chroma_u_std: float
    chroma_v_mean: float
    chroma_v_std: float


def make_re_anchor(enabled: Any = False, strength: Any = STRENGTH_DEFAULT) -> ReAnchor:
    if type(strength) is not bool and isinstance(strength, (int, float)):
        strength = float(strength)
    return validate_re_anchor(ReAnchor(bool(enabled), strength))


def validate_re_anchor(value: Any) -> ReAnchor:
    if not isinstance(value, ReAnchor):
        raise ReAnchorError(
            "re_anchor must come from H3 Continuum Re-anchor (Experimental)"
        )
    if type(value.enabled) is not bool:
        raise ReAnchorError("Re-anchor on/off must be a boolean")
    strength = value.strength
    if type(strength) is bool or not isinstance(strength, (int, float)):
        raise ReAnchorError("Re-anchor Strength must be a number")
    if not math.isfinite(strength) or not STRENGTH_MIN <= strength <= STRENGTH_MAX:
        raise ReAnchorError(
            f"Re-anchor Strength must be {STRENGTH_MIN:g}-{STRENGTH_MAX:g}, "
            f"got {strength}"
        )
    return value


@contextmanager
def re_anchor_scope(value: ReAnchor | None) -> Iterator[ReAnchor | None]:
    """Expose ``value`` to the nested Sampler layers of one execution."""

    validated = None if value is None else validate_re_anchor(value)
    token = _ACTIVE.set(validated)
    try:
        yield validated
    finally:
        _ACTIVE.reset(token)


def active_re_anchor() -> ReAnchor | None:
    """The connected bundle when it is switched on and does something.

    Disconnected, switched off and a Strength of 0 are the same thing to the
    runtime: None, and a run that is byte for byte the run without this
    input.
    """

    value = _ACTIVE.get()
    if value is None or not value.enabled or float(value.strength) <= 0.0:
        return None
    return value


def re_anchor_joins(*, chunks: int, has_initial_state: bool = False) -> int:
    """How many joins a run corrects: every join after the first one.

    The first frames a run carries are the anchor, so a run with a single
    join has nothing to correct and does not use the Video VAE for this.
    """

    joins = max(0, int(chunks) - 1) + (1 if has_initial_state else 0)
    return max(0, joins - 1)


def re_anchor_identity(base_hash: str, re_anchor: ReAnchor | None) -> str:
    """Scope Re-anchor runs without revising any other run's identity."""

    if re_anchor is None:
        return str(base_hash)
    payload = (
        f"{base_hash}|re_anchor_v{RE_ANCHOR_CONTRACT_VERSION}"
        f"|strength={float(re_anchor.strength):.4f}"
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _pixels(value: Any, *, label: str) -> torch.Tensor:
    if not torch.is_tensor(value) or value.ndim != 5 or int(value.shape[-1]) != 3:
        raise ReAnchorError(f"{label} must be [B,F,H,W,3] RGB pixels")
    measured = value.detach().float()
    if not bool(torch.isfinite(measured).all().item()):
        raise ReAnchorError(f"{label} contains NaN or Inf")
    return measured


def _luma_chroma(rgb: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    red, green, blue = rgb.unbind(dim=-1)
    luma = 0.2126 * red + 0.7152 * green + 0.0722 * blue
    return luma, blue - luma, red - luma


def measure_appearance(pixels: torch.Tensor) -> Appearance:
    """The global look of ``pixels``."""

    luma, chroma_u, chroma_v = _luma_chroma(_pixels(pixels, label="pixels"))
    return Appearance(
        luma_mean=float(luma.mean().item()),
        luma_std=float(luma.std(unbiased=False).item()),
        chroma_u_mean=float(chroma_u.mean().item()),
        chroma_u_std=float(chroma_u.std(unbiased=False).item()),
        chroma_v_mean=float(chroma_v.mean().item()),
        chroma_v_std=float(chroma_v.std(unbiased=False).item()),
    )


def _matched(channel: torch.Tensor, mean: float, std: float) -> tuple[torch.Tensor, float]:
    current_mean = channel.mean()
    current_std = channel.std(unbiased=False).clamp_min(_EPSILON)
    scale = (max(float(std), _EPSILON) / current_std).clamp(SCALE_MIN, SCALE_MAX)
    return (channel - current_mean) * scale + float(mean), float(scale.item())


def match_appearance(
    pixels: torch.Tensor,
    anchor: Appearance,
    *,
    strength: float = STRENGTH_DEFAULT,
) -> tuple[torch.Tensor, dict[str, float]]:
    """``pixels`` pulled ``strength`` of the way to the anchor's look.

    Matches only global luma and chroma statistics, so every pixel keeps its
    place. Returns float32 pixels in 0-1 and what the match did.
    """

    amount = float(strength)
    if not STRENGTH_MIN <= amount <= STRENGTH_MAX:
        raise ReAnchorError("Re-anchor Strength must be in [0,1]")
    if not isinstance(anchor, Appearance):
        raise ReAnchorError("the anchor is not a measured appearance")
    current = _pixels(pixels, label="carried frames")
    luma, chroma_u, chroma_v = _luma_chroma(current)
    matched_y, luma_scale = _matched(luma, anchor.luma_mean, anchor.luma_std)
    matched_u, u_scale = _matched(chroma_u, anchor.chroma_u_mean, anchor.chroma_u_std)
    matched_v, v_scale = _matched(chroma_v, anchor.chroma_v_mean, anchor.chroma_v_std)
    matched_r = matched_y + matched_v
    matched_b = matched_y + matched_u
    matched_g = (matched_y - 0.2126 * matched_r - 0.0722 * matched_b) / 0.7152
    fully = torch.stack((matched_r, matched_g, matched_b), dim=-1).clamp(0.0, 1.0)
    adjusted = (current + amount * (fully - current)).clamp(0.0, 1.0)
    delta = adjusted - current
    return adjusted, {
        "luma_scale": luma_scale,
        "chroma_u_scale": u_scale,
        "chroma_v_scale": v_scale,
        "delta_rms": float(delta.square().mean().sqrt().item()),
    }


class ReAnchorRun:
    """One execution's anchor, and the joins corrected against it."""

    def __init__(self, settings: ReAnchor) -> None:
        self.settings = validate_re_anchor(settings)
        self.anchor: Appearance | None = None
        self.anchor_chunk: int | None = None
        self.corrected: list[int] = []

    def _decode(self, video_context: torch.Tensor, video_vae: Any) -> torch.Tensor:
        if not torch.is_tensor(video_context) or video_context.ndim != 5:
            raise ReAnchorError("the carried frames must be a [B,C,T,H,W] latent")
        if not callable(getattr(video_vae, "decode", None)) or not callable(
            getattr(video_vae, "encode", None)
        ):
            raise ReAnchorError("Re-anchor needs the connected Video VAE")
        pixels = video_vae.decode(video_context)
        if not torch.is_tensor(pixels) or pixels.ndim != 5:
            raise ReAnchorError(
                "Video VAE decode must return pixels with shape [B,F,H,W,C]"
            )
        if int(pixels.shape[0]) != int(video_context.shape[0]):
            raise ReAnchorError("Video VAE decode changed the batch size")
        return _pixels(pixels, label="decoded carried frames")

    def apply(
        self,
        video_context: torch.Tensor,
        *,
        video_vae: Any,
        chunk: int,
    ) -> tuple[torch.Tensor, str]:
        """The frames chunk ``chunk`` should continue from, and what was done.

        The first call measures the anchor and returns ``video_context``
        itself. Later calls return a corrected copy; the input is never
        written to.
        """

        chunk = int(chunk)
        pixels = self._decode(video_context, video_vae)
        if self.anchor is None:
            self.anchor = measure_appearance(pixels)
            self.anchor_chunk = chunk
            return video_context, (
                f"re-anchor: the frames chunk {chunk} continues from are the "
                f"anchor (luma {self.anchor.luma_mean:.3f}, spread "
                f"{self.anchor.luma_std:.3f})"
            )
        strength = float(self.settings.strength)
        before = measure_appearance(pixels)
        adjusted, moved = match_appearance(pixels, self.anchor, strength=strength)
        if moved["delta_rms"] < QUIET_DELTA_RMS:
            return video_context, (
                f"re-anchor: the frames chunk {chunk} continues from are "
                "already at the anchor; left as they are"
            )
        # Core's Video VAE encode takes one [F,H,W,C] sequence at a time.
        encoded_batches = []
        expected = (1, *(int(value) for value in video_context.shape[1:]))
        for batch_index in range(int(adjusted.shape[0])):
            encoded = video_vae.encode(adjusted[batch_index])
            if not torch.is_tensor(encoded) or tuple(
                int(value) for value in encoded.shape
            ) != expected:
                raise ReAnchorError(
                    "the Video VAE round trip changed the carried frames' "
                    f"latent shape: {tuple(getattr(encoded, 'shape', ()))} "
                    f"instead of {expected}"
                )
            encoded_batches.append(encoded)
        corrected = (
            encoded_batches[0] if len(encoded_batches) == 1
            else torch.cat(encoded_batches, dim=0)
        ).detach().to(device=video_context.device, dtype=video_context.dtype).contiguous()
        if not bool(torch.isfinite(corrected.float()).all().item()):
            raise ReAnchorError("the corrected carried frames contain NaN or Inf")
        after = measure_appearance(adjusted)
        self.corrected.append(chunk)
        return corrected, (
            f"re-anchor: the frames chunk {chunk} continues from pulled "
            f"{strength:.0%} of the way to chunk {self.anchor_chunk}'s anchor "
            f"(luma {before.luma_mean:.3f} -> {after.luma_mean:.3f}, spread "
            f"{before.luma_std:.3f} -> {after.luma_std:.3f}, contrast x"
            f"{moved['luma_scale']:.3f}, colour x{moved['chroma_u_scale']:.3f}/"
            f"{moved['chroma_v_scale']:.3f})"
        )
