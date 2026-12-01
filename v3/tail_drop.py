"""Tail Drop and Sound Release for the Masked AV continuation (Experimental).

H3's last frames of a clip come out slightly degraded, and a continuation
that holds them carries that into the next chunk. Tail Drop treats every
chunk that another chunk continues as ending 17 frames (one whole
1, 4, 4, 4, 4 latent cycle, 5 steps) early: the chunk is sampled 17 frames
longer than it will keep, those frames are cut when the chunk is accepted,
and the next chunk holds the 22 frames before them. Kept lengths, the
assembly plan and the exact total are therefore the same as without it.

The sound is not cut short with the picture. The next chunk holds the
previous chunk's sound from the first held frame to its REAL end, past the
cut, so the sound runs on unbroken while the new picture starts. Sound
Release lets the last held steps go gradually (the mask rises from 0 towards
1) so H3 hands over without a pop; the release never reaches back past the
join.

PROVENANCE

Ported from H3 Motion Context 0.8.0
(https://github.com/NikoDemon80/ComfyUI-H3-Motion-Context, GPL-3.0),
``nodes.py``: ``_drop_tail`` (``cut_tail`` here), and the sound half and
release ramp of ``MiniMaxH3MotionContext._masked`` (``hold_sound_through``
here), with their index arithmetic unchanged. The method is Roycho's
(roycho87, Geiru Context Suite), from seitanism's MultiRef. See
THIRD_PARTY_NOTICES.md.

Continuum additions around the port: the per-run scope, the Run identity
suffix, the check that runs before anything samples, and
``restore_held_sound``, which reapplies the fully held sound after sampling
the way ``restore_masked_av_prefix`` reapplies the prefix.
"""

from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
import hashlib
from typing import Any, Iterator

import torch

from ..constants import FPS, FRAME_PER_TOKEN
from ..state import extract_av_streams
from ..temporal import (
    align_frame_count_up,
    audio_latent_t,
    context_slots,
    make_extension_shape,
    video_latent_t,
)


TAIL_DROP_TYPE = "H3_CONTINUUM_TAIL_DROP"
TAIL_DROP_CONTRACT_VERSION = 1
# Geiru Context's drop_last: one whole 1, 4, 4, 4, 4 cycle.
TAIL_DROP_FRAMES = 17
TAIL_DROP_STEPS = 5
# The Masked AV route this rides on holds 22 frames (Balanced).
TAIL_DROP_CONTEXT_FRAMES = 22
SOUND_RELEASE_DEFAULT = 12
SOUND_RELEASE_MIN = 0
SOUND_RELEASE_MAX = 64

_ACTIVE: ContextVar["TailDrop | None"] = ContextVar(
    "h3_continuum_tail_drop", default=None,
)


class TailDropError(ValueError):
    """A Tail Drop bundle, a chunk or a carried sound cannot be used."""


@dataclass(frozen=True, slots=True)
class TailDrop:
    """The bundle the helper node hands the Sampler."""

    enabled: bool = False
    sound_release: int = SOUND_RELEASE_DEFAULT


@dataclass(frozen=True, slots=True)
class TailDropCarry:
    """The cut chunk's sound, from the first frame the next chunk holds to
    the chunk's real end. Lives only between two chunks of one execution."""

    sound: torch.Tensor
    context_frames: int
    drop_frames: int
    source_frames: int


@dataclass(frozen=True, slots=True)
class HeldSound:
    """What ``hold_sound_through`` held in one chunk's target."""

    steps: int
    release: int
    asked_release: int

    @property
    def locked(self) -> int:
        """Audio steps held with a mask of exactly 0."""
        return self.steps - self.release

    @property
    def report(self) -> str:
        return (
            f"tail drop sound held {self.steps}T to the previous chunk's real "
            f"end, released over {self.release}T (asked {self.asked_release})"
        )


def make_tail_drop(enabled: Any = False, sound_release: Any = SOUND_RELEASE_DEFAULT) -> TailDrop:
    return validate_tail_drop(TailDrop(bool(enabled), sound_release))


def validate_tail_drop(value: Any) -> TailDrop:
    if not isinstance(value, TailDrop):
        raise TailDropError(
            "tail_drop must come from H3 Continuum Tail Drop (Experimental)"
        )
    if type(value.enabled) is not bool:
        raise TailDropError("Tail Drop on/off must be a boolean")
    release = value.sound_release
    if type(release) is bool or not isinstance(release, int):
        raise TailDropError("Sound Release must be a whole number of audio steps")
    if not SOUND_RELEASE_MIN <= release <= SOUND_RELEASE_MAX:
        raise TailDropError(
            f"Sound Release must be {SOUND_RELEASE_MIN}-{SOUND_RELEASE_MAX} "
            f"audio steps, got {release}"
        )
    return value


@contextmanager
def tail_drop_scope(value: TailDrop | None) -> Iterator[TailDrop | None]:
    """Expose ``value`` to the nested Sampler layers of one execution."""

    validated = None if value is None else validate_tail_drop(value)
    token = _ACTIVE.set(validated)
    try:
        yield validated
    finally:
        _ACTIVE.reset(token)


def active_tail_drop() -> TailDrop | None:
    """The connected bundle when it is switched on, else None.

    Disconnected and switched off are the same thing to the runtime: None,
    and a run that is byte for byte the run without this input.
    """

    value = _ACTIVE.get()
    return value if value is not None and value.enabled else None


def tail_drop_identity(base_hash: str, tail_drop: TailDrop | None) -> str:
    """Scope Tail Drop runs without revising any other run's identity."""

    if tail_drop is None:
        return str(base_hash)
    payload = (
        f"{base_hash}|tail_drop_v{TAIL_DROP_CONTRACT_VERSION}="
        f"{TAIL_DROP_FRAMES}|sound_release={int(tail_drop.sound_release)}"
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def tail_drop_refusal(
    *,
    masked_av: bool,
    driving_audio: bool,
    timeline_video: bool,
    still_image_guide: bool,
) -> str | None:
    """Why this run cannot use Tail Drop, or None. Checked before sampling.

    A Second Pass is not in the list, and cannot be: the Sampler captures its
    refine context on every run, connected or not, so the Sampler never knows
    whether one follows. It does not need to. A Second Pass refines the frames
    a chunk keeps, and the runtime captures a cut chunk as it is kept.
    """

    if not masked_av:
        return (
            "Tail Drop needs the Masked AV route: Continuity = Balanced - 22 "
            "frames, Continuation Backend = Standard and Audio Continuity on. "
            "Disconnect Tail Drop or change those settings."
        )
    blocked = [
        name
        for name, connected in (
            ("Driving Audio", driving_audio),
            ("Timeline Video", timeline_video),
            ("Still Image Guide", still_image_guide),
        )
        if connected
    ]
    if blocked:
        return (
            "Tail Drop cannot be combined with " + " or ".join(blocked) + ": "
            "they are placed against each chunk's sampled frames, and Tail "
            "Drop samples 17 frames a chunk does not keep. Disconnect one."
        )
    return None


def _frames(steps: int) -> int:
    """Pixel frames covered by ``steps`` latent steps from cycle position 0."""

    return sum(FRAME_PER_TOKEN[index % 5] for index in range(max(0, int(steps))))


def held_sound_steps(context_frames: int = TAIL_DROP_CONTEXT_FRAMES,
                     drop_frames: int = TAIL_DROP_FRAMES) -> int:
    """Audio steps a carried sound spans: the held frames plus the cut."""

    return audio_latent_t(int(context_frames) + int(drop_frames))


def tail_drop_plan_error(cumulative_targets, *, has_initial_state: bool = False) -> str | None:
    """Name the first chunk a Tail Drop run could not sample, or None.

    ``cumulative_targets[k]`` is the visible frames chunks 1..k+1 aim at
    together, as the sequence runtime computes them. This replays the
    runtime's frame plan with every continued chunk sampled 17 frames long,
    and applies the two guards ``hold_sound_through`` and ``cut_tail`` apply
    while sampling, so a short chunk is refused before the first chunk
    renders. Pure integer grid math: no model, no tensors.
    """

    targets = [int(value) for value in cumulative_targets]
    count = len(targets)
    if count < 2:
        return None
    context = TAIL_DROP_CONTEXT_FRAMES
    hold = held_sound_steps()
    retained = 0
    for index in range(count):
        continued = index < count - 1
        if index == 0 and not has_initial_state:
            total = align_frame_count_up(targets[0])
            retained = total
            receives_carry = False
        else:
            shape = make_extension_shape(
                context, max(1, targets[index] - retained) / FPS,
            )
            total = shape.total_frames
            retained += shape.net_new_frames
            receives_carry = index > 0
        sampled = total + (TAIL_DROP_FRAMES if continued else 0)
        if continued and video_latent_t(total) < context_slots(context):
            return (
                f"Tail Drop: chunk {index + 1} keeps {total} frames, fewer than "
                f"the {context} the next chunk holds. Lengthen chunk {index + 1} "
                "or disconnect Tail Drop."
            )
        if receives_carry and hold * 2 >= audio_latent_t(sampled):
            needed = _shortest_sampled_frames(hold)
            return (
                f"Tail Drop: chunk {index + 1} samples {sampled} frames, too few "
                f"to hold the previous chunk's sound ({hold} audio steps must be "
                f"under half of the chunk; it needs {needed} frames). Lengthen "
                f"chunk {index + 1} to about "
                f"{_seconds_for(needed, continued=continued, context=context):g} "
                "seconds or disconnect Tail Drop."
            )
    return None


def _shortest_sampled_frames(hold: int) -> int:
    frames = 5
    while hold * 2 >= audio_latent_t(frames):
        frames += 17
    return frames


def _seconds_for(sampled: int, *, continued: bool, context: int) -> float:
    kept_new = sampled - (TAIL_DROP_FRAMES if continued else 0) - context
    # one decimal, rounded up: the runtime snaps to the 17-frame grid
    return -(-kept_new * 10 // FPS) / 10


def _nested(parts):
    try:
        import comfy.nested_tensor
    except Exception as exc:  # pragma: no cover - ComfyUI runtime only
        raise RuntimeError(f"ComfyUI NestedTensor helper unavailable: {exc}") from exc
    return comfy.nested_tensor.NestedTensor(tuple(parts))


def cut_tail(
    sampled_latent: dict[str, Any],
    *,
    drop_frames: int = TAIL_DROP_FRAMES,
    context_frames: int = TAIL_DROP_CONTEXT_FRAMES,
) -> tuple[dict[str, Any], TailDropCarry]:
    """The chunk without its last ``drop_frames`` frames, picture and sound,
    as if it had ended there, and the sound the next chunk holds.

    The carried sound runs from the first frame the next chunk will hold to
    this chunk's real end (past the cut), on H3's audio grid, 5/3 of a step
    per frame.
    """

    drop_frames = int(drop_frames)
    if drop_frames != TAIL_DROP_FRAMES:
        raise TailDropError(
            f"Tail Drop is {TAIL_DROP_FRAMES} frames, got {drop_frames}"
        )
    video, audio = extract_av_streams(sampled_latent)
    full_steps = int(video.shape[2])
    drop_steps = drop_frames // 17 * 5
    keep = full_steps - drop_steps
    if keep < 1:
        raise TailDropError(
            f"the chunk has {full_steps} latent steps, too few for a Tail "
            f"Drop of {drop_frames} frames"
        )
    kept_frames = _frames(keep)
    # H3 sizes the sound to the nearest audio step for a frame count
    a_keep = audio_latent_t(kept_frames)
    if a_keep > int(audio.shape[-1]):
        raise TailDropError("the chunk's sound is shorter than its picture")

    steps = context_slots(int(context_frames))
    start = keep - steps
    if start < 0 or start % 5:
        raise TailDropError(
            f"the chunk's last {steps} kept steps do not start a "
            "1, 4, 4, 4, 4 cycle"
        )
    # sound from the first held frame to the chunk's real end
    held_frames = _frames(full_steps) - _frames(start)
    first = audio_latent_t(_frames(start))
    a_steps = audio_latent_t(held_frames)
    a_steps = min(a_steps, int(audio.shape[-1]) - first)
    if a_steps < 1 or first + a_steps > int(audio.shape[-1]):
        raise TailDropError(
            f"the chunk's sound is too short to carry {a_steps} audio steps "
            f"from step {first}"
        )
    sound = audio[..., first:first + a_steps].detach().to("cpu").contiguous().clone()
    if not bool(torch.isfinite(sound.float()).all().item()):
        raise TailDropError("the carried sound contains NaN or Inf")

    result = dict(sampled_latent)
    result["samples"] = _nested(
        (video[:, :, :keep].contiguous(), audio[..., :a_keep].contiguous())
    )
    result.pop("noise_mask", None)
    return result, TailDropCarry(
        sound=sound,
        context_frames=int(context_frames),
        drop_frames=drop_frames,
        source_frames=_frames(full_steps),
    )


def hold_sound_through(
    target_latent: dict[str, Any],
    carry: TailDropCarry,
    *,
    context_frames: int,
    sound_release: int,
) -> tuple[dict[str, Any], HeldSound]:
    """Hold the previous chunk's sound to its real end in a masked target.

    ``target_latent`` is the Masked AV target: the previous chunk's kept
    frames are already in its first latent steps with a noise mask of 0.
    The carried sound is written into the first audio steps and locked the
    same way, so it runs on unbroken while this chunk's own picture starts.
    The last ``sound_release`` held steps are let go gradually, the mask
    rising from 0 towards 1, and never before the join (the held frames'
    end), so the sound across the join stays exact.
    """

    if not isinstance(carry, TailDropCarry):
        raise TailDropError("the carried sound is not a Tail Drop carry")
    if int(carry.context_frames) != int(context_frames):
        raise TailDropError(
            f"the carried sound was cut for a {carry.context_frames}-frame "
            f"hold, this chunk holds {int(context_frames)}"
        )
    video, audio = extract_av_streams(target_latent)
    mask = target_latent.get("noise_mask")
    if mask is None or not hasattr(mask, "unbind"):
        raise TailDropError("Tail Drop needs the Masked AV target's noise mask")
    video_mask, audio_mask = list(mask.unbind())[:2]

    sound = carry.sound
    if not torch.is_tensor(sound) or sound.ndim != 4:
        raise TailDropError("the carried sound must be a four-dimensional Tensor")
    if tuple(sound.shape[:3]) != tuple(audio.shape[:3]):
        raise TailDropError(
            f"the previous chunk's sound is {tuple(sound.shape)}, this one "
            f"{tuple(audio.shape)}"
        )
    a_steps = int(sound.shape[-1])
    if a_steps < 1 or a_steps * 2 >= int(audio.shape[-1]):
        raise TailDropError(
            f"this chunk has {int(audio.shape[-1])} audio steps, too few to "
            f"hold {a_steps} from the previous chunk"
        )
    held_audio = audio.clone()
    held_audio[..., :a_steps] = sound.to(device=audio.device, dtype=audio.dtype)
    held_mask = audio_mask.clone()
    held_mask[..., :a_steps] = 0.0
    # let the held sound go over its last steps, never before the join
    join = audio_latent_t(int(context_frames))
    release = max(0, min(int(sound_release), a_steps - join))
    for k in range(release):
        held_mask[..., a_steps - release + k] = (k + 1.0) / (release + 1.0)

    result = dict(target_latent)
    result["samples"] = _nested((video, held_audio))
    result["noise_mask"] = _nested((video_mask, held_mask))
    return result, HeldSound(
        steps=a_steps, release=release, asked_release=int(sound_release),
    )


def restore_held_sound(
    sampled_latent: dict[str, Any],
    target_latent: dict[str, Any],
    held: HeldSound,
) -> dict[str, Any]:
    """Reapply the fully held sound after sampler integration rounding.

    Only the steps held with a mask of exactly 0; the released steps are
    this chunk's own and stay as sampled.
    """

    locked = int(held.locked)
    if locked < 1:
        return sampled_latent
    sampled_video, sampled_audio = extract_av_streams(sampled_latent)
    _, target_audio = extract_av_streams(target_latent)
    if tuple(sampled_audio.shape) != tuple(target_audio.shape):
        raise TailDropError(
            "sampled audio shape does not match the held target: "
            f"sampled={tuple(sampled_audio.shape)}, target={tuple(target_audio.shape)}"
        )
    restored = sampled_audio.clone()
    restored[..., :locked].copy_(
        target_audio[..., :locked].to(device=restored.device, dtype=restored.dtype)
    )
    result = dict(sampled_latent)
    result["samples"] = _nested((sampled_video, restored))
    return result
