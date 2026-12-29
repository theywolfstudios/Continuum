"""Generated Reference for the V3.9 Sampler (Experimental).

A run that opens on a First Image can give that image to its later chunks as
a Reference Image, so they keep its setting and look. A run that opens on
its prompt alone has no such picture until its first chunk has been made.

Generated Reference is that picture: the first frame the run makes, the
first frame of its first chunk, decoded with the connected Video VAE and put
in one of the nine original Reference Image slots for the chunks after the
first. From there it is a Reference Image like any other: prepared at the
connected Reference Size, encoded, counted against the per-chunk limit, and
named in a prompt by its slot's ``@R`` tag.

The first chunk is never given it: the frame does not exist until that chunk
has been sampled. So the chunks that are given it cannot be encoded ahead
of sampling with the rest; they are encoded together once the frame exists,
which is one more turn of the text encoder in a run.

It needs a run that makes its own first chunk and keeps nothing between
Queues: Full Run with Run Storage off. With Run Storage, Review or a State
to continue from, the chunks a later Queue reuses would be tied to a picture
that Queue does not have, so the Sampler refuses before it samples.
"""

from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
import hashlib
from typing import Any, Iterator

import torch

from ..constants import MAX_CHUNKS
from .reference_routing import REFERENCE_SLOT_IDS, parse_chunk_selector


GENERATED_REFERENCE_TYPE = "H3_CONTINUUM_GENERATED_REFERENCE"
GENERATED_REFERENCE_CONTRACT_VERSION = 1
SLOT_DEFAULT = 1
SLOT_MIN = 1
# The nine original slots: every run's routing request names them, connected
# or not, so filling one during a run adds no slot a run did not already have.
SLOT_MAX = len(REFERENCE_SLOT_IDS)
CHUNKS_DEFAULT = "all"
# The smallest clip H3 has is 5 frames, two latent steps (1 + 4 frames). The
# first step is the first frame by itself; the second is decoded with it so
# the Video VAE is handed a length it is built for.
OPENING_LATENT_STEPS = 2

_ACTIVE: ContextVar["GeneratedReferenceRoute | None"] = ContextVar(
    "h3_continuum_generated_reference", default=None,
)


class GeneratedReferenceError(ValueError):
    """A Generated Reference bundle, its slot, its chunks or the frame cannot be used."""


@dataclass(frozen=True, slots=True)
class GeneratedReference:
    """The bundle the helper node hands the Sampler."""

    enabled: bool = False
    slot: int = SLOT_DEFAULT
    chunks: str = CHUNKS_DEFAULT


@dataclass(frozen=True, slots=True)
class GeneratedReferenceRoute:
    """One execution's resolved request: the slot, and the chunks given it."""

    slot_id: str
    chunks: tuple[int, ...]

    @property
    def selector(self) -> str:
        return ",".join(map(str, self.chunks))


def make_generated_reference(
    enabled: Any = False, slot: Any = SLOT_DEFAULT, chunks: Any = CHUNKS_DEFAULT,
) -> GeneratedReference:
    return validate_generated_reference(
        GeneratedReference(bool(enabled), slot, chunks)
    )


def validate_generated_reference(value: Any) -> GeneratedReference:
    if not isinstance(value, GeneratedReference):
        raise GeneratedReferenceError(
            "generated_reference must come from H3 Continuum Generated "
            "Reference (Experimental)"
        )
    if type(value.enabled) is not bool:
        raise GeneratedReferenceError("Generated Reference on/off must be a boolean")
    slot = value.slot
    if type(slot) is bool or not isinstance(slot, int) or not SLOT_MIN <= slot <= SLOT_MAX:
        raise GeneratedReferenceError(
            f"Generated Reference Slot must be a whole number {SLOT_MIN}-{SLOT_MAX}, "
            f"got {slot!r}"
        )
    parsed = parse_chunk_selector(value.chunks, total_chunks=MAX_CHUNKS)
    if not parsed.valid:
        details = "; ".join(issue.message for issue in parsed.issues)
        raise GeneratedReferenceError(f"Generated Reference Chunks: {details}")
    return value


def route_generated_reference(
    value: GeneratedReference | None,
    *,
    images: tuple[Any, ...],
    chunks: int,
) -> GeneratedReferenceRoute | None:
    """What a bundle asks of one run, or None when it asks for nothing.

    Disconnected, switched off, and a selection with no chunk after the
    first (a single chunk, ``off``, or only chunk 1) are the same thing to
    the Sampler: None, and a run that is byte for byte the run without this
    input. ``images`` are the Reference Image sockets as connected, R1
    first.
    """

    if value is None:
        return None
    value = validate_generated_reference(value)
    if not value.enabled:
        return None
    slot = int(value.slot)
    if slot <= len(images) and images[slot - 1] is not None:
        raise GeneratedReferenceError(
            f"Generated Reference fills Reference Image {slot} (@R{slot}), and an "
            "image is connected there. Leave that socket empty or choose another Slot."
        )
    selected = parse_chunk_selector(value.chunks, total_chunks=MAX_CHUNKS).logical_chunks
    # The frame is the first chunk's own, so that chunk is never given it.
    given = tuple(n for n in selected if 2 <= n <= int(chunks))
    if not given:
        return None
    return GeneratedReferenceRoute(REFERENCE_SLOT_IDS[slot - 1], given)


@contextmanager
def generated_reference_scope(
    route: GeneratedReferenceRoute | None,
) -> Iterator[GeneratedReferenceRoute | None]:
    """Expose ``route`` to the nested Sampler layers of one execution."""

    if route is not None and not isinstance(route, GeneratedReferenceRoute):
        raise GeneratedReferenceError(
            "generated_reference must come from H3 Continuum Generated "
            "Reference (Experimental)"
        )
    token = _ACTIVE.set(route)
    try:
        yield route
    finally:
        _ACTIVE.reset(token)


def active_generated_reference() -> GeneratedReferenceRoute | None:
    """This execution's route, or None: a run without the input."""

    return _ACTIVE.get()


def generated_reference_refusal(
    *,
    run_storage: bool,
    session: bool,
    initial_state: bool,
    review: bool,
) -> str | None:
    """Why this run cannot make its own Reference, or None when it can."""

    reason = None
    if initial_state:
        reason = (
            "it continues from a State, so its first chunk is not the first "
            "this video has"
        )
    elif run_storage or session:
        reason = (
            "Run Storage keeps chunks for a later Queue, which would not have "
            "the frame they were given"
        )
    elif review:
        reason = "Review stops between chunks and resumes in a later Queue"
    if reason is None:
        return None
    return (
        "Generated Reference (Experimental) needs Full Run with Run Storage "
        f"off: {reason}. Nothing was sampled. Switch Generated Reference off, "
        "or connect a picture to that Reference Image slot instead."
    )


def generated_reference_identity(
    base_hash: str, route: GeneratedReferenceRoute | None,
) -> str:
    """Scope Generated Reference runs without revising any other run's identity."""

    if route is None:
        return str(base_hash)
    payload = (
        f"{base_hash}|generated_reference_v{GENERATED_REFERENCE_CONTRACT_VERSION}"
        f"|slot={route.slot_id}|chunks={route.selector}"
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def first_frame_image(video_latent: Any, *, video_vae: Any) -> torch.Tensor:
    """The first frame of a chunk's video latent, as a ``[1,H,W,3]`` image.

    Decodes the chunk's first two latent steps, its first 5 frames, and
    keeps the first. Float32 in 0-1 on the CPU, as a connected IMAGE is.
    """

    if (not torch.is_tensor(video_latent) or video_latent.ndim != 5
            or int(video_latent.shape[2]) < OPENING_LATENT_STEPS):
        raise GeneratedReferenceError(
            "the first chunk's video must be a [B,C,T,H,W] latent of at least "
            f"{OPENING_LATENT_STEPS} steps"
        )
    decode = getattr(video_vae, "decode", None)
    if not callable(decode):
        raise GeneratedReferenceError("Generated Reference needs the connected Video VAE")
    pixels = decode(video_latent[:1, :, :OPENING_LATENT_STEPS].contiguous())
    if (not torch.is_tensor(pixels) or pixels.ndim != 5
            or int(pixels.shape[-1]) != 3 or int(pixels.shape[1]) < 1):
        raise GeneratedReferenceError(
            "Video VAE decode must return pixels with shape [B,F,H,W,3]"
        )
    frame = pixels[:1, 0].detach().to(device="cpu", dtype=torch.float32)
    if not bool(torch.isfinite(frame).all().item()):
        raise GeneratedReferenceError("the first chunk's first frame contains NaN or Inf")
    return frame.clamp(0.0, 1.0).contiguous()
