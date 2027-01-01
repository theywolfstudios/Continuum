"""Keyframes (Experimental): stills pinned to moments of the whole run.

ComfyUI Core's ``MiniMaxH3AddGuide`` pins a still to a frame of one clip by
adding an entry to the conditioning's ``minimax_keyframes``; chained, it pins
several. A Continuum run is many clips inside one Sampler, so a graph cannot
wire Core's node to the clip that owns a moment. Here a keyframe names a frame
of the finished video, and the run gives it to the one physical group that
makes that frame, at Core's index inside that group.

The target arithmetic, the resize and the conditioning entry are the
package's own V3.7 Still Image Guide (``guide_timeline.py``), which did this
for a single still. What is added here: any number of them, and Tail Drop.

Tail Drop samples a continued chunk 17 frames longer and cuts those frames
from its END. A keyframe is resolved against the frames the chunk keeps and
counted from the chunk's start, so its index is the same in both, and it can
never land on a frame that is cut.
"""

from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
import hashlib
import json
from typing import Any, Iterator, Mapping

from ..guide_timeline import (
    GuideTargetError,
    StillImageGuideAssets,
    StillImageGuideSource,
    attach_still_image_guide,
    encode_still_image_guide,
    make_still_image_guide,
    prepare_still_image_guide_source,
    resolve_guide_for_physical_group,
)


KEYFRAMES_TYPE = "H3_CONTINUUM_KEYFRAMES"
KEYFRAMES_CONTRACT_VERSION = 1
KEYFRAMES_MAX = 64

_ACTIVE: ContextVar["Keyframes | None"] = ContextVar(
    "h3_continuum_keyframes", default=None,
)


class KeyframesError(ValueError):
    """A Keyframes bundle, or a moment in it, cannot be used."""


@dataclass(frozen=True, slots=True)
class Keyframes:
    """The bundle the helper nodes chain up and hand the Sampler."""

    guides: tuple[Mapping[str, Any], ...] = ()


def add_keyframe(image: Any, absolute_frame: Any, previous: Any = None) -> Keyframes:
    """``previous`` with one more still, in the order they were chained."""

    before = () if previous is None else validate_keyframes(previous).guides
    try:
        guide = make_still_image_guide(image, absolute_frame)
    except GuideTargetError as exc:
        raise KeyframesError(f"Keyframe: {exc}") from exc
    return validate_keyframes(Keyframes((*before, guide)))


def validate_keyframes(value: Any) -> Keyframes:
    if not isinstance(value, Keyframes):
        raise KeyframesError(
            "keyframes must come from H3 Continuum Keyframe (Experimental)"
        )
    if len(value.guides) > KEYFRAMES_MAX:
        raise KeyframesError(
            f"a run takes at most {KEYFRAMES_MAX} keyframes, got {len(value.guides)}"
        )
    frames = [int(guide["absolute_frame"]) for guide in value.guides]
    for frame in frames:
        if frames.count(frame) > 1:
            raise KeyframesError(
                f"two keyframes are on frame {frame}: one frame takes one picture"
            )
    return value


@contextmanager
def keyframes_scope(value: Keyframes | None) -> Iterator[Keyframes | None]:
    """Expose ``value`` to the nested Sampler layers of one execution."""

    validated = None if value is None else validate_keyframes(value)
    token = _ACTIVE.set(validated)
    try:
        yield validated
    finally:
        _ACTIVE.reset(token)


def active_keyframes() -> Keyframes | None:
    """The connected bundle when it holds a still, else None."""

    value = _ACTIVE.get()
    return value if value is not None and value.guides else None


@dataclass(slots=True)
class GroupKeyframes:
    """The stills one physical group was given, and where."""

    targets: list[dict[str, Any]]
    assets: list[StillImageGuideAssets]

    def attach(self, conditioning: list) -> list:
        for assets, target in zip(self.assets, self.targets):
            conditioning = attach_still_image_guide(conditioning, assets, target)
        return conditioning

    @property
    def images(self) -> dict[int, Any]:
        """The source pictures by frame index, for a Second Pass to re-encode."""

        return {
            int(target["resolved_frame_index"]): (
                assets.source.source_image
                if assets.source.source_image is not None
                else assets.source.image
            )
            for assets, target in zip(self.assets, self.targets)
        }

    @property
    def reports(self) -> list[str]:
        return [
            f"Keyframe: absolute_frame={target['absolute_frame']}, physical_group="
            f"{target['physical_group_index'] + 1}, logical_chunks="
            f"{target['logical_chunks']}, context_prefix="
            f"{target['context_prefix_frames']}, resolved_frame_index="
            f"{target['resolved_frame_index']}"
            for target in self.targets
        ]


class KeyframesRun:
    """One execution's keyframes: checked and resized before anything is
    encoded, encoded once, then handed to the group that owns each."""

    def __init__(self, sources: list[StillImageGuideSource], *, target_frames: int):
        self.sources = sources
        self.target_frames = int(target_frames)
        self._assets: list[StillImageGuideAssets] | None = None

    @property
    def contract(self) -> dict[str, Any]:
        return {
            "version": KEYFRAMES_CONTRACT_VERSION,
            "keyframes": [dict(source.contract) for source in self.sources],
        }

    def identity(self, base_hash: str) -> str:
        """Scope a run with keyframes without revising any other run's identity."""

        encoded = json.dumps(
            {"base_identity": str(base_hash), "keyframes": self.contract},
            sort_keys=True, separators=(",", ":"),
        ).encode("utf-8")
        return hashlib.sha256(encoded).hexdigest()

    def encode(self, video_vae: Any) -> None:
        if self._assets is None:
            self._assets = [
                encode_still_image_guide(video_vae, source) for source in self.sources
            ]

    def for_group(self, **geometry: Any) -> GroupKeyframes:
        """The keyframes whose frame this physical group makes."""

        if self._assets is None:
            raise KeyframesError("keyframes were asked for before they were encoded")
        targets: list[dict[str, Any]] = []
        owned: list[StillImageGuideAssets] = []
        for assets in self._assets:
            target = resolve_guide_for_physical_group(
                assets.source.absolute_frame,
                target_frames=self.target_frames,
                **geometry,
            )
            if target is not None:
                targets.append(target)
                owned.append(assets)
        return GroupKeyframes(targets, owned)


def make_keyframes_run(
    keyframes: Keyframes | None,
    *,
    width: int,
    height: int,
    target_frames: int,
    first_image: bool,
    last_image: bool,
    still_image_guide: int | None = None,
) -> KeyframesRun | None:
    """Check every moment against the run before anything is encoded."""

    if keyframes is None:
        return None
    target_frames = int(target_frames)
    for guide in keyframes.guides:
        frame = int(guide["absolute_frame"])
        if frame >= target_frames:
            raise KeyframesError(
                f"Keyframe: frame {frame} is past the end of the video, which "
                f"has frames 0-{target_frames - 1}"
            )
        taken = (
            "First Image" if first_image and frame == 0
            else "Last Image" if last_image and frame == target_frames - 1
            else "Still Image Guide" if still_image_guide == frame
            else None
        )
        if taken is not None:
            raise KeyframesError(
                f"Keyframe: frame {frame} already has the {taken}. Move the "
                f"keyframe or disconnect the {taken}."
            )
    sources = [
        prepare_still_image_guide_source(
            guide, output_width=int(width), output_height=int(height),
        )
        for guide in keyframes.guides
    ]
    return KeyframesRun(sources, target_frames=target_frames)
