"""Public helper node that switches Tail Drop on for the V3.9 Sampler."""

from __future__ import annotations

from .tail_drop import (
    SOUND_RELEASE_DEFAULT,
    SOUND_RELEASE_MAX,
    SOUND_RELEASE_MIN,
    TAIL_DROP_TYPE,
    make_tail_drop,
)


class H3ContinuumTailDrop:
    """Continue each chunk from before its degraded last frames."""

    CATEGORY = "MiniMax H3/Continuum/Input"
    DESCRIPTION = (
        "Experimental. H3's last frames of a chunk come out slightly "
        "degraded. On, every chunk that another chunk continues is sampled "
        "17 frames longer than it keeps, those frames are cut, and the next "
        "chunk carries on from just before them, with the sound held to the "
        "real end and handed over gradually. Chunk lengths and the total do "
        "not change. Off, or disconnected, changes nothing. From Roycho's "
        "Geiru Context, by way of H3 Motion Context."
    )
    SEARCH_ALIASES = [
        "H3 Continuum Tail Drop",
        "Geiru drop",
        "drop last 17 frames",
        "sound release",
    ]
    RETURN_TYPES = (TAIL_DROP_TYPE,)
    RETURN_NAMES = ("tail_drop",)
    FUNCTION = "build"

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "drop_tail": ("BOOLEAN", {
                    "default": False,
                    "label_on": "on",
                    "label_off": "off",
                    "display_name": "Drop Tail",
                    "tooltip": (
                        "On: each continued chunk's last 17 frames are cut and "
                        "the next chunk carries on from the frames before them. "
                        "Needs Continuity = Balanced, Continuation Backend = "
                        "Standard and Audio Continuity on. Each continued chunk "
                        "samples 17 extra frames."
                    ),
                }),
                "sound_release": ("INT", {
                    "default": SOUND_RELEASE_DEFAULT,
                    "min": SOUND_RELEASE_MIN,
                    "max": SOUND_RELEASE_MAX,
                    "step": 1,
                    "display_name": "Sound Release",
                    "tooltip": (
                        "How gently the carried sound hands over to the new "
                        "sound, in audio steps (40 a second). Stops pops on "
                        "noisy sound like water or wind. 12 is the default, 0 "
                        "switches at once. Only used while Drop Tail is on."
                    ),
                }),
            },
        }

    def build(self, drop_tail=False, sound_release=SOUND_RELEASE_DEFAULT):
        return (make_tail_drop(drop_tail, sound_release),)


NODE_CLASS_MAPPINGS = {"H3ContinuumTailDrop": H3ContinuumTailDrop}
NODE_DISPLAY_NAME_MAPPINGS = {
    "H3ContinuumTailDrop": "H3 Continuum Tail Drop (Experimental)",
}
