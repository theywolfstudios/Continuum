"""Public helper node that switches Re-anchor on for the V3.9 Sampler."""

from __future__ import annotations

from .re_anchor import (
    RE_ANCHOR_TYPE,
    STRENGTH_DEFAULT,
    STRENGTH_MAX,
    STRENGTH_MIN,
    make_re_anchor,
)


class H3ContinuumReAnchor:
    """Pull each join's carried frames back toward the look the video began with."""

    CATEGORY = "MiniMax H3/Continuum/Input"
    DESCRIPTION = (
        "Experimental. Over many chunks the contrast and colour can walk "
        "away from where the video began, because every chunk continues "
        "from the one before it. On, the look of the first frames the run "
        "carries forward (the end of chunk 1) is the anchor, and at every "
        "later join the carried frames are pulled part of the way back to "
        "it before the next chunk continues. Only global brightness, "
        "contrast and colour are matched. Chunk lengths, the total and the "
        "sound do not change. Off, or disconnected, changes nothing."
    )
    SEARCH_ALIASES = [
        "H3 Continuum Re-anchor",
        "reanchor",
        "colour drift",
        "color drift",
        "contrast drift",
    ]
    RETURN_TYPES = (RE_ANCHOR_TYPE,)
    RETURN_NAMES = ("re_anchor",)
    FUNCTION = "build"

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "re_anchor": ("BOOLEAN", {
                    "default": False,
                    "label_on": "on",
                    "label_off": "off",
                    "display_name": "Re-anchor",
                    "tooltip": (
                        "On: from the third chunk on, the frames each chunk "
                        "continues from are colour-matched toward the frames "
                        "chunk 2 continued from. Works with every Continuity. "
                        "Each corrected join decodes and encodes the carried "
                        "frames with the Video VAE."
                    ),
                }),
                "strength": ("FLOAT", {
                    "default": STRENGTH_DEFAULT,
                    "min": STRENGTH_MIN,
                    "max": STRENGTH_MAX,
                    "step": 0.05,
                    "display_name": "Strength",
                    "tooltip": (
                        "How far the carried frames are pulled to the anchor "
                        "at each join. 0.5 is the default; 1 matches the "
                        "anchor's brightness, contrast and colour fully; 0 "
                        "does nothing. Lower it when the scene's light is "
                        "meant to change. Only used while Re-anchor is on."
                    ),
                }),
            },
        }

    def build(self, re_anchor=False, strength=STRENGTH_DEFAULT):
        return (make_re_anchor(re_anchor, strength),)


NODE_CLASS_MAPPINGS = {"H3ContinuumReAnchor": H3ContinuumReAnchor}
NODE_DISPLAY_NAME_MAPPINGS = {
    "H3ContinuumReAnchor": "H3 Continuum Re-anchor (Experimental)",
}
