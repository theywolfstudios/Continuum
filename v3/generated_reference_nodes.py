"""Public helper node that switches Generated Reference on for the V3.9 Sampler."""

from __future__ import annotations

from .generated_reference import (
    CHUNKS_DEFAULT,
    GENERATED_REFERENCE_TYPE,
    SLOT_DEFAULT,
    SLOT_MAX,
    SLOT_MIN,
    make_generated_reference,
)


class H3ContinuumGeneratedReference:
    """Give the chunks after the first the first frame the run makes."""

    CATEGORY = "MiniMax H3/Continuum/Input"
    DESCRIPTION = (
        "Experimental. A run that opens on its prompt alone has no picture "
        "of where it began to give its later chunks. On, the first frame "
        "the run makes (the first frame of chunk 1) is decoded with the "
        "Video VAE and used as a Reference Image in the chosen slot for the "
        "chunks after the first, so they keep the setting and look the "
        "video opened on. Chunk 1 is never given it. Needs Full Run with "
        "Run Storage off. Off, or disconnected, changes nothing."
    )
    SEARCH_ALIASES = [
        "H3 Continuum Generated Reference",
        "first frame reference",
        "generated first frame",
        "opening frame reference",
    ]
    RETURN_TYPES = (GENERATED_REFERENCE_TYPE,)
    RETURN_NAMES = ("generated_reference",)
    FUNCTION = "build"

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "generated_reference": ("BOOLEAN", {
                    "default": False,
                    "label_on": "on",
                    "label_off": "off",
                    "display_name": "Generated Reference",
                    "tooltip": (
                        "On: the first frame of chunk 1 becomes a Reference "
                        "Image for the chunks after it. Those chunks are "
                        "encoded once that frame exists, so the text encoder "
                        "takes one more turn in the run."
                    ),
                }),
                "slot": ("INT", {
                    "default": SLOT_DEFAULT,
                    "min": SLOT_MIN,
                    "max": SLOT_MAX,
                    "step": 1,
                    "display_name": "Slot",
                    "tooltip": (
                        "The Reference Image slot the frame fills: 1 is @R1. "
                        "Leave that socket of Reference Images V3.9 empty. "
                        "It counts against the per-chunk limit like a "
                        "connected image."
                    ),
                }),
                "chunks": ("STRING", {
                    "default": CHUNKS_DEFAULT,
                    "display_name": "Chunks",
                    "tooltip": (
                        "The chunks given the frame: all, off, or a list "
                        "such as 2,4-6. Chunk 1 is left out whatever is "
                        "written, since the frame is its own."
                    ),
                }),
            },
        }

    def build(self, generated_reference=False, slot=SLOT_DEFAULT, chunks=CHUNKS_DEFAULT):
        return (make_generated_reference(generated_reference, slot, chunks),)


NODE_CLASS_MAPPINGS = {"H3ContinuumGeneratedReference": H3ContinuumGeneratedReference}
NODE_DISPLAY_NAME_MAPPINGS = {
    "H3ContinuumGeneratedReference": "H3 Continuum Generated Reference (Experimental)",
}
