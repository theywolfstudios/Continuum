"""Public helper node that pins a still to a moment of a V3.9 run."""

from __future__ import annotations

from .keyframes import KEYFRAMES_TYPE, add_keyframe


class H3ContinuumKeyframe:
    """One still the video passes through; chain them for several."""

    CATEGORY = "MiniMax H3/Continuum/Input"
    DESCRIPTION = (
        "Experimental. Pins an image to one frame of the finished video, so "
        "the video passes through that composition at that moment. The chunk "
        "that makes the frame is given the image the way ComfyUI's Add Guide "
        "for MiniMax H3 gives it to a single clip. Chain several nodes to pin "
        "several moments. Say in the prompt what happens there: an image the "
        "words do not lead up to can arrive as an abrupt change."
    )
    SEARCH_ALIASES = [
        "H3 Continuum Keyframe",
        "MiniMax H3 multiframe",
        "MiniMax H3 Add Guide timeline",
        "still image guide",
    ]
    RETURN_TYPES = (KEYFRAMES_TYPE,)
    RETURN_NAMES = ("keyframes",)
    FUNCTION = "build"

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "image": ("IMAGE",),
                "absolute_frame": ("INT", {
                    "default": 0,
                    "min": 0,
                    "max": 0x7FFFFFFF,
                    "step": 1,
                    "display_name": "Absolute Frame (24 fps)",
                    "tooltip": (
                        "The frame of the finished video, counted from 0 across "
                        "every chunk: seconds x 24. Each frame takes one image."
                    ),
                }),
            },
            "optional": {
                "keyframes": (KEYFRAMES_TYPE, {
                    "display_name": "Keyframes (Optional)",
                    "tooltip": "Another H3 Continuum Keyframe, to pin more than one.",
                }),
            },
        }

    def build(self, image, absolute_frame=0, keyframes=None):
        return (add_keyframe(image, absolute_frame, keyframes),)


NODE_CLASS_MAPPINGS = {"H3ContinuumKeyframe": H3ContinuumKeyframe}
NODE_DISPLAY_NAME_MAPPINGS = {"H3ContinuumKeyframe": "H3 Continuum Keyframe (Experimental)"}
