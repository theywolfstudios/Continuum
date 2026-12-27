"""A run's text is encoded before its first sample, and kept for the next Take.

Everything here goes through the V3.9 Sampler node with a studio's own inputs.
The stand-in encoder returns numbers made from exactly what it was given, so a
wrong reuse shows in what is sampled and not only in a call count.
"""

from __future__ import annotations

import hashlib
import sys
from types import ModuleType, SimpleNamespace

import pytest
import torch

from ComfyUI_H3_Continuum_Join.v2 import h3_builder, sequence
from ComfyUI_H3_Continuum_Join.v3.reference_images_v39 import H3ContinuumReferenceImagesV39

from .test_tail_drop import _node_run, _same, nested  # noqa: F401 - nested is a fixture


PER_CHUNK = "H3_CONTINUUM_ENCODE_PER_CHUNK"


class Clip:
    """Core's CLIP as the cache reads it, encoding a digest of its input."""

    def __init__(self, log):
        self.log = log
        self.layer_idx = None
        self.use_clip_schedule = False
        self.tokenizer_options = {}
        self.apply_hooks_to_conds = None
        self.patcher = SimpleNamespace(
            patches_uuid="patch-a", forced_hooks=None, current_hooks=None, hook_patches={},
        )

    def tokenize(self, prompt, images=(), minimax_ref_items=None, **kwargs):
        digest = hashlib.sha256(str(prompt).encode())
        items = minimax_ref_items or [{"type": "image", "data": image} for image in images]
        for item in items:
            digest.update(item["type"].encode())
            if "data" in item:
                digest.update(item["data"].contiguous().numpy().tobytes())
        digest.update(str(self.patcher.patches_uuid).encode())
        return digest.digest()

    def encode_from_tokens_scheduled(self, tokens):
        self.log.append("ENCODE")
        values = torch.tensor(list(tokens), dtype=torch.float32)
        return [[values.reshape(1, 2, 16), {"pooled_output": None}]]


class VAE:
    def __init__(self, offset=0.0):
        self.offset = offset

    def encode(self, image):
        return torch.full((1, 24, 1, 4, 6), float(image.mean()) + self.offset)


def _pictures(second=0.5, use=("1,3", "2")):
    (bundle,) = H3ContinuumReferenceImagesV39().pack(
        reference_use="Per chunk",
        reference_image_1=torch.full((1, 64, 96, 3), 0.25), reference_r1_chunks=use[0],
        reference_image_2=torch.full((1, 64, 96, 3), second), reference_r2_chunks=use[1],
    )
    return bundle


def _script(*parts):
    return "\n\n".join(f"[Chunk {n}]\n{part}" for n, part in enumerate(parts, start=1))


@pytest.fixture
def take(nested, monkeypatch):  # noqa: F811
    """take(clip, **inputs) -> what the node did, in order, and what it sampled."""

    def run(clip, **inputs):
        clip.log.clear()
        sampled = []

        def on_sample(conditioning):
            clip.log.append("SAMPLE")
            sampled.append(conditioning)

        result = _node_run(monkeypatch, clip=clip, on_sample=on_sample, **inputs)
        return SimpleNamespace(order=list(clip.log), sampled=sampled, result=result)

    return run


RUNS = {
    "text": {},
    "first image": dict(first=True),
    "pictures per chunk": dict(reference_images=_pictures),
    "first image and pictures": dict(first=True, reference_images=_pictures),
    "merged last pair": dict(first=True, last=True),
}


def _inputs(name):
    return {key: value() if callable(value) else value for key, value in RUNS[name].items()}


@pytest.mark.parametrize("name", RUNS)
def test_every_chunk_is_encoded_before_the_first_sample_and_kept_for_the_next_take(take, name):
    clip = Clip([])
    first = take(clip, **_inputs(name))
    samples = len(first.sampled)
    assert samples == (2 if name == "merged last pair" else 3)
    assert first.order == ["ENCODE"] * samples + ["SAMPLE"] * samples

    again = take(clip, base_seed=77, **_inputs(name))
    assert again.order == ["SAMPLE"] * samples


@pytest.mark.parametrize("name", RUNS)
def test_what_is_sampled_is_what_encoding_per_chunk_samples(take, monkeypatch, name):
    clip = Clip([])
    ahead = take(clip, **_inputs(name))
    reused = take(clip, **_inputs(name))

    monkeypatch.setenv(PER_CHUNK, "1")
    before = Clip([])
    per_chunk = take(before, **_inputs(name))
    repeated = take(before, **_inputs(name))
    samples = len(ahead.sampled)
    assert per_chunk.order == repeated.order == ["ENCODE", "SAMPLE"] * samples

    assert _same(ahead.sampled, per_chunk.sampled)
    assert _same(reused.sampled, per_chunk.sampled)
    assert _same(ahead.result.context["groups"], per_chunk.result.context["groups"])
    assert _same(ahead.result.video, per_chunk.result.video)
    assert _same(ahead.result.audio, per_chunk.result.audio)


@pytest.mark.parametrize("change,encodes", [
    (dict(sequence_prompt=_script("part 1", "rewritten", "part 3")), 1),
    (dict(reference_images=lambda: _pictures(second=0.75)), 1),
    (dict(reference_images=lambda: _pictures(use=("1,2,3", "2"))), 1),
    (dict(first=True), 3),
    (dict(video_vae=VAE(offset=1.0)), 0),
])
def test_a_change_encodes_only_the_chunks_it_reaches(take, change, encodes):
    change = {key: value() if callable(value) else value for key, value in change.items()}
    clip = Clip([])
    base = dict(sequence_prompt=_script("part 1", "part 2", "part 3"),
                reference_images=_pictures(), video_vae=VAE())
    take(clip, **base)
    changed = take(clip, **{**base, **change})
    assert changed.order == ["ENCODE"] * encodes + ["SAMPLE"] * 3
    fresh = take(Clip([]), **{**base, **change})
    assert _same(changed.sampled, fresh.sampled)


def test_a_repeated_reference_video_is_encoded_ahead_and_reused(take):
    video = dict(reference_video_1=torch.full((48, 64, 96, 3), 0.3))
    clip = Clip([])
    first = take(clip, **video)
    assert first.order == ["ENCODE"] * 3 + ["SAMPLE"] * 3
    assert [ref["kind"] for ref in first.sampled[2][0][1]["minimax_refs"]] == ["video"]
    assert take(clip, **video).order == ["SAMPLE"] * 3
    other = dict(reference_video_1=torch.full((48, 64, 96, 3), 0.4))
    assert take(clip, **other).order == ["ENCODE"] * 3 + ["SAMPLE"] * 3


def test_follow_timeline_still_reads_its_interval_with_each_chunk(take):
    # which frames a chunk follows is known only once the run has reached it
    video = torch.linspace(0.0, 1.0, 360).reshape(-1, 1, 1, 1).expand(-1, 64, 96, 3).contiguous()
    follow = dict(reference_video_1=video, video_reference_mode="Follow Timeline")
    clip = Clip([])
    for _ in range(2):
        assert take(clip, **follow).order == ["ENCODE", "SAMPLE"] * 3


def test_a_new_text_encoder_patch_reuses_nothing(take):
    clip = Clip([])
    take(clip)
    clip.patcher.patches_uuid = "patch-b"
    assert take(clip).order == ["ENCODE"] * 3 + ["SAMPLE"] * 3


def test_a_long_run_is_reused_whole(take):
    clip = Clip([])
    script = _script(*(f"part {n}" for n in range(1, 21)))
    long = dict(chunks=20, sequence_prompt=script)
    assert take(clip, **long).order == ["ENCODE"] * 20 + ["SAMPLE"] * 20
    assert take(clip, **long).order == ["SAMPLE"] * 20


def test_a_run_over_the_byte_limit_keeps_the_part_that_fits(take, monkeypatch):
    # least recently used alone would drop each chunk just before the next
    # Take reached it, and every Take would encode all five again
    monkeypatch.setattr(h3_builder, "_PROMPT_CACHE_MAX_BYTES", 3 * 32 * 4)
    clip = Clip([])
    run = dict(chunks=5, sequence_prompt=_script(*(f"part {n}" for n in range(1, 6))))
    assert take(clip, **run).order == ["ENCODE"] * 5 + ["SAMPLE"] * 5
    assert take(clip, **run).order == ["ENCODE"] * 2 + ["SAMPLE"] * 5

    # another run takes the room over; it is not locked by the first
    other = dict(sequence_prompt=_script("other 1", "other 2", "other 3"))
    take(clip, **other)
    assert take(clip, **other).order == ["SAMPLE"] * 3
    cache = getattr(clip, h3_builder._PROMPT_CACHE_ATTR)
    assert sum(map(h3_builder._tensor_bytes, cache.values())) <= 3 * 32 * 4


def test_results_left_on_the_gpu_stay_with_their_chunk(take, monkeypatch):
    monkeypatch.setattr(h3_builder, "_contains_cuda_tensor", lambda _value: True)
    monkeypatch.setattr(sequence, "_contains_cuda_tensor", lambda _value: True)
    clip = Clip([])
    for _ in range(2):
        assert take(clip).order == ["ENCODE", "SAMPLE"] * 3


def test_a_cancel_is_heard_between_two_encodes(take, monkeypatch):
    class Cancelled(Exception):
        pass

    clip = Clip([])

    def check():
        if clip.log:
            raise Cancelled

    management = ModuleType("comfy.model_management")
    management.throw_exception_if_processing_interrupted = check
    monkeypatch.setitem(sys.modules, "comfy.model_management", management)
    with pytest.raises(Cancelled):
        take(clip)
    assert clip.log == ["ENCODE"]


def test_the_console_says_what_was_encoded_and_what_was_reused(take, caplog):
    clip = Clip([])
    with caplog.at_level("INFO", logger="h3_continuum_join"):
        take(clip)
        take(clip)
    lines = [line for line in caplog.messages if "before sampling" in line]
    assert len(lines) == 2
    assert "3 of 3 samples" in lines[0] and "(0 text encodes reused)" in lines[0]
    assert "3 of 3 samples" in lines[1] and "(3 text encodes reused)" in lines[1]
