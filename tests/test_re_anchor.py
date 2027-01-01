"""Re-anchor: each join's carried frames pulled back toward the first chunk's look."""

from __future__ import annotations

import importlib.util
import re
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest
import torch

from ComfyUI_H3_Continuum_Join import nodes as public_nodes
from ComfyUI_H3_Continuum_Join.constants import CONTINUITY_OPTIONS, FRAME_PER_TOKEN
from ComfyUI_H3_Continuum_Join.temporal import audio_latent_t, video_latent_t
from ComfyUI_H3_Continuum_Join.v2 import sequence
from ComfyUI_H3_Continuum_Join.v2.h3_builder import IdentityAssets, _tensor_fingerprint
from ComfyUI_H3_Continuum_Join.v3 import driving_nodes
from ComfyUI_H3_Continuum_Join.v3.re_anchor import (
    QUIET_DELTA_RMS,
    RE_ANCHOR_TYPE,
    SCALE_MAX,
    SCALE_MIN,
    Appearance,
    ReAnchor,
    ReAnchorError,
    ReAnchorRun,
    active_re_anchor,
    make_re_anchor,
    match_appearance,
    measure_appearance,
    re_anchor_identity,
    re_anchor_joins,
    re_anchor_scope,
)
from ComfyUI_H3_Continuum_Join.v3.re_anchor_nodes import H3ContinuumReAnchor
from ComfyUI_H3_Continuum_Join.v3.refine_context import validate_refine_context
from ComfyUI_H3_Continuum_Join.v3.tail_drop import make_tail_drop


ROOT = Path(__file__).resolve().parents[1]
WIDTH, HEIGHT = 96, 64


class Nested:
    def __init__(self, parts):
        self.parts = list(parts)

    def unbind(self):
        return self.parts


class FakeClip:
    def tokenize(self, prompt, images=None, **kwargs):
        return prompt

    def encode_from_tokens_scheduled(self, tokens):
        return [[torch.zeros(1, 1, 2), {}]]


def _frames(steps):
    return sum(FRAME_PER_TOKEN[index % 5] for index in range(int(steps)))


class GreyVAE:
    """A round trip that can be read: a latent of level v is a grey of v/10.

    Decode spreads every latent step over its 1, 4, 4, 4, 4 frames and every
    latent cell over 16 x 16 pixels; encode takes the first frame of each
    step and the first pixel of each cell. Pictures (first and last frame)
    encode to their own level, as the Sampler's other tests have them.
    """

    def __init__(self):
        self.decoded = []
        self.encoded = []

    def decode(self, latent):
        self.decoded.append(tuple(latent.shape))
        level = latent.float().mean(dim=1)                       # [B,T,h,w]
        counts = torch.tensor([FRAME_PER_TOKEN[i % 5] for i in range(level.shape[1])])
        frames = level.repeat_interleave(counts, dim=1)          # [B,F,h,w]
        frames = frames.repeat_interleave(16, dim=2).repeat_interleave(16, dim=3)
        return (frames / 10.0).unsqueeze(-1).expand(*frames.shape, 3).contiguous()

    def encode(self, image):
        if image.ndim == 4 and int(image.shape[0]) == 1:
            return torch.full((1, 24, 1, 4, 6), float(image.mean()))
        self.encoded.append(tuple(image.shape))
        grey = image.float().mean(dim=-1)                        # [F,H,W]
        starts, frame = [], 0
        while frame < int(grey.shape[0]):
            frame_count = FRAME_PER_TOKEN[len(starts) % 5]
            starts.append(frame)
            frame += frame_count
        steps = grey[starts][:, ::16, ::16] * 10.0               # [T,h,w]
        return steps.unsqueeze(0).unsqueeze(0).expand(1, 24, *steps.shape).contiguous()


@pytest.fixture
def nested(monkeypatch):
    nested_module = ModuleType("comfy.nested_tensor")
    nested_module.NestedTensor = Nested
    comfy_module = sys.modules.get("comfy") or ModuleType("comfy")
    comfy_module.nested_tensor = nested_module
    monkeypatch.setitem(sys.modules, "comfy", comfy_module)
    monkeypatch.setitem(sys.modules, "comfy.nested_tensor", nested_module)


def _latent(width, height, frames, *, fill=0.0):
    return {
        "samples": Nested(
            (
                torch.full(
                    (1, 24, video_latent_t(frames), height // 16, width // 16),
                    float(fill),
                ),
                torch.full((1, 32, 2, audio_latent_t(frames)), float(fill)),
            )
        )
    }


def _context(level, *, steps=7):
    return torch.full((1, 24, steps, HEIGHT // 16, WIDTH // 16), float(level))


# --------------------------------------------------------------- the bundle

def test_bundle_is_off_unless_switched_on_with_a_strength_and_scoped():
    assert active_re_anchor() is None
    on = make_re_anchor(True, 0.5)
    assert on == ReAnchor(True, 0.5)
    with re_anchor_scope(on) as scoped:
        assert scoped is on and active_re_anchor() is on
    assert active_re_anchor() is None
    with re_anchor_scope(make_re_anchor(False, 0.5)):
        assert active_re_anchor() is None, "switched off is the same as disconnected"
    with re_anchor_scope(make_re_anchor(True, 0)):
        assert active_re_anchor() is None, "a Strength of 0 does nothing, so it is off"
    with re_anchor_scope(None):
        assert active_re_anchor() is None


@pytest.mark.parametrize("strength", (-0.05, 1.05, "0.5", True, None, float("nan"), float("inf")))
def test_bundle_rejects_a_strength_outside_its_range(strength):
    with pytest.raises(ReAnchorError, match="Strength"):
        make_re_anchor(True, strength)


def test_bundle_takes_a_whole_number_strength_as_a_float():
    assert make_re_anchor(True, 1) == ReAnchor(True, 1.0)
    assert type(make_re_anchor(True, 1).strength) is float


def test_scope_rejects_anything_but_the_helper_nodes_bundle():
    for value in (True, {"enabled": True}, 0.5):
        with pytest.raises(ReAnchorError, match="H3 Continuum Re-anchor"):
            with re_anchor_scope(value):
                pass
    assert active_re_anchor() is None


def test_identity_is_untouched_when_off_and_scoped_by_strength_when_on():
    assert re_anchor_identity("base", None) == "base"
    half = re_anchor_identity("base", make_re_anchor(True, 0.5))
    full = re_anchor_identity("base", make_re_anchor(True, 1.0))
    assert len(half) == 64 and half != "base" and half != full
    assert half == re_anchor_identity("base", make_re_anchor(True, 0.5))


@pytest.mark.parametrize(("chunks", "initial", "joins"), (
    (1, False, 0), (2, False, 0), (3, False, 1), (8, False, 6),
    (1, True, 0), (2, True, 1), (3, True, 2),
))
def test_only_the_joins_after_the_first_are_corrected(chunks, initial, joins):
    assert re_anchor_joins(chunks=chunks, has_initial_state=initial) == joins


# ----------------------------------------------------------- the arithmetic

def _pictures(seed, *, mean=0.5, spread=0.1, tint=(0.0, 0.0, 0.0)):
    generator = torch.Generator().manual_seed(seed)
    base = torch.rand(1, 6, 16, 24, 3, generator=generator)
    return (mean + (base - 0.5) * spread * 4 + torch.tensor(tint)).clamp(0.02, 0.98)


def test_a_full_match_takes_on_the_anchors_look_and_keeps_every_pixel_in_place():
    anchor_pixels = _pictures(1, mean=0.45, spread=0.08)
    drifted = _pictures(2, mean=0.55, spread=0.12, tint=(0.04, 0.0, -0.03))
    anchor = measure_appearance(anchor_pixels)
    matched, moved = match_appearance(drifted, anchor, strength=1.0)
    after = measure_appearance(matched)
    for name in Appearance.__dataclass_fields__:
        assert getattr(after, name) == pytest.approx(getattr(anchor, name), abs=2e-3), name
    assert matched.shape == drifted.shape and matched.dtype == torch.float32
    assert 0.0 <= float(matched.min()) and float(matched.max()) <= 1.0
    assert moved["delta_rms"] > QUIET_DELTA_RMS
    # global statistics only: the brightest and darkest pixels are where they were
    before_luma = drifted.mean(dim=-1).flatten()
    after_luma = matched.mean(dim=-1).flatten()
    assert int(before_luma.argmax()) == int(after_luma.argmax())
    assert int(before_luma.argmin()) == int(after_luma.argmin())


def test_strength_is_how_far_the_frames_go_and_zero_leaves_them():
    anchor = measure_appearance(_pictures(1, mean=0.40))
    drifted = _pictures(2, mean=0.60)
    full, _ = match_appearance(drifted, anchor, strength=1.0)
    half, _ = match_appearance(drifted, anchor, strength=0.5)
    none, moved = match_appearance(drifted, anchor, strength=0.0)
    assert torch.equal(none, drifted) and moved["delta_rms"] == 0.0
    assert torch.allclose(half, drifted + 0.5 * (full - drifted), atol=1e-6)
    with pytest.raises(ReAnchorError):
        match_appearance(drifted, anchor, strength=1.5)


def test_a_spread_is_never_stretched_or_squeezed_past_the_diagnostics_bounds():
    flat = _pictures(3, spread=0.01)
    wide = _pictures(4, spread=0.2)
    _, stretched = match_appearance(flat, measure_appearance(wide), strength=1.0)
    _, squeezed = match_appearance(wide, measure_appearance(flat), strength=1.0)
    assert stretched["luma_scale"] == SCALE_MAX
    assert squeezed["luma_scale"] == SCALE_MIN


def test_the_arithmetic_is_the_r27_diagnostics_unchanged():
    path = ROOT / "tools" / "gpu_diagnostic_node" / "soft_reanchor.py"
    spec = importlib.util.spec_from_file_location("issue13_soft_reanchor", path)
    diagnostic = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(diagnostic)
    reference = _pictures(5, mean=0.42, spread=0.07, tint=(0.0, 0.02, 0.0))
    current = _pictures(6, mean=0.58, spread=0.13, tint=(0.05, 0.0, -0.04))
    for strength in (0.25, 0.5, 1.0):
        theirs, report = diagnostic.soft_match_rgb_appearance(
            current, reference, strength=strength,
        )
        ours, moved = match_appearance(
            current, measure_appearance(reference), strength=strength,
        )
        assert torch.allclose(ours, theirs, atol=1e-6)
        assert moved["luma_scale"] == pytest.approx(report["scales"]["luma"], abs=1e-6)
        assert moved["delta_rms"] == pytest.approx(report["pixel_delta_rms"], abs=1e-6)


def test_measuring_refuses_what_is_not_a_finite_rgb_clip():
    with pytest.raises(ReAnchorError, match=r"\[B,F,H,W,3\]"):
        measure_appearance(torch.zeros(6, 16, 24, 3))
    bad = torch.zeros(1, 2, 4, 4, 3)
    bad[0, 0, 0, 0, 0] = float("nan")
    with pytest.raises(ReAnchorError, match="NaN or Inf"):
        measure_appearance(bad)


# ------------------------------------------------------------ one execution

def test_the_first_join_is_the_anchor_and_later_joins_are_pulled_to_it():
    vae = GreyVAE()
    run = ReAnchorRun(make_re_anchor(True, 0.5))
    first = _context(1.0)
    same, note = run.apply(first, video_vae=vae, chunk=2)
    assert same is first, "the anchor join continues from its frames as they are"
    assert "chunk 2" in note and "anchor" in note
    assert vae.encoded == [] and run.corrected == []
    assert run.anchor.luma_mean == pytest.approx(0.1) and run.anchor_chunk == 2

    drifted = _context(2.0)
    guard = drifted.clone()
    corrected, note = run.apply(drifted, video_vae=vae, chunk=3)
    assert torch.equal(drifted, guard), "the State's own tensor is never written to"
    assert corrected is not drifted and corrected.shape == drifted.shape
    assert corrected.dtype == drifted.dtype
    assert torch.allclose(corrected, torch.full_like(drifted, 1.5), atol=1e-5)
    assert "chunk 3" in note and "50%" in note and "chunk 2's anchor" in note
    assert run.corrected == [3] and len(vae.encoded) == 1
    assert vae.encoded[0] == (22, HEIGHT, WIDTH, 3), "one [F,H,W,C] sequence, as Core encodes"

    # the anchor does not move: every later join is pulled to the same look
    again, _ = run.apply(_context(3.0), video_vae=vae, chunk=4)
    assert torch.allclose(again, torch.full_like(drifted, 2.0), atol=1e-5)


def test_full_strength_matches_the_anchor_and_a_join_already_there_is_left_alone():
    vae = GreyVAE()
    run = ReAnchorRun(make_re_anchor(True, 1.0))
    run.apply(_context(1.0), video_vae=vae, chunk=2)
    full, _ = run.apply(_context(4.0), video_vae=vae, chunk=3)
    assert torch.allclose(full, torch.full_like(full, 1.0), atol=1e-5)
    encodes = len(vae.encoded)
    close = _context(1.0 + 10 * QUIET_DELTA_RMS * 0.5)
    same, note = run.apply(close, video_vae=vae, chunk=4)
    assert same is close and "already at the anchor" in note
    assert len(vae.encoded) == encodes, "no VAE round trip for a correction nobody could see"
    assert run.corrected == [3]


def test_a_batch_of_carried_frames_is_encoded_one_sequence_at_a_time():
    vae = GreyVAE()
    run = ReAnchorRun(make_re_anchor(True, 0.5))
    run.apply(torch.cat([_context(1.0), _context(1.0)]), video_vae=vae, chunk=2)
    both = torch.cat([_context(2.0), _context(3.0)])
    corrected, _ = run.apply(both, video_vae=vae, chunk=3)
    assert corrected.shape == both.shape and len(vae.encoded) == 2
    # one look for the whole batch: its mean is pulled half way to the anchor
    assert float(corrected.mean()) == pytest.approx(1.75, abs=1e-4)


def test_a_run_refuses_frames_or_a_vae_it_cannot_use():
    run = ReAnchorRun(make_re_anchor(True, 0.5))
    with pytest.raises(ReAnchorError, match=r"\[B,C,T,H,W\]"):
        run.apply(torch.zeros(24, 7, 4, 6), video_vae=GreyVAE(), chunk=2)
    with pytest.raises(ReAnchorError, match="Video VAE"):
        run.apply(_context(1.0), video_vae=SimpleNamespace(encode=lambda image: image), chunk=2)

    class Flat(GreyVAE):
        def decode(self, latent):
            return super().decode(latent)[0]

    with pytest.raises(ReAnchorError, match=r"\[B,F,H,W,C\]"):
        run.apply(_context(1.0), video_vae=Flat(), chunk=2)

    class Shrinks(GreyVAE):
        def encode(self, image):
            return super().encode(image)[:, :, :-1]

    run.apply(_context(1.0), video_vae=Shrinks(), chunk=2)
    with pytest.raises(ReAnchorError, match="latent shape"):
        run.apply(_context(2.0), video_vae=Shrinks(), chunk=3)

    class Poisons(GreyVAE):
        def encode(self, image):
            return super().encode(image) * float("nan")

    poisoned = ReAnchorRun(make_re_anchor(True, 0.5))
    poisoned.apply(_context(1.0), video_vae=Poisons(), chunk=2)
    with pytest.raises(ReAnchorError, match="NaN or Inf"):
        poisoned.apply(_context(2.0), video_vae=Poisons(), chunk=3)


# ------------------------------------------------------- the public surface

def test_helper_node_is_registered_and_builds_the_bundle():
    assert public_nodes.NODE_CLASS_MAPPINGS["H3ContinuumReAnchor"] is H3ContinuumReAnchor
    assert public_nodes.NODE_DISPLAY_NAME_MAPPINGS["H3ContinuumReAnchor"] == (
        "H3 Continuum Re-anchor (Experimental)"
    )
    assert H3ContinuumReAnchor.RETURN_TYPES == (RE_ANCHOR_TYPE,)
    schema = H3ContinuumReAnchor.INPUT_TYPES()["required"]
    assert list(schema) == ["re_anchor", "strength"]
    assert schema["re_anchor"][1]["default"] is False, "Experimental defaults OFF"
    assert schema["strength"][1]["default"] == 0.5
    assert (schema["strength"][1]["min"], schema["strength"][1]["max"]) == (0.0, 1.0)
    assert H3ContinuumReAnchor().build() == (ReAnchor(False, 0.5),)
    assert H3ContinuumReAnchor().build(re_anchor=True, strength=0.25) == (
        ReAnchor(True, 0.25),
    )


def test_sampler_input_is_appended_last_and_only_on_v39():
    old = driving_nodes.H3ContinuumSamplerV38.INPUT_TYPES()
    new = driving_nodes.H3ContinuumSamplerV39.INPUT_TYPES()
    assert "re_anchor" not in old["optional"] and "re_anchor" not in old["required"]
    assert new["required"] == old["required"]
    # Generated Reference was appended after the Re-anchor input.
    assert list(new["optional"])[-3:] == ["re_anchor", "generated_reference", "keyframes"]
    assert new["optional"]["re_anchor"][0] == RE_ANCHOR_TYPE


def test_sampler_scopes_the_bundle_and_does_not_forward_it(monkeypatch):
    seen = []
    plan = {"mode": "Custom", "accepted_chunks": 0, "connected_slots": [], "groups": []}

    def old_run(_self, **kwargs):
        seen.append((active_re_anchor(), kwargs))
        return (object(), object(), {"reference_routing_v1": plan}, "status", object())

    monkeypatch.setattr(driving_nodes.H3ContinuumSamplerV38, "run", old_run)
    sampler = driving_nodes.H3ContinuumSamplerV39()
    sampler.run(chunks=3)
    bundle = make_re_anchor(True, 0.4)
    sampler.run(chunks=3, re_anchor=bundle)
    sampler.run(chunks=3, re_anchor=make_re_anchor(False, 0.4))
    assert seen[0][0] is None and seen[1][0] is bundle and seen[2][0] is None
    assert all("re_anchor" not in kwargs for _, kwargs in seen)
    assert seen[0][1] == seen[1][1], "the runtime call itself is unchanged"
    assert active_re_anchor() is None
    with pytest.raises(ReAnchorError):
        sampler.run(chunks=3, re_anchor=True)


# ------------------------------------- the V3.9 Sampler node itself, on CPU
#
# tw-studio's own widget values, as tests/test_tail_drop.py dumps them from a
# compiled Continuum² graph. The node forces its refine capture, memory
# attribution and prompt cache on, so this is the path a real graph takes.

STUDIO = {
    "prompt_mode": "Timeline", "chunk_seconds": 5.0,
    "continuity": "Balanced — 22 frames", "base_seed": 4021, "width": WIDTH, "height": HEIGHT,
    "reference_size": "Match Output",
    "generation_mode": "Full Run", "run_storage": "Off", "run_name": "", "project_id": "",
    "reroll_from_chunk": "Auto", "reroll_nonce": 0, "review_action": "Continue / Next",
    "take_group": 0, "take_revision_id": "", "take_action": "Automatic",
    "size_source": "Manual", "aspect": "Auto from First Image", "preset": "Draft — 0.30 MP",
    "custom_mp": 0.3, "audio_continuity": True, "continuation_backend": "Standard",
    "video_reference_size": "Efficient - 0.4 MP", "diagnostics": "Basic", "debug": False,
    "strict_compatibility": False, "show_preview": True,
}


def _node_run(monkeypatch, *, chunks=3, first=False, last=False, **inputs):
    samples = []
    vae = GreyVAE()
    fake_model = SimpleNamespace(
        model=SimpleNamespace(diffusion_model=SimpleNamespace()),
        model_options={}, wrappers={},
        model_dtype=lambda: torch.bfloat16, model_size=lambda: 0,
    )
    first_image = torch.zeros(1, HEIGHT, WIDTH, 3) if first else None
    last_image = torch.ones(1, HEIGHT, WIDTH, 3) if last else None
    assets = IdentityAssets(
        first_image,
        torch.full((1, 24, 1, HEIGHT // 16, WIDTH // 16), 0.25) if first else None,
        last_image,
        torch.full((1, 24, 1, HEIGHT // 16, WIDTH // 16), 0.75) if last else None,
        _tensor_fingerprint(first_image),
    )
    if first and last:
        monkeypatch.setattr(
            sequence, "latent_from_cpu",
            lambda video, audio: {"samples": Nested((video, audio))},
        )
        monkeypatch.setattr(
            sequence, "latent_to_cpu", lambda latent: tuple(latent["samples"].unbind()),
        )
    monkeypatch.setattr(sequence, "check_comfy_h3_runtime", lambda: [])
    monkeypatch.setattr(sequence, "prepare_identity_assets", lambda *a, **k: assets)
    monkeypatch.setattr(sequence, "encode_identity_latents", lambda *a, **k: assets)
    monkeypatch.setattr(sequence, "empty_h3_latent", _latent)
    monkeypatch.setattr(sequence, "accelerator_summary", lambda model: "accelerators")
    monkeypatch.setattr(
        sequence, "clone_model_for_chunk",
        lambda model, **kwargs: SimpleNamespace(
            model=model.model, model_options=dict(model.model_options),
            wrappers=model.wrappers, model_dtype=model.model_dtype,
            model_size=model.model_size,
        ),
    )

    def sample_chunk(**kwargs):
        latent = kwargs["latent"]
        video, audio = latent["samples"].unbind()
        mask = latent.get("noise_mask")
        index = len(samples) + 1
        out_video = torch.full_like(video, float(index))
        out_audio = torch.full_like(audio, float(index))
        held = None
        if mask is not None:
            video_mask, audio_mask = mask.unbind()
            out_video = torch.where(video_mask == 0, video, out_video)
            out_audio = torch.where(audio_mask == 0, audio, out_audio)
            # the frames this chunk was told to continue from
            held = video[:, :, :7].clone()
        samples.append(SimpleNamespace(held=held, video_steps=int(video.shape[2])))
        return {"samples": Nested((out_video, out_audio))}

    monkeypatch.setattr(sequence, "sample_chunk", sample_chunk)
    script = "\n\n".join(f"[Chunk {n}]\npart {n}" for n in range(1, chunks + 1))
    outputs = driving_nodes.H3ContinuumSamplerV39().run(
        model=fake_model, clip=FakeClip(), video_vae=vae, sampler=object(),
        sigmas=torch.tensor([1.0, 0.0]), sequence_prompt=script,
        first_frame=first_image, last_frame=last_image,
        **{**STUDIO, "chunks": chunks, **inputs},
    )
    video_latents, audio_latents, plan, status, _, context = outputs["result"]
    return SimpleNamespace(
        video=[latent["samples"] for latent in video_latents],
        audio=[latent["samples"] for latent in audio_latents],
        plan=plan, status=status, context=context, samples=samples, vae=vae,
    )


def _plan(run):
    """The Assembly Plan without the wall-clock keys no two runs share."""
    return {key: value for key, value in run.plan.items() if not key.startswith("_runtime")}


def _status(run):
    """The status text without the session id every execution draws afresh."""
    return re.sub(r"Session [0-9a-f]{8}", "Session", run.status)


def _held(run):
    """The level of the frames each continued chunk was handed, in order."""
    return [round(float(sample.held.mean()), 4) for sample in run.samples if sample.held is not None]


def test_v39_node_pulls_every_join_after_the_first_back_to_the_anchor(nested, monkeypatch):
    plain = _node_run(monkeypatch, chunks=4)
    anchored = _node_run(monkeypatch, chunks=4, re_anchor=make_re_anchor(True, 0.5))

    # Chunk n's own frames come out at level n, so without Re-anchor chunk
    # n + 1 continues from level n: the walk away from chunk 1.
    assert _held(plain) == [1.0, 2.0, 3.0]
    assert plain.vae.decoded == [] and plain.vae.encoded == []
    # With it, chunk 2 continues from the anchor as it is, and chunks 3 and 4
    # from frames pulled half way back to it.
    assert _held(anchored) == [1.0, 1.5, 2.0]
    assert anchored.vae.decoded == [(1, 24, 7, 4, 6)] * 3
    assert anchored.vae.encoded == [(22, HEIGHT, WIDTH, 3)] * 2

    # Nothing but the carried frames moved: the same chunks, lengths, plan
    # and sound, and each chunk's own new frames.
    assert _plan(anchored) == _plan(plain)
    assert [video.shape for video in anchored.video] == [video.shape for video in plain.video]
    for ours, theirs in zip(anchored.audio, plain.audio):
        assert torch.equal(ours, theirs)
    for index, (ours, theirs) in enumerate(zip(anchored.video, plain.video), start=1):
        assert torch.equal(ours[:, :, 7:], theirs[:, :, 7:]), index
    assert torch.equal(anchored.video[1], plain.video[1]), "the anchor join is untouched"
    # the capture a Second Pass reads still fits the plan
    assert validate_refine_context(anchored.context, assembly_plan=anchored.plan) is anchored.context

    assert "re-anchor: the frames chunk 2 continues from are the anchor" in anchored.status
    assert "re-anchor: the frames chunk 3 continues from pulled 50%" in anchored.status
    assert "re-anchor: the frames chunk 4 continues from pulled 50%" in anchored.status
    assert "re-anchor" not in plain.status


@pytest.mark.parametrize(("chunks", "bundle"), (
    (4, make_re_anchor(False, 0.5)),
    (4, make_re_anchor(True, 0.0)),
    (2, make_re_anchor(True, 0.5)),
    (1, make_re_anchor(True, 1.0)),
))
def test_v39_node_is_unchanged_when_there_is_nothing_to_correct(nested, monkeypatch, chunks, bundle):
    plain = _node_run(monkeypatch, chunks=chunks)
    same = _node_run(monkeypatch, chunks=chunks, re_anchor=bundle)
    assert same.vae.decoded == [] and same.vae.encoded == [], "the Video VAE is not touched"
    assert _plan(same) == _plan(plain) and _status(same) == _status(plain)
    for ours, theirs in zip(same.video + same.audio, plain.video + plain.audio):
        assert torch.equal(ours, theirs)


def test_v39_node_runs_re_anchor_with_tail_drop(nested, monkeypatch):
    drop = _node_run(monkeypatch, chunks=4, tail_drop=make_tail_drop(True, 12))
    both = _node_run(
        monkeypatch, chunks=4, tail_drop=make_tail_drop(True, 12),
        re_anchor=make_re_anchor(True, 0.5),
    )
    assert _held(drop) == [1.0, 2.0, 3.0]
    assert _held(both) == [1.0, 1.5, 2.0]
    assert _plan(both) == _plan(drop)
    assert [video.shape for video in both.video] == [video.shape for video in drop.video]
    for ours, theirs in zip(both.audio, drop.audio):
        assert torch.equal(ours, theirs), "the carried sound is Tail Drop's, untouched"
    assert "tail drop cut the last 17" in both.status and "re-anchor" in both.status


def test_v39_node_corrects_the_join_into_the_merged_last_pair(nested, monkeypatch):
    # First and Last Frame on 5-second chunks: chunks 3 and 4 are one sample.
    plain = _node_run(monkeypatch, chunks=4, first=True, last=True)
    anchored = _node_run(
        monkeypatch, chunks=4, first=True, last=True, re_anchor=make_re_anchor(True, 1.0),
    )
    assert len(plain.samples) == 3, "chunk 1, chunk 2, then the merged pair"
    assert _held(plain) == [1.0, 2.0]
    assert _held(anchored) == [1.0, 1.0], "the pair continues from the anchor's look"
    assert _plan(anchored) == _plan(plain)
    assert "re-anchor: the frames chunk 3 continues from pulled 100%" in anchored.status


def test_v39_node_corrects_the_reference_context_route_too(nested, monkeypatch):
    seen = []
    real = sequence.prepare_conditioning

    def watched(conditioning, *, video_context, **kwargs):
        seen.append(round(float(video_context.mean()), 4))
        return real(conditioning, video_context=video_context, **kwargs)

    monkeypatch.setattr(sequence, "prepare_conditioning", watched)
    run = _node_run(
        monkeypatch, chunks=4, continuity=CONTINUITY_OPTIONS[1],
        re_anchor=make_re_anchor(True, 0.5),
    )
    assert seen == [1.0, 1.5, 2.0]
    assert len(run.vae.decoded) == 3 and len(run.vae.encoded) == 2
    assert "re-anchor: the frames chunk 4 continues from pulled 50%" in run.status
