"""Tail Drop and Sound Release (Experimental): the port's arithmetic, the
helper node and Sampler input, and the sequence runtime end to end on CPU."""

from __future__ import annotations

import re
import sys
from types import ModuleType, SimpleNamespace

import pytest
import torch

from ComfyUI_H3_Continuum_Join import nodes as public_nodes
from ComfyUI_H3_Continuum_Join.constants import (
    CONTINUITY_OPTIONS,
    DIAGNOSTICS_BASIC,
    PROMPT_MODE_FIXED,
    PROMPT_MODE_LIST,
)
from ComfyUI_H3_Continuum_Join.temporal import audio_latent_t, video_latent_t
from ComfyUI_H3_Continuum_Join.v2 import sequence
from ComfyUI_H3_Continuum_Join.v2.h3_builder import IdentityAssets
from ComfyUI_H3_Continuum_Join.v2.prompts import make_prompt_plan
from ComfyUI_H3_Continuum_Join.v3 import driving_nodes
from ComfyUI_H3_Continuum_Join.v3.masked_continuation import (
    MASKED_AV_PREFIX_22_V1,
    build_masked_av_prefix_latent,
)
from ComfyUI_H3_Continuum_Join.v3.tail_drop import (
    SOUND_RELEASE_DEFAULT,
    TAIL_DROP_FRAMES,
    TAIL_DROP_TYPE,
    HeldSound,
    TailDrop,
    TailDropError,
    active_tail_drop,
    cut_tail,
    held_sound_steps,
    hold_sound_through,
    make_tail_drop,
    restore_held_sound,
    tail_drop_identity,
    tail_drop_plan_error,
    tail_drop_refusal,
    tail_drop_scope,
)
from ComfyUI_H3_Continuum_Join.v3.tail_drop_nodes import H3ContinuumTailDrop


class Nested:
    def __init__(self, parts):
        self.parts = list(parts)

    def unbind(self):
        return self.parts


class FakeClip:
    def tokenize(self, prompt, images):
        return prompt

    def encode_from_tokens_scheduled(self, tokens):
        return [[torch.zeros(1, 1, 2), {}]]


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


def _counted(frames, *, width=96, height=64, offset=0.0):
    """A latent whose every element is distinct, so a slice names itself."""

    latent = _latent(width, height, frames)
    video, audio = latent["samples"].unbind()
    video = torch.arange(video.numel(), dtype=video.dtype).reshape_as(video) + offset
    audio = torch.arange(audio.numel(), dtype=audio.dtype).reshape_as(audio) + offset
    return {"samples": Nested((video, audio))}


# --------------------------------------------------------------- the bundle

def test_bundle_is_off_unless_switched_on_and_scoped():
    assert active_tail_drop() is None
    with tail_drop_scope(None):
        assert active_tail_drop() is None
    with tail_drop_scope(make_tail_drop(False, 12)):
        assert active_tail_drop() is None, "connected but off is the same as disconnected"
    bundle = make_tail_drop(True, 8)
    with tail_drop_scope(bundle):
        assert active_tail_drop() is bundle
    assert active_tail_drop() is None


@pytest.mark.parametrize("release", (-1, 65, 1.5, True, "12"))
def test_bundle_rejects_a_sound_release_outside_its_range(release):
    with pytest.raises(TailDropError):
        make_tail_drop(True, release)


def test_scope_rejects_anything_but_the_helper_nodes_bundle():
    with pytest.raises(TailDropError):
        with tail_drop_scope("on"):
            pass
    assert active_tail_drop() is None


def test_identity_is_untouched_when_off_and_scoped_when_on():
    base = "a" * 64
    assert tail_drop_identity(base, None) == base
    on = tail_drop_identity(base, make_tail_drop(True, 12))
    assert on != base
    assert on == tail_drop_identity(base, make_tail_drop(True, 12))
    assert on != tail_drop_identity(base, make_tail_drop(True, 0))


# ------------------------------------------------------- the ported cut

def test_cut_tail_ends_the_chunk_one_cycle_early_and_carries_its_sound(nested):
    sampled = _counted(141)
    video, audio = sampled["samples"].unbind()
    assert (int(video.shape[2]), int(audio.shape[-1])) == (42, 235)

    kept, carry = cut_tail(sampled)
    kept_video, kept_audio = kept["samples"].unbind()

    # 141 frames -> 124: five latent steps and the matching sound come off
    assert int(kept_video.shape[2]) == 37 == video_latent_t(124)
    assert int(kept_audio.shape[-1]) == 207 == audio_latent_t(124)
    assert torch.equal(kept_video, video[:, :, :37])
    assert torch.equal(kept_audio, audio[..., :207])
    assert "noise_mask" not in kept

    # the sound runs from the first held frame (step 30, frame 102) to the
    # chunk's REAL end, past the cut: 22 + 17 frames = 65 audio steps
    assert carry.source_frames == 141 and carry.drop_frames == TAIL_DROP_FRAMES
    assert carry.context_frames == 22
    assert int(carry.sound.shape[-1]) == 65 == held_sound_steps()
    assert torch.equal(carry.sound, audio[..., 170:235])
    assert carry.sound.device.type == "cpu"
    carry.sound.add_(1)
    assert torch.equal(audio[..., 170:235] + 1, carry.sound), "the carry is its own copy"


@pytest.mark.parametrize("frames", (56, 73, 90, 107, 124, 141, 158, 175, 192, 362))
def test_carried_sound_always_reaches_the_real_end_on_every_grid_phase(nested, frames):
    sampled = _counted(frames)
    _, audio = sampled["samples"].unbind()
    kept, carry = cut_tail(sampled)
    kept_video, kept_audio = kept["samples"].unbind()
    assert int(kept_video.shape[2]) == video_latent_t(frames - 17)
    assert int(kept_audio.shape[-1]) == audio_latent_t(frames - 17)
    steps = int(carry.sound.shape[-1])
    assert steps == 65
    assert torch.equal(carry.sound, audio[..., -steps:])


def test_cut_tail_refuses_a_chunk_too_short_or_a_drop_that_is_not_one_cycle(nested):
    with pytest.raises(TailDropError, match="17 frames"):
        cut_tail(_counted(141), drop_frames=34)
    with pytest.raises(TailDropError, match="cycle|too few"):
        cut_tail(_counted(22))


# ------------------------------------------------- the ported sound hold

def _masked_target(frames, source):
    video, audio = source["samples"].unbind()
    return build_masked_av_prefix_latent(
        _latent(96, 64, frames), video[:, :, -7:], audio[..., -37:], 22,
    )


def test_hold_sound_through_locks_the_carry_and_releases_its_last_steps(nested):
    sampled = _counted(141, offset=1000.0)
    kept, carry = cut_tail(sampled)
    target = _masked_target(158, kept)
    before_video, _ = target["samples"].unbind()
    before_video_mask, _ = target["noise_mask"].unbind()

    held_latent, held = hold_sound_through(
        target, carry, context_frames=22, sound_release=SOUND_RELEASE_DEFAULT,
    )
    video, audio = held_latent["samples"].unbind()
    video_mask, audio_mask = held_latent["noise_mask"].unbind()

    assert (held.steps, held.release, held.locked) == (65, 12, 53)
    assert torch.equal(audio[..., :65], carry.sound)
    assert torch.count_nonzero(audio[..., 65:]) == 0
    assert torch.count_nonzero(audio_mask[..., :53]) == 0
    for k in range(12):
        assert torch.allclose(audio_mask[..., 53 + k], torch.tensor((k + 1.0) / 13.0))
    assert torch.all(audio_mask[..., 65:] == 1)
    # the picture and its mask are the Masked AV target's, untouched
    assert torch.equal(video, before_video)
    assert torch.equal(video_mask, before_video_mask)
    assert "held 65T" in held.report and "released over 12T" in held.report
    # the input target is not mutated
    assert torch.count_nonzero(target["samples"].unbind()[1][..., 37:]) == 0


@pytest.mark.parametrize(("asked", "release"), ((0, 0), (5, 5), (28, 28), (64, 28)))
def test_release_never_reaches_back_past_the_join(nested, asked, release):
    kept, carry = cut_tail(_counted(141))
    _, held = hold_sound_through(
        _masked_target(158, kept), carry, context_frames=22, sound_release=asked,
    )
    assert held.release == release
    latent, _ = hold_sound_through(
        _masked_target(158, kept), carry, context_frames=22, sound_release=asked,
    )
    _, audio_mask = latent["noise_mask"].unbind()
    # 22 held frames are 37 audio steps: the sound across the join stays exact
    assert torch.count_nonzero(audio_mask[..., :37]) == 0
    assert torch.count_nonzero(audio_mask[..., :65 - release]) == 0
    if release:
        assert torch.all(audio_mask[..., 65 - release:65] > 0)
        assert torch.all(audio_mask[..., 65 - release:65] < 1)


def test_hold_sound_through_refuses_a_chunk_too_short_to_hold_it(nested):
    kept, carry = cut_tail(_counted(141))
    with pytest.raises(TailDropError, match="too few"):
        hold_sound_through(
            _masked_target(73, kept), carry, context_frames=22, sound_release=12,
        )
    with pytest.raises(TailDropError, match="22-frame"):
        hold_sound_through(
            _masked_target(158, kept), carry, context_frames=39, sound_release=12,
        )
    with pytest.raises(TailDropError, match="noise mask"):
        hold_sound_through(
            _latent(96, 64, 158), carry, context_frames=22, sound_release=12,
        )


def test_restore_held_sound_reapplies_only_the_fully_held_steps(nested):
    kept, carry = cut_tail(_counted(141, offset=5.0))
    target, held = hold_sound_through(
        _masked_target(158, kept), carry, context_frames=22, sound_release=12,
    )
    target_video, target_audio = target["samples"].unbind()
    sampled = {"samples": Nested((target_video + 3, target_audio + 7))}

    restored = restore_held_sound(sampled, target, held)
    video, audio = restored["samples"].unbind()
    assert torch.equal(audio[..., :53], target_audio[..., :53])
    assert torch.equal(audio[..., 53:], target_audio[..., 53:] + 7)
    assert torch.equal(video, target_video + 3)
    assert restore_held_sound(sampled, target, HeldSound(0, 0, 0)) is sampled


# ------------------------------------------------ refused before sampling

def test_plan_check_passes_ordinary_runs_and_names_a_short_chunk():
    five = [120 * count for count in range(1, 5)]
    assert tail_drop_plan_error(five) is None
    assert tail_drop_plan_error([120]) is None
    # 5 s then 2 s: the last chunk samples 73 frames, 122 audio steps
    message = tail_drop_plan_error([120, 168])
    assert message.startswith("Tail Drop: chunk 2 samples 73 frames")
    assert "needs 90 frames" in message and "2.9 seconds" in message
    # a continued short chunk is sampled 17 frames longer, so it needs less
    assert tail_drop_plan_error([120, 168, 288]) is None
    short = tail_drop_plan_error([120, 144, 264])
    assert short.startswith("Tail Drop: chunk 2 samples 56 frames") and "2.2 seconds" in short


def test_refusal_names_the_route_or_the_input_it_cannot_ride_with():
    ok = dict(masked_av=True, driving_audio=False, timeline_video=False,
              still_image_guide=False, second_pass=False)
    assert tail_drop_refusal(**ok) is None
    assert "Masked AV route" in tail_drop_refusal(**{**ok, "masked_av": False})
    message = tail_drop_refusal(**{**ok, "driving_audio": True, "second_pass": True})
    assert "Driving Audio or Second Pass" in message


# --------------------------------------------------- node and Sampler input

def test_helper_node_is_registered_and_builds_the_bundle():
    assert public_nodes.NODE_CLASS_MAPPINGS["H3ContinuumTailDrop"] is H3ContinuumTailDrop
    assert public_nodes.NODE_DISPLAY_NAME_MAPPINGS["H3ContinuumTailDrop"] == (
        "H3 Continuum Tail Drop (Experimental)"
    )
    assert H3ContinuumTailDrop.RETURN_TYPES == (TAIL_DROP_TYPE,)
    schema = H3ContinuumTailDrop.INPUT_TYPES()["required"]
    assert schema["drop_tail"][1]["default"] is False, "Experimental defaults OFF"
    assert schema["sound_release"][1]["default"] == 12
    assert H3ContinuumTailDrop().build() == (TailDrop(False, 12),)
    assert H3ContinuumTailDrop().build(drop_tail=True, sound_release=0) == (
        TailDrop(True, 0),
    )


def test_sampler_input_is_appended_last_and_only_on_v39():
    old = driving_nodes.H3ContinuumSamplerV38.INPUT_TYPES()
    new = driving_nodes.H3ContinuumSamplerV39.INPUT_TYPES()
    assert "tail_drop" not in old["optional"] and "tail_drop" not in old["required"]
    assert new["required"] == old["required"]
    assert list(new["optional"])[-1] == "tail_drop"
    assert new["optional"]["tail_drop"][0] == TAIL_DROP_TYPE


def test_sampler_scopes_the_bundle_and_does_not_forward_it(monkeypatch):
    seen = []
    plan = {"mode": "Custom", "accepted_chunks": 0, "connected_slots": [], "groups": []}

    def old_run(_self, **kwargs):
        seen.append((active_tail_drop(), kwargs))
        return (object(), object(), {"reference_routing_v1": plan}, "status", object())

    monkeypatch.setattr(driving_nodes.H3ContinuumSamplerV38, "run", old_run)
    sampler = driving_nodes.H3ContinuumSamplerV39()
    sampler.run(chunks=3)
    bundle = make_tail_drop(True, 6)
    sampler.run(chunks=3, tail_drop=bundle)
    sampler.run(chunks=3, tail_drop=make_tail_drop(False, 6))
    assert seen[0][0] is None and seen[1][0] is bundle and seen[2][0] is None
    assert all("tail_drop" not in kwargs for _, kwargs in seen)
    assert seen[0][1] == seen[1][1], "the runtime call itself is unchanged"
    assert active_tail_drop() is None
    with pytest.raises(TailDropError):
        sampler.run(chunks=3, tail_drop=True)


# ------------------------------------------------ the sequence runtime

def _run(monkeypatch, *, chunks=3, chunk_seconds=5.0, continuity=CONTINUITY_OPTIONS[0],
         transport=MASKED_AV_PREFIX_22_V1, first_and_last=False, **overrides):
    width, height = 96, 64
    samples = []
    fake_model = SimpleNamespace(
        model=SimpleNamespace(diffusion_model=SimpleNamespace()),
        model_options={}, wrappers={},
        model_dtype=lambda: torch.bfloat16, model_size=lambda: 0,
    )
    last_latent = torch.full((1, 24, 1, height // 16, width // 16), 0.75)
    assets = IdentityAssets(
        torch.zeros(1, height, width, 3),
        torch.full((1, 24, 1, height // 16, width // 16), 0.25),
        torch.ones(1, height, width, 3) if first_and_last else None,
        last_latent if first_and_last else None,
        "fl2va-identity" if first_and_last else "i2va-first-image",
    )
    if first_and_last:
        # the merged last pair is split on CPU; keep that on the fake container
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
        fresh_video = torch.arange(video.numel(), dtype=video.dtype).reshape_as(video) + index * 1e6
        fresh_audio = torch.arange(audio.numel(), dtype=audio.dtype).reshape_as(audio) + index * 1e6
        if mask is None:
            out_video, out_audio = fresh_video, fresh_audio
        else:
            video_mask, audio_mask = mask.unbind()
            # what a sampler leaves: held regions as given, up to a rounding
            # delta, everything else its own
            nudged_video = torch.nextafter(video, torch.full_like(video, float("inf")))
            nudged_audio = torch.nextafter(audio, torch.full_like(audio, float("inf")))
            out_video = torch.where(video_mask == 0, nudged_video, fresh_video)
            out_audio = torch.where(audio_mask == 0, nudged_audio, fresh_audio)
        samples.append(SimpleNamespace(
            video=video.clone(), audio=audio.clone(), mask=mask,
            frame_count=kwargs["conditioning"][0][1].get("minimax_frame_count"),
            out_video=out_video, out_audio=out_audio,
        ))
        return {"samples": Nested((out_video, out_audio))}

    monkeypatch.setattr(sequence, "sample_chunk", sample_chunk)
    plan = make_prompt_plan(
        mode=PROMPT_MODE_LIST if first_and_last else PROMPT_MODE_FIXED,
        script="\n---\n".join(f"part {n}" for n in range(1, chunks + 1))
        if first_and_last else "continuous shot",
        chunks=chunks, chunk_seconds=chunk_seconds,
    )
    arguments = dict(
        model=fake_model, clip=FakeClip(), video_vae=object(), audio_vae=object(),
        sampler=object(), sigmas=torch.tensor([1.0, 0.0]),
        first_frame=assets.first_image if first_and_last else None,
        last_frame=assets.last_image, prompt_plan=plan,
        width=width, height=height, continuity=continuity, base_seed=42,
        audio_continuity=True, exact_total_duration=False,
        diagnostics_mode=DIAGNOSTICS_BASIC, reroll_from_chunk=0, reroll_nonce=0,
        strict_compatibility=False, debug=False, latent_only=True,
        continuation_transport=transport,
    )
    arguments.update(overrides)
    entries, last_state, session, report = sequence.run_sequence(**arguments)
    return entries, samples, report


def test_runtime_cuts_each_continued_chunk_and_holds_its_sound(nested, monkeypatch):
    plain_entries, plain_samples, plain_report = _run(monkeypatch)
    with tail_drop_scope(make_tail_drop(True, 12)):
        entries, samples, report = _run(monkeypatch)

    # every kept length is the run's without Tail Drop
    assert [entry["plan"] for entry in entries] == [entry["plan"] for entry in plain_entries]
    assert [entry["plan"]["total_frames"] for entry in entries] == [124, 141, 141]
    assert [entry["plan"]["net_frames"] for entry in entries] == [124, 119, 119]
    assert "tail drop" not in plain_report

    # continued chunks sample 17 frames more; the last one does not
    assert [sample.frame_count for sample in plain_samples] == [124, 141, 141]
    assert [sample.frame_count for sample in samples] == [141, 158, 141]
    assert [int(sample.video.shape[2]) for sample in samples] == [42, 47, 42]

    # chunk 1 is accepted as ending 17 frames early
    first = samples[0]
    assert tuple(entries[0]["video"].shape[2:3]) == (37,)
    assert int(entries[0]["audio"].shape[-1]) == 207
    assert torch.equal(entries[0]["video"], first.out_video[:, :, :37])
    assert torch.equal(entries[0]["audio"], first.out_audio[..., :207])

    # chunk 2 holds the 22 frames before the cut, and the sound to the real end
    second = samples[1]
    video_mask, audio_mask = second.mask.unbind()
    assert torch.equal(second.video[:, :, :7], first.out_video[:, :, 30:37])
    assert torch.count_nonzero(video_mask[:, :, :7]) == 0
    assert torch.all(video_mask[:, :, 7:] == 1)
    assert torch.equal(second.audio[..., :65], first.out_audio[..., 170:235])
    assert torch.count_nonzero(audio_mask[..., :53]) == 0
    assert torch.all(audio_mask[..., 53:65] > 0) and torch.all(audio_mask[..., 53:65] < 1)
    assert torch.all(audio_mask[..., 65:] == 1)

    # accepted chunk 2: held picture and fully held sound are exact again,
    # the released steps and everything after are its own, its tail is cut
    assert int(entries[1]["video"].shape[2]) == 42
    assert int(entries[1]["audio"].shape[-1]) == 235
    assert torch.equal(entries[1]["video"][:, :, :7], first.out_video[:, :, 30:37])
    assert torch.equal(entries[1]["audio"][..., :53], first.out_audio[..., 170:223])
    assert torch.equal(entries[1]["audio"][..., 53:], second.out_audio[..., 53:235])

    # chunk 3 continues from before chunk 2's cut and is itself kept whole
    third = samples[2]
    assert torch.equal(third.video[:, :, :7], entries[1]["video"][:, :, -7:])
    assert torch.equal(third.video[:, :, :7], second.out_video[:, :, 35:42])
    assert torch.equal(third.audio[..., :65], second.out_audio[..., 198:263])
    assert int(entries[2]["video"].shape[2]) == 42
    assert torch.equal(entries[2]["video"][:, :, 7:], third.out_video[:, :, 7:])

    assert "chunk 1/3: tail drop cut the last 17 of 141 sampled frames; 65T of sound carried to chunk 2" in report
    assert "chunk 2/3: tail drop cut the last 17 of 158 sampled frames" in report
    assert "chunk 3/3: tail drop cut" not in report
    assert report.count("tail drop sound held 65T") == 2
    assert "released over 12T (asked 12)" in report


def test_runtime_is_unchanged_when_the_bundle_is_off_or_there_is_one_chunk(nested, monkeypatch):
    plain_entries, plain_samples, plain_report = _run(monkeypatch)
    with tail_drop_scope(make_tail_drop(False, 12)):
        entries, samples, report = _run(monkeypatch)
    # each run names its own Session; nothing else in the report differs
    session_id = re.compile(r"Session [0-9a-f]{8}")
    assert session_id.sub("Session", report) == session_id.sub("Session", plain_report)
    assert [sample.frame_count for sample in samples] == [124, 141, 141]
    for entry, plain in zip(entries, plain_entries):
        assert torch.equal(entry["video"], plain["video"])
        assert torch.equal(entry["audio"], plain["audio"])

    with tail_drop_scope(make_tail_drop(True, 12)):
        entries, samples, report = _run(monkeypatch, chunks=1)
    assert [sample.frame_count for sample in samples] == [124]
    assert "tail drop" not in report


def test_runtime_holds_the_carried_sound_in_the_merged_last_pair(nested, monkeypatch):
    # First and Last Image on 5-second chunks: chunks 2 and 3 are one sample
    plain_entries, plain_samples, _ = _run(monkeypatch, first_and_last=True)
    with tail_drop_scope(make_tail_drop(True, 12)):
        entries, samples, report = _run(monkeypatch, first_and_last=True)

    assert len(samples) == len(plain_samples) == 2 and len(entries) == 3
    assert [entry["plan"] for entry in entries] == [entry["plan"] for entry in plain_entries]
    first, pair = samples
    # chunk 1 is continued, so it samples 17 more and is cut; the pair is last
    assert (plain_samples[0].frame_count, first.frame_count) == (124, 141)
    assert pair.frame_count == plain_samples[1].frame_count
    assert int(entries[0]["video"].shape[2]) == 37
    video_mask, audio_mask = pair.mask.unbind()
    assert torch.equal(pair.video[:, :, :7], first.out_video[:, :, 30:37])
    assert torch.equal(pair.audio[..., :65], first.out_audio[..., 170:235])
    assert torch.count_nonzero(video_mask[:, :, :7]) == 0
    assert torch.count_nonzero(audio_mask[..., :53]) == 0
    assert torch.all(audio_mask[..., 53:65] > 0) and torch.all(audio_mask[..., 53:65] < 1)
    assert torch.all(audio_mask[..., 65:] == 1)
    # the fully held sound is exact in the accepted pair, past the 37-step prefix
    assert torch.equal(entries[1]["audio"][..., :53], first.out_audio[..., 170:223])
    assert "chunk 1/3: tail drop cut the last 17 of 141 sampled frames" in report
    assert report.count("tail drop sound held 65T") == 1


def test_runtime_refuses_before_sampling_what_it_cannot_carry(nested, monkeypatch):
    with tail_drop_scope(make_tail_drop(True, 12)):
        with pytest.raises(sequence.SequenceRuntimeError, match="Masked AV route"):
            _run(monkeypatch, transport=sequence.REFERENCE_CONTEXT_V1)
        with pytest.raises(sequence.SequenceRuntimeError, match="Tail Drop: chunk 2 samples"):
            _run(monkeypatch, chunks=2, chunk_seconds=1.5)
