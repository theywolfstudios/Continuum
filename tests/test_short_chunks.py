"""Chunks under 4 s (Experimental): the public floor is 1 s, and a fixed
Continuity a short chunk cannot carry is refused before anything samples."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from ComfyUI_H3_Continuum_Join.constants import (
    CHUNK_SECONDS_MIN,
    CONTINUITY_FRAMES,
    CONTINUITY_OPTIONS,
    DIAGNOSTICS_BASIC,
    FPS,
    LEGACY_CHUNK_SECONDS_MIN,
    PROMPT_MODE_FIXED,
    V2_CONTINUITY_AUTO,
)
from ComfyUI_H3_Continuum_Join.temporal import continuation_shortfall
from ComfyUI_H3_Continuum_Join.v2 import sequence
from ComfyUI_H3_Continuum_Join.v2.h3_builder import IdentityAssets
from ComfyUI_H3_Continuum_Join.v2.prompts import PromptPlanError, make_prompt_plan
from ComfyUI_H3_Continuum_Join.v3.chunk_timings import (
    ChunkTimingsError,
    parse_chunk_timings,
    resolve_chunk_durations,
)
from ComfyUI_H3_Continuum_Join.v3.driving_nodes import H3ContinuumSamplerV38, H3ContinuumSamplerV39

from . import test_v2_sequence_orchestration as orchestration

BALANCED, FAST, STRONG = CONTINUITY_OPTIONS


def _uniform(chunks, seconds):
    return [int(round(count * seconds * FPS)) for count in range(1, chunks + 1)]


# --- the floor ------------------------------------------------------------------


@pytest.mark.parametrize("node_class", [H3ContinuumSamplerV38, H3ContinuumSamplerV39])
def test_the_public_sampler_takes_one_second(node_class):
    schema = node_class.INPUT_TYPES()["required"]["chunk_seconds"][1]
    assert (schema["min"], schema["max"], schema["default"]) == (CHUNK_SECONDS_MIN, 30.0, 5.0) == (1.0, 30.0, 5.0)


def test_prompt_plans_and_chunk_timings_take_one_second():
    plan = make_prompt_plan(mode=PROMPT_MODE_FIXED, script="shot", chunks=3, chunk_seconds=1.0)
    assert plan["chunk_seconds"] == 1.0
    with pytest.raises(PromptPlanError, match="between 1.0 and 30.0"):
        make_prompt_plan(mode=PROMPT_MODE_FIXED, script="shot", chunks=3, chunk_seconds=0.9)
    assert resolve_chunk_durations(parse_chunk_timings("2: 1"), chunks=3, chunk_seconds=5.0) == (5.0, 1.0, 5.0)
    with pytest.raises(ChunkTimingsError, match="outside 1-30s"):
        parse_chunk_timings("2: 0.5")


# --- the replay -----------------------------------------------------------------


def test_each_continuity_has_its_own_shortest_chunk():
    """Uniform runs of 2 to 64 chunks, 1.0 s to 4.0 s in the widget's 0.1 s
    steps: Fast always continues; Balanced from 1.5 s; Strong from 2.5 s —
    and not at 2.4 s, where a chunk lands one grid step short."""
    def lowest(context):
        ok = [tenths / 10 for tenths in range(10, 41)
              if all(continuation_shortfall(_uniform(n, tenths / 10), context) is None for n in range(2, 65))]
        return ok[0], [tenths / 10 for tenths in range(int(ok[0] * 10), 41) if tenths / 10 not in ok]
    assert lowest(CONTINUITY_FRAMES[FAST]) == (1.0, [])
    assert lowest(CONTINUITY_FRAMES[BALANCED]) == (1.5, [])
    assert lowest(CONTINUITY_FRAMES[STRONG]) == (2.2, [2.4])
    assert continuation_shortfall(_uniform(3, 1.0), 22) == (3, 5), "chunk 2 nets 17 frames and keeps 5"
    assert continuation_shortfall(_uniform(1, 1.0), 39) is None, "one chunk continues nothing"


def test_every_run_at_the_legacy_floor_and_over_continues():
    for context in CONTINUITY_FRAMES.values():
        for tenths in range(int(LEGACY_CHUNK_SECONDS_MIN * 10), 301, 7):
            for chunks in (2, 3, 16, 64):
                assert continuation_shortfall(_uniform(chunks, tenths / 10), context) is None


# --- the runtime ----------------------------------------------------------------


def _run(monkeypatch, *, chunks, seconds, continuity, durations=None):
    fake_model = SimpleNamespace(
        name="base", model=SimpleNamespace(diffusion_model=SimpleNamespace()),
        model_options={}, wrappers={}, model_dtype=lambda: torch.bfloat16, model_size=lambda: 0,
    )
    assets = IdentityAssets(None, None, None, None, "none")
    sampled = []
    monkeypatch.setattr(sequence, "check_comfy_h3_runtime", lambda: [])
    monkeypatch.setattr(sequence, "clone_model_for_chunk", lambda model, **kwargs: SimpleNamespace(
        name=model.name, model=model.model, model_options={"transformer_options": {}},
        wrappers=model.wrappers, model_dtype=model.model_dtype, model_size=model.model_size,
    ))
    monkeypatch.setattr(sequence, "prepare_identity_assets", lambda *a, **k: assets)
    monkeypatch.setattr(sequence, "encode_identity_latents", lambda *a, **k: assets)
    monkeypatch.setattr(sequence, "empty_h3_latent", orchestration._latent)
    monkeypatch.setattr(sequence, "accelerator_summary", lambda model: "accelerators")

    def sample_chunk(**kwargs):
        sampled.append(kwargs["latent"]["samples"])
        return kwargs["latent"]

    def decode_sequence(**kwargs):
        frames = sum(int(entry["plan"]["net_frames"]) for entry in kwargs["entries"])
        return (torch.zeros(frames, 2, 2, 3),
                {"waveform": torch.zeros(1, 2, round(frames / 24 * 32000)), "sample_rate": 32000}, [])

    monkeypatch.setattr(sequence, "sample_chunk", sample_chunk)
    monkeypatch.setattr(sequence, "decode_sequence", decode_sequence)
    plan = make_prompt_plan(mode=PROMPT_MODE_FIXED, script="continuous shot", chunks=chunks,
                            chunk_seconds=seconds, chunk_durations=durations)
    try:
        result = sequence.run_sequence(
            model=fake_model, clip=orchestration.FakeClip([]), video_vae=object(),
            audio_vae=object(), sampler=object(), sigmas=torch.tensor([1.0, 0.0]),
            first_frame=None, last_frame=None, prompt_plan=plan, width=96, height=64,
            continuity=continuity, base_seed=42, audio_continuity=True,
            exact_total_duration=True, diagnostics_mode=DIAGNOSTICS_BASIC,
            reroll_from_chunk=0, reroll_nonce=0, strict_compatibility=True, debug=False,
        )
    except Exception as exc:  # noqa: BLE001 - the test reads what stopped the run
        return exc, sampled
    return result, sampled


def test_a_continuity_a_short_chunk_cannot_carry_is_refused_before_sampling(monkeypatch):
    error, sampled = _run(monkeypatch, chunks=3, seconds=1.0, continuity=BALANCED)
    assert isinstance(error, sequence.SequenceRuntimeError)
    assert str(error) == (f"chunk 3 cannot continue with Continuity {BALANCED!r}: at 1s, chunk 2 retains 5 frames "
                          f"and this Continuity carries 22. Lengthen chunk 2 or choose {FAST!r} "
                          "(short chunks under 4s are Experimental)")
    assert sampled == [], "nothing sampled: the run stops before chunk 1, not at chunk 3"


def test_one_second_chunks_render_on_fast_and_on_auto(monkeypatch):
    for continuity in (FAST, V2_CONTINUITY_AUTO):
        result, sampled = _run(monkeypatch, chunks=4, seconds=1.0, continuity=continuity)
        assert not isinstance(result, Exception), result
        assert len(sampled) == 4
        assert result[0].shape[0] == 96, "exact total: 4 × 1 s at 24 fps"


def test_a_short_own_length_is_judged_where_it_falls(monkeypatch):
    error, sampled = _run(monkeypatch, chunks=3, seconds=5.0, continuity=BALANCED, durations=(5.0, 1.0, 5.0))
    assert "at 1s, chunk 2 retains 5 frames" in str(error) and sampled == []
    result, sampled = _run(monkeypatch, chunks=3, seconds=5.0, continuity=BALANCED, durations=(5.0, 5.0, 1.0))
    assert not isinstance(result, Exception), "a short LAST chunk continues nothing"
    assert len(sampled) == 3


def test_the_replay_is_the_runtimes_own_plan(monkeypatch):
    """With the check out of the way, the runtime stops exactly where the
    replay says — after sampling the chunks before it — and runs to the end
    exactly where the replay says it will."""
    monkeypatch.setattr(sequence, "_short_chunk_continuity_error", lambda **kwargs: None)
    for continuity in CONTINUITY_OPTIONS:
        context = CONTINUITY_FRAMES[continuity]
        for seconds in (1.0, 1.3, 1.5, 2.0, 2.3, 2.4, 2.5, 3.1):
            chunks = 5
            predicted = continuation_shortfall(_uniform(chunks, seconds), context)
            result, sampled = _run(monkeypatch, chunks=chunks, seconds=seconds, continuity=continuity)
            where = (continuity, seconds)
            if predicted is None:
                assert not isinstance(result, Exception), (where, result)
                assert len(sampled) == chunks, where
            else:
                chunk, retained = predicted
                assert isinstance(result, Exception), where
                assert f"state retains {retained} frames but continuity requests {context}" in str(result), (where, result)
                assert len(sampled) == chunk - 1, where


def test_runs_at_the_legacy_floor_are_never_replayed(monkeypatch):
    def refuse(*args, **kwargs):
        raise AssertionError("a run at 4 s or over must take no new path")
    monkeypatch.setattr(sequence, "continuation_shortfall", refuse)
    result, sampled = _run(monkeypatch, chunks=3, seconds=4.0, continuity=STRONG)
    assert not isinstance(result, Exception), result
    assert len(sampled) == 3
