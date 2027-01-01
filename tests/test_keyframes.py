"""Keyframes (Experimental): the bundle, the helper node and Sampler input,
and the real V3.9 Sampler node end to end on CPU."""

from __future__ import annotations

import pytest
import torch

from ComfyUI_H3_Continuum_Join import guide_timeline
from ComfyUI_H3_Continuum_Join import nodes as public_nodes
from ComfyUI_H3_Continuum_Join.guide_timeline import MARK_STILL_IMAGE_GUIDE
from ComfyUI_H3_Continuum_Join.v2 import sequence
from ComfyUI_H3_Continuum_Join.v3 import driving_nodes
from ComfyUI_H3_Continuum_Join.v3.chunk_timings import parse_chunk_timings
from ComfyUI_H3_Continuum_Join.v3.keyframes import (
    KEYFRAMES_MAX,
    KEYFRAMES_TYPE,
    KeyframesError,
    active_keyframes,
    add_keyframe,
    keyframes_scope,
    make_keyframes_run,
)
from ComfyUI_H3_Continuum_Join.v3.keyframes_nodes import H3ContinuumKeyframe
from ComfyUI_H3_Continuum_Join.v3.refine_context import validate_refine_context
from ComfyUI_H3_Continuum_Join.v3.tail_drop import make_tail_drop

from .test_tail_drop import _node_run, _same, nested  # noqa: F401 - a fixture


@pytest.fixture(autouse=True)
def _no_core_resize(monkeypatch):
    """Core's resize is not here; every still is the run's size already."""
    monkeypatch.setattr(guide_timeline, "_resize_guide_image", lambda image, width, height: image)


def _still(level):
    return torch.full((1, 64, 96, 3), float(level))


def _chain(*pairs):
    bundle = None
    for level, frame in pairs:
        (bundle,) = H3ContinuumKeyframe().build(_still(level), frame, bundle)
    return bundle


def _run(monkeypatch, **inputs):
    """The run, and per sample the (frame index, picture) it was conditioned on."""
    given = []

    def on_sample(conditioning):
        given.append([
            (item["resolved_frame_index"], round(float(item["latent"].mean()), 3))
            for item in conditioning[0][1].get("minimax_keyframes") or []
        ])

    return _node_run(monkeypatch, on_sample=on_sample, **inputs), given


def test_node_is_registered_and_chains_in_order():
    assert public_nodes.NODE_CLASS_MAPPINGS["H3ContinuumKeyframe"] is H3ContinuumKeyframe
    assert H3ContinuumKeyframe.RETURN_TYPES == (KEYFRAMES_TYPE,)
    bundle = _chain((0.2, 36), (0.4, 72))
    assert [guide["absolute_frame"] for guide in bundle.guides] == [36, 72]


def test_sampler_input_is_appended_last_and_only_on_v39():
    old = driving_nodes.H3ContinuumSamplerV38.INPUT_TYPES()
    new = driving_nodes.H3ContinuumSamplerV39.INPUT_TYPES()
    assert "keyframes" not in old["optional"] and "keyframes" not in old["required"]
    assert new["required"] == old["required"]
    assert list(new["optional"])[-1] == "keyframes"
    assert new["optional"]["keyframes"][0] == KEYFRAMES_TYPE


def test_bundle_refuses_what_it_cannot_pin():
    with pytest.raises(KeyframesError, match="two keyframes are on frame 36"):
        _chain((0.2, 36), (0.4, 36))
    with pytest.raises(KeyframesError, match="batch must be exactly 1"):
        add_keyframe(torch.zeros(5, 64, 96, 3), 0)
    with pytest.raises(KeyframesError, match="must come from"):
        add_keyframe(_still(0), 0, "on")
    full = _chain(*((0.5, frame) for frame in range(KEYFRAMES_MAX)))
    with pytest.raises(KeyframesError, match="at most"):
        add_keyframe(_still(0), KEYFRAMES_MAX, full)


def test_scope_carries_one_executions_bundle():
    bundle = _chain((0.2, 36))
    assert active_keyframes() is None
    with keyframes_scope(bundle):
        assert active_keyframes() is bundle
    assert active_keyframes() is None


def test_identity_moves_with_the_picture_and_its_frame():
    def run(*pairs):
        return make_keyframes_run(_chain(*pairs), width=96, height=64, target_frames=360,
                                  first_image=False, last_image=False).identity("a" * 64)

    assert run((0.2, 36)) == run((0.2, 36))
    assert len({run((0.2, 36)), run((0.2, 37)), run((0.3, 36))}) == 3


@pytest.mark.parametrize("drop", [False, True])
def test_each_chunk_is_given_the_stills_whose_frames_it_makes(nested, monkeypatch, drop):
    # 3 x 5 s: chunk 1 keeps frames 0-123; chunks 2 and 3 carry 22 in and make
    # 119 new ones each, so they begin on frames 124 and 243.
    inputs = dict(keyframes=_chain((0.2, 36), (0.4, 72), (0.6, 124), (0.8, 359)))
    if drop:
        inputs["tail_drop"] = make_tail_drop(True, 12)
    run, given = _run(monkeypatch, **inputs)
    assert given == [[(36, 0.2), (72, 0.4)], [(22, 0.6)], [(22 + 359 - 243, 0.8)]]
    assert run.status.count("Keyframe: absolute_frame=") == 4
    assert "Keyframes: 4 at absolute frames 36, 72, 124, 359." in run.status


def test_tail_drop_leaves_the_capture_and_the_plan_as_they_were(nested, monkeypatch):
    """The refine capture of a cut chunk is the kept chunk's, its stills too."""
    frames = _chain((0.2, 36), (0.4, 123), (0.6, 200))
    plain, _ = _run(monkeypatch, keyframes=frames)
    drop, _ = _run(monkeypatch, keyframes=frames, tail_drop=make_tail_drop(True, 12))
    assert validate_refine_context(drop.context, assembly_plan=drop.plan) is drop.context
    assert _same(drop.context["groups"], plain.context["groups"])
    first = drop.context["groups"][0]
    assert sorted(first["guide_images"]) == [36, 123]
    assert all(item[MARK_STILL_IMAGE_GUIDE]
               for item in first["conditioning"][0][1]["minimax_keyframes"])


def test_stills_sit_beside_the_first_and_last_image_in_a_merged_pair(nested, monkeypatch):
    run, given = _run(monkeypatch, first=True, last=True,
                      keyframes=_chain((0.4, 60), (0.6, 130), (0.8, 300)),
                      tail_drop=make_tail_drop(True, 12))
    assert len(given) == 2, "chunks 2 and 3 sample as one"
    assert given[0] == [(0, 0.25), (60, 0.4)]
    assert given[1][0][1] == 0.75, "the Last Image first, as without keyframes"
    assert given[1][1:] == [(22 + 130 - 124, 0.6), (22 + 300 - 124, 0.8)]
    assert validate_refine_context(run.context, assembly_plan=run.plan) is run.context


def test_moments_follow_the_chunks_own_lengths(nested, monkeypatch):
    _, given = _run(monkeypatch, chunk_timings=parse_chunk_timings("1: 3"),
                    keyframes=_chain((0.4, 80)))
    # chunk 1 is 3 s, 73 frames on the grid, so frame 80 is chunk 2's
    assert given == [[], [(22 + 80 - 73, 0.4)], []]


def test_disconnected_is_the_run_without_it(nested, monkeypatch):
    plain, before = _run(monkeypatch, first=True)
    again, after = _run(monkeypatch, first=True, keyframes=None)
    assert before == after == [[(0, 0.25)], [], []]
    assert _same(plain.context["groups"], again.context["groups"])
    assert "Keyframe" not in again.status


@pytest.mark.parametrize("inputs, frame, said", [
    ({}, 360, "past the end of the video, which has frames 0-359"),
    ({"first": True}, 0, "already has the First Image"),
    ({"last": True}, 359, "already has the Last Image"),
])
def test_refused_before_anything_is_sampled(nested, monkeypatch, inputs, frame, said):
    sampled = []
    with pytest.raises(sequence.SequenceRuntimeError, match=said):
        _node_run(monkeypatch, on_sample=sampled.append, keyframes=_chain((0.5, frame)), **inputs)
    assert sampled == []
