"""Generated Reference: the first frame a run makes, as a Reference Image for its later chunks."""

from __future__ import annotations

import re
import sys
from types import ModuleType, SimpleNamespace

import pytest
import torch

from ComfyUI_H3_Continuum_Join import nodes as public_nodes
from ComfyUI_H3_Continuum_Join.constants import CONTINUITY_OPTIONS, FRAME_PER_TOKEN
from ComfyUI_H3_Continuum_Join.temporal import audio_latent_t, video_latent_t
from ComfyUI_H3_Continuum_Join.v2 import sequence
from ComfyUI_H3_Continuum_Join.v2.h3_builder import IdentityAssets, _tensor_fingerprint
from ComfyUI_H3_Continuum_Join.v2.sequence import SequenceRuntimeError
from ComfyUI_H3_Continuum_Join.v3 import driving_nodes
from ComfyUI_H3_Continuum_Join.v3.generated_reference import (
    GENERATED_REFERENCE_TYPE,
    OPENING_LATENT_STEPS,
    GeneratedReference,
    GeneratedReferenceError,
    GeneratedReferenceRoute,
    active_generated_reference,
    first_frame_image,
    generated_reference_identity,
    generated_reference_refusal,
    generated_reference_scope,
    make_generated_reference,
    route_generated_reference,
)
from ComfyUI_H3_Continuum_Join.v3.generated_reference_nodes import H3ContinuumGeneratedReference
from ComfyUI_H3_Continuum_Join.v3.re_anchor import make_re_anchor
from ComfyUI_H3_Continuum_Join.v3.reference_images_v39 import H3ContinuumReferenceImagesV39
from ComfyUI_H3_Continuum_Join.v3.reference_routing import compile_reference_routing_schedule
from ComfyUI_H3_Continuum_Join.v3.reference_runtime import (
    ReferenceInputSet,
    ReferenceRoutingRuntime,
    ReferenceRuntimeContractError,
)
from ComfyUI_H3_Continuum_Join.v3.refine_context import validate_refine_context
from ComfyUI_H3_Continuum_Join.v3.tail_drop import make_tail_drop


WIDTH, HEIGHT = 96, 64
NINE = (None,) * 9


class Nested:
    def __init__(self, parts):
        self.parts = list(parts)

    def unbind(self):
        return self.parts


class GreyVAE:
    """A round trip that can be read: a latent of level v is a grey of v/10.

    Decode spreads every latent step over its 1, 4, 4, 4, 4 frames and every
    latent cell over 16 x 16 pixels; encode takes the first frame of each
    step and the first pixel of each cell. A picture encodes to its own
    level, so a chunk's Reference Images can be told apart by it.
    """

    def __init__(self):
        self.decoded = []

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
        "samples": Nested((
            torch.full((1, 24, video_latent_t(frames), height // 16, width // 16), fill),
            torch.full((1, 32, 2, audio_latent_t(frames)), fill),
        )),
    }


# ----------------------------------------------------------------- the bundle

def test_bundle_is_validated_where_it_is_built():
    assert make_generated_reference() == GeneratedReference(False, 1, "all")
    assert make_generated_reference(True, 3, "2,4-6") == GeneratedReference(True, 3, "2,4-6")
    for slot in (0, 10, 1.0, True, "1"):
        with pytest.raises(GeneratedReferenceError, match="Slot"):
            make_generated_reference(True, slot)
    for chunks in ("", "two", "3-1", None):
        with pytest.raises(GeneratedReferenceError, match="Chunks"):
            make_generated_reference(True, 1, chunks)
    with pytest.raises(GeneratedReferenceError, match="Generated Reference"):
        route_generated_reference(True, images=NINE, chunks=3)


@pytest.mark.parametrize("bundle,chunks", (
    (None, 4),
    (GeneratedReference(False, 1, "all"), 4),
    (GeneratedReference(True, 1, "all"), 1),
    (GeneratedReference(True, 1, "off"), 4),
    (GeneratedReference(True, 1, "1"), 4),
    (GeneratedReference(True, 1, "5-8"), 4),
))
def test_a_bundle_that_gives_no_later_chunk_the_frame_asks_for_nothing(bundle, chunks):
    assert route_generated_reference(bundle, images=NINE, chunks=chunks) is None


def test_route_names_the_slot_and_never_the_first_chunk():
    route = route_generated_reference(GeneratedReference(True, 1, "all"), images=NINE, chunks=4)
    assert route == GeneratedReferenceRoute("R1", (2, 3, 4)) and route.selector == "2,3,4"
    assert route_generated_reference(
        GeneratedReference(True, 4, "1-2,4,9"), images=NINE, chunks=4,
    ) == GeneratedReferenceRoute("R4", (2, 4))
    # another slot's picture does not stand in the way
    pictured = (None, torch.zeros(1, 8, 8, 3), *NINE[2:])
    assert route_generated_reference(
        GeneratedReference(True, 1, "all"), images=pictured, chunks=2,
    ) == GeneratedReferenceRoute("R1", (2,))


def test_route_refuses_a_slot_that_has_a_picture_connected():
    pictured = (torch.zeros(1, 8, 8, 3), *NINE[1:])
    with pytest.raises(GeneratedReferenceError, match=r"Reference Image 1 \(@R1\)"):
        route_generated_reference(GeneratedReference(True, 1, "all"), images=pictured, chunks=3)
    # switched off, the connected picture is simply the slot's picture
    assert route_generated_reference(
        GeneratedReference(False, 1, "all"), images=pictured, chunks=3,
    ) is None


def test_scope_carries_one_executions_route_and_nothing_else():
    route = GeneratedReferenceRoute("R1", (2, 3))
    assert active_generated_reference() is None
    with generated_reference_scope(route):
        assert active_generated_reference() is route
        with generated_reference_scope(None):
            assert active_generated_reference() is None
        assert active_generated_reference() is route
    assert active_generated_reference() is None
    with pytest.raises(GeneratedReferenceError):
        with generated_reference_scope(GeneratedReference(True, 1, "all")):
            pass
    assert active_generated_reference() is None


def test_identity_is_untouched_without_a_route_and_scoped_with_one():
    assert generated_reference_identity("base", None) == "base"
    one = generated_reference_identity("base", GeneratedReferenceRoute("R1", (2, 3)))
    assert one != "base" and len(one) == 64
    assert one == generated_reference_identity("base", GeneratedReferenceRoute("R1", (2, 3)))
    assert one != generated_reference_identity("base", GeneratedReferenceRoute("R2", (2, 3)))
    assert one != generated_reference_identity("base", GeneratedReferenceRoute("R1", (2,)))


def test_refusal_names_what_keeps_a_run_from_making_its_own_reference():
    quiet = dict(run_storage=False, session=False, initial_state=False, review=False)
    assert generated_reference_refusal(**quiet) is None
    assert "Run Storage keeps chunks" in generated_reference_refusal(**{**quiet, "run_storage": True})
    assert "Run Storage keeps chunks" in generated_reference_refusal(**{**quiet, "session": True})
    assert "continues from a State" in generated_reference_refusal(**{**quiet, "initial_state": True})
    assert "Review stops between chunks" in generated_reference_refusal(**{**quiet, "review": True})
    for said in (generated_reference_refusal(**{**quiet, key: True}) for key in quiet):
        assert said.startswith("Generated Reference (Experimental) needs Full Run with Run Storage off")
        assert "Nothing was sampled" in said


# ------------------------------------------------------------------ the frame

def test_first_frame_is_the_chunks_first_frame_as_an_image():
    vae = GreyVAE()
    video = torch.full((1, 24, 12, 4, 6), 7.0)
    video[:, :, 0] = 3.0                                          # the first frame's own step
    frame = first_frame_image(video, video_vae=vae)
    assert vae.decoded == [(1, 24, OPENING_LATENT_STEPS, 4, 6)], "5 frames are decoded, not the chunk"
    assert tuple(frame.shape) == (1, HEIGHT, WIDTH, 3) and frame.dtype == torch.float32
    assert float(frame.min()) == float(frame.max()) == pytest.approx(0.3)


def test_first_frame_is_held_to_what_an_image_is():
    class Bright(GreyVAE):
        def decode(self, latent):
            return super().decode(latent) * 4.0 - 1.0

    frame = first_frame_image(torch.full((1, 24, 7, 4, 6), 5.0), video_vae=Bright())
    assert float(frame.max()) == 1.0, "clamped to 0-1"
    assert float(first_frame_image(torch.zeros(1, 24, 7, 4, 6), video_vae=Bright()).min()) == 0.0


def test_first_frame_refuses_a_latent_or_a_vae_it_cannot_use():
    with pytest.raises(GeneratedReferenceError, match=r"\[B,C,T,H,W\]"):
        first_frame_image(torch.zeros(24, 7, 4, 6), video_vae=GreyVAE())
    with pytest.raises(GeneratedReferenceError, match="at least 2 steps"):
        first_frame_image(torch.zeros(1, 24, 1, 4, 6), video_vae=GreyVAE())
    with pytest.raises(GeneratedReferenceError, match="Video VAE"):
        first_frame_image(torch.zeros(1, 24, 7, 4, 6), video_vae=SimpleNamespace())

    class Flat(GreyVAE):
        def decode(self, latent):
            return super().decode(latent)[0]

    with pytest.raises(GeneratedReferenceError, match=r"\[B,F,H,W,3\]"):
        first_frame_image(torch.zeros(1, 24, 7, 4, 6), video_vae=Flat())

    class Poisons(GreyVAE):
        def decode(self, latent):
            return super().decode(latent) * float("nan")

    with pytest.raises(GeneratedReferenceError, match="NaN or Inf"):
        first_frame_image(torch.zeros(1, 24, 7, 4, 6), video_vae=Poisons())


# -------------------------------------------------------- the routing runtime

def _runtime(selectors, images=NINE, chunks=3):
    schedule = compile_reference_routing_schedule(
        total_chunks=chunks, terminal_merge_enabled=False, mode="Custom",
        selectors_by_slot={f"R{index}": "off" for index in range(1, 10)} | selectors,
    )
    assert schedule.valid
    return ReferenceRoutingRuntime(
        schedule=schedule, inputs=ReferenceInputSet(tuple(images), WIDTH, HEIGHT, "Match Output"),
    )


def test_runtime_plans_for_the_slot_before_its_frame_exists():
    runtime = _runtime({"R1": "2,3"})
    assert not runtime.has_selected_references and runtime.planned_source_slot_ids == ()
    runtime.expect_generated("R1")
    assert runtime.generated_pending and runtime.has_selected_references
    assert runtime.planned_source_slot_ids == ("R1",)
    assert runtime.inputs.connected_source_slot_ids == ()
    assert [runtime.awaits_generated(group) for group in (1, 2, 3)] == [False, True, True]
    runtime.check_physical_contract(chunks=3, terminal_merge_enabled=False)

    frame = torch.full((1, HEIGHT, WIDTH, 3), 0.25)
    runtime.provide_generated(frame)
    assert not runtime.generated_pending and runtime.generated_slot_id == "R1"
    assert runtime.inputs.connected_source_slot_ids == ("R1",) and runtime.inputs.images[0] is frame
    assert [runtime.awaits_generated(group) for group in (1, 2, 3)] == [False, False, False]


def test_runtime_counts_the_planned_slot_against_the_per_chunk_limit():
    from ComfyUI_H3_Continuum_Join.constants import MAX_REFERENCES_PER_CHUNK

    # nine connected pictures in chunk 2 (R2-R10) are the most a chunk takes
    full = {f"R{index}": "2" for index in range(2, MAX_REFERENCES_PER_CHUNK + 2)}
    images = [None] + [torch.zeros(1, 8, 8, 3)] * MAX_REFERENCES_PER_CHUNK
    runtime = _runtime({"R1": "2", **full}, images=images)
    runtime.check_physical_contract(chunks=3, terminal_merge_enabled=False)
    runtime.expect_generated("R1")
    with pytest.raises(ReferenceRuntimeContractError, match=f"at most {MAX_REFERENCES_PER_CHUNK}"):
        runtime.check_physical_contract(chunks=3, terminal_merge_enabled=False)


def test_runtime_refuses_a_slot_or_an_order_it_cannot_keep():
    with pytest.raises(ReferenceRuntimeContractError, match="original slots"):
        _runtime({}).expect_generated("R12")
    pictured = _runtime({"R1": "2"}, images=(torch.zeros(1, 8, 8, 3), *NINE[1:]))
    with pytest.raises(ReferenceRuntimeContractError, match="image connected"):
        pictured.expect_generated("R1")
    twice = _runtime({"R1": "2"})
    twice.expect_generated("R1")
    with pytest.raises(ReferenceRuntimeContractError, match="one generated Reference"):
        twice.expect_generated("R2")
    with pytest.raises(ReferenceRuntimeContractError, match="no generated Reference is awaited"):
        _runtime({}).provide_generated(torch.zeros(1, 8, 8, 3))
    with pytest.raises(ReferenceRuntimeContractError, match=r"\[1,H,W,C\]"):
        twice.provide_generated(torch.zeros(8, 8, 3))

    # the first sample can never be given a frame it has yet to make
    first = _runtime({"R1": "1,2"})
    first.expect_generated("R1")
    with pytest.raises(ReferenceRuntimeContractError, match="before its frame exists"):
        first.check_physical_contract(chunks=3, terminal_merge_enabled=False)
    # …and a later one cannot be encoded ahead of it
    early = _runtime({"R1": "2"})
    early.expect_generated("R1")
    with pytest.raises(ReferenceRuntimeContractError, match="prepared before its frame existed"):
        early.prepare_group(
            physical_group=2, prompt="part 2", clip=object(), video_vae=GreyVAE(),
            first_image=None, last_image=None,
        )


# ------------------------------------------------------- the public surface

def test_helper_node_is_registered_and_builds_the_bundle():
    assert public_nodes.NODE_CLASS_MAPPINGS["H3ContinuumGeneratedReference"] is (
        H3ContinuumGeneratedReference
    )
    assert public_nodes.NODE_DISPLAY_NAME_MAPPINGS["H3ContinuumGeneratedReference"] == (
        "H3 Continuum Generated Reference (Experimental)"
    )
    assert H3ContinuumGeneratedReference.RETURN_TYPES == (GENERATED_REFERENCE_TYPE,)
    schema = H3ContinuumGeneratedReference.INPUT_TYPES()["required"]
    assert list(schema) == ["generated_reference", "slot", "chunks"]
    assert schema["generated_reference"][1]["default"] is False, "Experimental defaults OFF"
    assert (schema["slot"][1]["default"], schema["slot"][1]["min"], schema["slot"][1]["max"]) == (1, 1, 9)
    assert schema["chunks"][1]["default"] == "all"
    assert H3ContinuumGeneratedReference().build() == (GeneratedReference(False, 1, "all"),)
    assert H3ContinuumGeneratedReference().build(
        generated_reference=True, slot=2, chunks="2,3",
    ) == (GeneratedReference(True, 2, "2,3"),)


def test_sampler_input_is_appended_last_and_only_on_v39():
    old = driving_nodes.H3ContinuumSamplerV38.INPUT_TYPES()
    new = driving_nodes.H3ContinuumSamplerV39.INPUT_TYPES()
    assert "generated_reference" not in old["optional"]
    assert "generated_reference" not in old["required"]
    assert new["required"] == old["required"]
    # Keyframes was appended after the Generated Reference input.
    assert list(new["optional"])[-2:] == ["generated_reference", "keyframes"]
    assert new["optional"]["generated_reference"][0] == GENERATED_REFERENCE_TYPE


def test_sampler_scopes_the_route_and_does_not_forward_the_bundle(monkeypatch):
    seen = []
    plan = {"mode": "Custom", "accepted_chunks": 0, "connected_slots": [], "groups": []}

    def old_run(_self, **kwargs):
        seen.append((active_generated_reference(), kwargs))
        return (object(), object(), {"reference_routing_v1": plan}, "status", object())

    monkeypatch.setattr(driving_nodes.H3ContinuumSamplerV38, "run", old_run)
    sampler = driving_nodes.H3ContinuumSamplerV39()
    sampler.run(chunks=3)
    sampler.run(chunks=3, generated_reference=make_generated_reference(True, 1, "all"))
    sampler.run(chunks=3, generated_reference=make_generated_reference(False, 1, "all"))
    sampler.run(chunks=1, generated_reference=make_generated_reference(True, 1, "all"))
    assert [route for route, _ in seen] == [None, GeneratedReferenceRoute("R1", (2, 3)), None, None]
    assert all("generated_reference" not in kwargs for _, kwargs in seen)
    plain, routed, off, single = (kwargs["_reference_routing_settings"] for _, kwargs in seen)
    assert routed == {**plain, "R1": "2,3"}, "only the slot's own chunks change"
    assert off == plain and single == plain
    assert active_generated_reference() is None
    with pytest.raises(GeneratedReferenceError):
        sampler.run(chunks=3, generated_reference=True)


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
ON = make_generated_reference(True, 1, "all")


def _node_run(monkeypatch, *, chunks=3, first=False, last=False, **inputs):
    """One execution of the real node. `events` is what happened, in order:
    ("encode", prompt) for a text encode, ("sample", n) for a sample."""
    samples, events = [], []
    vae = GreyVAE()

    class Clip:
        def tokenize(self, prompt, images=None, **kwargs):
            events.append(("encode", str(prompt)))
            return prompt

        def encode_from_tokens_scheduled(self, tokens):
            return [[torch.zeros(1, 1, 2), {}]]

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
        events.append(("sample", index))
        refs = kwargs["conditioning"][0][1].get("minimax_refs") or []
        out_video = torch.full_like(video, float(index))
        out_audio = torch.full_like(audio, float(index))
        if mask is not None:
            video_mask, audio_mask = mask.unbind()
            out_video = torch.where(video_mask == 0, video, out_video)
            out_audio = torch.where(audio_mask == 0, audio, out_audio)
        samples.append(SimpleNamespace(
            video_steps=int(video.shape[2]),
            # the level of each Reference Image this sample was given, in order
            pictures=[round(float(ref["latent"].mean()), 3) for ref in refs if ref.get("kind") == "image"],
        ))
        return {"samples": Nested((out_video, out_audio))}

    monkeypatch.setattr(sequence, "sample_chunk", sample_chunk)
    script = "\n\n".join(f"[Chunk {n}]\npart {n}" for n in range(1, chunks + 1))
    outputs = driving_nodes.H3ContinuumSamplerV39().run(
        model=fake_model, clip=Clip(), video_vae=vae, sampler=object(),
        sigmas=torch.tensor([1.0, 0.0]),
        first_frame=first_image, last_frame=last_image,
        **{"sequence_prompt": script, **STUDIO, "chunks": chunks, **inputs},
    )
    video_latents, audio_latents, plan, status, _, context = outputs["result"]
    return SimpleNamespace(
        video=[latent["samples"] for latent in video_latents],
        audio=[latent["samples"] for latent in audio_latents],
        plan=plan, status=status, context=context, samples=samples, events=events, vae=vae,
        ui=outputs["ui"],
    )


def _plan(run):
    """The Assembly Plan without the wall-clock keys no two runs share."""
    return {key: value for key, value in run.plan.items() if not key.startswith("_runtime")}


def _status(run):
    """The status text without the session id every execution draws afresh."""
    return re.sub(r"Session [0-9a-f]{8}", "Session", run.status)


def _pictures(run):
    return [sample.pictures for sample in run.samples]


def _order(run):
    """What happened, in order: E for a text encode, S for a sample."""
    return "".join(kind[0].upper() for kind, _ in run.events)


def test_v39_node_gives_the_later_chunks_the_first_frame_it_made(nested, monkeypatch):
    plain = _node_run(monkeypatch, chunks=4)
    run = _node_run(monkeypatch, chunks=4, generated_reference=ON)

    # chunk 1 samples to level 1, so its first frame is a grey of 0.1
    assert _pictures(plain) == [[], [], [], []]
    assert _pictures(run) == [[], [0.1], [0.1], [0.1]]
    assert run.vae.decoded == [(1, 24, OPENING_LATENT_STEPS, 4, 6)], "one decode, of 5 frames"
    assert (
        "chunk 1/4: generated reference: its first frame is Reference Image 1 (@R1) "
        "for chunks 2,3,4" in run.status
    )
    assert "generated reference" not in plain.status
    # every length is the run's without it
    assert [video.shape for video in run.video] == [video.shape for video in plain.video]
    for ours, theirs in zip(run.video + run.audio, plain.video + plain.audio):
        assert torch.equal(ours, theirs), "the fake sampler ignores pictures: same latents"
    routed = run.plan["reference_routing_v1"]
    assert routed != plain.plan["reference_routing_v1"]
    assert run.context["complete"] is True
    assert validate_refine_context(run.context, assembly_plan=run.plan) is run.context


def test_v39_node_encodes_the_later_chunks_once_the_frame_exists(nested, monkeypatch):
    plain = _node_run(monkeypatch, chunks=4)
    run = _node_run(monkeypatch, chunks=4, generated_reference=ON)
    # without it every chunk's text is encoded before the first sample
    assert _order(plain) == "EEEESSSS"
    # with it chunk 1 is, and the rest together right after it has sampled:
    # one more turn of the text encoder, not one a chunk
    assert _order(run) == "ESEEESSS"
    assert [event for event in run.events if event[0] == "sample"] == [
        ("sample", index) for index in range(1, 5)
    ]

    some = _node_run(monkeypatch, chunks=4, generated_reference=make_generated_reference(True, 1, "3"))
    assert _pictures(some) == [[], [], [0.1], []]
    assert _order(some) == "EEESESSS", "only the chunk given it waits"


def test_v39_node_names_it_by_its_slots_tag(nested, monkeypatch):
    script = "[Chunk 1]\nopen\n\n[Chunk 2]\nstay in @R1\n\n[Chunk 3]\nstill @R1"
    run = _node_run(monkeypatch, chunks=3, sequence_prompt=script, generated_reference=ON)
    encoded = [prompt for kind, prompt in run.events if kind == "encode"]
    assert encoded == ["open", "stay in <Picture 1>", "still <Picture 1>"]

    # beside a First Image it is the second picture a chunk is shown
    opened = _node_run(monkeypatch, chunks=3, first=True, sequence_prompt=script, generated_reference=ON)
    assert [prompt for kind, prompt in opened.events if kind == "encode"] == [
        "open", "stay in <Picture 2>", "still <Picture 2>",
    ]
    assert _pictures(opened) == [[], [0.1], [0.1]]


def test_v39_node_fills_its_slot_among_connected_pictures(nested, monkeypatch):
    def pictures():
        (bundle,) = H3ContinuumReferenceImagesV39().pack(
            reference_use="Per chunk",
            reference_image_2=torch.full((1, HEIGHT, WIDTH, 3), 0.5), reference_r2_chunks="1,3",
            reference_image_3=torch.full((1, HEIGHT, WIDTH, 3), 0.75), reference_r3_chunks="2",
        )
        return bundle

    plain = _node_run(monkeypatch, reference_images=pictures())
    run = _node_run(monkeypatch, reference_images=pictures(), generated_reference=ON)
    assert _pictures(plain) == [[0.5], [0.75], [0.5]]
    # slot order: the generated frame is @R1, ahead of the connected ones
    assert _pictures(run) == [[0.5], [0.1, 0.75], [0.1, 0.5]]
    assert _order(run) == "ESEESS"

    behind = _node_run(
        monkeypatch, reference_images=pictures(),
        generated_reference=make_generated_reference(True, 4, "all"),
    )
    assert _pictures(behind) == [[0.5], [0.75, 0.1], [0.5, 0.1]]

    (taken,) = H3ContinuumReferenceImagesV39().pack(
        reference_use="Per chunk",
        reference_image_1=torch.full((1, HEIGHT, WIDTH, 3), 0.5), reference_r1_chunks="1",
    )
    with pytest.raises(GeneratedReferenceError, match=r"Reference Image 1 \(@R1\)"):
        _node_run(monkeypatch, reference_images=taken, generated_reference=ON)


@pytest.mark.parametrize("chunks,bundle", (
    (3, None),
    (3, make_generated_reference(False, 1, "all")),
    (3, make_generated_reference(True, 1, "off")),
    (3, make_generated_reference(True, 1, "1")),
    (1, make_generated_reference(True, 1, "all")),
))
def test_v39_node_is_unchanged_when_no_later_chunk_is_given_it(nested, monkeypatch, chunks, bundle):
    plain = _node_run(monkeypatch, chunks=chunks)
    same = _node_run(monkeypatch, chunks=chunks, generated_reference=bundle)
    assert same.vae.decoded == [], "the Video VAE is not touched"
    assert _plan(same) == _plan(plain) and _status(same) == _status(plain)
    assert same.events == plain.events and same.ui == plain.ui
    for ours, theirs in zip(same.video + same.audio, plain.video + plain.audio):
        assert torch.equal(ours, theirs)


def test_v39_node_runs_it_with_tail_drop_and_re_anchor(nested, monkeypatch):
    others = dict(tail_drop=make_tail_drop(True, 12), re_anchor=make_re_anchor(True, 0.5))
    plain = _node_run(monkeypatch, chunks=4, **others)
    run = _node_run(monkeypatch, chunks=4, generated_reference=ON, **others)
    assert _pictures(run) == [[], [0.1], [0.1], [0.1]]
    # the frame is the chunk's first, which Tail Drop's cut of its last 17 leaves alone
    assert (1, 24, OPENING_LATENT_STEPS, 4, 6) in run.vae.decoded
    assert [video.shape for video in run.video] == [video.shape for video in plain.video]
    assert "tail drop cut the last 17" in run.status and "re-anchor" in run.status
    assert "generated reference: its first frame" in run.status


def test_v39_node_gives_it_to_the_merged_last_pair(nested, monkeypatch):
    # a first and a last frame on 5 s chunks: the last two sample as one piece
    run = _node_run(monkeypatch, chunks=4, first=True, last=True, generated_reference=ON)
    assert len(run.samples) == 3
    assert _pictures(run) == [[], [0.1], [0.1]]
    assert _order(run) == "ESEESS"

    # two chunks would be one piece: chunk 1 cannot be given its own frame
    with pytest.raises(SequenceRuntimeError, match="conflicting terminal physical group"):
        _node_run(monkeypatch, chunks=2, first=True, last=True, generated_reference=ON)


def test_v39_node_works_on_the_reference_context_route(nested, monkeypatch):
    run = _node_run(monkeypatch, chunks=3, continuity=CONTINUITY_OPTIONS[1], generated_reference=ON)
    assert _pictures(run) == [[], [0.1], [0.1]]


def test_v39_node_refuses_before_it_encodes_or_samples(nested, monkeypatch):
    from ComfyUI_H3_Continuum_Join.v3 import generated_reference as module

    asked = []

    def refusal(**facts):
        asked.append(facts)
        return "Generated Reference (Experimental) needs Full Run with Run Storage off: told so."

    # a Full Run with Run Storage off is asked, and passes
    real = module.generated_reference_refusal
    monkeypatch.setattr(module, "generated_reference_refusal", lambda **facts: asked.append(facts) or real(**facts))
    _node_run(monkeypatch, chunks=3, generated_reference=ON)
    assert asked == [dict(run_storage=False, session=False, initial_state=False, review=False)]

    events = []
    monkeypatch.setattr(module, "generated_reference_refusal", refusal)
    monkeypatch.setattr(sequence, "_prepare_groups_before_sampling", lambda *a, **k: events.append("encode") or {})
    with pytest.raises(SequenceRuntimeError, match="needs Full Run with Run Storage off: told so"):
        _node_run(monkeypatch, chunks=3, generated_reference=ON)
    assert events == [], "refused before anything was encoded"
