# Changelog

## Unreleased — Keyframes (Experimental)

- New node **H3 Continuum Keyframe (Experimental)** and a V3.9 Sampler input
  `Keyframes (Optional, Experimental)`, appended after `Generated Reference`.
  Each node pins one image to one frame of the finished video
  (`Absolute Frame (24 fps)`); chained, they pin several. This is ComfyUI's
  own MiniMax H3 Multiframe (chained `Add Guide for MiniMax H3` nodes) for a
  run of many chunks: only the sampling group that makes a frame is given its
  image, at Core's frame index inside that group, First and Last Image and a
  merged last pair included.
- It works with Tail Drop. The frames Tail Drop cuts are at a chunk's end and
  a keyframe is counted from its start against the frames the chunk keeps, so
  none lands on a cut frame. The V3.7 single Still Image Guide input is
  unchanged and is still refused beside Tail Drop.
- Refused before anything is encoded: two keyframes on one frame, one on the
  First Image's frame 0 or the last visible frame of a run with a Last Image,
  and one past the end of the video.
- The images are not shown to the text encoder. Say in the prompt what is
  seen at that moment; Core's anchors are hard ones, and an image the words
  do not lead up to can arrive as an abrupt change.
- Disconnected, a run is unchanged. A run with keyframes gets its own Run
  identity. Sampling Contract v6, Graph Contract v4, existing node IDs,
  socket/widget order and the shipped workflow files are unchanged. Public
  registration is now eighteen nodes. Package version remains 3.10.3.
- Checked on CPU only, with the real V3.9 Sampler node driven end to end.
  Nothing has been generated with it on a GPU, and the node has not been
  opened in a browser.

## Unreleased — Generated Reference (Experimental)

- New node **H3 Continuum Generated Reference (Experimental)** and a V3.9
  Sampler input `Generated Reference (Optional, Experimental)`, appended
  after `Re-anchor`. A run that opens on a First Image can give that image to
  its later chunks as a Reference Image. A run that opens on its prompt alone
  had no such picture. With `Generated Reference` on, the first frame the run
  makes (the first frame of chunk 1) is decoded with the Video VAE and used
  as a Reference Image for the chunks after the first.
- `Slot` (1-9, default 1) is the Reference Image slot the frame fills, named
  in a prompt by that slot's `@R` tag. The socket of that slot on Reference
  Images V3.9 must be empty; a connected image there is refused before
  anything samples. `Chunks` (`all`, `off`, or a list such as `2,4-6`) is
  which chunks are given it. Chunk 1 is left out whatever is written: the
  frame does not exist until that chunk has sampled.
- From there it is a Reference Image like any other: prepared at the
  connected Reference Size, encoded, counted against the nine a chunk takes,
  numbered in slot order among the chunk's pictures.
- Cost: one Video VAE decode of the first chunk's first 5 frames, and one
  more turn of the text encoder. The chunks given the frame cannot be encoded
  ahead of sampling with the rest, so they are encoded together right after
  the first chunk has sampled. Chunks not given it are encoded ahead as
  before.
- It needs a run that makes its own first chunk and keeps nothing between
  Queues: `Full Run` with `Run Storage` off. With Run Storage on the Sampler
  refuses before it encodes or samples. First and Last Image together on
  two 5-second chunks sample as one piece, so there is no later chunk to
  give it to and that run is refused too.
- Disconnected, switched off, on a single chunk, or with a `Chunks` selection
  that reaches no chunk after the first, a run is unchanged and the Video
  VAE is not used for this. Sampling Contract v6, Graph Contract v4, Run
  Storage and State/Session formats, existing node IDs, socket/widget order
  and the shipped workflow files are unchanged; a run that uses it gets its
  own Run identity. Public registration is now seventeen nodes. Package
  version remains 3.10.3.
- Checked on CPU only, with the real V3.9 Sampler node driven end to end.
  Nothing has been generated with it on a GPU, and the node has not been
  opened in a browser. Whether a chunk's own first frame is a useful
  Reference Image, and whether the Video VAE decodes two latent steps to the
  frame a full decode shows, are not known.

## Unreleased — LoRA Plan: one model reload fewer per Take

- ComfyUI Core loads and patches every H3 weight again when the LoRA set of a
  sample differs from the one before it. A LoRA Plan rebuilt its patched MODEL
  on every Queue under a new random id, so the first chunk counted as changed
  even when the last chunk of the previous Take had used the same LoRAs. The
  id now comes from the input MODEL, the LoRA files' content, their strengths
  and their order.
- This saves one reload per Take when the first and the last chunk use the
  same LoRAs (a LoRA on chunks 1 and 3 of 3: two reloads, was three), and all
  of them when every chunk uses the same set. **A change of LoRAs between two
  chunks is still a reload**, so other patterns cost what they did.
- The generated result, node IDs, sockets, widgets, workflows, contracts and
  stored formats are unchanged.
- Checked on CPU only, including with ComfyUI Core's own MODEL patcher and
  LoRA loader. Core's dynamic VRAM loader needs a CUDA card and was read, not
  run. The time saved has not been measured.

## Unreleased — Text is encoded before sampling, and kept for the next Take

- The V3.9 Sampler now encodes the prompt of every chunk it is about to
  generate before the first one samples. It used to encode each chunk's
  prompt right before that chunk, so on a card that cannot hold H3 and its
  text encoder together the two were loaded in turn for every chunk.
- The text encoder's results are kept in RAM and reused by a later Queue when
  nothing the encoder is given has changed: another seed encodes nothing, and
  a changed prompt or Reference Image encodes only the chunks it reaches.
  This was limited to `Fixed` prompts without References; it now covers
  List and Timeline prompts, Reference Images, Reference Audio, a repeated
  Reference Video and the merged last pair. Reference latents are not part of
  what is kept: they are attached new to every chunk.
- The cache holds up to 64 chunks (was 16) and at most 2 GiB (was unbounded).
  A run larger than that keeps the part that fits. It goes with the loaded
  CLIP, and changing the CLIP or its LoRAs reuses nothing.
- The generated result, node IDs, sockets, widgets, workflows, Sampling
  Contract v6, Graph Contract v4, Run Storage and State/Session formats are
  unchanged. `Follow Timeline` and the legacy Timeline Video input still
  encode with each chunk. With `--gpu-only` results stay on the GPU, so they
  are neither gathered nor kept.
- The console says once per run how many samples were prepared, how long it
  took and how many text encodes were reused. Set
  `H3_CONTINUUM_ENCODE_PER_CHUNK=1` before starting ComfyUI for the previous
  behavior.
- Checked on CPU only, including with ComfyUI Core's own CLIP, H3 tokenizer
  and H3 text encoder classes at a tiny random size. No GPU generation has
  been run, and the time it saves has not been measured.

## Unreleased — Re-anchor (Experimental)

- New node **H3 Continuum Re-anchor (Experimental)** and a V3.9 Sampler input
  `Re-anchor (Optional, Experimental)`, appended after `Tail Drop`. Every
  chunk continues from frames the chunk before it made, takes on their look
  and adds a little of its own, so over many chunks contrast and colour can
  walk away from where the video began (Issue #13). With `Re-anchor` on, the
  look of the first frames the run carries forward (the end of chunk 1) is
  the anchor, and at every later join the carried frames are pulled part of
  the way back to it before the next chunk continues from them.
- Only global brightness, contrast and colour are matched: the mean and
  spread of luma and of two chroma differences over the carried frames,
  with each spread stretched or squeezed by at most 0.5-2.0. Nothing is
  blurred, warped or resized. `Strength` (0-1, default 0.5) is how far the
  frames are pulled at each join.
- Only the copy the next chunk continues from is changed. Kept frames, the
  State, the sound, the assembly plan, chunk lengths and the exact total are
  the same as without it. It works with every Continuity and with Tail Drop.
- Cost: the carried frames are decoded with the Video VAE at every join and
  encoded again at every join after the first. A join already at the anchor
  (a correction under half an 8-bit level) is left as it is and not encoded.
- The arithmetic is this package's own Issue #13 R2.7 diagnostic
  (`tools/gpu_diagnostic_node/soft_reanchor.py`), unchanged and checked
  against it. That diagnostic corrected one join; this corrects every join
  after the first and keeps the anchor as six numbers.
- Disconnected, switched off, at a Strength of 0 or on a run with a single
  join, a run is unchanged and the Video VAE is not used for this. Sampling
  Contract v6, Graph Contract v4, Run Storage and State/Session formats,
  existing node IDs, socket/widget order and the shipped workflow files are
  unchanged; a run it corrects gets its own Run identity. Public
  registration is now sixteen nodes. Package version remains 3.10.3.
- Checked on CPU only. Nothing has been generated with it on a GPU, the node
  has not been opened in a browser, and whether it holds a look across seeds
  is not known: the R2.7 diagnostic it comes from helped some runs and not
  others.

## Unreleased — Tail Drop: the V3.9 Sampler no longer refuses every run

- With `Drop Tail` on, the V3.9 Sampler stopped before sampling with
  "Tail Drop cannot be combined with Second Pass", whether or not a Second
  Pass was connected. The Sampler captures its Second Pass context on every
  run, and Tail Drop read that capture as a connected Second Pass. The
  check is removed: the Sampler cannot see what follows it.
- A second failure sat behind that one and is fixed with it. A cut chunk
  was captured 17 frames longer than it is kept, so the Sampler's own check
  of the capture against the Assembly Plan would have failed after the last
  chunk sampled. A cut chunk is now captured as it is kept, which is the
  capture of the same run without Tail Drop.
- A Second Pass after a Tail Drop run refines the frames each chunk keeps.
  That pairing has not been generated on a GPU. Driving Audio, Timeline
  Video and Still Image Guide are still refused before sampling.
- The tests now drive the V3.9 Sampler node itself, capture on, with the
  inputs a studio sends: no image, First Image, First and Last Image (the
  merged last pair), Reference Images per chunk, Chunk Timings, 5 to 15
  second chunks. The first tests called the runtime with the capture off,
  which no V3.9 graph does.
- A run without Tail Drop is unchanged. Sampling Contract v6, Graph
  Contract v4, Run Storage and State/Session formats, node IDs, socket and
  widget order and the shipped workflow files are unchanged. Package
  version remains 3.10.3. Checked on CPU only.

## Unreleased — Tail Drop and Sound Release (Experimental)

- New node **H3 Continuum Tail Drop (Experimental)** and a V3.9 Sampler input
  `Tail Drop (Optional, Experimental)`, appended after `Chunk Timings`. H3's
  last frames of a chunk come out slightly degraded, and a continuation that
  holds them carries that into the next chunk. With `Drop Tail` on, every
  chunk that another chunk continues is sampled 17 frames (one latent cycle)
  longer than it keeps, those frames are cut when the chunk is accepted, and
  the next chunk holds the 22 frames before them.
- The sound is held from the first held frame to the cut chunk's real end,
  so it runs on unbroken while the new picture starts. `Sound Release` (0–64
  audio steps, default 12) lets the last held steps go gradually and never
  reaches back past the join.
- Kept chunk lengths, the assembly plan and the exact total are the same as
  without it; each continued chunk costs 17 more sampled frames. It needs
  the Masked AV route (Balanced, Standard, Audio Continuity on), and every
  chunk after the first must be long enough to hold the carried sound
  (roughly 2 s, 2.5 s for the last). A run that cannot carry it, or that
  also connects Driving Audio, Timeline Video or Still Image Guide, stops
  **before anything samples** and says why.
- Ported from H3 Motion Context 0.8.0 (GPL-3.0); the method is Roycho's
  Geiru Context, from seitanism's MultiRef. See THIRD_PARTY_NOTICES.md.
- Disconnected or switched off, a run is unchanged. Sampling Contract v6,
  Graph Contract v4, Run Storage and State/Session formats, existing node
  IDs, socket/widget order and the shipped workflow files are unchanged; a
  run with it on gets its own Run identity. Public registration is now
  fifteen nodes. Package version remains 3.10.3.
- Checked on CPU only. Nothing has been generated with it on a GPU, and the
  node has not been opened in a browser.

## Unreleased — Chunks down to 1 second (Experimental)

- `Seconds per Chunk` on the V3.9 Sampler line (Production V3.2.4 through
  V3.9), Chunk Timings values and prompt plans now accept **1–30 s**; under
  4 s is Experimental. The legacy V2/V3 Samplers and Prompt Plan Preview keep
  their 4 s floor, as they keep 16 Chunks.
- A continuation can only carry as many frames as the chunk before it kept,
  and a short chunk keeps few: Fast continues from any length, Balanced from
  1.5 s, Strong from 2.5 s. A run with a fixed Continuity that a chunk under
  4 s cannot carry now stops **before anything samples**, naming the chunk
  and a Continuity that fits, instead of at that chunk with the chunks before
  it already sampled. Auto and a short last chunk need no check.
- Runs whose chunks are all 4 s or longer take no new path. Sampling
  Contract v6, Graph Contract v4, Run Storage and State/Session formats,
  node IDs, socket/widget order and the shipped workflow files are
  unchanged. Package version remains 3.10.3.
- Checked on CPU only. No chunk under 4 s has been generated on a GPU.

## Unreleased — Per-chunk lengths: Chunk Timings (Experimental)

- Add **H3 Continuum Chunk Timings (Experimental)**: one text field that
  gives selected chunks their own length, as a list in chunk order
  (`5, 8, 6.5`) or one line per change (`2: 8`, `4-6: 10`). Connect it to the
  new optional `Chunk Timings` input of the V3.9 Sampler, appended after
  `LoRA Plan`. Chunks not listed keep `Seconds per Chunk`; each value is
  4–30 s.
- Each chunk aims at its cumulative target, so a chunk lands within one H3
  frame-grid step of its length and the next chunk absorbs the difference,
  as with uniform chunks. Finalize trims or pads to the exact total. The
  Status lists every chunk's length and the total.
- Timeline prompt sections follow the new chunk boundaries, and Driving
  Audio covers the new total. With First and Last Image, the last two chunks
  are only merged when both are 5 s. The legacy Timeline Video (VIDEO) input
  is refused with an override; Timeline Video Frames with Follow Timeline
  works.
- With saved progress, changing chunk N's length keeps chunks 1 … N−1.
  `Seconds per Chunk` stays in the common contract, so changing it still
  starts from chunk 1.
- Without an override (input disconnected, empty, or only repeating
  `Seconds per Chunk`) the Sampling Contract, Session and assembly plan are
  byte-identical to before. Sampling Contract v6, Graph Contract v4, Run
  Storage and State/Session formats, existing node IDs and socket/widget
  order and the shipped workflow files are unchanged. Public registration is
  now fourteen nodes. Package version remains 3.10.3.
- Checked on CPU and in the JavaScript suites only. Not run against ComfyUI
  Core, in a browser or on a GPU. See docs/CHUNK_TIMINGS_CONTRACT_V1.md.

## Unreleased — Reference Images: 24 slots and Tagged chunks

- `H3 Continuum Reference Images V3.9` has 24 fixed image slots (previously
  nine). Slots 10–24 and their saved assignments are appended after the
  existing inputs; `@R10`–`@R24` are their prompt tags.
- New `Reference Use = Tagged chunks`: each image is sent only to the chunks
  whose prompt contains its `@R` tag. An untagged image is not encoded or
  presented. `All chunks` remains the default.
- One chunk can use at most nine Reference Images, as before. A chunk that
  would receive more stops the Queue before any Reference Image is encoded
  or anything is sampled, and names the chunk; nothing is dropped
  automatically. More than nine connected
  images therefore need `Per chunk` or `Tagged chunks`.
- With First + Last Image merging the final two chunks, `Tagged chunks` gives
  the merged group the images tagged in either chunk. `Per chunk` keeps its
  existing same-assignment rule.
- The Reference Plan lists connected images that no chunk uses when an
  extended slot is connected.
- Runs that connect only slots 1–9 keep their Reference contracts, Status and
  Reference Plan text. A run that uses slots 10–24 records those slot IDs in
  its Reference contract; older package versions cannot read such a run.
- Text such as `@R10` in an existing prompt was not a tag before. It is still
  passed through unchanged when Image 10 is not connected, and now adds a
  Reference Plan warning.
- Sampling Contract v6, Graph Contract v4, Run Storage and State/Session
  formats, node IDs, existing socket/widget order and the shipped workflow
  files are unchanged. Package version remains 3.10.3. Checked on CPU and
  with the JavaScript suites only; browser save/reload and GPU generation
  with extended slots or `Tagged chunks` have not been run.

## Unreleased — Core sampling allocations released between chunks

- Every sampling path of the package (the Continuum Samplers and Second
  Pass) now returns ComfyUI Core's sampling allocations after each physical
  sample instead of holding them until the node finishes. This targets an
  out-of-memory stop in which a later chunk is refused one large request
  while the device still reports free memory (reported on a 32 GB card:
  7.07 GiB requested with 14.09 GiB free).
- The package calls Core's own node-boundary cleanup
  (`comfy.model_prefetch.cleanup_prefetch_queues`), and only when Core's
  allocator is enabled. A Core without that cleanup is unaffected. Core's
  console line `Comfy model compiler graph breaks: N, rogues: M` now appears
  once per chunk instead of once per node.
- Set the environment variable `H3_CONTINUUM_KEEP_CORE_ALLOCATIONS=1` before
  starting ComfyUI to keep the previous behavior.
- No sampling input, seed or tensor is read or changed. Sampling Contract
  v6, Graph Contract v4, Run Storage and State/Session formats, node IDs,
  socket/widget order and the shipped workflow files are unchanged. Package
  version remains 3.10.3.
- Checked on CPU only, with Core replaced by recording stand-ins. Not run
  against ComfyUI Core or on a GPU: the reported stop has not been
  reproduced, and whether this removes it has not been measured.

## Unreleased — Per-chunk LoRA Plan (Experimental)

- Add **H3 Continuum LoRA Plan (Experimental)**: one model-only LoRA, a
  strength and a chunk selection (`all`, `off`, `1,3-5`). Chain nodes to add
  more LoRAs. Connect it to the new optional `LoRA Plan` input of the V3.9
  Sampler. LoRAs for every chunk stay on the MODEL input as before.
- With saved progress, changing the plan keeps every chunk before the first
  chunk whose LoRAs changed. Attaching a plan to an existing V3.9 run keeps
  the chunks before its first LoRA. A LoRA is identified by file content.
- With First and Last Image both connected, the last two chunks must use the
  same LoRAs. A missing LoRA file stops the Sampler before sampling.
- Without a connected plan the Sampling Contract is byte-identical to
  before. Sampling Contract v6, Graph Contract v4, Run Storage and
  State/Session formats, existing node IDs and socket/widget order and the
  shipped workflow files are unchanged. Public registration is now thirteen
  nodes. Package version remains 3.10.3.
- Limits: model strength only; one sampler/sigma schedule for all chunks;
  Second Pass does not read the plan; V3.9 Sampler only.
- Checked on CPU only. Not run against ComfyUI Core, in a browser or on a
  GPU. See docs/LORA_PLAN_CONTRACT_V1.md.

## Unreleased — Chunks limit raised to 64

- The V3.8 and V3.9 Samplers accept `Chunks` from 1 to 64 (previously 16).
  `Regenerate From`, Take selection, prompt formats and per-chunk Reference
  Images follow the same limit. To extend a saved run, raise `Chunks` and
  Queue again; compatible earlier chunks are reused as before.
- `Regenerate From` above Chunk 16 re-executes the Sampler instead of
  returning a cached result.
- Runs above 16 chunks add one Status line with the estimated size of the
  decoded frames. Runs of 16 chunks or fewer keep their existing Status text.
- Sampling Contract v6, Graph Contract v4, Run Storage and State/Session
  formats, node IDs, socket/widget order and the shipped workflow files are
  unchanged. Unregistered legacy V2/V3/Easy nodes keep their 16-chunk limit.
- Package version remains 3.10.3. Checked on CPU and with the JavaScript
  suites only; browser save/reload and GPU generation above 16 chunks have
  not been run.

## 3.10.3 — Review and reference input fixes

- Review honors a seed wired from an external INT. Local seed controls still apply to an unwired seed, and the backend checks the effective seed before reusing a Take.
- Per-chunk Reference Images preserves inactive assignments. Connecting an image activates validation, including duplicate chunk checks.

- The V3.9 Reference Plan Inspector displays a result only when it can match
  the submitted prompt, Sampler and settings. An earlier Queue finishing after
  a reference edit can no longer restore an obsolete verified plan.
- Project / Take Manager keeps the selected Project, trial and savepoint when
  an operation such as adding the same Run twice is refused. A Project
  revision conflict still requires a refresh.
- Per-chunk Reference Images identifies the repeated chunk in a saved range.
  Use **Reset to Off** on the affected image to clear its assignment and
  select chunks again. Opening the workflow preserves the original text.
- State and V2 Session loading accepts valid embedded safetensors metadata
  when the accompanying JSON mirror contains an array, null or another
  non-object value. The loader logs the unusable mirror.

### KJ Preview Override compatibility

Recognize the audited KJ Preview Override implementation that reads
`model_sampling.audio_scale` through the model patcher. Keep the two previous
profiles and their sampling identities. Unknown source or runtime code and
unsupported preview VAEs remain ineligible for Take reuse. Use a new Run to
check the added profile. Saved read-only Takes keep their existing status.

### Run exclusion and metadata recovery

Protect stale Run lock recovery with a per-Run nonblocking OS guard held until
release. Preserve legacy owner checks; leave the guard file in place.
Windows PID checks distinguish exited processes from retained monitor handles;
unreadable process status remains protected. Concurrent
old/new runtimes writing the same Run and network filesystem locking are outside
the verified scope. Reconnect now ignores explicitly empty accepted Queue targets.
State loading uses the legacy JSON sidecar only when embedded metadata is absent,
and rejects corrupt embedded metadata. Saved formats, Take reuse contracts and
workflow files remain unchanged. Targeted CPU/JavaScript and local browser checks
passed when these changes first landed on main.

### Second Pass documentation

Add current V3.9 English/Japanese wiring diagrams, socket tables, low-denoise
schedule guidance and latent/pixel upscaler boundaries. Correct stale V3.8-only
partial-Review restrictions in the user guide. Product code, package version,
saved Takes and official workflow files are unchanged. No new GPU acceptance.

## 3.10.2 — hotfix: Review history and regeneration boundaries

- Keep published Take manifests immutable during continuation; stage work in
  separate storage revisions using existing schema and raw references. Publish
  finalized status and provenance together, preserving earlier Takes/savepoints
  after interruption or project-index failure. Sampling identity is unchanged.
- Reject unreachable manual targets before sampling in capped Review Continue;
  retain valid next groups, terminal pairs and uncapped generation modes.
- Preserve regeneration requests for linked Run Storage inputs; only a direct
  literal Off resets the request. Core still resolves and validates links.
- Generate Manager UUIDs with cryptographic getRandomValues when randomUUID is
  unavailable, with English/Japanese errors if no secure random source exists.
- Store accepted Second Pass video outputs on CPU, preserving normal CPU tensor
  identity, First Pass audio and unselected groups. No Core device override.

CPU/JavaScript: 2,248 passed / 2 skipped / zero failures, with zero CUDA
initialization attempts. Offline registration/layout passed. This includes
preserved safe v6 reuse, unknown-code refusal, legacy history, abrupt-exit and
savepoint integrity checks. No live deployment, browser acceptance or GPU
generation is claimed. GitHub-only hotfix; Registry resubmission remains held.
See docs/RELEASE_NOTES_V3102.md.

## 3.10.1 — Project Manager refusal messages

Identify actual revision conflicts with `project_revision_conflict`; other
HTTP 409 refusals retain the server's specific reason. Refusal checks, retry
behavior, sampling contracts and saved schemas are unchanged.
CPU/JavaScript: 2,214 passed / 2 skipped / zero failures or expected failures,
zero CUDA initialization attempts. Manager subset: 66 pytest cases; 38 panel
JavaScript cases are included through wrappers, not added to the total.
Live Chrome/backend checks in English and Japanese distinguished actual revision
conflicts from duplicate Run attachment. The same repaired modules were deployed
for those checks before the version bump. All 184 protected data/settings files
and 21 official workflows retained their hashes. No new GPU generation.
Prepare package 3.10.1 for GitHub-only publication. The automatic release job has
no Registry build/upload. The separate manual 3.10.0 Registry workflow remains
unchanged and is not dispatched; resubmission is held pending manual review.
See docs/RELEASE_NOTES_V3101.md.

## 3.10.0 — optional Project / Take Manager V1.2

- Add a default-OFF right-side panel for named Projects, independent trials and
  immutable named savepoints, with ComfyUI English/Japanese locale support.
- Store management metadata separately in the user's profile using short
  per-Project locks, atomic JSON updates, revision conflicts and operation IDs.
- Verify saved ancestry and raw hashes, then prepare the existing Review action;
  never automatically Queue, restore workflow settings or promote read-only Takes.
- Keep sampling, Run Storage, contracts, node IDs and shipped workflows unchanged.
- Reopen a panel whose DOM was detached by the host, cancelling obsolete requests
  before replacing it. Include the repair in the final full regression gate.
- Final CPU/JavaScript: 2,210 passed / 2 skipped / zero failures; no CUDA
  initialization attempts. Chrome save/reload and four dedicated GPU Queues
  passed, preserving the original Chunk 1 and earlier Takes. All four AV files
  decoded with matching stream durations. This is targeted functional acceptance.
  See [validation conditions and limits](docs/RELEASE_NOTES_V3100.md).
  Manager V1.2 ships in package 3.10.0 and defaults OFF.

### Portable CPU regression tests

Pin memory probe values only in small assembly/buffer correctness tests. Explicit
low-memory and unavailable-counter tests still exercise the production guard.
Replace the test-time Git/HEAD lookup with a SHA-256-checked model-signature
fixture extracted from the actual v3.9.1 source, with commit/blob provenance.
ZIP-based test runs no longer need Git metadata. Product RAM safety, generation,
Take identity/storage and official workflows are unchanged.

Validation: the original snapshot reproduced 44 RAM-reserve failures and one
Git-metadata failure under a simulated 1 GiB memory probe without .git. The same
203 cases passed after this test-only repair. Full CPU/JavaScript regression in
an identical ZIP-extracted source copy: 2,148 passed / 2 skipped / zero failures;
CUDA initialization attempts: zero. Targeted results overlap the full total.



## 3.9.12 — Reference Plan Inspector refresh (2026-10-22)

Fix stale verified Reference Plan text after the Sampler UI is reconfigured,
including workflow save/reload. Changing Reference assignments now invalidates
the old Inspector display; the next backend result supplies the verified plan.
Refresh callbacks do not accumulate, and Inspector text is not saved as workflow data.

CPU/JavaScript: **2,148 passed / 2 skipped / 0 failures or expected failures**.
Chrome save/reload checks passed. After actual GPU sampling, unchecking the
Reference assignment changed the visible Inspector heading from **runtime verified**
to **Configured only — Queue has not verified...**, without another Queue.
The 140 protected existing files and all three files of the new Run remained
hash-identical. This is targeted UI acceptance, not video-quality acceptance.

Update through Manager or replace the existing custom-node package, then
**restart ComfyUI and hard-refresh the browser (Ctrl+F5)**. Existing Takes and
workflows can be kept; no rewiring, deletion or new Run is required for this UI fix.
[Validation conditions and limits](docs/RELEASE_NOTES_V3912.md).

## 3.9.11 — Spectrum loaded-code audit stability (2026-10-20)

- Avoid rejecting an unchanged audited Spectrum implementation when repeated
  imports produce different marshal encodings of equivalent code objects.
  Keep the legacy audit first; only code-digest differences can use the fixed,
  Python-specific supplemental audit of complete loaded descriptors.
- Preserve the original provider metadata and persisted Sampling v6 identity.
  Existing safe Takes remain compatible; old unsafe/v5 history remains read-only.
  Unknown source, changed code/defaults/closures and extra runtime state remain
  non-reusable. Public inputs, workflows and generation/storage code are unchanged.
- CPU/JS: 2,139 passed / 2 skipped / 2 known Inspector expected failures, zero unexpected failures. Targeted Spectrum + Kitchen browser/GPU continuation passed: enabled Review buttons, Chunk 1 preserved, Chunk 2 generated, one reused / one new; both AV outputs fully decoded. See docs/RELEASE_NOTES_V3911.md for scope and a separate third-party MP4 menu-thumbnail workaround.

## 3.9.10 — Spectrum reuse and Reference assignment display (2026-10-20)

- Normalize CRLF source line endings in both Spectrum file and module-closure audits. Keep the pinned source identities and existing Python 3.13 profile bytes unchanged.
- Add separate audited Python 3.12 profiles for the supported local and upstream 0.2.29 implementations. Keep unknown source/runtime state non-reusable, preserve old unsafe/v5 Takes, and require a new Run for newly supported configurations. Sampling v6, Graph v4, public nodes and workflow bytes are unchanged. No new GPU acceptance is claimed for this repair.

### Reference assignment table (included in 3.9.10)

- Treat externally connected Chunks as unresolved in the V3.9 Reference Images
  helper. Display assignment range 1–16 with the reason and explicit All/Off
  range labels; retain direct-count tables and saved future assignments.
- Keep existing selectors, backend routing, Sampling/Run Storage contracts,
  public inputs and official workflows unchanged. Loading or refreshing does
  not automatically expand old selections.

## 3.9.9 — upstream KJ Preview Override / Review continuation (2026-10-20)

Fix new-Run v6 read-only with the separately audited upstream KJ profile, and
show saved reasons when reuse is unavailable. Keep the original local profile,
Sampling v6 guards, old Takes and official workflow bytes.

CPU: **2,075 passed / 2 skipped / 2 known expected failures**, plus overlapping
90-case JS coverage. Upstream KJ GPU and normal-ComfyUI browser Continue both
passed: **Chunk 1 preserved, Chunk 2 generated, one reused / one new**; all four
AV outputs fully decoded. Browser checks used the existing local KJ profile.
These are targeted repair checks, not general quality or all-provider acceptance.

Restart ComfyUI and hard-refresh after updating. On Preview Override, disconnect
optional VAE/Audio VAE and set Tiny VAE `none`; retain generation VAEs. Correct
unsupported settings before starting a new Run. Old unsafe/v5 Takes remain
readable and are not automatically made reusable. No workflow rewiring or Take
deletion is required. [Full release notes](docs/RELEASE_NOTES_V399.md).

## Unreleased — V3.9 Turbo Sample (2026-10-16)

- Add a separate user-supplied Auto / 2 x 8s Turbo dance and Thai rap sample, gallery copy, ZIP and setup notes. Preserve standard workflows, saved Takes and product code. This source-only sample has no new GPU acceptance and does not replace v3.9.8 release assets.


## 3.9.8 — Issue #31 Preview Override Phase A (2026-10-16)

- Post-release documentation: after installing and restarting published tag `58fbd855`, both PyTorch/KJ and Kitchen + audited local Spectrum/KJ passed new-Run, separate-Queue Chunk 1 to 2 continuation with retained previews, unchanged prefix/contracts and four fully decoded AV outputs. Record the limited audited profile and unverified browser/quality/performance scope. Keep the original tag/assets and existing Takes/workflows.

- Add a finite KJ Model Preview Override signature for the explicitly audited source profile. Preserve fixed preview settings, loaded implementation identity and cross-key/list wrapper execution order; omit only the reviewed builtin `frames` list.
- Limit reuse support to VAE/Audio VAE disconnected, KJ Tiny VAE `none`, and Core NoPreviews/Auto/Latent2RGB. Unknown source, altered helpers, additional state and approximate-VAE preview remain non-reusable. Generation itself retains the existing fallback.
- Keep unaffected MODEL signatures, Sampling v6 guards, old unsafe/v5 history and official Workflow bytes unchanged. Full real-Core CPU gate: 1,995 passed / 3 skipped / 2 existing Inspector expected failures / zero unexpected failures and CUDA initialization attempts; the 48 dedicated KJ tests passed without skips. Normal ComfyUI GPU acceptance passed four Core-API Queues: PyTorch and Comfy Kitchen INT8 + the audited local Spectrum implementation, each with separate-Queue Chunk 1 to 2 continuation and held preview images. Both second Queues reused one chunk and generated one; original Chunk 1 bytes and contracts were unchanged. All four video/audio outputs fully decoded. See docs/KJ_PREVIEW_OVERRIDE_V398.md for exact support and limits.

## 3.9.7 — external-input regeneration cache (2026-10-15)

- Fix automatic Full Run variations when Chunks or Variation Nonce come from external nodes. Unresolved linked inputs no longer let Core skip an explicitly requested regeneration. Earlier accepted chunks, existing Takes, public inputs and official workflows are preserved. Update the custom nodes, restart ComfyUI and refresh the browser; no workflow changes or history deletion are required.
- CPU: 1,948 passed / 2 skipped / 2 known Inspector expected failures; zero unexpected failures and zero CUDA initialization attempts. Targeted Core-API GPU queues verified external Chunks=2 / Nonce=0, repeated identical automatic variations 1 then 2, and 1 reused / 1 generated chunk per variation. Browser save/reload and Run-button submissions were checked separately. GPU scope: PyTorch attention, Spectrum OFF, 512x512, 8-step Turbo, two 5-second chunks. This is a targeted cache repair, not general image-quality or all-accelerator acceptance.

## 3.9.6 — regeneration intent and automatic variation cache (2026-10-15)

- Preserve explicit Regenerate From and Variation Nonce across V3.8/V3.9 workflow restoration and Queue submission. Persist only the selected intent as workflow metadata; keep the legacy unowned Chunk 1 / nonce 0 cleanup and one-shot restart behavior.
- Execute Full Run explicit regeneration with automatic nonce 0 through Run Storage on every Queue. Ordinary Full Run and fixed positive nonces retain Core caching. Sampling v6 safety, accepted Takes, public inputs and official workflow files are unchanged.
- Full CPU gate: 1,908 passed / 2 skipped / 2 known Inspector expected failures; zero unexpected failures and CUDA initialization attempts. Normal ComfyUI browser save/reload retained Chunk 2 / nonce 5 and Chunk 1 / nonce 0 after history loading. Five new-Run GPU queues passed continuation, Chunk 2 regeneration and two identical Full Run / nonce 0 submissions; earlier Chunk 1 bytes were preserved. GPU scope: PyTorch, Spectrum OFF, 512x512, 8-step Turbo; all five media outputs fully decoded. See docs/REGENERATE_INTENT_V396.md.

## 3.9.5 — Issue #31 Attention and Spectrum reuse signatures (2026-10-15)

- Observe the loaded Core PyTorch and Comfy Kitchen INT8 attention overrides with a finite local descriptor, including the verified wrapper self-reference, implementations, defaults, closure, both container dispatch paths, numerical helpers and provider state.
- Keep Sampling v6, runtime signature v1 and Graph v4 unchanged. Overrides outside this adapter retain their existing observation policy; unrelated incomplete MODEL/CFG observations still disable reuse.
- Add a dedicated Spectrum binding identity for explicit audited provider implementations, including upstream Spectrum 0.2.29. Include every effective immutable config value and verified loaded functions/wrappers; exclude reviewed execution-local history and counters. Unknown provider sources, extra runtime state or altered callables remain non-reusable.
- Preserve original unsafe Takes and v5 history. Only new correctly identified runs can gain reusable prefixes. Public nodes, workflow bytes and storage schemas are unchanged. See the versioned validation record for CPU/GPU coverage and remaining limits.

## 3.9.4 — Registry packaging repair (2026-10-14)

Include the declared Review restoration guide and exclude repository-only prompt-authoring files from the Registry ZIP. The publishing workflow now builds the actual package and checks its exact file set, CRC and every Registry Manifest hash before uploading. Runtime behavior, twelve public node IDs, workflows and saved Runs/Takes are unchanged. GitHub Releases 3.9.3 and 3.9.2 remain available.

## 3.9.3 — temporary storage settings (2026-10-13)

- Add a server-owned scratch folder setting for both Finalize and Decode Cache, with storage candidates, logical file sizes, free space and conservative unused-file cleanup.
- Apply changes to new files while keeping existing outputs and aliases valid. Preserve blank/default paths and explicit internal overrides; never fall back silently to the original disk when a selected drive is unavailable.
- Protect unknown owners, live processes and mapped outputs during cleanup, including outputs whose helper has already been removed. Track new cache directories for dead-process recovery.
- Add manual RAM and Disk-backed capacity checks and account for discoverable Linux cgroup memory limits. Keep Auto's 4 GiB threshold and reserve, existing node controls, frame dtype and generation/storage identities.
- Keep V3.9 and V3.8X2 workflows and public node schemas unchanged. No new GPU generation is claimed for this storage update; see PACKAGE_VALIDATION.txt for CPU/browser/platform coverage.
- Follow-up: report missing/empty/invalid storage responses with HTTP status and recovery guidance. Keep storage candidates visible at a usable width and mutations disabled until status is available. Preserve Core address/profile handling and never replay a mutating request.

## 3.9.2 — Issue #30 frontend hotfix (2026-10-13)

- Skip upstream Review settings snapshots when no comparison baseline exists. Keep drawing-time edit detection and synchronous Queue/Take checks for reviewed settings.
- Notify connected Samplers once per Reference selection through the native callback, and skip `setSize()` when node dimensions are unchanged. Native assignment values still update synchronously; saved workflow and generation contracts are unchanged.
- Track the separate Reference Plan Inspector refresh failure after repeated Sampler configuration as an expected regression failure. No delayed update timer or new animation-frame scheduling is introduced.
- Bump package metadata to 3.9.2 while keeping V3.9 node IDs and existing generation/storage contracts. Native values and Review safety guards remain synchronous. Mobile freeze resolution is unconfirmed; Reference table rebuilding and snapshots with a Review baseline remain.

## 3.9.1 — stability fixes (2026-10-04)

- Preserve audio-only and mixed Second Pass keyframes while spatially adapting only video.
- Use Sampling Contract v6 / Graph Contract v4 for safe Take reuse, including sampler closures and MODEL CFG/wrappers. Keep v5 history readable without adopting its prefixes into v6 generation or rewriting old manifests.
- Slice Review Driving Audio once from physical-group natural time; use Core resampling and document explicit Reference Encode Cache invalidation for direct VAE weight mutation.
- Match V3.9 partial Review conditioning and Reference routes to actual output-group identities before Second Pass. Preserve complete-run behavior, original audio LATENT objects and saved Takes.
- The repaired runtime passed 1696 CPU cases (1 skipped) and three targeted 512×512 Review Second Pass GPU cases. Browser acceptance remains pending. Optional latent-upscale doubled outlines are tracked separately in Issue #27 and are not a required gate for this stabilization.
- Bump package metadata to 3.9.1 while preserving V3.9 public node IDs, widget order and official workflows. Restart ComfyUI and refresh the browser after updating. Keep historical V3.8 releases untouched; this patch adds no LoRA Plan. Versioned source downloads are provided through GitHub Releases; Registry publication is separate.

## 3.9.0 — V3.9 source on main (2026-09-29)

- Publish the separate V3.9 Sampler and nine-slot Reference Images V3.9 helper with fixed `@R1`–`@R9` identities and All / Per chunk assignments. V3.8X2 keeps its existing Sampler and Reference connections; saved Runs/Takes are not automatically migrated.
- Ship the user-selected V3.9 workflow JSON unchanged, a V3.9-only workflow ZIP, and a combined V3.8X2/V3.9 workflow ZIP. The ComfyUI Templates gallery exposes both separate workflows.
- Promote package metadata and startup version to `3.9.0`. Keep historical Releases/tags untouched. This main-source commit is not a new GitHub Release or Registry publication; browser save/reload and the unchanged default template's GPU acceptance remain separate gates.

## V3.9 development history — Reference Images in-node UI (2026-09-27)

- Add a separate nine-slot Reference Images V3.9 helper with fixed `@R1`–`@R9` IDs, in-node All chunks / Per chunk table, and one typed connection to the V3.9 Sampler. Both choices use the existing group-effective routing engine; disconnected or unassigned slots do not renumber later images.
- Supply a separate V3.9 workflow JSON/ZIP and user guide. V3.8 Sampler and V38X2 workflow JSON/ZIP remain unchanged. Older V3.9 prototype graphs require manual rewiring and saved Runs/Takes do not migrate automatically.
- Local CPU `1530 passed / 1 skipped / 0 failed`, frontend Reference Images and Review Queue contracts, and standalone runtime verification passed. Live-browser and GPU acceptance of this new helper/UI remain pending. No commit, push, Release or Registry publication.
- Rebase the separate V3.9 JSON/ZIP on the supplied V38X2+Decode Cache Helper workflow, preserving its appended Repeat Reference video setting, media loader values, Image bypass and Decode Cache Helper. Route Reference Images 1–9 through the new helper; keep all other graph nodes and settings unchanged. Restart ComfyUI fully after updating to load the new node schema.

## Prior local prototype — V3.9 Reference Routing RR-R6B (2026-09-25)

- Add a separate V3.9 Sampler ID with default All (unchanged V3.8 Reference path) and opt-in Custom R1–R9 per-chunk selectors. Keep the V3.8 schema/widget order and official V3.8X2 workflow files unchanged.
- Carry the frozen RR-R5 group contract to a read-only, post-Queue Plan Inspector. Pending groups remain configured/unverified; accepted groups display backend-verified generated/reused status, effective Picture mapping, SHA and warnings.
- Capture matching group-local routed conditioning in same-Queue Refine Context; Second Pass distinguishes verified Reference inheritance from prompt-only fallback. No cross-session reconstruction is claimed.
- Local full CPU: `1524 passed / 1 skipped / 0 failed`. RR-R6 GPU/API integration passed 11 Queues, including Review Q1–Q3, Second Pass, and the Sage/Sol/Spectrum wrapper matrix. The subsequent real-browser B0–B5 Review, completion, and save/reload gate passed using a corrected Ref2V 8-step LoRA / eight-step workflow; this is not a six-step rerun. Subjective identity and long-form image quality remain ungraded.
- V3.8X2 workflow JSON/ZIP and the V3.8 Sampler remain available. V3.9 `All` uses the V3.8 shared-reference path; changing to V3.9 `Custom` is a manual workflow change and does not automatically migrate an accepted Run or Take.
- The planned separate V3.8X2 tag/Release and `release/3.8x2` maintenance branch have not been created. V3.9 workflow, commit, push, Release, and Registry publication remain pending.

## Experimental on main — Unified Timeline Video (2026-09-22)

- Opt-in Follow Timeline / legacy-compatible Repeat Reference on the existing IMAGE input.
- Per-physical-group reference selection; source-end fallback; distinct interval VAE keys and local prompt caches.
- Local acceptance passed: full CPU `1424 passed / 1 skipped / 0 failed`, browser save/reload, and Follow/Repeat `2 × 5 s` GPU runs at 704×416/24fps with synchronized 10-second audio/video, mode separation, and no OOM/NaN/crash. This remains Experimental and is not a frame-perfect motion-copying or long-video RAM-optimization claim.

## Unreleased — Loader persistence repair (2026-09-21)

- Repair Issue #23 by delegating inherited native mode accessors; preserve Enable Image and remove draw/save-time widget collection replacement.
- Switch the two paired official V3.8X2 workflows to Core Load Audio and Core Load Video plus an Enable-free H3 Continuum Video Adapter using the existing FPS converter.
- Keep old Audio/Video IDs as deprecated compatibility nodes. Preserve other workflow nodes, settings and output contracts; regenerate matching ZIPs and integrity hashes.
- Add store-backed loader and converter regressions. Windows/browser acceptance remains a separate pending check; no Release/tag/Registry publication.


## 3.8.3 — V3.8X2 release preparation (2026-09-19)

- Vendor the previously standalone Decode Cache Helper implementation into Continuum as a separate `H3DecodeCacheHelper` public node. Preserve its node ID, inputs, outputs, list behavior, native Core Decode delegation, and process-local cache behavior.
- Add `H3 Continuum Reference Images` for optional Reference Images 4–9 while retaining the Sampler's direct Reference Images 1–3 and existing 0–3 image workflows.
- Keep Sampler, Finalize, Assembly Plan, Core Decode and existing V3.8X widget/socket contracts unchanged.
- Add the accepted workflow under two official distribution names: `MiniMax_H3_Continuum_V38X2` and `MiniMax_H3_Continuum_V38X2+Decode_Cache_Helper`. The files contain the same graph and are not separate workflow variants.
- Document the nine-reference GPU/RAM gate and recommend pre-scaling large reference sources to about 0.30 MP when using all nine on a 16 GB GPU.
- Clarify that Decode Cache Helper speeds only repeated Decode of unchanged latents. It does not speed Sampling, a first MISS may be slower, and the measured 20%+ reductions are configuration-specific rather than a general guarantee.

## 3.8.1 — V3.8X release candidate (2026-09-15)

- Promote the accepted R0–R6 Runtime Redesign and final local GPU Functional Gate to the V3.8X (`3.8.1`) release candidate.
- Rename the current supplied Spectrum workflow to `MiniMax_H3_Continuum_V38x.json` and its matching ZIP. The JSON and ZIP remain byte-for-byte paired; the graph is unchanged.
- Preserve old V3.8.0 installation through the existing `v3.8.0` Git tag. Do not mix its workflow with V3.8X; use the matching tag/package for an older saved workflow.
- No new public node, socket, widget-order, Sampling, Review, or Run Storage contract is introduced by this release label.
- Compatibility note: validated V3.8X with external ComfyUI-Spectrum-MiniMax-H3 v0.2.27 in a Sage + Spectrum 3 x 5-second run. It completed without the previous `aimdo memory compile error`; decoded video/audio integrity and chunk-boundary checks passed. This relies on Spectrum's own v0.2.25+ AimDo malloc-graph fix; Continuum does not vendor or modify Spectrum.

## Unreleased — V3.8.x release hygiene (2026-09-14)

- Updated the canonical V3.8 workflow to remove both `easy cleanGpuUsed` nodes. First Image now connects directly to the Sampler, and Core Create Video connects directly to Core Save Video; ComfyUI-Easy-Use is no longer a workflow dependency.
- Fixed the shipped legacy `v3.reference_video` module to import the shared temporal helper from the package root.
- Hardened the Windows installer: validate and copy only the Registry Manifest payload, and move previous installations to a backup directory outside `custom_nodes`.
- No Sampling, Review, or Run Storage behavior is changed by these release-hygiene repairs.

## 3.8.0 — Review UI hotfix on main (2026-09-08)

- Withdraw stale Continue/Retry/Finish actions after local or connected generation inputs change. A stale queued Retry falls back to normal backend compatibility/reuse checks instead of targeting an incompatible saved review.
- Add the frontend-only `Start again from Chunk 1` action: use existing non-destructive branch controls, preserve saved Takes, and consume the restart selection once after Queue.
- Preserve explicit Regenerate From boundaries instead of resetting them when a Review action is clicked. Preserve normal continuation, completed review, history and serialized widget order.
- No sampling, audio, continuation transport, workflow or public Python schema change. The separate 15-second Review static/noise report remains unresolved. This main-branch hotfix is not a new Registry publication or release asset.

## 3.8.0

### Added

- Established the seven-node V3.8 public surface: Sampler V3.8, Finalize, Load Image, Load Audio, Load Video, Second Pass, and the modular Reference Audios helper. Unreleased Easy facade prototypes remain in source but are not registered.
- Added `H3 Continuum Sampler V3.8` with shared `Draft` 0.30 MP, `Balanced` 0.60 MP, `Native 768`, and `Custom MP` resolution presets.
- Added `Review Each Chunk`, `Continue / Next`, `Regenerate Current`, and `Finish Remaining` controls backed by Run Storage review branches and canonical-head recovery.
- Publish one user-supplied V3.8 Spectrum workflow as matching JSON and ZIP. It requires Spectrum, rgthree, and KJNodes; the same graph can be switched to a task-matched LightX2V Turbo LoRA.
- Added Continuum Image, Audio, and Video loaders with explicit native bypass behavior for optional workflow inputs.
- Added `H3 Continuum Reference Audios`, which bundles up to three ordered Core-native standalone audio references behind one appended V3.8 Sampler socket while preserving the legacy single-reference path.
- Replaced the Main `Landscape / Portrait / Square` choice with a two-path `Size Source`: preserve the connected First Image aspect at the selected preset, or enter an exact aligned Manual Width and Height.

### Improved

- Integrated Driving Audio with Review, Smart Regenerate, Finish Remaining, and restart persistence.
- Preserved FL2VA Long Terminal Merge as one atomic physical review unit, including Smart Regenerate of the complete terminal pair.
- Reused one resolution resolver across Easy and normal V3.8 samplers while leaving the V3.7 schema and Production path unchanged.
- Extended Run Storage with Review lifecycle metadata, prefix reuse, nonce branches, and latest canonical-head restoration without changing the sampling identity contract.
- Added a frontend-only `Basic / Production` node property for Sampler V3.8. It changes presentation only and preserves the Python schema, widget order and values, backend inputs, Sampling identity, and Run Storage identity.
- Added Registry packaging rules that exclude tests, tools, diagnostics, Labs assets, and historical workflows while retaining all runtime-imported implementation modules.
- Kept the old V3.8 Aspect input as a hidden compatibility field. Saved Auto workflows migrate to First Image, while saved Landscape, Portrait, and Square workflows migrate to the same resolved Manual canvas.

### Notes

- Second Pass / `refine_context` is not supported on a partial Review sequence. Complete Review before running Second Pass.
- The 16GB GPU Gate passed with small headroom: Strict Minimal peaked at `14.96 GiB`, and complex accepted gates reached about `15.5-15.6 GiB`. Results vary by environment and are not a universal 16GB guarantee.
- Still Image Guide remains Experimental. V3.7 and earlier Node IDs are not exported by V3.8; workflows using them can appear with unknown nodes and should be opened with the matching historical Release/tag.

## 3.7.0

- Added `H3 Continuum Sampler V3.7` with one optional Still Image Guide input while preserving the V3.6 required-input schema, Production defaults, and saved-workflow compatibility.
- Generalized the Second Pass Conditioning Adapter so First/Last images, continuation context, and an owned Still Image Guide can be rebuilt at target latent geometry. Physical-group and Long Terminal Merge ownership remain intact.
- Added the internal schema-v1 `RefineSchedule` contract with `External`, `Full`, `Tail`, and `Partial` modes. Existing SIGMAS input remains compatible, and Tail/Partial use exact ranges from the source schedule.
- GPU-validated the internal Tail 6 suffix at 704×704 against the prior external Tail 6 path, with decoded Video SSIM `0.982936` and bit-exact decoded Audio PCM.
- Completed a 1152×1152 Conditioning correctness gate in which the original Still Image Guide source was reencoded at target geometry without changing the first-pass Audio contract.
- Added explicit source-role ownership so a Still Guide sharing the same frame as First/Last is not replaced by the endpoint image, and restricted Still Image Guide input to exactly one IMAGE.
- Added V3.7 compact-frontend parity for project identity, hidden internal widgets, Run Storage controls, queue normalization, diagnostics, and permanent Reference Audio sockets.
- Kept Still Image Guide **Experimental / Production HOLD**. Core hard-anchor semantics can cause an abrupt trajectory change at the Guide frame and redirect later motion; it is not a smooth transition control.
- Preserved V3.6/V3.5/V3.4 node IDs, public Second Pass schemas, Core PackedLayout/RoPE construction, Run Storage compatibility, and Production generation defaults.

## 3.6.1

- Canonicalized an absent Last Frame hash as `""` and added a narrowly scoped compatibility path for V3.6.1 caches whose old final chunk stored `"none"`. Extending a normal no-Last-Frame run from two to three chunks now reuses both stored chunks, while a real Last Frame and Long Terminal Merge still invalidate/regenerate their required sampling units.
- When Run Storage is turned Off, the compact frontend now resets hidden `Regenerate From` to `Auto` and `Variation Nonce` to `0`; the backend rejection remains as a non-UI safety check.
- Added non-blocking mixed Prompt syntax diagnostics. Timeline mode now ignores standalone `---` separator lines with `H3C-P105`, while preserving existing uncovered-chunk fallback and Fixed-prompt fail-open behavior.
- Prevented V3.6 Standard continuation from stopping when Audio Continuity is enabled with Fast 5, Strong 39, or Auto. These modes now resolve to the accepted Reference Context transport before Run Storage identity is created; Balanced 22 continues to use Masked AV.
- Kept Standard with Audio Continuity disabled on Masked Video, and kept Compatibility on Reference Context for every Continuity mode.
- Added explicit resolved-transport diagnostics without rewriting the user's Backend or Continuity selections.
- Preserved V3.5.3/V3.4 nodes, Sampling, Terminal Merge, Assembly, Seam, Run Storage schema, and saved-workflow compatibility.

## 3.6.0

- Added `H3 Continuum Sampler V3.6` with Standard Masked AV continuation. Prior finalized Video/Audio prefixes are preserved inside the next H3 target with Core noise masks instead of being appended as duplicate Reference rows.
- Retained `Compatibility` as an Advanced fallback to the V3.5 `Reference Context` transport. Internal transport identifiers are not exposed in the public UI, and all V3.4/V3.5 node IDs and saved workflows remain loadable.
- Scoped Run Storage identity and Sampling Contract execution semantics by nondefault continuation backend, preventing Reference and Masked chunks from being mixed while preserving legacy Reference revision identity.
- Preserved Long Terminal Merge as one physical sample during resume and `Regenerate From`; logical chunks `[2,3]` are never split or partially reused.
- Extended the shared V2/V3 `chunk_seconds` range to 4–30 seconds with a 5-second default and 0.1-second step. The 5–15 second range remains recommended and validated; longer high-resolution chunks can substantially increase VRAM and runtime.
- GPU-accepted T2VA, I2VA, Reference Image + Reference Audio, Balanced 22f/37T Joint AV, and 3×5-second FL2VA Long Terminal Merge Masked continuation. Protected Video/Audio prefixes finalize bit-exact, and the accepted PIG-3 audio output passed subjective listening.
- Measured the accepted FL2VA Terminal Group 2 path at 8.01% fewer packed rows and a 4.06% lower median Sampling time than Reference Context in the tested paired runs. These are environment-specific measurements, not universal speed guarantees.
- Preserved V3.5 Second Pass, Hi-Res Fix, Conditioning Bridge, disk-backed Assembly, Prompt/CLIP cache, Video Guide optimization, V3.4 compatibility, and existing Audio/Video Seam algorithms.

## 3.5.3

- Repaired the public Conditioning Bridge workflow's Width/Height input slots and added serialization-integrity checks for every published workflow.
- Removed stale orphan link IDs from the public V3.4, V3.4 Turbo, and V3.5 workflow files.
- Corrected Hybrid First/Last + Reference warning messages so public `<Picture N>` numbering remains absolute and matches the accepted runtime behavior.
- Losslessly re-encoded one unreferenced legacy PNG that strict image decoders could not read.
- Preserved all V3.5.2 generation, Sampling, Conditioning, Terminal Merge, Assembly, Seam, Run Storage, Prompt/CLIP cache, Video Guide optimization, and V3.4 compatibility contracts.

## 3.5.2

- Added a conservative V3.5-only Prompt/CLIP cross-run LRU cache for unchanged T2VA, I2VA, and FL2VA conditioning. Reference, scheduled, tokenizer-option, and hook-modified CLIP paths bypass the cache; V3.4 is unchanged.
- Verified cache HIT execution with `encode_calls=0` and bit-identical decoded video and audio PCM. The optimization removes repeated Prompt/CLIP work only; Sampling still runs normally.
- Reduced long Video Guide preprocessing memory by hashing and finite-checking the complete source in eight-frame CPU chunks while retaining only the prefix required by H3 conditioning.
- Preserved the exact Video Guide source SHA-256, Run Storage identity, `17k+5` frame alignment, final-frame padding, VAE input, Qwen input, Sampling seed, decoded video, and decoded audio.
- Measured the deterministic CPU comparison at approximately 71% lower additional peak RSS (`396.8 MiB` to `114.7 MiB`) and 59% lower retained storage (`225 MiB` to `93 MiB`) with effectively unchanged preprocessing time.
- Completed the Phase 3/4 performance and feature-overhead audit. No speculative Sampling, Driving Audio lazy-decode, Audio hash, Assembly, Seam, Session, or V3.4 optimization was adopted.
- Preserved all V3.4/V3.5 node IDs, backend socket keys, saved-workflow compatibility, Sampling, Conditioning, Terminal Merge, Assembly, Seam, and Run Storage contracts.

## 3.5.1

- Added `H3 Continuum Conditioning Bridge V3.5`, exposing one complete Core-compatible MODEL and CONDITIONING object per Continuum physical group without flattening CONDITIONING entries.
- Added optional standalone Reference Audio conditioning to Sampler V3.5. Its two Python-defined sockets remain permanently present; the frontend no longer adds/removes them or serializes a visibility-only widget, preserving workflow widget alignment on save/reload.
- Removed the experimental Last Queued Seed override and restored standard ComfyUI `control after generate` behavior for the V3.5 sampler.
- Renamed the displayed video-guide inputs to `Video Guide Frames` and `Video Guide Size` to distinguish a video loader's IMAGE frame batch from still Reference Images. Backend input keys and saved-workflow links are unchanged.
- GPU-accepted Conditioning Bridge generation, Reference Audio/Image retention, and the V3.5 Second Pass/Hi-Res paths while preserving physical-group, Terminal Merge, Run Storage, and audio contracts.

## 3.5.0

- Added `H3 Continuum Sampler V3.5` with a Continuum-aware refine-context output while preserving the V3.4 sampler path.
- Added `H3 Continuum Second Pass V3.5` as the advanced bridge for externally processed H3 video latents, including physical-group and Long Terminal Merge preservation.
- Added experimental `H3 Continuum Hi-Res Fix V3.5`, using a bounded pixel/VAE resize round trip before low-denoise Second Pass sampling.
- Added `H3 Continuum Latent Resize V3.5` as an advanced utility; direct high-ratio latent interpolation is not the recommended main Hi-Res Fix path.
- Added `H3 Continuum Assemble + Seam V3.5` with Auto, RAM, and Windows-safe disk-backed video buffers while keeping audio in RAM.
- Added the recommended V3.5 template workflow with optional Hi-Res Fix, Auto assembly, shared still-image megapixel sizing, and separate Video Guide Frames sizing.
- Preserved Exact Duration, seam behavior, physical decode-group ordering, first-pass audio passthrough, and external Core VAE Decode contracts.
- Kept V3.4 nodes and saved-workflow compatibility unchanged.
- Validated a 9.49 GiB final IMAGE with hash-identical RAM/Disk-backed output and approximately 9.50 GiB lower Windows private memory in Disk-backed mode.
- GPU-accepted the integrated 1x5 576-to-1152 Main path and Hybrid/Reference 1x5 paths; documented that the 3x5 2x terminal 77T group exceeds the tested RTX 5060 Ti 16 GiB.

## 3.4.0

- Completed the V3.4 runtime path from the public sampler through V3/V2 to `run_sequence()`.
- Added Driving Audio with absolute-time guide slices while preserving the original source for final output.
- Added persistent Video Guide Frames conditioning with Efficient 0.4 MP, Balanced 0.6 MP, and Match Output modes.
- Included Driving Audio and Video Guide Frames identities in Run Storage contracts.
- Changed malformed or empty prompts to warning-and-fallback behavior instead of stopping generation.
- Removed independent compatibility, model, and upstream-node restrictions that were stricter than ComfyUI Core.
- Added V3.4 runtime, driving-audio, and context diagnostics coverage.

## 3.3.0

- Promoted Timeline Video to a stable public node with chunk-local slicing and a 0.4 MP default.
- Added `H3 Continuum Assemble + Seam` with stable Audio Seam Auto and guarded Video Seam Auto defaults.
- Kept `Auto 2` as an experimental exposure-ramp extension without widening the visible option label.
- Added native Reference Audio conditioning and retained up to three ordered Reference Images.
- Preserved stable sampler Node IDs, Run Storage compatibility, Core VAE decode, and Spectrum Interop API v1 Actual Prefix 2 behavior.
- Added consolidated runtime validation results and documented known Timeline Video and Auto 2 limitations.

## 3.2.4

- Added native MiniMax H3 Reference Audio 1 conditioning with deferred Audio VAE encoding.
- Matched Core's permissive prompt handling by warning instead of stopping on unavailable Picture or Audio tags.
- Matched Core's dynamic Reference behavior by compacting active image inputs into Picture 1 through Picture N.
- Kept Sampling, Continuation, Spectrum Interop, external Core VAE Decode, and assembly semantics unchanged.

## 3.2.3

- Formalized the third ordered Reference Image as a compatibility-preserving extension.
- Kept V3.2.2 zero, one, and two-image Reference Contract JSON unchanged.
- Added Image 3 shape, dtype, exact SHA-256, position, and preprocess metadata only for three-image runs.
- Added Golden Contract and Revision identity regression coverage for V3.2.2 saved runs.
- Kept Sampling, Continuation, Spectrum Interop, Core VAE Decode, and assembly semantics unchanged.

## 3.2.2

- Allowed Ref2VA, FL2VA, and unverified checkpoints with Reference conditioning.
- Kept checkpoint classification as diagnostics without automatic MODEL switching.
- Kept Strict Compatibility for genuinely unsafe or unsupported H3 contracts.

## 3.2.1

- Declared V3.2.1 stable after GitHub Actions, Windows Ref2VA generation, Spectrum Actual Prefix 2, chunk integrity and complete Auto Resume passed.
- Added T2VA, First/Last Frame, FL2VA and persistent two-image Reference conditioning to the production sampler.
- Added crash-safe raw AV Run Storage, automatic resume, deterministic Revisions and partial regeneration.
- Combined ordered upstream graph fingerprints with runtime MODEL/CLIP/VAE weight probes for fail-closed reuse.
- Added per-chunk SHA-256 verification and rejected Regenerate From when Run Storage is disabled.
- Added official MiniMax H3 Sigma Shift graph-contract support.
- Updated CI dependencies, Windows runtime verification and package metadata for V3.2.1.
- Standardized project licensing as MIT.
- Kept sampling, Continuation, Spectrum Interop and external Core VAE decode semantics unchanged.

## 2.1.7

- Added the compact static `H3 Continuum Sampler` facade over the unchanged V2 execution core.
- Added Clip Overrides, Advanced, and Result pack helper nodes.
- Preserved `H3ContinuumSamplerV2` as a Legacy/Core workflow compatibility node.
- Removed the frontend display controller and all dynamic socket, proxy-widget, DOM, resize, and serialization workarounds.
- Kept State, Session, Prompt Plan, Sampling, Native Continuity, and Spectrum Interop contracts unchanged.

## 2.1.6

- Rebuilt the Sampler V2 frontend as one Vue-aware display controller.
- Removed the Individual Clip Overrides accordion; only active Clip Prompt sockets are shown.
- Kept connected out-of-range Clip Prompt sockets visible when chunks is reduced.
- Added one Advanced Settings control; connected advanced sockets stay visible while collapsed.
- Removed fixed node-height handling and all input/output add/remove UI folding.
- Kept backend socket/widget order, types, serialization, State/Session/Prompt Plan schemas, sampling, and Spectrum Interop unchanged.
- Exposed show_preview as a per-node basic control and removed the duplicate global preview setting.

## 2.0.1

- Fixed the bundled V2 example workflow widget serialization for `base_seed` with `control_after_generate`.
- Added an in-memory migration guard for the malformed 2.0.0 example where later widgets were shifted by one slot (`diagnostics` arrived as `0`).
- Preserved valid 2.0.0 workflows and all V1/V2 node identifiers and schemas.
- Added regression coverage for the legacy shifted-widget signature.

## 2.0.0

- Added production **H3 Continuum Sampler V2** for integrated N-chunk generation.
- Kept the V1 continuation algorithm and all V1 node identifiers unchanged.
- Added Fixed, List, and Timeline prompt planning plus a connectable Prompt Plan node.
- Cached each unique Qwen prompt conditioning before H3 sampling.
- Reused one externally accelerator-patched MODEL, sampler, and sigma schedule across all chunks.
- Deferred Video/Audio VAE decoding until every H3 chunk finished.
- Captured full raw AV chunk latents and next-state tails on CPU before decoding.
- Removed the second device-to-host state transfer by deriving next-state tails from committed CPU entries.
- Added conservative latent-motion Auto Context selection with 5/22/39-frame profiles.
- Added deterministic independent 64-bit per-chunk seeds and reroll nonces.
- Added V2 Session resume, accepted-prefix reuse, branch-safe reroll, and atomic safetensors/JSON persistence.
- Added exact cumulative audio sample-boundary assembly to prevent long-chain rounding drift.
- Added exact total-duration correction.
- Added single-allocation decoded IMAGE assembly and preflight RAM safety checks.
- Added Basic and Full diagnostics, including video overlap MAE/PSNR and audio correlation/boundary jump.
- Added optional V1 State entry point and V2 Session-to-V1 State conversion.
- Added V2 public API modules and regression/orchestration tests.
- Updated installer runtime verification for all ten registered nodes.

## 1.0.1

- Fixed a false strict-compatibility failure when Sol-Attn wraps MiniMax H3
  `PackedLayout.__init__` with `*args` / `**kwargs` for Morton/span tracking.
- Strict checking still fails closed when the native H3 constructor genuinely
  removes required positional or keyword capabilities.
- Added regression tests for the native signature, Sol-Attn forwarding wrapper,
  and a genuinely incompatible constructor.

## 1.0.0

- Added **H3 Continuum Join** for initial and continuation clips.
- Added direct native video/audio latent state capture with 5/22/39-frame profiles.
- Represented continuation history as one native H3 `video` / `video_audio` reference block.
- Added Finish, Assemble, atomic State Save/Load, signed audio-grid offsets, in-place MM-RoPE adjustment, strict compatibility tests, and accelerator composition.
