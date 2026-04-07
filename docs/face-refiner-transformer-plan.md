# Face Refiner Transformer Plan

## Goal

Implement a real-time facial refinement backend that generates the final face frame-by-frame from a facial crop, while keeping the existing deterministic renderer as the structural base for pose, torso motion, and lighting.

## Product truth

The current single-image geometry demo cannot faithfully synthesize:

- closed eyelids
- inner-mouth appearance
- teeth
- new lip shapes

A learned facial refiner is the intended seam for those features.

## Target architecture

1. `tracking/`
   - capture facial and upper-body landmarks
   - compute explicit facial control signals
2. `rendering/`
   - create deterministic base avatar render
   - extract a face crop and face mask
3. `face_refiner/`
   - refine the facial crop using a conditioned learned model
4. `rendering/compose`
   - composite the refined face crop back into the frame
5. `output/`
   - preview / virtual camera / RTMP

## Inputs to the face refiner

The real backend should consume:

- base face crop
- face mask
- normalized landmarks or landmark heatmaps
- control vector:
  - left eye openness
  - right eye openness
  - mouth openness
  - smile
  - yaw / pitch / roll
  - face offsets
- lighting bias features
- optional previous refined face state for temporal stability

## Output from the face refiner

- refined face crop
- confidence score
- backend name
- latency in milliseconds
- optional alpha or blend mask
- notes about temporal reuse / fallback

## Recommended model strategy

### Preferred v1 model

Use a lightweight conditioned image-to-image facial model over a face crop, not a full-frame generator.

Recommended order of preference:

1. small U-Net with attention blocks
2. lightweight face ViT / windowed transformer
3. hybrid CNN + attention face editor

### Crop size

Start with:

- `128x128` face crop for first end-to-end prototype
- optionally `192x192` if quality justifies latency

### Why not full-frame generation

Because it would hurt:

- latency
- controllability
- debuggability
- CPU fallback viability

## Conditioning strategy

The model should be tightly controlled, not free-running.

Use:

- landmark heatmaps
- region masks for eyes and mouth
- explicit scalar controls
- deterministic base render as appearance prior

This keeps identity and pose anchored to the current renderer.

## Implementation phases

### Phase 1 — Interface and pipeline seam

Create or finalize:

- `src/deep_fake_camera/face_refiner.py`
- request/result dataclasses
- backend interface
- no-op backend
- pipeline integration hooks
- face crop extraction and recomposition utilities

Success criteria:

- renderer can call a refiner backend
- noop backend preserves current behavior
- pipeline reports whether refinement is active

### Phase 2 — Pre/post-processing utilities

Implement:

- face crop extraction
- crop normalization
- landmark heatmap generation
- region mask generation for eyes and mouth
- refined face composition back into full frame

Success criteria:

- deterministic testable utilities
- no model dependency required

### Phase 3 — Torch backend scaffold

Implement optional ML backend:

- lazy torch import
- model loader
- device selection: `auto|cpu|cuda`
- warmup pass
- inference wrapper

Suggested config additions:

- `face_refiner_enabled`
- `face_refiner_backend`
- `face_refiner_model_path`
- `face_refiner_device`
- `face_refiner_face_size`
- `face_refiner_max_fps`

Success criteria:

- backend can be toggled from config
- CLI can report model/device readiness

### Phase 4 — First learned prototype

Train or adapt a small face model for:

- eye open / close
- wink left / right
- mouth open / close
- smile

Scope only the face crop.

Success criteria:

- facial gestures become visibly more realistic than geometry-only warps
- identity is preserved acceptably

### Phase 5 — Temporal stability

Add anti-flicker support through one of:

- previous-frame conditioning
- temporal EMA smoothing outside the model
- short temporal window model later

Recommended order:

1. external temporal smoothing first
2. previous refined frame conditioning second
3. temporal transformer only if needed

Success criteria:

- reduced flicker frame-to-frame
- stable eyelid and mouth behavior

### Phase 6 — Real-time integration

Integrate into `live-preview` and later virtual camera output.

Budget goals per frame:

- tracking: 3–8 ms
- deterministic render: 2–6 ms
- face refinement: 6–14 ms
- compose/output: 1–4 ms

Target total:

- under 25 ms/frame when GPU is available

## Validation plan

### Functional validation

Add tests for:

- request/result contracts
- crop extraction
- landmark heatmap generation
- recomposition
- no-op backend behavior
- model-loading fallback

### Runtime validation

Measure:

- face refiner latency
- total pipeline latency
- average FPS
- face crop size
- percentage of refined frames

### Visual validation scenarios

Use short scripted sequences for:

- left wink
- right wink
- mouth open
- smile
- head tilt
- side lighting changes

## CLI additions

Recommended commands:

- `deep-fake-camera inspect`
  - show face refiner backend and status
- `deep-fake-camera phase5-face-refiner-check`
  - validate model path, device, crop size, and warmup
- `deep-fake-camera live-preview --face-refiner`
  - enable the learned backend during live preview

## Risks

1. **Latency**
   - model too large to stay real-time
2. **Flicker**
   - per-frame instability without temporal support
3. **Identity drift**
   - face no longer resembles the avatar
4. **Control drift**
   - model invents gestures not requested by control signals

## Practical next step

The best immediate next implementation step is:

1. finalize the `FaceRefiner` contract
2. add preprocessing and composition utilities
3. add a torch backend scaffold with config and diagnostics
4. keep the deterministic renderer as fallback at all times

## Definition of success

The plan is successful when the project can:

- render frame-by-frame in real time
- keep the existing deterministic pipeline as fallback
- generate more believable eyes and mouth than geometry-only warps
- preserve lighting and pose consistency
- degrade gracefully on machines without GPU support
