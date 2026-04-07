# deep-fake-camera

`deep-fake-camera` is a Python toolkit for building VTuber-style avatar pipelines with a strong focus on:

- upper-body and facial expression capture
- lighting-aware avatar relighting
- simple avatar input from a base 2D image
- realtime outputs such as a virtual camera now and RTMP later

## MVP direction

The current implementation targets **Option A** for lighting in v1:

- a deterministic 2D avatar renderer drives the base animation
- environmental lighting is approximated as a dedicated relighting post-process
- a future image-to-image backend may refine the result later without replacing the whole architecture

## Planned architecture

- `tracking/`: face and upper-body signals from camera frames
- `rendering/`: layered avatar composition, deformation, and relighting
- `output/`: virtual camera and future RTMP sinks
- `core/`: orchestration pipeline and shared contracts
- `.github/`: Copilot memory, instructions, and reusable skills

## Installation

Minimal developer install:

```bash
pip install -e .[dev]
```

For CV + virtual camera work later:

```bash
pip install -e .[cv,virtualcam,dev]
```

## CLI

```bash
deep-fake-camera --help
deep-fake-camera inspect
deep-fake-camera phase1-check --probe-source
deep-fake-camera phase2-check
deep-fake-camera phase3-check
deep-fake-camera phase4-preview --output artifacts/phase4-preview.png
deep-fake-camera phase4-preview --output artifacts/phase4-preview.png --show-window
deep-fake-camera live-preview --show-window
deep-fake-camera run --avatar thispersondoesnotexist.jpeg --camera 0
```

At this stage the commands scaffold configuration and report pipeline intent. The heavy realtime integrations are intentionally stubbed but structured.

## Example avatar asset

The repository now includes a synthetic placeholder avatar image at `thispersondoesnotexist.jpeg`.

- it is intended only for early pipeline validation
- the example rig lives at `assets/avatar/example-rig.yaml`
- phase 2 should replace this with a real avatar asset flow based on layers and anchors

## Phase-by-phase checks

- `phase1-check` validates capture and tracking readiness
- `phase1-check --probe-source` attempts to open the configured webcam/video/image source
- `phase2-check` loads the avatar rig and prints the deterministic deformation plan derived from the dry-run tracking snapshot
- `phase3-check` prints the deterministic relighting plan derived from the current dry-run tracking snapshot and phase 2 render plan
- `phase4-preview` renders a small preview image that combines the avatar source, deterministic deformation, and relighting plan
- `phase4-preview --show-window` also opens the rendered preview in a GUI window when a graphical display is available
- `live-preview` runs a continuous frame-by-frame preview loop using the configured input source; add `--no-show-window --max-frames N` for scripted validation
- when OpenCV is using a Qt-backed window on Linux/Wayland, `--no-show-window` avoids desktop font warnings while keeping the realtime render path testable
- the current preview is still a **single-image geometry demo**; realistic closed eyelids, inner-mouth content, and teeth require layered avatar assets or a learned face-refinement backend

## First goals

1. define the package and CLI contracts
2. represent avatar assets as layers + anchors
3. keep relighting explicit and testable
4. preserve room for future pixel-to-pixel refinement

## Status

This repository is in early architecture-first implementation.

Current honesty check:

- the deterministic preview can suggest pose, eye openness, and mouth openness
- it **cannot** faithfully synthesize new facial content from one flat photo
- a future `FaceRefiner` backend is the intended seam for transformer/image-to-image facial refinement
