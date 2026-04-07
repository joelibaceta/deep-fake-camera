# deep-fake-camera workspace instructions

This repository builds a Python toolkit for VTuber avatar driving with a staged architecture.

## Product intent

- Focus on upper-body and facial expression capture.
- Use a simple avatar input path first: a base 2D image plus rig/layer metadata.
- Treat lighting as a first-class product concern.
- For MVP, implement **Option A**: relighting as a deterministic post-process.
- Keep room for a future image-to-image backend, but do not force generative dependencies into the MVP.

## Architecture rules

- Keep the realtime pipeline modular: tracking, rendering, relighting, outputs.
- Prefer deterministic, inspectable components before ML-heavy runtime components.
- Design contracts so future pixel refinement can be inserted after the base renderer.
- Keep Linux virtual camera support as the primary output target in v1.
- RTMP should stay behind a sink interface until it is production ready.

## Coding guidance

- Prefer standard-library-first scaffolding unless a dependency unlocks major ergonomics.
- Keep imports lightweight at startup so the CLI works before optional CV packages are installed.
- Use explicit config models and avoid anonymous dictionaries in the pipeline.
- When a feature is not implemented yet, provide a stable contract and clear status text instead of vague placeholders.

## Git commit guidance

- Always use semantic Conventional Commit messages in this repository.
- Format every commit message as `<type>: <summary>`.
- Prefer `feat`, `fix`, `docs`, `test`, `refactor`, and `chore`.
- For mixed commits, choose the type that reflects the main user-visible outcome.
- When preparing or proposing commits, use the `semantic-commits` skill.

## Repository memory

- The project already uses a local virtual environment under `env/`.
- `env/` is ignored by Git.
- Distinguish the Python virtualenv directory from a future `.env` file for secrets.
