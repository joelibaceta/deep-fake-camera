---
name: pipeline-architecture
description: "Use when evolving the core realtime pipeline, renderer contracts, output sinks, or architecture boundaries in deep-fake-camera."
user-invocable: true
---

# Pipeline Architecture Skill

## Use when

- changing how tracking, rendering, relighting, and outputs connect
- reviewing whether a new feature belongs in MVP or in the future generative backend
- adding interfaces for virtual camera, RTMP, or pixel-refine backends

## Rules

- Preserve Option A relighting for MVP unless requirements explicitly change.
- Keep the pipeline composable and explicit.
- Prefer stable contracts over speculative integration details.
