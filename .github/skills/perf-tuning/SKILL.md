---
name: perf-tuning
description: "Use when measuring or improving realtime latency, startup cost, or sink performance in deep-fake-camera."
user-invocable: true
---

# Performance Tuning Skill

## Use when

- CLI startup becomes heavy
- the pipeline loses frame rate
- virtual camera or future RTMP sinks add too much latency

## Principles

- measure each stage separately
- optimize imports and data copies before reaching for bigger models
- preserve a CPU-viable fallback path
