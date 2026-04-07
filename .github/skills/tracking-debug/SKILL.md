---
name: tracking-debug
description: "Use when debugging face landmarks, upper-body tracking, confidence gating, or smoothing behavior in deep-fake-camera."
user-invocable: true
---

# Tracking Debug Skill

## Use when

- facial expressions are jittery
- shoulder or torso motion feels unstable
- lighting estimation behaves incorrectly because tracking regions drift

## Checklist

1. inspect confidence thresholds
2. inspect temporal smoothing
3. compare left/right face luminance regions for lighting bias
4. keep logs and metrics readable before changing models
