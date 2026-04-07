---
description: "Use when implementing Python computer-vision, tracking, relighting, or realtime pipeline files for the VTuber toolkit."
applyTo: "src/deep_fake_camera/**/*.py"
---

# Python CV and realtime guidance

- Keep startup imports light; optional runtime backends should be imported lazily when needed.
- Preserve the architecture split between tracking, rendering, relighting, and outputs.
- For MVP lighting, prefer deterministic estimation and post-process relighting over hidden generative behavior.
- Face and upper-body tracking should remain explicit, debuggable, and confidence-aware.
- If adding ML backends later, integrate them behind a narrow interface instead of leaking model details into the CLI.
