---
description: "Use when editing packaging, CLI, tests, docs, or repository setup for deep-fake-camera."
applyTo: "{pyproject.toml,README.md,tests/**/*.py,src/deep_fake_camera/cli/**/*.py,.gitignore}"
---

# Packaging and CLI guidance

- Keep the package pip-installable with a working CLI even if optional CV dependencies are not present.
- Prefer optional dependency groups for heavy runtime features such as CV, virtual camera, streaming, and ML.
- Every new CLI command should produce useful output in scaffold mode, not just `pass`.
- Add smoke tests for user-facing commands when practical.
