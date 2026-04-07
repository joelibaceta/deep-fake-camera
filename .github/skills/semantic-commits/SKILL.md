---
name: semantic-commits
description: "Use when preparing git commits, proposing commit messages, staging related changes, or splitting work into commits in deep-fake-camera. Always produce Conventional Commit messages like feat:, fix:, docs:, refactor:, test:, chore:."
user-invocable: true
---

# Semantic Commits Skill

## Use when

- creating a commit for this repository
- proposing a commit message
- splitting changes into one or more commits
- reviewing whether a change should be `feat`, `fix`, `docs`, `refactor`, `test`, or `chore`

## Rules

- Always use Conventional Commits format: `<type>: <summary>`.
- Keep the summary short, imperative, and lowercase except for required proper nouns.
- Prefer these types:
  - `feat` for user-visible functionality or new CLI/pipeline capabilities
  - `fix` for bug fixes and regressions
  - `docs` for README, plans, and documentation-only changes
  - `test` for test-only changes
  - `refactor` for internal restructuring without behavior changes
  - `chore` for repository maintenance, tooling, or meta configuration
- When a commit mixes many kinds of work, choose the type that best matches the primary user-facing outcome.
- Do not use vague summaries like `update stuff` or `misc changes`.
- If multiple commits are needed, group changes by concern and give each commit its own semantic message.

## Heuristics for this repo

- Use `feat` for new realtime pipeline modules, rendering paths, tracker capabilities, or CLI commands.
- Use `docs` for architecture notes and implementation plans under `docs/`.
- Use `chore` for Copilot customization files under `.github/` when they are the only changes.
- For a mixed initial bootstrap commit, prefer `feat` if the repository becomes runnable or testable afterward.
