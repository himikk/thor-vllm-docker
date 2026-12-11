# ADR-0006: One memory root (`.memory/`) and one writer

**Status:** Accepted
**Date:** 2026-12-11

## Context

The repository went through three memory layouts in one day (`.claude/` kit adoption, a root
`memory/` variant, then a harness-independent `.memory/`). Each move left stale paths, and
Claude Code's built-in auto memory would write a second, machine-local truth beside the repo
files.

## Decision

- All memory lives under the hidden **`.memory/`** root, following the Agent Memory Kit protocol
  in `.memory/PROTOCOL.md`.
- Harness files (`AGENTS.md`, `CLAUDE.md`, `GEMINI.md`, `.cursor/rules/`) are thin adapters that
  point at the protocol and never duplicate it.
- Claude Code's auto memory is disabled in `.claude/settings.json` (`autoMemoryEnabled: false`),
  so `.memory/` has exactly one writer.
- Previous layouts are archived under `.memory/archive/legacy-2026-12-11/`, not deleted.

## Considered alternatives

- **Keep the custom `.memory/` layout (MEMORY.md + handoffs + rules)** — rejected: it diverged
  from the skill's canonical protocol (STATE/PLAN/ADR/journal/notes/evidence), so the installed
  skill could not be used as designed.
- **Leave auto memory on** — rejected: two writers, two truths, and the built-in index rewrites
  files in its own format.

## Consequences

- (+) One protocol for every harness; `scripts/memory-context.py` prints the same startup
  context anywhere.
- (−) No hook enforces the startup read; each adapter has to instruct the agent.
