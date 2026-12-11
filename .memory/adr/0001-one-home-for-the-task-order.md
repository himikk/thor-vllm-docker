# ADR-0001: One home for the task order; fix every copy of a changed fact

**Status:** Accepted
**Date:** 2026-12-11

## Context

Measurements live in `recipes/*-notes.md`, the URL catalog in `WATCHLIST.md`, and the task
order used to live in a separate backlog file. The same score, port or config value copied by
hand into several files drifts, and a moved file leaves dead references.

## Decision

- The order of work lives only in `.memory/PLAN.md`.
- When a fact changes (port, model name, benchmark score, config value), grep the old value and
  fix every copy in the same commit.
- When a file is moved or deleted, update every live reference to it in the same change.

## Considered alternatives

- **A backlog per document** — rejected: several sources of truth for the same task order.
- **Let duplicates drift and reconcile later** — rejected: that is how the benchmark numbers
  became incomparable in the first place.

## Consequences

- (+) One place answers "what is next"; `rg` finds every stale copy in one pass.
- (−) Every fact change touches several files in one commit; discipline is required.
- Check: `rg -n "<old value>"` returns only intended historical mentions.
