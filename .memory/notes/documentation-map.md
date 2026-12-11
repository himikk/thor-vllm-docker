# Documentation map

**Updated:** 2026-12-11
**Related:** ADR-0001

## Summary

Where every class of document lives in this repository. The defaults are a default, not a law:
this repo's own layout outranks them.

## Details

| Class | Path | Written by |
|---|---|---|
| Overview and upstream tracking | `/README.md` | the agent |
| Upstream watchlist (URLs, PR status) | `/WATCHLIST.md` | the agent on each sweep |
| Flash-Next measurements and rationale | `/recipes/qwen38-flash-next-notes.md` | the agent |
| 35B (FP8 / NVFP4) measurements and rationale | `/recipes/qwen4-35b-notes.md` | the agent |
| Recipes (one YAML per serving profile) | `/recipes/*.yaml` | the agent |
| Runtime mods (patches applied at container start) | `/mods/*/` | the agent |
| Build-time patches | `/patches/` | the agent |
| Memory protocol and layout | `/.memory/PROTOCOL.md`, `/.memory/README.md` | the agent |
| Current state snapshot | `/.memory/STATE.md` | the agent, every session |
| Task order | `/.memory/PLAN.md` | the agent, continuously |
| Decisions | `/.memory/adr/` (index in `README.md`) | the agent, on a decision |
| Session journal | `/.memory/journal/YYYY-MM-DD-<slug>.md` | the agent, every session |
| Technical notes | `/.memory/notes/<topic>.md` (+ index) | the agent, when knowledge is non-trivial |
| Evidence of completion | `/.memory/evidence/` | the agent, before marking a task done |
| Retired material | `/.memory/archive/` | the agent, on a migration or stage close |
