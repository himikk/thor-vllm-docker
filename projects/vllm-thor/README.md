# vllm-thor — project

**Status:** active
**Started:** 2026-11-16 · **Last verified:** 2026-12-11

A Jetson AGX Thor (sm_110a) vLLM build system with serving recipes and runtime mods
for Qwen3.8-Flash-Next and Qwen4-35B-A3B. "Done" means the repo builds the image
reproducibly, `run-recipe.py` starts a healthy server from any recipe, and the
measurement notes say which configuration is the current best.

## Where this project's documents live

This repo already had a documentation home before the memory kit, so nothing was
moved; the map points at the existing paths (repo-root paths start with `/`).

| Class | Path | Written by |
|---|---|---|
| Overview + upstream tracking | `/README.md` | the agent |
| Upstream watchlist (URLs, PR status) | `/WATCHLIST.md` | the agent on each sweep |
| Flash-Next measurements and rationale | `/recipes/qwen38-flash-next-notes.md` | the agent |
| 35B (FP8 / NVFP4) measurements and rationale | `/recipes/qwen4-35b-notes.md` | the agent |
| Recipes (one YAML per serving profile) | `/recipes/*.yaml` | the agent |
| Runtime mods (patches applied at container start) | `/mods/*/` | the agent |
| Build-time patches | `/patches/` | the agent |
| Tasks | `BACKLOG.md` (this folder) | the agent |
| Decisions ledger | `decisions-log.md` (this folder) | the agent, on a decision |
| Hard rules | `/.memory/rules/*.md` | the agent, only after promotion |
| Session handoffs | `/.memory/handoffs/<topic>-YYYY-MM-DD.md` | the agent |
| Deep memory (concepts, rationale) | `/knowledge/` | the agent, on promotion |

## Current state

35B FP8 serves on 8001 with canonical top-k, prefix cache off and `qwen4`
parsers; it scores 95 on tool-eval v3.1.0 and is reproducible up to batch 3.
Batch >= 4 stays nondeterministic (upstream #73173). NVFP4 is faster but loses
2 accuracy points and its CuTeDSL MoE path breaks batch-1 reproducibility.

## Pointers

- Live at: `http://<thor-host>:8001/v1`, model name `qwen4-35b`
- Where the deliverables go: `/recipes/` (serving profiles) and `/mods/` (runtime fixes)
- External state this project owns: the HF checkpoint cache on the Thor box, image `vllm-thor:latest`
