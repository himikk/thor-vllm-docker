# vllm-thor — backlog

**Last updated:** 2026-12-11 (the agent maintains this file; the user only talks)
**Authority:** ssot for this project's tasks and their status

## Statuses

`TODO` queued · `IN PROGRESS` active · `BLOCKED` waiting on something named · `DONE` finished and verified.
A `DONE` nobody verified is `IN PROGRESS`.

## Active

### T-001: Re-run llama-benchy on the current FP8 knobs
**Status:** TODO · **Priority:** P1 · **Opened:** 2026-12-11

The serving recipe now has canonical top-k on, prefix cache off and 12 slots; the
last benchy numbers (c8/c12/c16 201/256/190) predate those changes.

**Done when:**
- [ ] `llama-benchy --depth 0 --concurrency 8 12 16 --tg 256` is run against `qwen4-35b`
- [ ] the new numbers are appended to `recipes/qwen4-35b-notes.md` with the config named

### T-002: Port the draft-head mod to Qwen4-35B
**Status:** TODO · **Priority:** P1 · **Opened:** 2026-12-07

The 8-bit heads / HC / MTP + screened lm_head gave Flash-Next 40 -> 44 tok/s. The
35B uses the same qwen4_exp files; the draft vocabulary was built for the
Flash-Next tokenizer and must be rebuilt for the 35B one first.

**Done when:**
- [ ] `draft_vocab_code_47232.npy` is rebuilt from the 35B tokenizer (`build_draft_vocab.py`)
- [ ] the mod's sha256 pins are re-merged against the current `model.py`/`mtp.py`
- [ ] an A/B (mod on/off) is recorded with Tool Eval v3.1.0 and benchy numbers

### T-003: Track upstream batch invariance for hybrid GDN
**Status:** BLOCKED · **Priority:** P2 · **Opened:** 2026-12-11

Batch >= 4 is nondeterministic because GDN and dense GEMM kernels depend on the
batch shape (#73173). PR #69488 covers qwen3-next/3.5 but leaves qwen4's QSA,
indexer and PLE out.

**Blocked by:** vLLM PR #69488 merge + follow-up work for qwen4 (upstream).

**Done when:**
- [ ] a vLLM pin containing the GDN batch-invariant path is built
- [ ] the batch-4 probe (four identical prompts, six waves) is 6/6 identical

### T-004: JetPack 7.2.2 / CUDA 13.2.2, when the base image exists
**Status:** BLOCKED · **Priority:** P2 · **Opened:** 2026-12-10

Host is on R39.2.0; JetPack 7.2.2 ships CUDA 13.2.2 (cuBLAS NVFP4 scale fix,
ptxas reconvergence fix). Docker Hub has no `nvidia/cuda:13.2.2-*` tag yet.

**Blocked by:** NVIDIA publishing a 13.2.2 CUDA base image.

**Done when:**
- [ ] `Dockerfile`'s `FROM nvidia/cuda:13.2.1-...` is bumped and the image builds
- [ ] the server starts on the new base with the same KV size and a quick probe passes

### T-005: Refresh README/WATCHLIST with the v3.1.0 numbers
**Status:** TODO · **Priority:** P2 · **Opened:** 2026-12-11

README and the notes still carry numbers measured with the old benchmark and the
pre-canonical configurations.

**Done when:**
- [ ] README's result table cites v3.1.0 and the current recipes
- [ ] WATCHLIST's "last sweep" date is current

---

## Done

### T-000: Adopt the memory kit
**Status:** DONE · **Opened/closed:** 2026-12-11

Scaffolded `.claude/memory/MEMORY.md`, `context/handoffs/`, `knowledge/`,
`projects/vllm-thor/`; existing docs are mapped, not moved.
