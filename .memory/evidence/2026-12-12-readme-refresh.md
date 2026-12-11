# Evidence: README/WATCHLIST refreshed to the v3.1.0 baseline

**Date:** 2026-12-12
**Task:** T-005
**Executor:** OpenCode

## What was checked

README must state the current pin and stack, carry the accuracy table on the pinned benchmark,
list the runtime mods, and WATCHLIST must name the same pin and sweep date.

## Commands and result

```bash
$ grep -n "Current measured results" -A6 README.md
79:Current measured results — Tool Eval on the **pinned benchmark**
80:(`tool-eval-bench@v3.1.0`, `--parallel 1`; ...)
| Qwen4-35B FP8 + draft-head (**serving**) | **94** (130/138) | c1 61-64, c8 200.6 tok/s |
| Qwen4-35B FP8 baseline | 95 (131/138) | c1 ~45, c8 168.7 tok/s |
| Qwen4-35B NVFP4 | 93 (129/138) | c8 ~225 tok/s |
| Qwen3.8-Flash-Next FP4-Local | 93 (128/138) | c1 39.0, c4 86.8 tok/s |

$ grep -n "Last full sweep" WATCHLIST.md
8:Last full sweep: **2026-12-11 22:40 UTC** (main HEAD `566b244a`; release `v0.35.0` = `4cc0dd4cb`).
```

- README: pin/stack updated (`f5a4f7dd22`, FlashInfer 0.7.6.post1, transformers 5.25.1), results
  table added, runtime-mods section added, rows for #54521/#67044/#67897/#55122 updated.
- WATCHLIST already carried the 2026-12-11 sweep and the corrected pin statement.

## Artifacts

- `README.md`, `WATCHLIST.md`
