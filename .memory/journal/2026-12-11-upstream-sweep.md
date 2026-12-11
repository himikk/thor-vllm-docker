# Session 2026-12-11: upstream sweep (vLLM, FlashInfer, forums)

**Agent / tool:** OpenCode
**Language:** Russian (body), English headings
**Plan tasks:** none (monitoring)

## Resume Point

Session finished, see Outcome.

## Log

- vLLM main на 2026-12-11 (`566b244a`); релиз `v0.35.0` = `4cc0dd4cb` — это линия 1 декабря,
  Qwen4 MoE (#71659, 4 декабря) в нём нет, поэтому наш пин `f5a4f7dd2` остаётся впереди.
- Открыты #73173 (batch invariance для гибридного GDN) и #69488 (GDN для qwen3-next/3.5);
  для qwen4 QSA/indexer/PLE покрытия по-прежнему нет.
- Новое по теме: #72606 `qwen4_mega_moe` (fused CuTeDSL MoE для Flash-Next NVFP4, включён по
  умолчанию) — кандидат заменить наш `qwen4-thor-cutedsl`; #73349 и #73109 — баги парсера
  Qwen4 (литеральный `</function>`, tool calls из текста аргументов); #72851 — нативный
  токенизатор Qwen4 (убрал бы `--trust-remote-code`).
- FlashInfer: `v0.7.7` (10 декабря), `v0.7.8rc1/rc2` (9/11 декабря); у нас `v0.7.6.post1`.
- Форумы: 389198 статичен (17 ноября); 389731 активен (8 декабря, Hibana PR #44, QAD FP4
  tool-eval, LoRA только на lm_head); 391169 — неподтверждённые 288 tok/s C1; 391253 — гайд по
  NVFP4 и Q8 на llama.cpp (9 декабря); новые 391709 (Emerald v0.5.0, sm_121a), 391749 (1-bit VQ),
  391814 (Qwen4-35B-A3B).

## Outcome

`WATCHLIST.md` обновлён: исправлено утверждение о пине (было «пин v0.35.0», на деле
`f5a4f7dd2`), добавлен раздел со свежими PR и тредами. В `PLAN.md` добавлена задача T-006
(оценить #72606 после мержа). Кода и сервиса изменения не касаются.

## Open Questions

- Поднимать ли FlashInfer до 0.7.7/0.7.8 — отдельное решение, требует пересборки и совпадения
  AOT jit-cache.

## Next Steps

- T-001 (benchy на текущих настройках FP8) — по-прежнему первый шаг.
- T-005: обновить README под baseline v3.1.0.
