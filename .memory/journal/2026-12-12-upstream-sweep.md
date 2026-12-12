# Session 2026-12-12: upstream sweep (vLLM, FlashInfer, forums)

**Agent / tool:** OpenCode
**Language:** Russian (body), English headings
**Plan tasks:** none (monitoring)

## Resume Point

Session finished, see Outcome.

## Log

- main HEAD `6bd44f0c` (12 декабря); релиз `v0.35.0` по-прежнему `4cc0dd4cb` (линия 1 декабря).
- Новое по qwen4: #73791 (QSA indexer rotary в FP32 — численные изменения), #73784 (рецепт драфта
  с NVFP4-копией lm_head), #73730/#73537/#73559 (парсеры tool-call).
- #69488 обновлён 12 декабря, всё ещё открыт; #72606 (`qwen4_mega_moe`) открыт — T-006 остаётся
  заблокированной.
- FlashInfer: `v0.7.8rc3` (12 декабря); наш пин 0.7.6.post1.
- Форумы: новых постов в 389198/389731/391169/391253 нет; в 391814 добавили замер llama.cpp Q8
  на GB10 (104.9 tok/s код, 44.4 проза).

## Outcome

`WATCHLIST.md` дополнен разделом Sweep 2026-12-12, дата среза обновлена. Кода и сервиса изменения
не касаются; новых действий не требуется.

## Open Questions

- #73791 может улучшить/изменить численные результаты QSA — проверить воспроизводимость после мержа.

## Next Steps

- T-003/T-004/T-006 остаются заблокированы апстримом/NVIDIA.
- Свободные шаги: acceptance draft-head на не-кодовых текстах, статистика Tool Eval (3 trials).
