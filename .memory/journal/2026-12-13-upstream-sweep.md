# Session 2026-12-13: upstream sweep

**Agent / tool:** OpenCode
**Language:** Russian (body), English headings
**Plan tasks:** none (monitoring)

## Resume Point

Session finished, see Outcome.

## Log

- vLLM main `cd6fd0b5` (12 декабря), FlashInfer `v0.7.8rc3`; наш пин не меняется.
- `#67376` (Hopper matmul fallback для batch invariance) смержен — не Thor, но трек движется.
- Открыты `#72606` (обновлён 12 декабря), `#73173`, `#69488` (12 декабря), парсеры `#73349`/`#73109`.
- Новое: `#73791` (QSA indexer rotary в FP32 — численность/качество), `#73784` (драфт с NVFP4-копией
  lm_head — близко к нашему screened head), `#73762` (temperature scale драфтера), `#73825/#73826`
  (DeepGEMM block-FP8 на SM120), `#73914` (structured decisions на Qwen4).
- Форумы: 391253 активен (FP8/BF16-KV данные, 26-й пост); новый 392099 — RadixArk NVFP4 + DFlash2
  на образе eugr: ~120-135 tok/s c1, 265/390/540 на 4/8/16, prefill 6.1-6.5k, tool calling 93-95
  hardmode, 1M ctx 20/20; конвертер BF16-файнтюнов в NVFP4. 392112 veloGB10 — только sm_121a.
  392080 — методическая заметка про контракт грейдера tool-calling.

### Later on 13 Dec (evening sweep)

- vLLM main `ebf0f0c0`; **#69488 merged** 2026-12-13 04:27 UTC — GDN batch invariance for
  Qwen3-Next/3.5/3.6/3.8.
- Открыт PR **#74025** — batch invariance для qwen4: PLE short conv, QSA attention и indexer;
  вместе с #69488 Qwen4 проходит `VLLM_BATCH_INVARIANT=1` и determinism-тест для
  `Qwen/Qwen4-35B-A3B-FP8`.
- Баг **#74051**: MTP меняет жадный вывод на literal-output промпте (спекуляция включена —
  модель отказывается, принимая «token» за запрос учётных данных).
- В план добавлена T-007 (batch-invariant режим после мержа #74025), помечена как заблокированная.

## Outcome

`WATCHLIST.md` обновлён разделом Sweep 2026-12-13. Ничего не требует немедленного действия;
`#73791` и `#73784` стоит проверить после мержа (первый — качество QSA, второй — сравнить с нашим
screened head). Вечером того же дня #69488 смержен, открыт #74025 (qwen4 batch invariance) —
следующий практический шаг после его мержа: T-007.

## Open Questions

- 392099 заявляет 93-95 hardmode на NVFP4+DFlash2; наша NVFP4-конфигурация даёт 93 на полном
  наборе — сравнение некорректно без указания версии бенчмарка и hardmode-режима.

## Next Steps

- Следить за `#73791`, `#73784`, `#72606`.
- Свободный шаг: acceptance draft-head на не-кодовых текстах.
