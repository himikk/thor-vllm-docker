# Session 2026-12-13: upstream sweep

**Agent / tool:** OpenCode
**Language:** Russian (body), English headings
**Plan tasks:** monitoring (T-003/T-007)

## Resume Point

Session finished, see Outcome.

## Log

- vLLM main `ebf0f0c0`; новых релизов после `v0.35.0` нет. FlashInfer `v0.7.8rc3` (12 декабря).
- **#69488 смержен** (13 декабря): GDN batch invariance для Qwen3-Next/3.5/3.6/3.8. Для qwen4
  этого мало: PLE short conv, QSA attention и indexer не поддерживают batch-invariant режим.
- Открыт PR **#74025** — ровно эти три пути для qwen4; в описании сказано, что вместе с #69488
  Qwen4 проходит `VLLM_BATCH_INVARIANT=1` и determinism-тест для `Qwen/Qwen4-35B-A3B-FP8`.
- **#74051**: MTP меняет жадный вывод на literal-output промпте (модель отказывается, принимая
  слово "token" за запрос учётных данных). Наблюдать: у нас MTP-3.
- **#73791**: rotary-произведения QSA indexer считаются в FP32 — fused/unfused пути сейчас
  округляют по-разному.
- Форумы: 391253 (27 постов, 13 декабря) — `local-inference-lab` NVFP4 + Hyperflare на Spark;
  391709 — приложение на 500k контексте; новые 392112 (veloGB10 v0.8.6) и 392127 (Orin NX 16GB).
  389731/391169 без изменений с 8 декабря, 389198 статичен.

## Outcome

WATCHLIST обновлён разделом за 13 декабря; заметка `batch-invariance-69488.md` дополнена
статусом мержа и PR #74025; в план добавлена T-007 (batch-invariant режим после мержа #74025,
заблокирована). Кода и сервиса изменения не касаются.

## Open Questions

- #74051 может объяснять часть расхождений MTP-вывода на чувствительных промптах — нужен ли
  A/B `mtp: 0` на нашем 35B?

## Next Steps

- T-007 после мержа #74025.
- T-006 после мержа #72606.
- T-004 (JetPack 7.2.2) — ждём базовый образ CUDA 13.2.2.
