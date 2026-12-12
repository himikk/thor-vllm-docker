# Session 2026-12-12: upstream sweep (vLLM, FlashInfer, forums)

**Agent / tool:** OpenCode
**Language:** Russian (body), English headings
**Plan tasks:** none (monitoring)

## Resume Point

Session finished, see Outcome.

## Log

- vLLM main `47ef7350` (12 декабря). Новое: `a91cf05c` #67376 — generic Hopper matmul fallback для
  batch-invariant режима (перф, на qwen4 пока не влияет). #69488 обновлён 12 декабря, всё ещё open.
- #72606 `qwen4_mega_moe` не смержен (обновлён 11 декабря) — T-006 остаётся заблокированной.
- FlashInfer `v0.7.8rc3` (12 декабря); наш пин без изменений.
- Форумы: 392080 (Spanish tool calling, 28 кейсов — важное про интерпретацию грейдера), 391996
  (семь моделей на GB10), 391253 #26 (FP8/BF16 KV на Dell GB10), 391526 (agentic quality vs speed),
  391809 (просят обновлённый рецепт Flash-Next). 389731 и 389198 без изменений.

## Outcome

`WATCHLIST.md` дополнен разделом Sweep 2026-12-12 и новой датой полного среза. Действий по коду
и сервису нет; T-006 всё ещё ждёт мержа.

## Open Questions

- Нет.

## Next Steps

- Следить за #72606 и #69488; при мерже — T-006 и, возможно, пересмотр batch-4.
