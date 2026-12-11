# Session 2026-12-11: benchy baseline on the current FP8 knobs

**Agent / tool:** OpenCode
**Language:** Russian (body), English headings
**Plan tasks:** T-001

## Resume Point

Session finished, see Outcome.

## Log

- Сервис: 35B FP8, health 200, KV 666,721, seqs 12, canonical top-k, prefix cache off.
- Прогон llama-benchy (c8/c12/c16, tg256, pp2048): 168.7 / 200.8 / 173.3 tok/s (пики 250.7 / 302.3 / 318.0), prefill 3624 / 3922 / 1618 tok/s.
- c12 — колено: c16 упирается в лимит 12 слотов, prefill падает до 1618 и TTFT растёт.
- Цифры записаны в `recipes/qwen4-35b-notes.md`; evidence — `evidence/2026-12-11-benchy-fp8.md`; T-001 закрыта.

## Open Questions

- Стоит ли поднять `seqs` до 16 ради c16, если приложение реально нагружает 16 слотов? Пока
  knee на c12.

## Next Steps

- T-005: обновить README/WATCHLIST под baseline v3.1.0.
- T-002: draft-head на 35B.
