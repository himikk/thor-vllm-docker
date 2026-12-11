# Session 2026-12-12: README and WATCHLIST refresh

**Agent / tool:** OpenCode
**Language:** Russian (body), English headings
**Plan tasks:** T-005

## Resume Point

Session finished, see Outcome.

## Log

- README: блок Upstream Tracking переписан под пин `f5a4f7dd22` (5 декабря), main HEAD `566b244a`,
  FlashInfer 0.7.6.post1, transformers 5.25.1 без пина; добавлена таблица текущих результатов на
  v3.1.0 и раздел Runtime mods (девять модов).
- Обновлены строки таблицы: #54521 (canonical top-k чинит длинный одиночный запрос, batch ≥4 —
  #73173), #67044 (портирован как мод), #67897 (наш draft-head его покрывает), #55122 (детерминированный
  кернел выключен: 7-11% и без фикса batch-4).
- WATCHLIST уже содержал срез 2026-12-11 и исправленный пин — оставлен как есть.

## Outcome

T-005 закрыта: README и WATCHLIST описывают текущий стек и цифры в одной шкале (v3.1.0),
runtime-моды перечислены. Evidence — `evidence/2026-12-12-readme-refresh.md`.

## Open Questions

- Нет.

## Next Steps

- T-006 (заблокирована мержем #72606), T-003/T-004 (апстрим/NVIDIA).
- Свободный шаг: поднять `seqs` при необходимости или проверить acceptance draft-head на
  не-кодовых текстах.
