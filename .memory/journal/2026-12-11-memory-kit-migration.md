# Session 2026-12-11: memory kit migration

**Agent / tool:** OpenCode
**Language:** Russian (body), English headings
**Plan tasks:** memory migration (stage 0 → 1 setup)

## Resume Point

Session finished, see Outcome.

## Log

- Проверен скилл `agent-memory-kit`: канонический протокол — `STATE.md`, `PLAN.md`, `adr/`,
  `journal/`, `notes/`, `evidence/`, `archive/`. Предыдущие layout'ы (`.claude/` кит, корневой
  `memory/`, `knowledge/`, `context/handoffs/`) признаны устаревшими.
- Старый layout перенесён в `archive/legacy-2026-12-11/`; содержимое сконвертировано:
  `MEMORY.md` → `STATE.md` + `notes/project-facts.md`; `BACKLOG.md` → `PLAN.md`;
  `handoffs/` → `journal/`; `rules/` и `decisions-log.md` → ADR-0001…0006; `knowledge/index.md`
  → индекс `notes/`.
- `AGENTS.md` переписан по стартовому шаблону с заполненной секцией `## Project`;
  `CLAUDE.md`, `GEMINI.md`, `.cursor/rules/memory.mdc` оставлены тонкими адаптерами.
- `scripts/memory-context.py` переписан под порядок чтения протокола: STATE → PLAN → ADR index →
  последний журнал (+ заметки по запросу).
- Автопамять Claude Code отключена (`.claude/settings.json`), чтобы у `.memory/` был один писатель.

## Outcome

Миграция завершена: память живёт в `.memory/` по канону скилла, старые системы в архиве,
скрипт стартового контекста проверен. Сервис (35B FP8, порт 8001) не затрагивался.

## Open Questions

- Нужен ли отдельный hook/скрипт, который печатает контекст автоматически при старте сессии в
  каждом харнессе (сейчас это делается вручную/по инструкции адаптера)?

## Next Steps

- T-001: перезапустить llama-benchy на текущих настройках FP8 и записать цифры.
- T-005: обновить README/WATCHLIST под baseline v3.1.0.
