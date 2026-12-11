---
created: 2026-12-11
last-reviewed: 2026-12-11
---

# One home for the task order; facts are fixed everywhere in the same change

**Always:** the order of work lives only in `projects/vllm-thor/BACKLOG.md`; when a fact changes
(port, model name, benchmark score, config value), grep the old value and fix every copy in the
same commit; when a file is moved or deleted, update every live reference to it.

**Why:** measurements live in `recipes/*-notes.md`, the URL catalog in `WATCHLIST.md` and the
task list in `BACKLOG.md`; the same score or port copied by hand into three files drifts.

**Check:** `rg -n "<old value>"` returns only the intended historical mentions; `rg -n "TODO|IN PROGRESS"`
appears only in `projects/vllm-thor/BACKLOG.md`.
