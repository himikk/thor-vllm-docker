# Agent protocol

How an agent works with project memory: what to read at startup, how to record
progress, how to end a session and how to hand over a stage. The root `AGENTS.md`
points here; the layout and the layer table are in `README.md`.

## 1. Initialization (mandatory, before any work)

Read in order:

1. `STATE.md` — where we are now.
2. `PLAN.md` — what we are doing and which task is next.
3. `adr/README.md` — index of decisions; open individual ADRs if the task touches
   that area.
4. The last `YYYY-MM-DD-*.md` file in `journal/` (by name, descending) — where the
   previous session stopped, open questions.
   **Interruption check:** if the "Outcome" section is empty and the "Resume Point"
   is filled in, the previous session was interrupted. `STATE.md` may be stale in
   that case: the source of truth is the "Resume Point". Check the actual state of
   the affected files (`git status` / `git diff`), report to the user, and with their
   confirmation continue from the "Next action" in the **same** journal file (append
   an entry "Session resumed YYYY-MM-DD").

On demand (do not read in full unless needed):
- `notes/README.md` → the relevant note, if the topic overlaps with the task.
- `archive/README.md` → stage archive, if historical context is needed ("why was it
  done this way", "what has already been tried").

After reading, briefly (2–4 lines) tell the user: current stage, next task from the
plan, known blockers. If the user's request diverges from `PLAN.md`, say so and ask
whether to update the plan.

## 2. During work

- **Session start**: create a journal file `journal/YYYY-MM-DD-<short-slug>.md` from
  `templates/session.md`. When resuming an interrupted session, do not create a new
  file — continue the existing one. If a file with that name already exists, add a
  `-2` suffix.
- **Plan tasks**: mark `[~]` when taking a task, `[x]` when done, `[-]` with a reason
  when cancelled. Add new tasks to `PLAN.md` rather than keeping them in mind.
- **Progress**: after every logical step (task closed, important finding, change of
  direction) append an entry to the journal's "Log" section and **overwrite the
  "Resume Point"**. Do not wait for the end of the session: it can break at any
  moment. Test: another agent reading only the "Resume Point" must know what to do
  next.
- **Architecture decision** (technology, format, structure, contract, rejecting an
  alternative) → a new ADR from `templates/adr.md` with `NNNN` = max + 1, plus a row
  in `adr/README.md`. Never make significant decisions silently.
- **Non-trivial knowledge** (workaround, unobvious command, bug cause, research
  result) → a note in `notes/<topic>.md` + a row in `notes/README.md`.
- **Evidence**: a task with a verifiable result (code, build, migration,
  configuration) moves to `[x]` only after a file in `evidence/` per
  `templates/evidence.md` + a row in `evidence/README.md`. Evidence holds output
  excerpts and exit codes, not a retelling. Link it from `PLAN.md`.
- Do not duplicate: the journal links to ADRs and notes instead of restating them.

## 3. Session end (mandatory when work is finished or the user says goodbye)

1. Close the journal: fill in "Outcome", "Open Questions", "Next Steps"; replace the
   "Resume Point" content with "Session finished, see Outcome".
2. Update task statuses in `PLAN.md`.
3. Overwrite `STATE.md` to reflect the actual state (date, "Last session", "Next step").
4. If all stage tasks are done — archive the stage (see below).
5. Tell the user which memory files were updated.

## 4. Stage transition (archiving)

1. Copy `PLAN.md` to `archive/YYYY-MM-DD-<stage-slug>.md` and append a "Stage results"
   section (outcome, deviations from the plan, links to ADRs, journals and evidence).
2. Create a stage-closure evidence file in `evidence/`.
3. Add a row to `archive/README.md`.
4. Create a new `PLAN.md` from `templates/plan.md` (agree the new stage goals with the
   user).
5. Update `STATE.md`.

## Rules

- Dates are ISO `YYYY-MM-DD`; file names are latin, `kebab-case`.
- Journal, ADR and archive entries are never rewritten retroactively; corrections go
  in a new entry. Exception: the journal's "Resume Point".
- Never write secrets, tokens or personal data into `.memory/`.
- `.memory/` is a hidden directory: `rg` and some file trees skip it by default. Use
  `rg --hidden` when searching inside it (`notes/search-hidden-directories.md`).
- Write briefly and factually: memory is read by other agents with limited context.
- Documentation language is English. Exception: the journal is written in the language
  the user communicates in. Code, identifiers and commands stay as they are.

## Directory hygiene

- A new folder or document type in `.memory/` is added only via an ADR, together with
  a row in the memory map in `README.md` and a mention in `AGENTS.md` when it changes
  the startup read.
- One fact, one place; everything else links to it. Duplicating content is forbidden.
- Files are never deleted or renamed retroactively: obsolete material is marked
  (`Superseded`, `Deprecated`, `[-]` with a reason). Deletion requires a reason
  recorded in the session journal.
- Do not create temporary files (`*.tmp`, `*.bak`, `*~`, drafts) in `.memory/`.
- Growing files are split: `STATE.md` ≤ 80 lines, `AGENTS.md` ≤ 40 lines;
  large topics get their own files in `notes/` or `adr/`.
- Only Markdown belongs in the repository; logs, dumps and binary artifacts are not
  committed, evidence contains excerpts only.
