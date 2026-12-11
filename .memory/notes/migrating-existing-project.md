# Migrating a project that already has agent history

How to adopt `.memory/` in a repository that already carries instructions, notes and
handoffs from previous agents. Principle: **do not import history — draw a line.**
The system's value is that startup reads a small volume; a bulk import destroys
exactly that.

## 1. Inventory (one session, read-only)

Collect every file agents read: `AGENTS.md`, `CLAUDE.md`, `GEMINI.md`,
`.cursor/rules/*`, `.github/copilot-instructions.md`, `.claude/commands`, `docs/`,
`README`, `CONTRIBUTING`, old handoff files, scattered notes. For each record:
current / stale / duplicate / historical rationale.

## 2. Resolve conflicts

In a repository touched by several agents the "history" is often several
incompatible rule sets: different build commands, styles, prohibitions. The main
output of the inventory is **one canon**. Record conflict resolutions in an ADR so
they are not reopened.

## 3. Bootstrap without overwriting

Do not run the new-project `cp -R template/. ...` command in an existing repository:
it overwrites same-named files, including `AGENTS.md`. Copy the starter into a new
temporary directory instead, then merge files selectively into the repository:

- if `AGENTS.md` exists, keep its text and sections in place. Add only the missing
  pointer to `.memory/PROTOCOL.md` and the missing invariants from the starter.
  Confirm in the diff that this edit only adds the needed instructions;
- if `AGENTS.md` is absent, use the starter file and fill its `## Project` section;
- if `CLAUDE.md` or `GEMINI.md` contains unique instructions, merge them into
  `AGENTS.md` and remove the duplicate file or symlink; do not create replacement
  compatibility symlinks;
- tool-specific material (MCP, hooks, slash commands) is either moved into
  `AGENTS.md` or kept as a separate addendum that links to it — decide explicitly.

## 4. Sort what is true now into the layers

| Existing material | Destination |
|---|---|
| current conventions, stack, commands | existing sections in `AGENTS.md` or linked documentation |
| what we are doing now | `PLAN.md` — one stage, not the whole backlog; the rest stays in issues |
| where we are | `STATE.md` — written after the inventory |
| why it is so (active decisions) | ADR — only decisions that will be relitigated; no backfill |
| how we got here | `journal/` — only from the adoption day; old logs are not imported |
| proof | `evidence/` — only for tasks done after adoption |

## 5. Legacy index

Keep one file, `notes/legacy-sources.md`: `source → status (authoritative / merged
into X / superseded / historical) → where it lives`. Do not delete or rewrite old
documents; a misleading one gets a "Superseded by …" header. Link the index from
`STATE.md`.

## Do not

- copy old journals or chats into `journal/` — they drown the startup read and break
  "one fact, one place";
- write ADRs retroactively for every historical decision — only for those that drive
  today's code;
- translate the old documentation wholesale during migration — translate on touch;
- reconstruct the chronology: `git log` already holds it.

## Shape of the work

Adoption is stage 0 of the new system: `PLAN.md` with "inventory → merge
instructions → legacy index → first canon in an ADR", a journal from that day, and
`STATE.md` filled after the inventory.
