# Project memory (`.memory/`)

A tool-independent system for tracking state, plans, decisions and logs.
The agent workflow is `PROTOCOL.md`, reached from the root `AGENTS.md`; this file
covers the layout and conventions.

The directory is dot-prefixed on purpose: memory is project internals, not product
documentation. Tools that skip hidden paths need `--hidden` — see
`notes/search-hidden-directories.md`.

```
.memory/
├── README.md          ← this file
├── PROTOCOL.md        ← agent workflow: init, progress, session end, archiving
├── STATE.md           ← "where we are now" snapshot (overwritten)
├── PLAN.md            ← active plan for the current stage
├── adr/               ← architecture decisions
│   ├── README.md      ← ADR index
│   └── NNNN-<slug>.md
├── journal/           ← session log, one file per session
│   └── YYYY-MM-DD-<slug>.md
├── notes/             ← technical notes by topic
│   ├── README.md      ← notes index
│   └── <topic>.md
├── evidence/          ← proof of task completion
│   ├── README.md      ← rules and index
│   └── YYYY-MM-DD-<task-slug>.md
├── archive/           ← completed stages
│   ├── README.md      ← stage index
│   └── YYYY-MM-DD-<stage-slug>.md
└── templates/         ← templates: plan, session, adr, note, evidence, stage-archive
```

## Memory layers

| Layer     | Question it answers                | Lifecycle                          | Read at startup     |
|-----------|------------------------------------|------------------------------------|---------------------|
| STATE     | Where are we now?                  | Overwritten every session          | Always              |
| PLAN      | What do we do next?                | Lives for one stage, then archived | Always              |
| ADR       | Why is it built this way?          | Append-only, statuses change       | Index — always      |
| journal   | What happened during the session?  | Append-only                        | Last file           |
| ↳ "Resume Point" | Where to resume a broken session? | Overwritten after every step     | In the last journal |
| notes     | How to do X / why does Y break?    | Editable                           | On demand           |
| evidence  | What proves the task is done?      | Append-only                        | On demand           |
| archive   | What happened in earlier stages?   | Append-only                        | On demand           |

Principle: at startup the agent reads a small volume (PROTOCOL + STATE + PLAN + ADR
index + last journal); everything else is reached by links. That is why `STATE.md`
stays short (≤ 80 lines) and `PLAN.md` holds only the current stage.

## Task statuses in PLAN.md

- `[ ]` — not started
- `[~]` — in progress
- `[x]` — done
- `[-]` — cancelled (with a reason)
- `[!]` — blocked (with a reason)

## ADR statuses

`Proposed` → `Accepted` → (`Deprecated` | `Superseded by NNNN`).
An accepted ADR is never rewritten; on reconsideration a new ADR is created and only
the status field of the old one changes.

## Language

Documentation, ADRs, plans, notes and evidence are written in English.
The journal body is written in the language the user communicates in; journal headings
stay in English so the protocol can check the structure in any language.
