# Searching inside `.memory/`

`.memory/` starts with a dot, so tools that ignore hidden files skip it by default.
This is the known cost of the layout this template uses.

## What skips it by default

| Tool | Behaviour |
|------|-----------|
| `rg` (ripgrep) | skips hidden files and directories |
| `fd` | skips hidden entries |
| `grep -r` | includes them |
| `find .` | includes them |
| `ls` | hides it; `ls -a` shows it |
| most editors | hide dot-entries unless "show hidden files" is on |

## Commands

```bash
rg --hidden "Superseded" .memory/        # search memory, including dot-dirs
rg --hidden -g '!.git/*' "TODO" .memory/ # same, excluding .git if present
find .memory -name '*.md' | sort         # list every memory file
ls -a .memory                            # see the top level
```

## Why this is acceptable

The agent protocol in `.memory/PROTOCOL.md` names exact paths (`STATE.md`, `PLAN.md`,
`adr/README.md`, the last journal file), so session startup never depends on search.
Ad-hoc search inside memory is rare and the flag is easy to add.
