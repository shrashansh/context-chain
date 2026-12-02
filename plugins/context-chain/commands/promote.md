---
description: Move an instruction into this project's CLAUDE.md so Claude Code keeps it natively
argument-hint: "<#id>"
allowed-tools: Bash(python3:*)
---
!`python3 "${CLAUDE_PLUGIN_ROOT}/scripts/cc.py" promote "$ARGUMENTS"`

Confirm the result above to the user in one short sentence.
