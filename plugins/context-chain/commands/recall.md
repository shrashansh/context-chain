---
description: Search everything context-chain stored for this project
argument-hint: "<query>"
allowed-tools: Bash(python3:*)
---
!`python3 "${CLAUDE_PLUGIN_ROOT}/scripts/cc.py" search "$ARGUMENTS"`

Use the matches above to answer the user's question about earlier work. Say which turn each fact comes from.
