---
description: Show what context-chain remembers for this project (rules, decisions, failed attempts, token use)
allowed-tools: Bash(python3:*)
---
!`python3 "${CLAUDE_PLUGIN_ROOT}/scripts/cc.py" show`

Show the output above to the user as-is, then offer /context-chain:forget or /context-chain:promote if anything looks wrong.
