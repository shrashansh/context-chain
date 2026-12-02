---
description: Store a rule or project decision so it carries over to future sessions
argument-hint: "<rule or decision>"
allowed-tools: Bash(python3:*)
---
!`python3 "${CLAUDE_PLUGIN_ROOT}/scripts/cc.py" remember "$ARGUMENTS"`

Confirm the result above to the user in one short sentence.
