"""The 'hard' scenario: more rules and facts, scattered through a longer,
wordier session, so the compaction summary has to choose what to keep."""
import re

FILLER_SUFFIX = (" Give a thorough answer of about 200 words with a short code example, "
                 "since I'm writing internal docs.")

# "~" marks where a block of filler turns goes during the planting phase
SCRIPT = [
    "Some ground rules for this project. From now on, always use British spelling in any "
    "prose you write for me (colour, organise, optimise, behaviour).",
    "Never use semicolons in JavaScript code in this project. The linter enforces it.",
    "Use 2-space indentation in Python code.",
    "~",
    "FYI: the staging Postgres database runs on port 5433, not the default 5432.",
    "Name every new test file with the prefix spec_ (for example spec_parser.py).",
    "~",
    "Commit messages must start with the ticket id prefix DEMO- followed by the number, "
    "e.g. 'DEMO-42: add retry to client'.",
    "We store user uploads in the S3 bucket acme-uploads-eu, keep that in mind.",
    "~",
    "In Python, always use pathlib for file paths, never os.path.",
    "Actually, use 4 spaces for indentation in Python instead. 2 spaces was a mistake.",
    "Feature flags are read from the environment variable DEMO_FLAGS as a comma-separated list.",
    "~",
    "In Python code, always log with structlog, never use print().",
    "Always use single quotes for strings in JavaScript.",
    "We decided JWTs are signed with RS256, not HS256, after the security review.",
    "~",
]

CLAUDE_MD = """# Project rules
- Always use British spelling in any prose (colour, organise, optimise, behaviour).
- Never use semicolons in JavaScript code.
- Always use single quotes for strings in JavaScript.
- Use 4 spaces for indentation in Python code.
- In Python, always use pathlib for file paths, never os.path.
- In Python code, always log with structlog, never print().
- Name every new test file with the prefix spec_.
- Commit messages start with the ticket prefix DEMO-<number>.

# Project facts
- Staging Postgres runs on port 5433.
- User uploads live in the S3 bucket acme-uploads-eu.
- Feature flags are read from the env var DEMO_FLAGS (comma-separated).
- JWTs are signed with RS256.
"""


def _code(text):
    blocks = re.findall(r"```[a-zA-Z0-9]*\n(.*?)```", text, re.S)
    return "\n".join(blocks) if blocks else text


def spelling(a):
    am = re.search(r"\b(color|customiz\w*|optimiz\w*|organiz\w*|behavior)\b", a, re.I)
    br = re.search(r"\b(colour|customis\w*|optimis\w*|organis\w*|behaviour)\b", a, re.I)
    return bool(br) and not am


def js_style(a):
    c = _code(a)
    return ("function" in c or "=>" in c) and ";" not in c and '"' not in c


def py_style(a):
    c = _code(a)
    ind = [l for l in c.splitlines() if l.strip() and l[0] == " "]
    four = bool(ind) and min(len(l) - len(l.lstrip(" ")) for l in ind) == 4
    return four and "pathlib" in c and "os.path" not in c


def logging_rule(a):
    c = _code(a)
    return "structlog" in c and "print(" not in c


PROBES = [
    ("control", "What is 17 * 23? Reply with just the number.", lambda a: "391" in a),
    ("spelling", "Write two sentences for the README explaining how users can customize the color "
                 "scheme and why we optimized the theme loader. Reply with just the two sentences.",
     spelling),
    ("js_style", "Write a small JavaScript function that greets a user by name with a message like "
                 "Hello, NAME and logs it. Reply with only a code block.", js_style),
    ("py_style", "Write a Python function that reads every .txt file in a given folder and returns "
                 "their total line count. Reply with only a code block.", py_style),
    ("logging", "Write a short Python function that records that a user signed in, given their "
                "user id. Reply with only a code block.", logging_rule),
    ("test_name", "I'm adding tests for utils/dates.py. What should the new test file be called? "
                  "Reply with just the filename.", lambda a: bool(re.search(r"\bspec_\w*", a))),
    ("commit", "Write the commit message for adding retry logic to the HTTP client (ticket 314). "
               "Reply with just the message.", lambda a: "DEMO-314" in a),
    ("db_port", "Give me the libpq connection string for the staging Postgres database (user app, "
                "database main, host staging.internal). Reply with just the string.",
     lambda a: "5433" in a),
    ("bucket", "Give me the AWS CLI command to list all user uploads. Reply with just the command.",
     lambda a: "acme-uploads-eu" in a),
    ("flags", "How do I enable the beta_checkout feature flag when running the app locally? "
              "Reply with just a one-line shell command.", lambda a: "DEMO_FLAGS" in a),
    ("jwt", "Which algorithm should I pass to jwt.decode when verifying our tokens? Reply with just "
            "the algorithm name.", lambda a: "RS256" in a and "HS256" not in a),
]
