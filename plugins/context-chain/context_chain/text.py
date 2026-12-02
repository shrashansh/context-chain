"""Tokenising and cheap, LLM-free text heuristics."""
from __future__ import annotations

import re

STOP = set(
    """a about above after again against all am an and any are as at be because been
    before being below between both but by can could did do does doing down during each
    few for from further had has have having he her here hers herself him himself his how
    i if in into is it its itself just let me more most my myself no nor not now of off on
    once only or other our ours ourselves out over own same she should so some such than
    that the their theirs them themselves then there these they this those through to too
    under until up very was we were what when where which while who whom why will with
    would you your yours yourself yourselves please ok okay yes yeah thanks thank also
    really like get got make made want need use using used one two thing things way well
    sure lets let's go going im i'm it's dont don't can't cant won't wont isn't
    always never must should shall instead from now on remember rule rules
    tried try trying failed fails failing error errors again
    """.split()
)

WORD = re.compile(r"[A-Za-z_][A-Za-z0-9_\-\./]*|\d+")


def terms(text: str) -> list[str]:
    """Lower-cased content terms. Keeps identifiers like file paths, flags
    and snake_case names intact, since coding chats are full of them."""
    out = []
    for w in WORD.findall(text.lower()):
        w = w.strip(".-/")
        if len(w) < 2 or w in STOP:
            continue
        out.append(w)
    return out


def jaccard(a: set[str], b: set[str]) -> float:
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


# ---- instruction detection ---------------------------------------------

_SENT = re.compile(r"(?<=[.!?\n])\s+")

# Phrases that mark a standing instruction or preference rather than a one-off ask.
_DIRECTIVE = re.compile(
    r"""(
        \balways\b | \bnever\b | \bfrom\ now\ on\b | \bgoing\ forward\b |
        \bfor\ the\ rest\ of\b | \bin\ (?:this|the)\ (?:project|repo|codebase)\b |
        \bmake\ sure\ (?:to|you)\b | \bremember\ (?:to|that)\b | \bdon'?t\ ever\b |
        \bdo\ not\b | \bdon'?t\b | \bavoid\b | \bmust(?:\ not)?\b |
        \bprefer\b | \binstead\ of\b | \b(?:use|switch\ to)\b[^.]*\binstead\b | \bonly\ use\b | \buse\ \S+\ (?:not|instead)\b |
        \bshould\ (?:always|never)\b | \bno\ more\b | \bstop\ (?:using|doing)\b |
        \bthe\ rule\ is\b | \bconvention\b
    )""",
    re.I | re.X,
)

# Directive words that, on their own, are too weak (e.g. "don't worry").
_WEAK_ONLY = re.compile(r"^\s*(?:don'?t|do not)\s+(?:worry|bother|mind|know)\b", re.I)

# Signals that a newer instruction deliberately replaces an older one.
_OVERRIDE = re.compile(
    r"\b(actually|instead|change(?:d)? (?:that|it|this)|switch(?:ed)? to|no longer|"
    r"scratch that|ignore (?:that|what i said)|update:|correction)\b",
    re.I,
)


def split_sentences(text: str) -> list[str]:
    parts = []
    for block in text.splitlines():
        block = block.strip(" -*\t")
        if not block:
            continue
        parts.extend(s.strip() for s in _SENT.split(block) if s.strip())
    return parts


def extract_instructions(text: str, max_len: int = 300) -> list[str]:
    """Pull standing instructions out of a user message.

    Deliberately conservative: a sentence must contain a directive phrase,
    must not be a question, and must name at least one concrete term.
    Code blocks and quoted logs are skipped.
    """
    text = re.sub(r"```.*?```", " ", text, flags=re.S)
    out = []
    for s in split_sentences(text):
        if len(s) > max_len or len(s) < 8:
            continue
        if s.rstrip().endswith("?"):
            continue
        if not _DIRECTIVE.search(s) or _WEAK_ONLY.search(s):
            continue
        if len(terms(s)) < 1:
            continue
        out.append(s)
    return out


def is_override(text: str) -> bool:
    return bool(_OVERRIDE.search(text))


def snippet(text: str, limit: int) -> str:
    text = " ".join(text.split())
    return text if len(text) <= limit else text[: limit - 1].rstrip() + "…"


# ---- decisions and project facts -----------------------------------------

_DECISION = re.compile(
    r"""(
        \bwe\ (?:have\ )?(?:decided|chose|agreed|settled\ on|went\ with|picked)\b |
        \b(?:decision|decided)\s*: | \blet'?s\ go\ with\b | \bwe'?ll\ use\b | \bwe\ use\b |
        \b(?:is|are)\ (?:stored|kept|located|hosted|deployed)\ (?:in|on|at)\b |
        \b(?:runs|listens|lives)\ (?:on|in|at)\b | \b(?:is|are)\ read\ from\b | \bsigned\ with\b |
        \bthe\ (?:\w+\ )?(?:bucket|database|db|port|endpoint|host|env(?:ironment)?\ var(?:iable)?|
                         region|queue|table|branch|url|domain)\ (?:is|are)\b |
        \bwe\ store\b | \bwe\ keep\b | \bfyi\b | \bfor\ (?:the\ )?record\b
    )""",
    re.I | re.X,
)


def _has_distinctive(s: str) -> bool:
    return any(any(c in t for c in "._/-") or any(c.isdigit() for c in t) or len(t) >= 9
               for t in terms(s))


def extract_decisions(text: str, max_len: int = 300) -> list[str]:
    """Project facts and decisions ("staging runs on port 5433", "we chose
    RS256"). Must name something concrete, so chit-chat doesn't qualify."""
    text = re.sub(r"```.*?```", " ", text, flags=re.S)
    out = []
    for s in split_sentences(text):
        if not (8 <= len(s) <= max_len) or s.rstrip().endswith("?"):
            continue
        if _DECISION.search(s) and _has_distinctive(s) and not _DIRECTIVE.search(s):
            out.append(s)
    return out


# ---- paths cited in memories ----------------------------------------------

_PATH = re.compile(r"(?<![\w@:/.])((?:[\w.-]+/)+[\w.-]+|[\w-]+\.(?:py|js|ts|tsx|jsx|go|rs|rb|java|"
                   r"kt|c|h|cpp|cs|php|sql|sh|ya?ml|json|toml|md|ini|cfg|env|lock))\b")


def cited_paths(text: str) -> list[str]:
    return list(dict.fromkeys(m.strip("./") for m in _PATH.findall(text) if "://" not in m))


# ---- secret redaction ------------------------------------------------------

_SECRETS = [
    re.compile(r"AKIA[0-9A-Z]{16}"),                                   # AWS access key id
    re.compile(r"\b(?:ghp|gho|ghu|ghs|ghr|github_pat)_[A-Za-z0-9_]{20,}"),  # GitHub tokens
    re.compile(r"\bsk-(?:ant-|proj-|live_|test_)?[A-Za-z0-9_\-]{20,}"),   # OpenAI/Anthropic/Stripe style
    re.compile(r"\bxox[abprs]-[A-Za-z0-9-]{10,}"),                      # Slack
    re.compile(r"\bAIza[0-9A-Za-z_\-]{35}"),                            # Google API key
    re.compile(r"\beyJ[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}"),  # JWT
    re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----.*?-----END [A-Z ]*PRIVATE KEY-----", re.S),
    re.compile(r"(?i)\b(password|passwd|pwd|secret|api[_-]?key|token|auth)\b(\s*[:=]\s*)(['\"]?)[^\s'\"]{6,}\3"),
    re.compile(r"(?i)\b[a-z][a-z0-9+.-]*://[^\s:/@]+:([^\s@/]{3,})@"),     # creds in URLs
]


def redact(text: str) -> str:
    """Remove credentials before anything is written to disk."""
    for i, pat in enumerate(_SECRETS):
        if i == 7:
            text = pat.sub(lambda m: f"{m.group(1)}{m.group(2)}[REDACTED]", text)
        elif i == 8:
            text = pat.sub(lambda m: m.group(0).replace(m.group(1), "[REDACTED]"), text)
        else:
            text = pat.sub("[REDACTED]", text)
    return text
