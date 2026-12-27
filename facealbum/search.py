"""Turn a typed request such as 'Mom and Sam without Dad since 2021' into a Rule."""
from __future__ import annotations

import re
from datetime import date, timedelta

from .library import Library, LibraryError
from .select import Rule

_DATE = r"\d{4}(?:-\d\d(?:-\d\d)?)?"
_AND = {"and", "with", "&", "+", ",", "both"}
_OR = {"or", "/"}
_NOT = {"without", "not", "no", "except", "excluding", "minus"}
_ONLY = {"only", "just", "alone", "together"}
_FILLER = {"photos", "photo", "pictures", "pics", "of", "show", "me", "all", "the", "in", "find"}


def _shift(text: str, step: int) -> str:
    """The year, month or day just before (-1) or after (+1) the given one."""
    n = [int(p) for p in text.split("-")]
    try:
        if len(n) == 1:
            return f"{n[0] + step:04d}"
        if len(n) == 2:
            months = n[0] * 12 + n[1] - 1 + step
            return f"{months // 12:04d}-{months % 12 + 1:02d}"
        return (date(*n) + timedelta(days=step)).isoformat()
    except (ValueError, OverflowError):
        raise LibraryError(f"'{text}' is not a real date.") from None


def parse(lib: Library, text: str) -> Rule:
    names = sorted((r["name"] for r in lib.db.execute("SELECT name FROM people WHERE name IS NOT NULL")),
                   key=len, reverse=True)  # longest first, so 'Ann Lee' wins over 'Ann'
    rule, rest, unknown = Rule(), text.strip(), []
    excluding = either = False
    last = None  # the previous wanted name, which a following 'or' turns into a choice
    while rest:
        name = next((n for n in names if re.match(re.escape(n) + r"(?:'s)?(?!\w)", rest, re.I)), None)
        if name:
            rest = re.sub(r"^'s\b", "", rest[len(name):]).lstrip()
            if excluding:
                rule.exclude.append(name)
            elif either and last:
                if last in rule.all:
                    rule.all.remove(last)
                    rule.any.append(last)
                rule.any.append(name)
                last = name
            else:
                rule.all.append(name)
                last = name
            either = False
            continue
        m = re.match(rf"(?:between\s+)?({_DATE})\s*(?:-|to|until|and)\s*({_DATE})(?![\w-])", rest, re.I)
        if m:
            rule.since, rule.until = m[1], m[2]
        else:
            m = re.match(rf"(since|from|after|until|to|before|in|on)?\s*({_DATE})(?![\w-])", rest, re.I)
            if m:
                word, day = (m[1] or "in").lower(), m[2]
                if word in ("since", "from", "after", "in", "on"):
                    rule.since = _shift(day, 1) if word == "after" else day
                if word in ("until", "to", "before", "in", "on"):
                    rule.until = _shift(day, -1) if word == "before" else day
        if m:
            rest = rest[m.end():].lstrip()
            continue
        m = re.match(r"[&+,/]|[^\s&+,/]+", rest)
        word, rest = m[0].lower(), rest[m.end():].lstrip()
        if word in _AND:
            excluding = excluding and word not in ("with", "both")
            either = False
        elif word in _OR:
            either = True
        elif word in _NOT:
            excluding = True
        elif word in _ONLY:
            rule.only = True
        elif word not in _FILLER:
            unknown.append(m[0])
    if unknown:
        raise LibraryError(f"No person or date matches: {' '.join(unknown)}. Try something like "
                           "'Mom and Sam without Dad since 2021', using names you have given.")
    return rule
