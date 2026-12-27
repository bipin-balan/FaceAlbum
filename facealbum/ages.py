"""Pair photos of two people taken when they were about the same age."""
from __future__ import annotations

import re
from bisect import bisect_left
from dataclasses import replace
from datetime import date

from .library import Library, LibraryError
from .select import Rule, select

YEAR = 365.2425


def parse_date(text: str) -> date:
    """2015, 2015-06 or 2015-06-20. Missing parts become the middle of the period."""
    m = re.fullmatch(r"(\d{4})(?:-(\d\d))?(?:-(\d\d))?", str(text).strip())
    try:
        if not m:
            raise ValueError
        return date(int(m[1]), int(m[2] or 7), int(m[3] or (15 if m[2] else 1)))
    except ValueError:
        raise LibraryError(f"'{text}' is not a date. Use 2015, 2015-06 or 2015-06-20.") from None


def _describe(name, birthday, day, exact):
    if not exact:
        return f"{name}, about {max(0, round((day - birthday).days / YEAR))}"
    # Whole calendar months, so a photo taken on a birthday shows the new age.
    months = (day.year - birthday.year) * 12 + day.month - birthday.month - (day.day < birthday.day)
    months = max(0, months)
    return f"{name}, {months} months" if months < 24 else f"{name}, {months // 12} y {months % 12} m"


def _with_face(photos, name, notes):
    """Name tags alone are not enough here: these layouts need to see the face."""
    seen = [p for p in photos if p["eyes"]]
    if len(seen) < len(photos):
        notes.append(f"{len(photos) - len(seen)} photo(s) of {name} left out: no face was found.")
    return seen


def dated_photos(lib: Library, key: str, rule: Rule, notes: list) -> list[tuple[float, dict]]:
    """One person's photos, oldest first, captioned with their age (or the year if the birth
    date isn't known). Photos whose date is only a guess are left out."""
    pid = lib.find_person(key)
    if lib.db.execute("SELECT born FROM people WHERE id=?", (pid,)).fetchone()["born"]:
        out = _aged(lib, key, rule, notes)
        for _, p in out:
            age = p["caption"].split(", ", 1)[1]
            p["caption"] = age.capitalize() if "month" in age or "about" in age else f"Age {age.split()[0]}"
        return out
    out, name = [], lib.label(pid)
    found = _with_face(select(lib, replace(rule, all=[f"#{pid}"], any=[], limit=0, sort="date")), name, notes)
    for p in found:
        if p["taken_src"] != "file":
            day = date.fromisoformat(p["taken"][:10])
            out.append((day.toordinal() / YEAR, {**p, "caption": p["taken"][:4]}))
    if len(out) < len(found):
        notes.append(f"{len(found) - len(out)} photo(s) of {name} left out: the date taken is unknown.")
    return out


def _aged(lib: Library, key: str, rule: Rule, notes: list) -> list[tuple[float, dict]]:
    pid = lib.find_person(key)
    name = lib.label(pid)
    born = lib.db.execute("SELECT born FROM people WHERE id=?", (pid,)).fetchone()["born"]
    if not born:
        raise LibraryError(f"Add a birth date for {name} first.")
    birthday, out, undated, before = parse_date(born), [], 0, 0
    found = select(lib, replace(rule, all=[f"#{pid}"], any=[], limit=0, sort="date"))
    for p in _with_face(found, name, notes):
        if p["taken_src"] == "file":
            undated += 1
            continue
        day = date.fromisoformat(p["taken"][:10])
        age = (day - birthday).days / YEAR
        if age < (0 if len(born) > 4 and p["taken_src"] != "year" else -0.6):
            before += 1
            continue
        exact = len(born) > 4 and p["taken_src"] != "year"
        out.append((max(0.0, age), {**p, "caption": _describe(name, birthday, day, exact)}))
    if undated:
        notes.append(f"{undated} photo(s) of {name} left out: the date taken is unknown.")
    if before:
        notes.append(f"{before} photo(s) of {name} left out: dated before {name} was born.")
    return sorted(out, key=lambda t: (t[0], t[1]["path"]))


def match_ages(lib: Library, match: dict, rule: Rule) -> tuple[list[dict], list[str]]:
    """Closest-age pairs, youngest first. match: {people: [A, B], gap: years}"""
    people = match.get("people") or []
    if len(people) != 2 or lib.find_person(people[0]) == lib.find_person(people[1]):
        raise LibraryError("Choose two different people to match by age.")
    if rule.all or rule.any:
        raise LibraryError("Age matching picks the people itself; clear the other people choices.")
    try:
        gap = float(match.get("gap", 1))
    except (TypeError, ValueError):
        raise LibraryError("The age gap must be a number of years.") from None
    if not 0 <= gap <= 50:
        raise LibraryError("The age gap must be from 0 to 50 years.")
    notes: list[str] = []
    a, b = (_aged(lib, p, rule, notes) for p in people)

    ages_b, options = [t[0] for t in b], []
    for i, (age, photo) in enumerate(a):
        at = bisect_left(ages_b, age)
        for j in range(max(0, at - 10), min(len(b), at + 10)):
            if abs(ages_b[j] - age) <= gap and b[j][1]["id"] != photo["id"]:
                options.append((abs(ages_b[j] - age), i, j))
    used_a, used_b, pairs = set(), set(), []
    for _, i, j in sorted(options):  # closest ages first, each photo used once
        if i not in used_a and j not in used_b:
            used_a.add(i)
            used_b.add(j)
            pairs.append((a[i][0], {"pair": [a[i][1], b[j][1]]}))
    pairs = [p for _, p in sorted(pairs, key=lambda t: t[0])]
    if not pairs:
        raise LibraryError(" ".join([f"No photos within {gap:g} year(s) of the same age."] + notes))
    most = max(1, rule.limit // 2) if rule.limit else len(pairs)
    if most < len(pairs):  # spread the choice across the whole age range
        pairs = [pairs[round(k * (len(pairs) - 1) / max(1, most - 1))] for k in range(most)]
    return pairs, notes
