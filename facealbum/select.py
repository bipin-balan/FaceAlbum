"""Choose photos by who is in them and when they were taken."""
from __future__ import annotations

import random
import re
from dataclasses import asdict, dataclass, field, fields

from .library import Library, LibraryError


@dataclass
class Rule:
    """Every condition that is set must hold. Names are not case-sensitive."""
    all: list[str] = field(default_factory=list)      # everyone here must be in the photo
    any: list[str] = field(default_factory=list)      # at least one of these
    exclude: list[str] = field(default_factory=list)  # none of these
    only: bool = False                                # nobody else in the photo
    since: str = ""                                   # YYYY, YYYY-MM or YYYY-MM-DD
    until: str = ""                                   # same, inclusive
    min_people: int = 0
    max_people: int = 0                               # 0 means no limit
    folder: str = ""                                  # text the photo's path must contain
    orientation: str = ""                             # landscape, portrait or square
    sort: str = "date"                                # date, newest, faces (largest) or random
    limit: int = 0
    seed: int = 1                                     # makes random order repeatable
    keep_duplicates: bool = False

    @classmethod
    def from_dict(cls, data: dict) -> "Rule":
        known = {f.name: f for f in fields(cls)}
        unknown = set(data) - set(known)
        if unknown:
            raise LibraryError(f"Unknown setting: {', '.join(sorted(unknown))}")
        out = {}
        for k, v in data.items():
            default = getattr(cls(), k)
            if v is None or v == "":
                continue
            if isinstance(default, list):
                if not isinstance(v, list):
                    raise LibraryError(f"'{k}' must be a list of names.")
                out[k] = [str(x) for x in v if str(x).strip()]
            elif isinstance(default, bool):
                out[k] = bool(v)
            elif isinstance(default, int):
                try:
                    out[k] = int(v)
                except (TypeError, ValueError):
                    raise LibraryError(f"'{k}' must be a whole number.") from None
                if out[k] < 0:
                    raise LibraryError(f"'{k}' can't be negative.")
            else:
                out[k] = str(v).strip()
        return cls(**out)

    def to_dict(self) -> dict:
        blank = asdict(Rule())
        return {k: v for k, v in asdict(self).items() if v != blank[k]}


def _check_date(text, label):
    if text and not re.fullmatch(r"\d{4}(-(0[1-9]|1[0-2])(-(0[1-9]|[12]\d|3[01]))?)?", text):
        raise LibraryError(f"'{label}' must look like 2023, 2023-07 or 2023-07-15.")


def select(lib: Library, rule: Rule) -> list[dict]:
    """Matching photos, each with 'focus': boxes of the faces a crop should keep."""
    _check_date(rule.since, "since")
    _check_date(rule.until, "until")
    if rule.sort not in ("date", "newest", "faces", "random"):
        raise LibraryError("Sort must be date, newest, faces or random.")
    if rule.orientation not in ("", "landscape", "portrait", "square"):
        raise LibraryError("Orientation must be landscape, portrait or square.")
    need = {lib.find_person(n) for n in rule.all}
    some = {lib.find_person(n) for n in rule.any}
    ban = {lib.find_person(n) for n in rule.exclude}
    wanted = need | some
    if rule.only and not wanted:
        raise LibraryError("'Only' needs at least one chosen person.")

    faces: dict[int, list] = {}
    for f in lib.db.execute("SELECT * FROM faces"):
        faces.setdefault(f["photo_id"], []).append(f)

    tags: dict[int, set] = {}
    for t in lib.db.execute("SELECT photo_id, person_id FROM tags"):
        tags.setdefault(t["photo_id"], set()).add(t["person_id"])

    out, seen = [], set()
    for p in lib.db.execute("SELECT * FROM photos WHERE error IS NULL ORDER BY taken, path"):
        # Ignored faces still count as people: hiding a stranger doesn't remove them from a photo.
        fs = faces.get(p["id"], [])
        who = {f["person_id"] for f in fs if f["person_id"] is not None}
        extra = tags.get(p["id"], set()) - who  # tagged by name, with no face found
        who |= extra
        if not need <= who or (some and not some & who) or ban & who:
            continue
        if rule.only and (extra - wanted or any(f["person_id"] not in wanted for f in fs)):
            continue
        if len(fs) + len(extra) < rule.min_people or (
                rule.max_people and len(fs) + len(extra) > rule.max_people):
            continue
        if rule.since and p["taken"][:len(rule.since)] < rule.since:
            continue
        if rule.until and p["taken"][:len(rule.until)] > rule.until:
            continue
        if rule.folder and rule.folder.lower() not in p["path"].lower():
            continue
        ratio = p["width"] / p["height"]
        shape = "landscape" if ratio > 1.05 else "portrait" if ratio < 0.95 else "square"
        if rule.orientation and shape != rule.orientation:
            continue
        if not rule.keep_duplicates and p["sha"] in seen:
            continue
        seen.add(p["sha"])
        chosen = [f for f in fs if f["person_id"] in wanted]
        if not chosen and not wanted:  # never frame someone else in place of a chosen person
            chosen = [f for f in fs if f["person_id"] is not None] or fs
        # Eye alignment follows the largest of the chosen faces.
        main = max(chosen, key=lambda f: f["w"] * f["h"], default=None)
        out.append({"id": p["id"], "path": p["path"], "taken": p["taken"], "sha": p["sha"],
                    "taken_src": p["taken_src"],
                    "eyes": main and tuple(main[k] for k in ("ex1", "ey1", "ex2", "ey2", "w")),
                    "width": p["width"], "height": p["height"],
                    "people": sorted(lib.label(i) for i in who),
                    "focus": [(f["x"], f["y"], f["w"], f["h"]) for f in chosen]})

    if rule.sort == "newest":
        out.reverse()
    elif rule.sort == "faces":
        out.sort(key=lambda p: -max((b[2] * b[3] for b in p["focus"]), default=0))
    elif rule.sort == "random":
        random.Random(rule.seed).shuffle(out)
    return out[:rule.limit] if rule.limit else out
