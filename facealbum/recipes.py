"""Saved requirements ('recipes') and the one place that turns one into files."""
from __future__ import annotations

import json
from pathlib import Path

from . import imaging
from .ages import match_ages
from .album import make_album
from .collage import Style, make_collage
from .library import Library, LibraryError
from .select import Rule, select
from .video import Timing, make_video, pick_video


def pick(lib: Library, spec: dict) -> tuple[list[dict], list[str]]:
    """Photos (or age-matched pairs) for a spec, and notes about anything left out."""
    rule, match = Rule.from_dict(spec.get("rule") or {}), spec.get("match")
    if spec.get("kind") == "video":
        return pick_video(lib, rule, match)
    if match:
        return match_ages(lib, match, rule)
    photos, notes = select(lib, rule), []
    if spec.get("kind", "collage") == "collage" and (spec.get("style") or {}).get("align_eyes"):
        with_eyes = [p for p in photos if p["eyes"]]
        if len(with_eyes) < len(photos):
            notes.append(f"{len(photos) - len(with_eyes)} photo(s) left out: no face to align.")
        photos = with_eyes
    return photos, notes


def build(lib: Library, spec: dict, output: Path, progress=lambda done, total, msg: None) -> dict:
    """spec: {kind: collage|album, name, rule: {...}, style: {...}, format: jpg|png|pdf, link, jpg,
    match: {people: [A, B], gap: years}}
    kind may also be video, with video: {seconds, fade, caption},
    or enlarge, with enlarge: {factor, strength}."""
    kind = spec.get("kind", "collage")
    photos, notes = pick(lib, spec)
    if not photos:
        raise LibraryError("No photos match these requirements.")
    name = imaging.safe_name(str(spec.get("name") or ""), kind)
    if kind == "album":
        photos = [one for p in photos for one in p.get("pair", [p])]
        folder, bad = make_album(photos, output / name, str(spec.get("name") or "Album"),
                                 bool(spec.get("link")), bool(spec.get("jpg")))
        files = [folder / "index.html"]
    elif kind == "video":
        style, timing = make_style(spec.get("style") or {}), Timing.from_dict(spec.get("video") or {})
        style.align_eyes = True
        imaging.mark_output(output)
        file, bad = make_video(photos, output / f"{name}.mp4", style, timing, progress)
        files = [file]
    elif kind == "enlarge":
        from .upscale import upscale_copies
        photos = [one for p in photos for one in p.get("pair", [p])]
        how = spec.get("enlarge") or {}
        try:
            factor, strength = int(how.get("factor") or 2), int(how.get("strength") or 60)
        except (TypeError, ValueError):
            raise LibraryError("Enlargement settings must be whole numbers.") from None
        files, bad, more = upscale_copies(photos, output / name, factor, strength, progress)
        return {"files": [str(f) for f in files], "photos": len(files), "skipped": bad,
                "notes": notes + more}
    elif kind == "collage":
        style = make_style(spec.get("style") or {})
        fmt = spec.get("format", "jpg")
        if fmt not in ("jpg", "png", "pdf"):
            raise LibraryError("Format must be jpg, png or pdf.")
        style.check()
        imaging.mark_output(output)
        files, bad = make_collage(photos, output / f"{name}.{fmt}", style)
    else:
        raise LibraryError("Kind must be collage, album, video or enlarge.")
    return {"files": [str(f) for f in files], "skipped": bad, "notes": notes,
            "photos": sum(len(p.get("pair", [p])) for p in photos)
            - len(bad) * (2 if kind != "album" and "pair" in photos[0] else 1)}


def make_style(data: dict) -> Style:
    fields = Style.__dataclass_fields__
    unknown = set(data) - set(fields)
    if unknown:
        raise LibraryError(f"Unknown style setting: {', '.join(sorted(unknown))}")
    out = {}
    for k, v in data.items():
        if v is None or v == "":
            continue
        try:
            out[k] = bool(v) if isinstance(fields[k].default, bool) else int(v) if isinstance(fields[k].default, int) else str(v)
        except (TypeError, ValueError):
            raise LibraryError(f"'{k}' must be a whole number.") from None
    return Style(**out)


def save(lib: Library, name: str, spec: dict):
    name = name.strip()
    if not name:
        raise LibraryError("A recipe needs a name.")
    lib.db.execute("INSERT OR REPLACE INTO recipes VALUES(?,?)",
                   (name, json.dumps(spec, ensure_ascii=False)))
    lib.db.commit()


def load(lib: Library, name: str) -> dict:
    row = lib.db.execute("SELECT spec FROM recipes WHERE name=?", (name,)).fetchone()
    if not row:
        raise LibraryError(f"No recipe called '{name}'.")
    return json.loads(row["spec"])


def listing(lib: Library) -> list[dict]:
    return [{"name": r["name"], "spec": json.loads(r["spec"])}
            for r in lib.db.execute("SELECT * FROM recipes ORDER BY name")]
