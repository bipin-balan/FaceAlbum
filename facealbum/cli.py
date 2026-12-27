"""Command line interface."""
from __future__ import annotations

import argparse
import sqlite3
import sys
from pathlib import Path

from . import __version__, recipes
from .album import organize
from .collage import LAYOUTS, SIZES
from .library import DEFAULT_THRESHOLD, Library, LibraryError
from .search import parse
from .select import Rule, select

HOME = Path(__file__).resolve().parent.parent


def _rule_args(p):
    g = p.add_argument_group("which photos (all conditions must hold)")
    g.add_argument("--all", nargs="+", default=[], metavar="NAME", help="everyone listed is in the photo")
    g.add_argument("--any", nargs="+", default=[], metavar="NAME", help="at least one of these is")
    g.add_argument("--exclude", nargs="+", default=[], metavar="NAME", help="none of these are")
    g.add_argument("--only", action="store_true", help="nobody besides the people listed")
    g.add_argument("--since", default="", metavar="DATE", help="2023, 2023-07 or 2023-07-15")
    g.add_argument("--until", default="", metavar="DATE", help="inclusive")
    g.add_argument("--min-people", type=int, default=0, metavar="N")
    g.add_argument("--max-people", type=int, default=0, metavar="N")
    g.add_argument("--folder", default="", help="text the photo's path must contain")
    g.add_argument("--orientation", default="", choices=["landscape", "portrait", "square"])
    g.add_argument("--sort", default="date", choices=["date", "newest", "faces", "random"])
    g.add_argument("--limit", type=int, default=0, metavar="N")
    g.add_argument("--keep-duplicates", action="store_true")


def _rule(a) -> dict:
    return Rule.from_dict({k: getattr(a, k) for k in Rule.__dataclass_fields__ if hasattr(a, k)}).to_dict()


def parser():
    ap = argparse.ArgumentParser(prog="facealbum", description="Group photos by the people in them, "
                                 "then make albums and collages. Your originals are never changed.")
    ap.add_argument("--version", action="version", version=__version__)
    ap.add_argument("--library", default=str(HOME / "library"), help="where the index is kept")
    ap.add_argument("--output", default=str(HOME / "output"), help="where albums and collages go")
    sub = ap.add_subparsers(dest="cmd")

    p = sub.add_parser("web", help="open the app in your browser (the default)")
    p.add_argument("--port", type=int, default=8765)
    p.add_argument("--no-browser", action="store_true")
    p = sub.add_parser("scan", help="index folders; run again any time to pick up changes")
    p.add_argument("folders", nargs="+")
    p.add_argument("--threshold", type=float, default=DEFAULT_THRESHOLD)
    p.add_argument("--workers", type=int)
    p = sub.add_parser("regroup", help="redo automatic grouping; confirmed faces stay put")
    p.add_argument("--threshold", type=float, default=DEFAULT_THRESHOLD,
                   help="higher = stricter; default %(default)s")
    sub.add_parser("people", help="list people")
    p = sub.add_parser("name", help="name a group, e.g. name 3 Mom")
    p.add_argument("person")
    p.add_argument("name")
    p = sub.add_parser("search", help='find photos by typing names, e.g. search "Mom and Sam since 2021"')
    p.add_argument("text", nargs="+")
    for cmd, about in (("tag", "say someone is in these photos, even if no face was found"),
                       ("untag", "take back a name added with 'tag'")):
        p = sub.add_parser(cmd, help=about)
        p.add_argument("name")
        p.add_argument("files", nargs="+")
    p = sub.add_parser("born", help="set a birth date, for age matching, e.g. born Sam 2015-06-20")
    p.add_argument("person")
    p.add_argument("date", help="2015, 2015-06 or 2015-06-20; use '' to clear")
    p = sub.add_parser("set-date", help="correct when photos were taken (index only, files untouched)")
    p.add_argument("date", help="1987, 1987-06 or 1987-06-20")
    p.add_argument("files", nargs="+")
    p = sub.add_parser("find", help="list matching photos")
    _rule_args(p)
    p = sub.add_parser("collage", help="make a collage")
    p.add_argument("name")
    _rule_args(p)
    p.add_argument("--layout", choices=LAYOUTS, default="mosaic")
    p.add_argument("--size", default="landscape", help=f"{', '.join(SIZES)} or WIDTHxHEIGHT")
    p.add_argument("--title", default="")
    p.add_argument("--background", default="white")
    p.add_argument("--gap", type=int, default=24)
    p.add_argument("--per-page", type=int, default=20)
    p.add_argument("--seed", type=int, default=1, help="change for a different random arrangement")
    p.add_argument("--match-age", nargs=2, metavar=("A", "B"), help="pair two people at similar ages")
    p.add_argument("--age-gap", type=float, default=1, metavar="YEARS", help="default %(default)s")
    p.add_argument("--align-eyes", action="store_true",
                   help="put the eyes at the same spot, size and angle in every photo")
    p.add_argument("--eye-x", type=int, default=50, metavar="PCT", help="0 left, 100 right")
    p.add_argument("--eye-y", type=int, default=50, metavar="PCT", help="0 top, 100 bottom")
    p.add_argument("--eye-size", type=int, default=22, metavar="PCT", help="larger = closer crop")
    p.add_argument("--upscale", action="store_true", help="AI-sharpen small photos that must be enlarged (slower)")
    p.add_argument("--upscale-strength", type=int, default=60, metavar="PCT", help="lower looks more natural")
    p.add_argument("--format", choices=["jpg", "png", "pdf"], default="jpg")
    p.add_argument("--save", action="store_true", help="also save as a recipe under this name")
    p = sub.add_parser("video", help="show someone growing up: eyes stay put, photos fade by age")
    p.add_argument("name")
    _rule_args(p)
    p.add_argument("--match-age", nargs=2, metavar=("A", "B"), help="two people side by side at similar ages")
    p.add_argument("--age-gap", type=float, default=1, metavar="YEARS", help="default %(default)s")
    p.add_argument("--seconds", type=float, default=1.2, help="time each photo stays; default %(default)s")
    p.add_argument("--fade", type=float, default=0.8, help="time to turn into the next; default %(default)s")
    p.add_argument("--caption", choices=["age", "date", "none"], default="age")
    p.add_argument("--size", default="square", help="square, landscape, portrait or WIDTHxHEIGHT")
    p.add_argument("--title", default="")
    p.add_argument("--eye-x", type=int, default=50, metavar="PCT", help="0 left, 100 right")
    p.add_argument("--eye-y", type=int, default=50, metavar="PCT", help="0 top, 100 bottom")
    p.add_argument("--eye-size", type=int, default=22, metavar="PCT", help="larger = closer crop")
    p.add_argument("--upscale", action="store_true", help="AI-sharpen small photos that must be enlarged (slower)")
    p.add_argument("--upscale-strength", type=int, default=60, metavar="PCT", help="lower looks more natural")
    p.add_argument("--save", action="store_true", help="also save as a recipe under this name")
    p = sub.add_parser("upscale", help="save sharper, larger copies of matching photos")
    p.add_argument("name", help="folder name for the copies")
    _rule_args(p)
    p.add_argument("--files", nargs="+", default=[], help="enlarge these files instead of matching photos")
    p.add_argument("--factor", type=int, choices=[2, 3, 4], default=2)
    p.add_argument("--strength", type=int, default=60, metavar="PCT", help="lower looks more natural")
    p = sub.add_parser("album", help="make an album folder with a gallery page")
    p.add_argument("name")
    _rule_args(p)
    p.add_argument("--link", action="store_true", help="hard-link instead of copying, to save space")
    p.add_argument("--jpg", action="store_true", help="save HEIC and TIFF copies as JPG, for sharing")
    p.add_argument("--save", action="store_true", help="also save as a recipe under this name")
    p = sub.add_parser("run", help="run a saved recipe again; without a name, list them")
    p.add_argument("recipe", nargs="?")
    p = sub.add_parser("organize", help="copy photos into one folder per person")
    p.add_argument("dest", nargs="?", help="default: 'People' in the output folder")
    p.add_argument("--by-year", action="store_true")
    p.add_argument("--link", action="store_true", help="hard-link instead of copying, to save space")
    p.add_argument("--jpg", action="store_true", help="save HEIC and TIFF copies as JPG, for sharing")
    p.add_argument("--include-unnamed", action="store_true")
    return ap


def _photo_ids(lib, files) -> list[int]:
    ids = []
    for f in files:
        row = lib.db.execute("SELECT id FROM photos WHERE path=? COLLATE NOCASE",
                             (str(Path(f).expanduser().resolve()),)).fetchone()
        if not row:
            raise LibraryError(f"Not in the library: {f}. Scan its folder first.")
        ids.append(row["id"])
    return ids


def _progress(done, total, msg):
    if total and done and (done % 20 == 0 or done == total):
        print(f"  {done}/{total}  {msg}", flush=True)


def _report(result):
    print(f"Used {result['photos']} photos. Created:")
    for f in result["files"]:
        print(" ", f)
    for note in result["notes"]:
        print("  note:", note)
    for f in result["skipped"]:
        print("  skipped (could not open):", f)


def main(argv=None) -> int:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(errors="replace")  # names the console can't show must not crash it
    a = parser().parse_args(argv)
    output = Path(a.output).expanduser().resolve()
    try:
        if a.cmd in (None, "web"):
            from .web import serve
            serve(Path(a.library), output, getattr(a, "port", 8765), not getattr(a, "no_browser", False))
            return 0
        lib = Library(a.library)
        if a.cmd == "scan":
            s = lib.scan(a.folders, workers=a.workers, threshold=a.threshold, progress=_progress)
            print(f"{s['found']} photos: {s['new']} indexed, {s['unchanged']} unchanged, {s['moved']} moved, "
                  f"{s['removed']} removed, {s['failed']} unreadable.\n{s['faces']} new faces; "
                  f"{s['matched']} matched to known people, {s['new_groups']} new groups.")
        elif a.cmd == "regroup":
            s = lib.group(a.threshold, reset=True)
            print(f"{s['matched']} faces matched, {s['new_groups']} new groups.")
        elif a.cmd == "people":
            for p in lib.people():
                print(f"#{p['id']:<5} {p['name'] or '(no name)':<28} {p['photos']} photos")
        elif a.cmd == "name":
            pid = lib.rename(lib.find_person(a.person), a.name)
            print(f"#{pid} is now {lib.label(pid)}.")
        elif a.cmd == "born":
            lib.set_born(lib.find_person(a.person), a.date)
            print("Saved.")
        elif a.cmd == "set-date":
            print(f"Updated {lib.set_taken(_photo_ids(lib, a.files), a.date)} photo(s).")
        elif a.cmd == "tag":
            pid = lib.tag_photos(_photo_ids(lib, a.files), a.name)
            print(f"Tagged {lib.label(pid)}.")
        elif a.cmd == "untag":
            lib.untag_photos(_photo_ids(lib, a.files), lib.find_person(a.name))
            print("Removed.")
        elif a.cmd in ("find", "search"):
            found = select(lib, parse(lib, " ".join(a.text)) if a.cmd == "search" else Rule.from_dict(_rule(a)))
            for p in found:
                print(p["taken"][:10], p["path"], "|", ", ".join(p["people"]))
            print(f"{len(found)} photos")
        elif a.cmd in ("collage", "album", "video"):
            spec = {"kind": a.cmd, "name": a.name, "rule": _rule(a)}
            if a.cmd == "collage":
                spec["format"] = a.format
                spec["style"] = {k: getattr(a, k) for k in
                                 ("layout", "size", "title", "background", "gap", "per_page", "seed",
                                  "align_eyes", "eye_x", "eye_y", "eye_size",
                                  "upscale", "upscale_strength")}
                if a.match_age:
                    spec["match"] = {"people": a.match_age, "gap": a.age_gap}
                spec["rule"]["seed"] = a.seed
            elif a.cmd == "video":
                spec["style"] = {k: getattr(a, k) for k in ("size", "title", "eye_x", "eye_y", "eye_size",
                                                           "upscale", "upscale_strength")}
                spec["video"] = {k: getattr(a, k) for k in ("seconds", "fade", "caption")}
                if a.match_age:
                    spec["match"] = {"people": a.match_age, "gap": a.age_gap}
            else:
                spec["link"], spec["jpg"] = a.link, a.jpg
            _report(recipes.build(lib, spec, output, _progress))
            if a.save:
                recipes.save(lib, a.name, spec)
        elif a.cmd == "upscale":
            if a.files:
                from .imaging import safe_name
                from .upscale import upscale_copies
                files, bad, notes = upscale_copies([{"path": f} for f in a.files],
                                                   output / safe_name(a.name), a.factor, a.strength, _progress)
                _report({"files": files, "photos": len(files), "skipped": bad, "notes": notes})
            else:
                _report(recipes.build(lib, {"kind": "enlarge", "name": a.name, "rule": _rule(a), "enlarge":
                                      {"factor": a.factor, "strength": a.strength}}, output, _progress))
        elif a.cmd == "run":
            if a.recipe:
                _report(recipes.build(lib, recipes.load(lib, a.recipe), output, _progress))
            else:
                for r in recipes.listing(lib):
                    print(f"{r['name']}  ({r['spec']['kind']})  {r['spec']['rule']}")
        elif a.cmd == "organize":
            dest = Path(a.dest).expanduser().resolve() if a.dest else output / "People"
            s = organize(lib, dest, a.by_year, a.link, a.include_unnamed, a.jpg)
            print(f"{dest}\n{s['people']} people: {s['added']} photos added, "
                  f"{s['already_there']} already there, {s['failed']} failed.")
        return 0
    except KeyboardInterrupt:
        print("\nStopped. Finished work is saved; run the same command to continue.")
        return 130
    except (LibraryError, OSError, RuntimeError, sqlite3.Error) as e:
        print(f"Error: {e}", file=sys.stderr)
        return 1
