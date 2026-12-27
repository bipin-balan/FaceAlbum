"""Album folders, and sorting photos into one folder per person. Originals stay put."""
from __future__ import annotations

import html
import os
import shutil
from pathlib import Path
from urllib.parse import quote

from . import imaging
from .library import Library, LibraryError

PAGE = """<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>{title}</title>
<style>body{{margin:0;padding:24px;font:16px system-ui,sans-serif;background:#faf9f7;color:#222}}
h1{{margin:0 0 4px}}p{{color:#666;margin:0 0 20px}}
main{{display:flex;flex-wrap:wrap;gap:10px}}main::after{{content:"";flex:1e6}}
figure{{margin:0;flex:var(--r) 1 calc(var(--r)*230px)}}
img{{width:100%;aspect-ratio:var(--r);object-fit:cover;display:block;border-radius:6px}}
figcaption{{font-size:13px;color:#666;padding:4px 2px}}
@media print{{figure{{break-inside:avoid}}}}</style>
<h1>{title}</h1><p>{count}</p><main>{items}</main></html>
"""


def _copy_name(src: str, jpg: bool) -> str:
    """The copy's file name. 'IMG_1.HEIC' becomes 'IMG_1_heic.jpg', so it can't be mixed up
    with an IMG_1.jpg from the same folder."""
    stem, ext = os.path.splitext(os.path.basename(src))
    return f"{stem}_{ext[1:].lower()}.jpg" if jpg and ext.lower() in imaging.CONVERT else stem + ext


def _place(src: str, dest: Path, link: bool) -> bool:
    """Copy (or hard-link) one photo, converting it if dest asks for a JPG of another format.
    False if the same photo is already there."""
    st = os.stat(src)
    convert = dest.suffix == ".jpg" and os.path.splitext(src)[1].lower() in imaging.CONVERT
    candidate, n = dest, 2
    while candidate.exists():
        have = candidate.stat()
        # NTFS, FAT and network drives round times differently, hence the tolerance.
        if (convert or have.st_size == st.st_size) and abs(have.st_mtime - st.st_mtime) < 2.1:
            return False
        candidate = dest.with_name(f"{dest.stem} ({n}){dest.suffix}")
        n += 1
    if convert:
        part = candidate.with_name(candidate.name + ".part")
        try:
            imaging.save_as_jpeg(src, part)
            os.replace(part, candidate)
        finally:
            part.unlink(missing_ok=True)
        return True
    if link:
        try:
            os.link(src, candidate)
            return True
        except OSError:
            pass  # different drive or unsupported file system: copy instead
    shutil.copy2(src, candidate)
    return True


def make_album(photos, folder: Path, title: str, link=False, jpg=False) -> tuple[Path, list[str]]:
    """A new folder of numbered photos plus an index.html gallery that opens offline."""
    if not photos:
        raise LibraryError("No photos match.")
    folder = imaging.unique_path(folder)
    imaging.mark_output(folder)
    items, bad = [], []
    for i, p in enumerate(photos, 1):
        name = f"{i:04d}_{_copy_name(p['path'], jpg)}"
        thumb = f"thumbs/{i:04d}.jpg"
        try:
            im = imaging.load_image(p["path"], 900)
            _place(p["path"], folder / name, link)
            (folder / "thumbs").mkdir(exist_ok=True)
            im.save(folder / thumb, quality=85)
        except Exception:
            bad.append(p["path"])
            continue
        caption = " · ".join([p["taken"][:10], *(x for x in p["people"] if not x.startswith("Person "))])
        items.append(f'<figure style="--r:{im.width / im.height:.3f}"><a href="{quote(name)}">'
                     f'<img src="{thumb}" loading="lazy" alt="{html.escape(caption)}"></a>'
                     f"<figcaption>{html.escape(caption)}</figcaption></figure>")
    if not items:
        raise LibraryError("None of the matching photos could be opened.")
    count = f"{len(items)} photo{'s' if len(items) != 1 else ''}"
    (folder / "index.html").write_text(
        PAGE.format(title=html.escape(title), count=count, items="\n".join(items)), encoding="utf-8")
    return folder, bad


def organize(lib: Library, dest: Path, by_year=False, link=False, include_unnamed=False,
             jpg=False) -> dict:
    """Copy photos into dest/<person>/[<year>/]. Safe to repeat: only adds what is new."""
    people = [p for p in lib.people() if p["photos"] and (p["name"] or include_unnamed)]
    if not people:
        raise LibraryError("Nobody has been named yet. Name some people first.")
    imaging.mark_output(dest)
    taken_names: dict[str, int] = {}
    stats = {"people": len(people), "added": 0, "already_there": 0, "failed": 0}
    for p in people:
        name = imaging.safe_name(p["name"] or f"Person {p['id']}")
        if taken_names.setdefault(name.lower(), p["id"]) != p["id"]:
            name += f" ({p['id']})"  # e.g. 'A/B' and 'A:B' clean up to the same folder name
        rows = lib.db.execute("""SELECT MIN(path) AS path, taken FROM photos WHERE error IS NULL
            AND id IN (SELECT photo_id FROM faces WHERE person_id=?
            UNION SELECT photo_id FROM tags WHERE person_id=?) GROUP BY sha""", (p["id"], p["id"]))
        for r in rows.fetchall():
            folder = dest / name / r["taken"][:4] if by_year else dest / name
            try:
                folder.mkdir(parents=True, exist_ok=True)
                new = _place(r["path"], folder / _copy_name(r["path"], jpg), link)
                stats["added" if new else "already_there"] += 1
            except OSError:
                stats["failed"] += 1
    return stats
