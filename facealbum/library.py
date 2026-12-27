"""The library: a SQLite index of photos, faces and people. Photos are never modified."""
from __future__ import annotations

import hashlib
import os
import sqlite3
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from . import imaging
from .grouping import cluster, match_people

SCHEMA = """
CREATE TABLE IF NOT EXISTS photos(
  id INTEGER PRIMARY KEY, path TEXT NOT NULL UNIQUE, mtime REAL, size INTEGER,
  sha TEXT, taken TEXT, taken_src TEXT, width INTEGER, height INTEGER, error TEXT);
CREATE INDEX IF NOT EXISTS photos_sha ON photos(sha);
CREATE TABLE IF NOT EXISTS people(id INTEGER PRIMARY KEY, name TEXT, born TEXT);
CREATE UNIQUE INDEX IF NOT EXISTS people_name ON people(name COLLATE NOCASE);
CREATE TABLE IF NOT EXISTS faces(
  id INTEGER PRIMARY KEY,
  photo_id INTEGER NOT NULL REFERENCES photos(id) ON DELETE CASCADE,
  x REAL, y REAL, w REAL, h REAL,
  ex1 REAL, ey1 REAL, ex2 REAL, ey2 REAL, score REAL, embedding BLOB NOT NULL,
  person_id INTEGER REFERENCES people(id) ON DELETE SET NULL,
  confirmed INTEGER NOT NULL DEFAULT 0,   -- 1: the user approved this assignment
  ignored INTEGER NOT NULL DEFAULT 0);    -- 1: a stranger or a false detection
CREATE INDEX IF NOT EXISTS faces_photo ON faces(photo_id);
CREATE INDEX IF NOT EXISTS faces_person ON faces(person_id);
CREATE TABLE IF NOT EXISTS rejected(     -- "this face is not that person"
  face_id INTEGER REFERENCES faces(id) ON DELETE CASCADE,
  person_id INTEGER REFERENCES people(id) ON DELETE CASCADE,
  PRIMARY KEY(face_id, person_id));
CREATE TABLE IF NOT EXISTS tags(         -- people named on a photo without a detected face
  photo_id INTEGER NOT NULL REFERENCES photos(id) ON DELETE CASCADE,
  person_id INTEGER NOT NULL REFERENCES people(id) ON DELETE CASCADE,
  PRIMARY KEY(photo_id, person_id));
CREATE TABLE IF NOT EXISTS recipes(name TEXT PRIMARY KEY COLLATE NOCASE, spec TEXT NOT NULL);
"""

DEFAULT_THRESHOLD = 0.45


class LibraryError(Exception):
    """A problem to show the user as a plain message."""


class Library:
    def __init__(self, root: str | Path):
        self.root = Path(root).expanduser().resolve()
        self.root.mkdir(parents=True, exist_ok=True)
        # The index and thumbnails hold face data: keep them out of later scans.
        (self.root / imaging.OUTPUT_MARKER).touch()
        self.db = sqlite3.connect(self.root / "library.db", timeout=30)
        self.db.row_factory = sqlite3.Row
        self.db.execute("PRAGMA foreign_keys=ON")
        self.db.execute("PRAGMA journal_mode=WAL")
        self.db.executescript(SCHEMA)

    def close(self):
        self.db.close()

    # ---------------------------------------------------------------- scanning

    def scan(self, folders, engine_factory=None, workers=None, threshold=DEFAULT_THRESHOLD,
             progress=lambda done, total, msg: None) -> dict:
        """Index new and changed photos, then sort their faces into people."""
        if engine_factory is None:
            from .engine import FaceEngine, ensure_models
            ensure_models()
            engine_factory = FaceEngine
        roots = [Path(f).expanduser().resolve() for f in folders]
        for r in roots:
            if not r.is_dir():
                raise LibraryError(f"Folder not found: {r}")
        progress(0, 0, "Looking for photos")

        unreadable: list[str] = []
        files = sorted({p for r in roots for p in _walk(r, unreadable)})
        known = {r["path"]: r for r in self.db.execute("SELECT * FROM photos")}
        todo = []
        for p in files:
            try:
                st = os.stat(p)
            except OSError:
                continue
            row = known.get(p)
            if row is None or row["error"] or row["mtime"] != st.st_mtime or row["size"] != st.st_size:
                todo.append((p, st.st_mtime, st.st_size))

        stats = {"found": len(files), "new": 0, "moved": 0, "removed": 0, "failed": 0,
                 "faces": 0, "unchanged": len(files) - len(todo)}
        present = set(files)
        # Known photos under these folders that have gone. Checked individually, and never
        # under a folder that could not be read, so a glitch cannot wipe the user's naming.
        gone = {p: r for p, r in known.items() if p not in present
                and any(_inside(p, r2) for r2 in roots)
                and not any(_inside(p, u) for u in unreadable)
                and not os.path.exists(p)}
        gone_by_sha: dict[str, list] = {}
        for p, r in gone.items():
            gone_by_sha.setdefault(r["sha"], []).append(p)

        local = threading.local()

        def work(item):
            path, mtime, size = item
            result = {"path": path, "mtime": mtime, "size": size, "sha": None, "taken": None, "taken_src": None,
                      "width": None, "height": None, "faces": [], "error": None}
            try:
                data = Path(path).read_bytes()
                result["sha"] = hashlib.sha256(data).hexdigest()
                if result["sha"] in gone_by_sha:
                    return result  # moved or renamed; no need to detect again
                self._detect(result, data, local, engine_factory)
            except Exception as e:
                result["error"] = f"{type(e).__name__}: {e}"[:300]
            return result

        workers = workers or max(1, min(4, (os.cpu_count() or 2) // 2))
        with ThreadPoolExecutor(workers) as pool:
            # Feed in small batches so huge libraries do not pile up results in memory.
            step = workers * 4
            done = 0
            for i in range(0, len(todo), step):
                for res in pool.map(work, todo[i:i + step]):
                    done += 1
                    candidates = gone_by_sha.get(res["sha"]) if res["sha"] else None
                    if res["sha"] in gone_by_sha:
                        if candidates and res["path"] not in known:
                            old = candidates.pop()
                            gone.pop(old)
                            self.db.execute("UPDATE photos SET path=?, mtime=?, size=? WHERE path=?",
                                            (res["path"], res["mtime"], res["size"], old))
                            stats["moved"] += 1
                            progress(done, len(todo), res["path"])
                            continue
                        # A second copy of a moved photo still needs its own detection.
                        try:
                            self._detect(res, Path(res["path"]).read_bytes(), local, engine_factory)
                        except Exception as e:
                            res["error"] = f"{type(e).__name__}: {e}"[:300]
                    self._store(res)
                    stats["failed" if res["error"] else "new"] += 1
                    stats["faces"] += len(res["faces"])
                    progress(done, len(todo), res["path"])
                self.db.commit()

        for p in gone:
            self.db.execute("DELETE FROM photos WHERE path=?", (p,))
            stats["removed"] += 1
        self._drop_empty()
        self.db.commit()
        progress(len(todo), len(todo), "Grouping faces")
        stats.update(self.group(threshold))
        return stats

    @staticmethod
    def _detect(result, data, local, engine_factory):
        if not hasattr(local, "engine"):
            local.engine = engine_factory()
        im = imaging.load_image(data, 1920)
        result["width"], result["height"] = im.size
        result["taken"], result["taken_src"] = imaging.date_taken(data, os.path.basename(result["path"]), result["mtime"])
        result["faces"] = local.engine.faces(im)

    def _store(self, r):
        tags = self.db.execute("""SELECT person_id FROM tags JOIN photos ON id=photo_id
                                  WHERE path=?""", (r["path"],)).fetchall()
        old = self.db.execute("SELECT taken, taken_src FROM photos WHERE path=?", (r["path"],)).fetchone()
        if old and old["taken_src"] in ("user", "year"):  # keep a date the user corrected
            r["taken"], r["taken_src"] = old
        self.db.execute("DELETE FROM photos WHERE path=?", (r["path"],))
        cur = self.db.execute(
            "INSERT INTO photos(path,mtime,size,sha,taken,taken_src,width,height,error) VALUES(?,?,?,?,?,?,?,?,?)",
            [r[k] for k in ("path", "mtime", "size", "sha", "taken", "taken_src", "width", "height", "error")])
        self.db.executemany(
            "INSERT INTO faces(photo_id,x,y,w,h,ex1,ey1,ex2,ey2,score,embedding) VALUES(?,?,?,?,?,?,?,?,?,?,?)",
            [(cur.lastrowid, *f["box"], *f["eyes"], f["score"], f["embedding"].astype("<f4").tobytes())
             for f in r["faces"]])
        self.db.executemany("INSERT INTO tags VALUES(?,?)", [(cur.lastrowid, t[0]) for t in tags])

    # ---------------------------------------------------------------- grouping

    def _faces(self, where):
        rows = self.db.execute(
            f"SELECT id, person_id, embedding FROM faces WHERE {where} ORDER BY id").fetchall()
        vecs = (np.frombuffer(b"".join(r["embedding"] for r in rows), "<f4").reshape(len(rows), -1)
                if rows else np.zeros((0, 128), np.float32))
        return [r["id"] for r in rows], [r["person_id"] for r in rows], vecs

    def group(self, threshold=DEFAULT_THRESHOLD, reset=False) -> dict:
        """Match unsorted faces to known people, then form new groups from the rest.

        With reset, automatic assignments are redone; anything the user confirmed stays.
        """
        if not 0 < threshold < 1:
            raise LibraryError("Threshold must be between 0 and 1.")
        if reset:
            self.db.execute("UPDATE faces SET person_id=NULL WHERE confirmed=0")
            self._drop_empty()
        rejected: dict[int, set] = {}
        for r in self.db.execute("SELECT face_id, person_id FROM rejected"):
            rejected.setdefault(r["face_id"], set()).add(r["person_id"])

        ids, _, vecs = self._faces("person_id IS NULL AND ignored=0")
        _, owners, kvecs = self._faces("person_id IS NOT NULL")
        matched = match_people(vecs, kvecs, owners, threshold,
                               [rejected.get(i, set()) for i in ids])
        self.db.executemany("UPDATE faces SET person_id=? WHERE id=?",
                            [(int(p), i) for i, p in zip(ids, matched) if p is not None])

        # Faces the user took off someone wait in Unsorted rather than forming new groups.
        rest = [k for k, p in enumerate(matched) if p is None and ids[k] not in rejected]
        created = 0
        for members in cluster(vecs[rest], threshold):
            if len(members) < 2:
                continue
            pid = self.db.execute("INSERT INTO people(name) VALUES(NULL)").lastrowid
            self.db.executemany("UPDATE faces SET person_id=? WHERE id=?",
                                [(pid, ids[rest[m]]) for m in members])
            created += 1
        self.db.commit()
        return {"matched": sum(p is not None for p in matched), "new_groups": created}

    # ------------------------------------------------------------------ people

    def people(self):
        return [dict(r) for r in self.db.execute("""
            SELECT p.id, p.name, p.born, COUNT(f.id) AS faces,
              (SELECT COUNT(*) FROM (SELECT photo_id FROM faces WHERE person_id=p.id
               UNION SELECT photo_id FROM tags WHERE person_id=p.id)) AS photos,
              (SELECT id FROM faces c WHERE c.person_id=p.id
               ORDER BY c.confirmed DESC, c.score * MIN(c.w, 0.3) DESC LIMIT 1) AS cover
            FROM people p LEFT JOIN faces f ON f.person_id=p.id
            GROUP BY p.id ORDER BY p.name IS NULL, photos DESC, p.id""")]

    def find_person(self, key) -> int:
        """Accept a name, or '#12' / 12 for a group that has no name yet."""
        text = str(key).strip()
        row = self.db.execute("SELECT id FROM people WHERE name=? COLLATE NOCASE", (text,)).fetchone()
        if row is None and text.lstrip("#").isdigit():
            row = self.db.execute("SELECT id FROM people WHERE id=?", (int(text.lstrip("#")),)).fetchone()
        if row is None:
            raise LibraryError(f"No person called '{text}'. Run 'people' to see who is known.")
        return row["id"]

    def rename(self, person_id: int, name: str) -> int:
        """Name a group. If the name is already in use, the two groups are merged."""
        name = " ".join(name.split())
        if not name:
            raise LibraryError("Please enter a name.")
        if name.startswith("#") or name.isdigit():
            raise LibraryError("A name can't be only digits or start with '#'.")
        self._need_person(person_id)
        other = self.db.execute("SELECT id FROM people WHERE name=? COLLATE NOCASE AND id<>?",
                                (name, person_id)).fetchone()
        if other:
            return self.merge(other["id"], [person_id])
        self.db.execute("UPDATE people SET name=? WHERE id=?", (name, person_id))
        self.db.execute("UPDATE faces SET confirmed=1 WHERE person_id=?", (person_id,))
        self.db.commit()
        return person_id

    def merge(self, target: int, sources) -> int:
        for pid in (target, *sources):
            self._need_person(pid)
        for s in sources:
            if s != target:
                self.db.execute("UPDATE faces SET person_id=?, confirmed=1 WHERE person_id=?", (target, s))
                self.db.execute("""UPDATE people SET born=COALESCE(born,
                    (SELECT born FROM people WHERE id=?)) WHERE id=?""", (s, target))
                self.db.execute("UPDATE OR IGNORE tags SET person_id=? WHERE person_id=?", (target, s))
                self.db.execute("DELETE FROM people WHERE id=?", (s,))
        self.db.commit()
        return target

    def set_born(self, person_id: int, text: str):
        """Birth date as 2015, 2015-06 or 2015-06-20; empty clears it."""
        from .ages import parse_date
        text = text.strip()
        if text:
            parse_date(text)
        self._need_person(person_id)
        self.db.execute("UPDATE people SET born=? WHERE id=?", (text or None, person_id))
        self.db.commit()

    def set_taken(self, photo_ids, text: str) -> int:
        """Correct when photos were taken. Kept in the index; the files are not touched."""
        from .ages import parse_date
        day, src = parse_date(text), "year" if len(text.strip()) == 4 else "user"
        for i in photo_ids:  # exact copies share the same date
            self.db.execute("""UPDATE photos SET taken=?, taken_src=? WHERE id=? OR
                sha=(SELECT sha FROM photos WHERE id=?)""", (f"{day}T00:00:00", src, i, i))
        self.db.commit()
        return len(photo_ids)

    def assign_faces(self, face_ids, name: str) -> int:
        """Move faces to a person, creating them if needed."""
        if not face_ids:
            raise LibraryError("Select at least one face.")
        pid = self._named(name)
        for f in face_ids:
            self.db.execute("UPDATE faces SET person_id=?, confirmed=1, ignored=0 WHERE id=?", (pid, f))
            self.db.execute("DELETE FROM rejected WHERE face_id=? AND person_id=?", (f, pid))
        self._drop_empty()
        self.db.commit()
        return pid

    def _named(self, name: str) -> int:
        """The person with this name, created if new."""
        name = " ".join(name.split())
        if not name or name.startswith("#") or name.isdigit():
            raise LibraryError("Please enter a name (not a number).")
        row = self.db.execute("SELECT id FROM people WHERE name=? COLLATE NOCASE", (name,)).fetchone()
        return row["id"] if row else self.db.execute(
            "INSERT INTO people(name) VALUES(?)", (name,)).lastrowid

    def name_face(self, face_id: int, name: str) -> int:
        """Name a face. If it belongs to a group with no name yet, the whole group gets it;
        if it was under another person's name, only this face moves."""
        row = self.db.execute("""SELECT person_id, name FROM faces LEFT JOIN people
            ON people.id=person_id WHERE faces.id=?""", (face_id,)).fetchone()
        if row is None:
            raise LibraryError("That face is no longer in the library.")
        if row["person_id"] and not row["name"]:
            return self.rename(row["person_id"], name)
        return self.assign_faces([face_id], name)

    def tag_photos(self, photo_ids, name: str) -> int:
        """Say someone is in these photos, even where no face was found."""
        pid = self._named(name)
        self.db.executemany("""INSERT OR IGNORE INTO tags SELECT id, ? FROM photos WHERE id=?
            AND NOT EXISTS (SELECT 1 FROM faces WHERE photo_id=photos.id AND person_id=?)""",
                            [(pid, i, pid) for i in photo_ids])
        self.db.commit()
        return pid

    def untag_photos(self, photo_ids, person_id: int):
        self.db.executemany("DELETE FROM tags WHERE photo_id=? AND person_id=?",
                            [(i, person_id) for i in photo_ids])
        self.db.commit()

    def remove_faces(self, face_ids, ignore=False):
        """Take faces off their person. They are remembered and won't be put back."""
        for f in face_ids:
            self.db.execute("""INSERT OR IGNORE INTO rejected
                SELECT id, person_id FROM faces WHERE id=? AND person_id IS NOT NULL""", (f,))
            self.db.execute("UPDATE faces SET person_id=NULL, confirmed=0, ignored=? WHERE id=?",
                            (int(ignore), f))
        self._drop_empty()
        self.db.commit()

    def _need_person(self, pid):
        if not self.db.execute("SELECT 1 FROM people WHERE id=?", (pid,)).fetchone():
            raise LibraryError("That person no longer exists. Refresh and try again.")

    def _drop_empty(self):
        # Named people are kept even with no photos, so a name is never lost.
        self.db.execute("""DELETE FROM people WHERE name IS NULL
            AND id NOT IN (SELECT person_id FROM faces WHERE person_id IS NOT NULL)""")

    def label(self, pid) -> str:
        row = self.db.execute("SELECT name FROM people WHERE id=?", (pid,)).fetchone()
        return (row and row["name"]) or f"Person {pid}"


def _walk(root: Path, unreadable: list):
    for folder, dirs, files in os.walk(root, onerror=lambda e: unreadable.append(e.filename)):
        if imaging.OUTPUT_MARKER in files:
            dirs[:] = []
            continue
        dirs[:] = [d for d in dirs if not d.startswith((".", "$"))]
        for f in files:
            if not f.startswith(".") and os.path.splitext(f)[1].lower() in imaging.EXTENSIONS:
                yield os.path.join(folder, f)


def _inside(path, folder) -> bool:
    p, f = os.path.normcase(str(path)), os.path.normcase(str(folder))
    return p == f or p.startswith(f.rstrip("\\/") + os.sep)
