"""Local web interface. Listens on this computer only."""
from __future__ import annotations

import io
import os
import threading
import webbrowser
from pathlib import Path

from flask import Flask, abort, g, jsonify, request, send_file

from . import imaging, recipes
from .album import organize
from .collage import LAYOUTS, SIZES
from .search import parse
from .select import select
from .library import DEFAULT_THRESHOLD, Library, LibraryError


def create_app(library: Path, output: Path, engine_factory=None) -> Flask:
    app = Flask(__name__, static_folder="static")
    Library(library).close()  # create or upgrade the index up front
    job = {"running": False, "done": 0, "total": 0, "message": "", "result": None, "error": None}
    lock = threading.Lock()

    @app.before_request
    def guard():
        # Other websites open in the same browser must not be able to read or change anything.
        if request.host.rsplit(":", 1)[0] not in ("127.0.0.1", "localhost"):
            abort(403)
        if request.method != "GET" and request.headers.get("X-FaceAlbum") != "1":
            abort(403)
        g.lib = Library(library)

    @app.teardown_request
    def close(_):
        if "lib" in g:
            g.lib.close()

    @app.errorhandler(LibraryError)
    def friendly(e):
        return jsonify(error=str(e)), 400

    @app.errorhandler(OSError)
    def file_problem(e):
        return jsonify(error=f"File problem: {e}"), 500

    @app.get("/")
    def index():
        return app.send_static_file("index.html")

    @app.get("/api/state")
    def state():
        count = lambda q: g.lib.db.execute(q).fetchone()[0]
        return jsonify(
            people=g.lib.people(), photos=count("SELECT COUNT(*) FROM photos WHERE error IS NULL"),
            unreadable=count("SELECT COUNT(*) FROM photos WHERE error IS NOT NULL"),
            unsorted=count("SELECT COUNT(*) FROM faces WHERE person_id IS NULL AND ignored=0"),
            recipes=recipes.listing(g.lib), layouts=LAYOUTS, sizes=list(SIZES),
            threshold=DEFAULT_THRESHOLD, output=str(output), job=job)

    @app.get("/api/job")
    def job_state():
        return jsonify(job)

    def start(work):
        with lock:
            if job["running"]:
                raise LibraryError("Still working on the previous task. Try again when it finishes.")
            job.update(running=True, done=0, total=0, message="Starting", result=None, error=None)

        def run():
            lib = Library(library)
            try:
                job["result"] = work(lib)
            except Exception as e:
                job["error"] = str(e) or type(e).__name__
            finally:
                lib.close()
                job["running"] = False
        threading.Thread(target=run, daemon=True).start()
        return jsonify(ok=True)

    def threshold(d):
        try:
            return float(d.get("threshold") or DEFAULT_THRESHOLD)
        except ValueError:
            raise LibraryError("Strictness must be a number.") from None

    @app.post("/api/scan")
    def scan():
        d = request.get_json()
        folder = str(d.get("folder", "")).strip().strip('"')
        if not folder:
            raise LibraryError("Enter a folder.")
        if not Path(folder).expanduser().is_dir():
            raise LibraryError(f"Folder not found: {folder}")
        t = threshold(d)
        return start(lambda lib: lib.scan(
            [folder], engine_factory, threshold=t,
            progress=lambda a, b, m: job.update(done=a, total=b, message=os.path.basename(m) or m)))

    @app.post("/api/regroup")
    def regroup():
        t = threshold(request.get_json())
        return start(lambda lib: lib.group(t, reset=True))

    @app.get("/api/faces")
    def faces():
        pid = request.args.get("person", type=int)
        where, args = ("person_id=?", (pid,)) if pid else ("person_id IS NULL AND ignored=0", ())
        rows = g.lib.db.execute(f"""SELECT f.id, f.photo_id, f.confirmed, p.path, p.taken, p.taken_src FROM faces f
            JOIN photos p ON p.id=f.photo_id WHERE {where} ORDER BY f.confirmed, p.taken LIMIT 1000""", args)
        return jsonify([{**dict(r), "path": os.path.basename(r["path"])} for r in rows])

    @app.post("/api/person/<int:pid>/name")
    def name(pid):
        return jsonify(id=g.lib.rename(pid, str(request.get_json().get("name", ""))))

    @app.post("/api/person/<int:pid>/born")
    def born(pid):
        g.lib.set_born(pid, str(request.get_json().get("born", "")))
        return jsonify(ok=True)

    @app.post("/api/photos/date")
    def set_date():
        d = request.get_json()
        return jsonify(count=g.lib.set_taken([int(i) for i in d["photos"]], str(d.get("date", ""))))

    @app.post("/api/face/<int:fid>/name")
    def name_face(fid):
        return jsonify(id=g.lib.name_face(fid, str(request.get_json().get("name", ""))))

    @app.post("/api/faces/assign")
    def assign():
        d = request.get_json()
        return jsonify(id=g.lib.assign_faces([int(i) for i in d["faces"]], str(d.get("name", ""))))

    @app.post("/api/faces/remove")
    def remove():
        d = request.get_json()
        g.lib.remove_faces([int(i) for i in d["faces"]], bool(d.get("ignore")))
        return jsonify(ok=True)

    def cached(key, make):
        """Small JPEGs are kept in the library folder so pages load quickly."""
        path = Path(library) / "thumbs" / f"{key}.jpg"
        if not path.exists():
            path.parent.mkdir(exist_ok=True)
            buf = io.BytesIO()
            make().save(buf, "JPEG", quality=85)
            tmp = path.with_suffix(f".{threading.get_ident()}.tmp")
            tmp.write_bytes(buf.getvalue())
            try:
                os.replace(tmp, path)
            except PermissionError:  # another request is reading the same new thumbnail
                tmp.unlink(missing_ok=True)
                return send_file(io.BytesIO(buf.getvalue()), "image/jpeg")
        return send_file(path.resolve(), "image/jpeg", max_age=3600)

    @app.get("/face/<int:fid>")
    def face(fid):
        r = g.lib.db.execute("""SELECT f.*, p.path, p.sha FROM faces f JOIN photos p
                                ON p.id=f.photo_id WHERE f.id=?""", (fid,)).fetchone()
        if not r or not os.path.exists(r["path"]):
            abort(404)

        def make():
            im = imaging.load_image(r["path"], 1920)
            side = max(r["w"] * im.width, r["h"] * im.height) * 1.5
            cx, cy = (r["x"] + r["w"] / 2) * im.width, (r["y"] + r["h"] / 2) * im.height
            return im.crop([round(v) for v in (cx - side / 2, cy - side / 2, cx + side / 2,
                                               cy + side / 2)]).resize((200, 200))
        # Row ids can be reused after deletions, so the content hash and position are in the key.
        return cached(f"f_{r['sha'][:16]}_{r['x']:.4f}_{r['y']:.4f}", make)

    @app.get("/photo/<int:pid>")
    def photo(pid):
        r = g.lib.db.execute("SELECT path, sha FROM photos WHERE id=?", (pid,)).fetchone()
        if not r or not os.path.exists(r["path"]):
            abort(404)
        side = 1600 if request.args.get("large") else 360
        return cached(f"p_{r['sha'][:16]}_{side}", lambda: imaging.load_image(r["path"], side))

    @app.get("/api/photo/<int:pid>")
    def photo_info(pid):
        p = g.lib.db.execute("SELECT * FROM photos WHERE id=?", (pid,)).fetchone()
        if not p:
            raise LibraryError("That photo is no longer in the library.")
        faces = g.lib.db.execute("""SELECT f.id, f.x, f.y, f.w, f.h, f.person_id, n.name FROM faces f
            LEFT JOIN people n ON n.id=f.person_id WHERE photo_id=? AND ignored=0 ORDER BY f.x""", (pid,))
        tags = g.lib.db.execute("""SELECT n.id, n.name FROM tags JOIN people n ON n.id=person_id
            WHERE photo_id=? ORDER BY n.name""", (pid,))
        return jsonify(id=pid, path=p["path"], taken=p["taken"], taken_src=p["taken_src"],
                       faces=[dict(f) for f in faces], tags=[dict(t) for t in tags])

    @app.post("/api/photo/<int:pid>/tag")
    def tag(pid):
        return jsonify(id=g.lib.tag_photos([pid], str(request.get_json().get("name", ""))))

    @app.post("/api/photo/<int:pid>/untag")
    def untag(pid):
        g.lib.untag_photos([pid], int(request.get_json()["person"]))
        return jsonify(ok=True)

    @app.post("/api/search")
    def search():
        rule = parse(g.lib, str(request.get_json().get("text", "")))
        found = select(g.lib, rule)
        return jsonify(rule=rule.to_dict(), count=len(found), photos=[
            {k: p[k] for k in ("id", "taken", "people")} for p in found[:500]])

    @app.post("/api/find")
    def find():
        found, notes = recipes.pick(g.lib, request.get_json())
        found = [one for p in found for one in p.get("pair", [p])]
        return jsonify(count=len(found), notes=notes, photos=[
            {"caption": p.get("caption", ""), **{k: p[k] for k in ("id", "taken", "people")}}
            for p in found[:200]])

    @app.post("/api/build")
    def make():
        spec = request.get_json()
        keep = spec.pop("save", False)
        recipes.pick(g.lib, spec)  # report problems with the choices straight away

        def work(lib):
            result = recipes.build(lib, spec, output, lambda a, b, m: job.update(done=a, total=b, message=m))
            if keep:
                recipes.save(lib, str(spec.get("name") or spec.get("kind")), spec)
            result["urls"] = ["/output/" + Path(f).relative_to(output).as_posix() for f in result["files"]]
            return result
        return start(work)

    @app.post("/api/organize")
    def organise():
        d = request.get_json()
        dest = output / "People"
        return jsonify(dest=str(dest), **organize(g.lib, dest, bool(d.get("by_year")),
                                                 include_unnamed=bool(d.get("include_unnamed")),
                                                 jpg=bool(d.get("jpg"))))

    @app.get("/output/<path:name>")
    def result_file(name):
        from flask import send_from_directory
        return send_from_directory(output.resolve(), name)

    return app


def serve(library: Path, output: Path, port: int, open_browser: bool):
    app = create_app(library, output)
    url = f"http://127.0.0.1:{port}/"
    print(f"FaceAlbum is running at {url}\nPress Ctrl+C to stop.", flush=True)
    if open_browser:
        threading.Timer(1.0, webbrowser.open, [url]).start()
    app.run("127.0.0.1", port, threaded=True)
