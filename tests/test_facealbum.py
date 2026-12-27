"""Tests use drawn pictures and a stand-in recognizer, so they need no models or real faces.

Each 'face' is a coloured square; its colour decides whose face it is.
"""
import os
import shutil
import time

import numpy as np
import pytest
from PIL import Image

from facealbum import collage, recipes
from facealbum.album import organize
from facealbum.cli import main
from facealbum.imaging import safe_name
from facealbum.library import Library, LibraryError
from facealbum.select import Rule, select
from facealbum.web import create_app

COLORS = {"ann": (200, 0, 0), "bob": (0, 200, 0), "cat": (0, 0, 200)}
SPOTS = [(0.1, 0.3), (0.4, 0.3), (0.7, 0.3)]
rng = np.random.default_rng(0)
BASE = {k: v / np.linalg.norm(v) for k, v in ((k, rng.normal(size=128)) for k in COLORS)}


class FakeEngine:
    calls = 0

    def faces(self, im):
        FakeEngine.calls += 1
        out = []
        for x, y in SPOTS:
            px = im.getpixel((int((x + .1) * im.width), int((y + .1) * im.height)))
            for name, c in COLORS.items():
                if sum(abs(a - b) for a, b in zip(px, c)) < 60:
                    noise = np.random.default_rng(im.width + im.height).normal(size=128) * 0.03
                    v = (BASE[name] + noise).astype(np.float32)
                    out.append({"box": (x, y, .2, .2), "score": .9,
                                "eyes": (x + .06, y + .08, x + .14, y + .08), "embedding": v / np.linalg.norm(v)})
        return out


def draw(path, names, size=(400, 300), taken=None):
    im = Image.new("RGB", size, "white")
    for n, (x, y) in zip(names, SPOTS):
        im.paste(COLORS[n], (int(x * size[0]), int(y * size[1]),
                             int((x + .2) * size[0]), int((y + .2) * size[1])))
    exif = Image.Exif()
    if taken:
        exif[0x0132] = taken
    path.parent.mkdir(parents=True, exist_ok=True)
    im.save(path, exif=exif, quality=95)


@pytest.fixture
def pics(tmp_path):
    d = tmp_path / "pics"
    draw(d / "a1.jpg", ["ann"], (400, 300), "2022:01:05 10:00:00")
    draw(d / "a2.jpg", ["ann"], (300, 400), "2023:06:01 10:00:00")
    draw(d / "sub" / "ab.jpg", ["ann", "bob"], (410, 300), "2023:07:01 10:00:00")
    draw(d / "b1.jpg", ["bob"], (420, 300), "2023:12:31 23:00:00")
    draw(d / "abc.jpg", ["ann", "bob", "cat"], (430, 300), "2024:01:01 10:00:00")
    shutil.copy2(d / "a1.jpg", d / "a1 copy.jpg")
    (d / "broken.jpg").write_bytes(b"not a picture")
    return d


@pytest.fixture
def lib(tmp_path, pics):
    lib = Library(tmp_path / "lib")
    lib.stats = lib.scan([pics], FakeEngine, workers=2)
    yield lib
    lib.close()


def pid_of(lib, photo):
    return lib.db.execute("""SELECT person_id FROM faces f JOIN photos p ON p.id=f.photo_id
        WHERE p.path LIKE ? ORDER BY f.x""", (f"%{photo}",)).fetchone()[0]


@pytest.fixture
def named(lib):
    lib.rename(pid_of(lib, "a2.jpg"), "Ann")
    lib.rename(pid_of(lib, "b1.jpg"), "Bob")
    return lib


def names(photos):
    return [os.path.basename(p["path"]) for p in photos]


def test_scan_groups_people(lib):
    assert (lib.stats["new"], lib.stats["failed"]) == (6, 1)
    assert sorted(p["photos"] for p in lib.people()) == [3, 5]  # Cat appears once: unsorted


def test_rescan_only_does_new_work(named, pics):
    before = FakeEngine.calls
    s = named.scan([pics], FakeEngine)
    assert FakeEngine.calls == before and s["new"] == 0
    draw(pics / "a9.jpg", ["ann"], (440, 300))
    assert named.scan([pics], FakeEngine)["matched"] == 1
    assert pid_of(named, "a9.jpg") == named.find_person("ann")


def test_moved_photo_keeps_people_and_deleted_photo_goes(named, pics):
    (pics / "new").mkdir()
    os.rename(pics / "b1.jpg", pics / "new" / "renamed.jpg")
    (pics / "abc.jpg").unlink()
    s = named.scan([pics], FakeEngine)
    assert (s["moved"], s["removed"], s["new"]) == (1, 1, 0)
    assert pid_of(named, "renamed.jpg") == named.find_person("Bob")


def test_moved_photo_with_extra_copy(named, pics):
    shutil.copy2(pics / "b1.jpg", pics / "x1.jpg")
    os.rename(pics / "b1.jpg", pics / "x2.jpg")
    s = named.scan([pics], FakeEngine)
    assert (s["moved"], s["new"], s["removed"]) == (1, 1, 0)
    assert pid_of(named, "x1.jpg") == pid_of(named, "x2.jpg") == named.find_person("Bob")


def test_scanning_another_folder_or_missing_drive_keeps_library(named, tmp_path, pics):
    other = tmp_path / "other"
    draw(other / "z.jpg", ["bob"])
    assert named.scan([other], FakeEngine)["removed"] == 0
    os.rename(pics, tmp_path / "unplugged")
    with pytest.raises(LibraryError):
        named.scan([pics], FakeEngine)
    assert len(named.people()) == 2


@pytest.mark.parametrize("rule,expected", [
    (dict(all=["Ann"]), ["a1", "a2.jpg", "ab.jpg", "abc.jpg"]),
    (dict(all=["ann", "BOB"]), ["ab.jpg", "abc.jpg"]),
    (dict(all=["Ann", "Bob"], only=True), ["ab.jpg"]),
    (dict(any=["Ann", "Bob"], exclude=["Ann"]), ["b1.jpg"]),
    (dict(since="2023", until="2023"), ["a2.jpg", "ab.jpg", "b1.jpg"]),
    (dict(since="2023-07", until="2023-12-31"), ["ab.jpg", "b1.jpg"]),
    (dict(min_people=2), ["ab.jpg", "abc.jpg"]),
    (dict(max_people=1, sort="newest", limit=2), ["b1.jpg", "a2.jpg"]),
    (dict(orientation="portrait"), ["a2.jpg"]),
    (dict(folder="sub"), ["ab.jpg"]),
])
def test_rules(named, rule, expected):
    got = names(select(named, Rule.from_dict(rule)))
    assert len(got) == len(expected) and all(g.startswith(e) for g, e in zip(got, expected)), got


@pytest.mark.parametrize("bad", [dict(all=["Zed"]), dict(since="last year"), dict(limit="x"),
                                 dict(only=True), dict(nope=1), dict(limit=-1)])
def test_bad_rules_are_explained(named, bad):
    with pytest.raises(LibraryError):
        select(named, Rule.from_dict(bad))


def test_corrections_survive_regrouping(named):
    fid = named.db.execute("""SELECT f.id FROM faces f JOIN photos p ON p.id=f.photo_id
        WHERE p.path LIKE '%a2.jpg'""").fetchone()[0]
    named.remove_faces([fid])
    named.group(reset=True)
    assert pid_of(named, "a2.jpg") is None
    named.assign_faces([fid], "Annabel")
    named.group(reset=True)
    assert named.label(pid_of(named, "a2.jpg")) == "Annabel"
    assert named.label(pid_of(named, "a1.jpg")) == "Ann"


def test_same_name_merges(named):
    bob = named.find_person("Bob")
    assert named.rename(bob, " ann ") == named.find_person("Ann")
    assert [p["name"] for p in named.people()] == ["Ann"]


@pytest.mark.parametrize("layout", ["mosaic", "grid", "hero"])
@pytest.mark.parametrize("n", [1, 2, 3, 5, 7, 12, 23, 60])
@pytest.mark.parametrize("box", [(24, 24, 3000, 2000), (0, 200, 1080, 1920)])
def test_cells_fill_page_without_overlap(layout, n, box):
    ratios = list(np.random.default_rng(n).choice([0.56, 0.75, 1.0, 1.33, 1.78], n))
    got = collage.cells(ratios, box, 10, layout)
    page = np.zeros((box[3], box[2]), int)
    for x0, y0, x1, y1 in got:
        assert box[0] <= x0 < x1 <= box[2] and box[1] <= y0 < y1 <= box[3]
        page[y0:y1, x0:x1] += 1
    assert len(got) == n and page.max() == 1
    assert page[box[1]:, box[0]:].mean() > (0.75 if n > 20 else 0.88)


def test_crop_keeps_faces():
    x0, _, x1, _ = collage.crop_box((1000, 500), 1.0, [(0.8, 0.3, 0.15, 0.3)])
    assert x0 <= 800 and x1 >= 950 and x1 - x0 == 500 and x1 <= 1000


@pytest.mark.parametrize("layout", collage.LAYOUTS)
def test_build_collage_never_overwrites(named, tmp_path, layout):
    spec = {"kind": "collage", "name": "c", "rule": {"all": ["Ann"]},
            "style": {"layout": layout, "size": "600x400", "title": "Ann é", "gap": 6}}
    first, second = (recipes.build(named, spec, tmp_path / "out")["files"][0] for _ in range(2))
    assert first != second and Image.open(first).size == (600, 400)


def test_pages_pdf_and_missing_photo(named, tmp_path, pics):
    (pics / "ab.jpg").unlink(missing_ok=True)
    (pics / "abc.jpg").unlink()
    style = {"size": "400x400", "per_page": 2}
    r = recipes.build(named, {"name": "p", "style": style}, tmp_path / "out")
    assert len(r["files"]) == 2 and len(r["skipped"]) == 1
    r = recipes.build(named, {"name": "p", "style": style, "format": "pdf"}, tmp_path / "out")
    assert len(r["files"]) == 1 and open(r["files"][0], "rb").read(4) == b"%PDF"


def test_album_and_organize(named, tmp_path, pics):
    originals = {p: p.read_bytes() for p in pics.rglob("*.jpg")}
    out = tmp_path / "out"
    r = recipes.build(named, {"kind": "album", "name": "A & B: <x>", "rule": {"all": ["Bob"]}}, out)
    page = open(r["files"][0], encoding="utf-8").read()
    assert r["photos"] == 3 and "<x>" not in page and "&lt;x&gt;" in page
    s = organize(named, out / "People", by_year=True)
    assert (s["added"], s["failed"]) == (7, 0)
    assert (out / "People" / "Ann" / "2023" / "a2.jpg").exists()
    again = organize(named, out / "People", by_year=True)
    assert (again["added"], again["already_there"]) == (0, 7)
    assert named.scan([tmp_path], FakeEngine)["found"] == 7  # output is never re-indexed
    assert originals == {p: p.read_bytes() for p in pics.rglob("*.jpg")}


def set_date(lib, name, day):
    lib.set_taken([r["id"] for r in lib.db.execute(
        "SELECT id FROM photos WHERE path LIKE ?", (f"%{name}",))], day)


def test_age_matching(named, tmp_path, pics):
    ann, bob = named.find_person("Ann"), named.find_person("Bob")
    match = {"people": ["Ann", "Bob"], "gap": 0.5}
    with pytest.raises(LibraryError, match="birth date"):
        recipes.pick(named, {"match": match})
    named.set_born(ann, "2000-01-01")
    named.set_born(bob, "2010-01-01")
    with pytest.raises(LibraryError, match="date taken is unknown"):  # edited-date only
        recipes.pick(named, {"match": match})
    set_date(named, "a2.jpg", "2005-01-01")   # Ann is 5
    set_date(named, "a1.jpg", "2009-01-01")   # Ann is 9
    set_date(named, "b1.jpg", "2015-03-01")   # Bob is 5
    set_date(named, "abc.jpg", "2019-02-01")  # Bob is 9, Ann is 19
    set_date(named, "ab.jpg", "1999-01-01")   # before both were born
    pairs, notes = recipes.pick(named, {"match": match})
    assert [names(p["pair"]) for p in pairs] in (
        [["a2.jpg", "b1.jpg"], [a, "abc.jpg"]] for a in ("a1.jpg", "a1 copy.jpg"))
    assert pairs[0]["pair"][1]["caption"] == "Bob, 5 y 2 m" and len(notes) == 2
    spec = {"name": "ages", "match": match, "style": {"size": "600x400", "align_eyes": True}}
    r = recipes.build(named, spec, tmp_path / "out")
    assert r["photos"] == 4 and Image.open(r["files"][0]).size == (600, 400)
    assert recipes.build(named, {**spec, "kind": "album"}, tmp_path / "out")["photos"] == 4
    draw(pics / "a2.jpg", ["ann"], (500, 300))  # editing the file keeps the corrected date
    named.scan([pics], FakeEngine)
    assert [p["taken"][:4] for p in select(named, Rule(folder="a2.jpg"))] == ["2005"]


@pytest.mark.parametrize("bad", [dict(people=["Ann"]), dict(people=["Ann", "ann"]),
                                 dict(people=["Ann", "Bob"], gap="x")])
def test_bad_age_match(named, bad):
    with pytest.raises(LibraryError):
        recipes.pick(named, {"match": bad})


@pytest.mark.parametrize("angle", [0, 25, -90, 180])
@pytest.mark.parametrize("spot", [(50, 50), (30, 70)])
def test_eyes_land_on_the_chosen_spot(tmp_path, angle, spot):
    """Red and blue dots stand in for the eyes, on a tilted head."""
    turn = np.exp(1j * np.radians(angle))
    mid = 420 + 260j
    a, b = mid - 60 * turn, mid + 60 * turn
    im = Image.new("RGB", (800, 600), "white")
    from PIL import ImageDraw
    for p, c in ((a, "red"), (b, "blue")):
        ImageDraw.Draw(im).ellipse([p.real - 9, p.imag - 9, p.real + 9, p.imag + 9], fill=c)
    im.save(tmp_path / "e.png")
    photo = {"path": str(tmp_path / "e.png"),
             "eyes": (a.real / 800, a.imag / 600, b.real / 800, b.imag / 600, 0.3)}
    style = collage.Style(align_eyes=True, eye_x=spot[0], eye_y=spot[1], eye_size=20)
    px = np.asarray(collage._eye_aligned(photo, (300, 200), style)).astype(int)
    for dx, on, off in ((-20, 0, 2), (20, 2, 0)):
        ys, xs = np.nonzero(px[:, :, on] - px[:, :, off] > 150)
        assert abs(xs.mean() - (3 * spot[0] + dx)) < 1.5 and abs(ys.mean() - 2 * spot[1]) < 1.5


@pytest.mark.parametrize("n", [1, 2, 5, 7, 20])
def test_even_cells_are_identical(n):
    got = collage.even_cells(n, (20, 90, 1580, 980), 12)
    assert len({(c[2] - c[0], c[3] - c[1]) for c in got}) == 1 and len(set(got)) == n
    assert all(c[0] >= 20 and c[1] >= 90 and c[2] <= 1580 and c[3] <= 980 for c in got)


def play(path):
    import av
    with av.open(path) as v:
        s = v.streams.video[0]
        return s.codec_context.name, [f.to_ndarray(format="rgb24").astype(int) for f in v.decode(s)]


def test_age_on_and_before_a_birthday():
    from datetime import date
    from facealbum.ages import _describe
    born = date(2015, 6, 20)
    assert _describe("S", born, date(2020, 6, 20), True) == "S, 5 y 0 m"
    assert _describe("S", born, date(2020, 6, 19), True) == "S, 4 y 11 m"
    assert _describe("S", born, date(2016, 6, 19), True) == "S, 11 months"


def test_age_video(named, tmp_path):
    spec = {"kind": "video", "name": "Zoë grows", "rule": {"all": ["Ann"]},
            "style": {"size": "301x201"}, "video": {"seconds": 0.2, "fade": 0.5, "caption": "none"}}
    with pytest.raises(LibraryError, match="date taken is unknown"):
        recipes.build(named, spec, tmp_path / "out")
    set_date(named, "abc.jpg", "2012-06-01")
    set_date(named, "a2.jpg", "2003-06-01")
    set_date(named, "a1.jpg", "2007-06-01")
    items, notes = recipes.pick(named, spec)
    assert [p["caption"] for p in items] == ["2003", "2007", "2012"] and len(notes) == 1
    named.set_born(named.find_person("Ann"), "2002-01-01")
    items, _ = recipes.pick(named, spec)
    assert [p["caption"] for p in items] == ["17 months", "Age 5", "Age 10"]
    assert names(items)[0] == "a2.jpg"
    r = recipes.build(named, spec, tmp_path / "out")
    codec, frames = play(r["files"][0])
    assert codec == "h264" and frames[0].shape == (200, 300, 3)
    assert len(frames) == 3 * 6 + 2 * 15 + 2 * 15
    assert not list((tmp_path / "out").glob("*.part"))
    # Mid-fade is a blend of its neighbours, not a cut.
    a, m, b = frames[10], frames[21 + 7], frames[21 + 15 + 3]
    assert abs(m - (a + b) / 2).mean() < 3


def test_pair_video_and_bad_choices(named, tmp_path):
    named.set_born(named.find_person("Ann"), "2000-01-01")
    named.set_born(named.find_person("Bob"), "2010-01-01")
    set_date(named, "a2.jpg", "2005-01-01")
    set_date(named, "b1.jpg", "2015-03-01")
    spec = {"kind": "video", "name": "both", "match": {"people": ["Ann", "Bob"]},
            "style": {"size": "400x200"}, "video": {"seconds": 0.1, "fade": 0}}
    r = recipes.build(named, spec, tmp_path / "out")
    assert r["photos"] == 2 and play(r["files"][0])[1][0].shape == (200, 400, 3)
    for change in ({"match": None}, {"video": {"seconds": "x"}}, {"video": {"seconds": 0, "fade": 0}},
                   {"style": {"size": "9999x10"}}, {"match": None, "rule": {"all": ["Ann", "Bob"]}}):
        with pytest.raises(LibraryError):
            recipes.build(named, {**spec, **change}, tmp_path / "out")


def test_video_photos_are_spread_over_time():
    from facealbum.video import spread
    def shot(i, w):
        return {"id": i, "width": 1000, "height": 1000, "eyes": (.4, .5, .4 + w * .4, .5, w)}
    burst = [(5 + k / 1000, shot(k, .1)) for k in range(50)]
    burst[20] = (5.02, shot(99, .3))
    items = [(1.0, shot(100, .1)), *burst, (9.0, shot(101, .1))]
    assert [p["id"] for p in spread(items, 4)] == [100, 99, 101]
    assert len(spread(items, 60)) == 52


@pytest.fixture
def fake_net(monkeypatch):
    """A network that adds no detail, so results equal a plain 4x enlargement."""
    from facealbum import upscale as up

    class Net:
        def setInput(self, x):
            self.x = x

        def forward(self):
            return np.zeros((1, 48, *self.x.shape[2:]), np.float32)
    monkeypatch.setattr(up, "_net", Net())
    return up


@pytest.mark.parametrize("size", [(1, 1), (256, 256), (257, 300), (600, 40)])
def test_upscale_tiles_join_exactly(fake_net, size):
    im = Image.fromarray(np.random.default_rng(1).integers(0, 255, (size[1], size[0], 3), np.uint8))
    want = np.asarray(im).repeat(4, 0).repeat(4, 1)
    assert np.array_equal(np.asarray(fake_net.upscale(im, 4)), want)
    assert fake_net.upscale(im, 2.5, 50).size == (max(1, round(size[0] * 2.5)), round(size[1] * 2.5))


def test_enlarged_copies(fake_net, named, tmp_path, pics, monkeypatch):
    spec = {"kind": "enlarge", "name": "big", "rule": {"folder": "a2.jpg"}, "enlarge": {"factor": 3}}
    r = recipes.build(named, spec, tmp_path / "out")
    with Image.open(r["files"][0]) as im:
        assert im.size == (900, 1200) and im.getexif()[0x0132].startswith("2023")
    with pytest.raises(LibraryError):
        recipes.build(named, {**spec, "enlarge": {"factor": 9}}, tmp_path / "out")
    monkeypatch.setattr(fake_net, "MAX_OUTPUT", 1000)
    with pytest.raises(LibraryError, match="large enough"):
        recipes.build(named, spec, tmp_path / "out")


@pytest.mark.parametrize("align", [False, True])
def test_upscaling_does_not_move_anything(fake_net, named, align):
    photo = select(named, Rule(folder="a2.jpg"))[0]
    plain = collage.Style(align_eyes=align, eye_size=30)
    sharp = collage.Style(align_eyes=align, eye_size=30, upscale=True, upscale_strength=100)
    a, b = (np.asarray(collage._fitted(photo, (900, 700), s)).astype(int) for s in (plain, sharp))
    assert abs(a - b).mean() < 1.5


def test_model_file_cannot_run_code(tmp_path):
    import io, pickle, zipfile
    from facealbum.upscale import _read_weights

    class Bad:
        def __reduce__(self):
            return os.system, ("echo unsafe",)
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        z.writestr("m/data.pkl", pickle.dumps(Bad()))
    with pytest.raises(pickle.UnpicklingError):
        _read_weights(buf.getvalue())


def test_safe_names():
    assert [safe_name(n) for n in ("a/b", "CON", "..", "Zoë ")] == ["a_b", "_CON", "untitled", "Zoë"]


def test_cli_and_recipe(named, tmp_path, capsys):
    base = ["--library", str(named.root), "--output", str(tmp_path / "o")]
    assert main(base + ["collage", "duo", "--all", "Ann", "Bob", "--size", "500x500", "--save"]) == 0
    assert main(base + ["run", "DUO"]) == 0
    assert main(base + ["find", "--all", "Nobody"]) == 1
    assert "No person called" in capsys.readouterr().err
    assert len(list((tmp_path / "o").glob("duo*.jpg"))) == 2


def test_web(tmp_path, pics):
    app = create_app(tmp_path / "lib", tmp_path / "out", FakeEngine)
    c, h = app.test_client(), {"X-FaceAlbum": "1"}
    assert c.post("/api/scan", json={"folder": str(pics)}).status_code == 403
    assert c.get("/api/state", headers={"Host": "evil.example"}).status_code == 403
    assert c.post("/api/scan", json={"folder": str(pics)}, headers=h).status_code == 200

    def finish():
        for _ in range(100):
            if not c.get("/api/job").json["running"]:
                break
            time.sleep(0.1)
        return c.get("/api/job").json
    finish()
    st = c.get("/api/state").json
    assert st["job"]["error"] is None and st["photos"] == 6 and st["unsorted"] == 1
    p = st["people"][0]
    assert c.get(f"/face/{p['cover']}").mimetype == "image/jpeg"
    assert c.post(f"/api/person/{p['id']}/name", json={"name": "Ann"}, headers=h).status_code == 200
    assert c.post("/api/find", json={"rule": {"all": ["Ann"]}}, headers=h).json["count"] == 4
    assert c.post("/api/build", headers=h, json={"kind": "collage", "name": "w x", "save": True,
                  "rule": {"all": ["Ann"]}, "style": {"size": "300x300"}}).status_code == 200
    r = finish()["result"]
    assert c.get(r["urls"][0]).status_code == 200
    assert c.get("/api/state").json["recipes"][0]["name"] == "w x"
    assert c.get("/output/../lib/library.db").status_code == 404
    assert c.post("/api/build", json={"rule": {"since": "x"}}, headers=h).status_code == 400
