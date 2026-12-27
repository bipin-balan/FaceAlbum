"""Age-transition videos: eyes locked in place while each photo fades into the next."""
from __future__ import annotations

import os
import re
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from . import imaging
from .ages import dated_photos, match_ages
from .collage import Style, _eye_aligned, _font, usable
from .library import Library, LibraryError
from .select import Rule

FPS = 30
MOST = 60           # photos (or pairs) used when no limit is given
MIN_FACE = 40       # pixels; smaller faces are only a blur when enlarged
SIZES = {"square": (1080, 1080), "landscape": (1920, 1080), "portrait": (1080, 1920),
         "story": (1080, 1920), "wallpaper": (3840, 2160)}


@dataclass
class Timing:
    seconds: float = 1.2     # how long each photo stays still
    fade: float = 0.8        # how long it takes to turn into the next one
    caption: str = "age"     # age, date or none

    @classmethod
    def from_dict(cls, data: dict) -> "Timing":
        if set(data) - set(cls.__dataclass_fields__):
            raise LibraryError("Unknown video setting.")
        t = cls(**{k: v for k, v in data.items() if v is not None and v != ""})
        try:
            t.seconds, t.fade = float(t.seconds), float(t.fade)
        except (TypeError, ValueError):
            raise LibraryError("Video times must be numbers of seconds.") from None
        if not (0 <= t.seconds <= 30 and 0 <= t.fade <= 10 and t.seconds + t.fade >= 0.1):
            raise LibraryError("Use 0-30 seconds per photo and 0-10 seconds of fade, not both 0.")
        if t.caption not in ("age", "date", "none"):
            raise LibraryError("Caption must be age, date or none.")
        return t


def frame_size(size: str) -> tuple[int, int]:
    m = re.fullmatch(r"(\d{3,4})x(\d{3,4})", size.lower())
    w, h = SIZES.get(size) or ((int(m[1]), int(m[2])) if m else (0, 0))
    if not (200 <= w <= 3840 and 200 <= h <= 3840):
        raise LibraryError(f"Video size must be {', '.join(SIZES)}, or WIDTHxHEIGHT up to 3840.")
    return w // 2 * 2, h // 2 * 2  # H.264 needs even numbers


def _face_px(p) -> float:
    return p["eyes"][4] * p["width"]


def _quality(p) -> float:
    """Prefer large faces that look at the camera (eyes far apart for the face width)."""
    ax, ay, bx, by, w = p["eyes"]
    apart = np.hypot((bx - ax) * p["width"], (by - ay) * p["height"]) / max(1.0, w * p["width"])
    return min(_face_px(p), 300) * min(apart, 0.42)


def spread(items: list[tuple[float, dict]], most: int) -> list[dict]:
    """At most this many photos, evenly spaced in time, taking the best face each time."""
    if len(items) <= most:
        return [p for _, p in items]
    first, last = items[0][0], items[-1][0]
    if last == first:
        return [p for _, p in items[:most]]
    slots: dict[int, dict] = {}
    for when, p in items:
        k = min(most - 1, int((when - first) / (last - first) * most))
        if k not in slots or _quality(p) > _quality(slots[k]):
            slots[k] = p
    return [slots[k] for k in sorted(slots)]


def pick_video(lib: Library, rule: Rule, match: dict | None) -> tuple[list[dict], list[str]]:
    """Photos in the order the person grew up, or age-matched pairs."""
    most = rule.limit or MOST
    if match:
        items, notes = match_ages(lib, match, replace(rule, limit=(rule.limit or 2 * MOST)))
    else:
        people = rule.all + rule.any
        if len(people) != 1:
            raise LibraryError("Choose exactly one person for the video, "
                               "or pair two people at similar ages.")
        notes = []
        timed = dated_photos(lib, people[0], rule, notes)
        clear = [t for t in timed if _face_px(t[1]) >= MIN_FACE]
        if len(clear) < len(timed):
            notes.append(f"{len(timed) - len(clear)} photo(s) left out: the face is too small.")
        items = spread(clear, most)
        if len(items) < len(clear):
            notes.append(f"Using {len(items)} of {len(clear)} photos, spread evenly over time.")
        if not items:
            raise LibraryError(" ".join(["No photos can be used for the video."] + notes))
    if rule.sort == "newest":
        items = items[::-1]
    return items, notes


def _still(item, size, style: Style, caption: str) -> np.ndarray:
    w, h = size
    canvas = Image.new("RGB", size, style.background)
    shots = item.get("pair", [item])
    gap = 4 if len(shots) > 1 else 0
    part = (w - gap * (len(shots) - 1)) // len(shots)
    draw = ImageDraw.Draw(canvas)

    def write(text, middle, y, room, px):
        while px > 10 and draw.textlength(text, font=_font(px, text)) > room * 0.94:
            px -= 1
        draw.text((middle, y), text, font=_font(px, text), anchor="mm", fill="white",
                  stroke_width=max(2, px // 14), stroke_fill="#202020")

    px = max(16, min(w, h) // 18)
    for k, photo in enumerate(shots):
        left = k * (part + gap)
        wide = part if k < len(shots) - 1 else w - left
        canvas.paste(_eye_aligned(photo, (wide, h), style), (left, 0))
        text = {"age": photo["caption"], "date": photo["taken"][:7]}.get(caption, "")
        if text:
            write(text, left + wide / 2, h - px * 1.3, wide, px)
    if style.title:
        write(style.title, w / 2, px * 1.3, w, px)
    return np.asarray(canvas)


def make_video(items, out: Path, style: Style, timing: Timing,
               progress=lambda done, total, msg: None) -> tuple[Path, list[str]]:
    """Write an H.264 .mp4. Never overwrites, and leaves nothing behind if it fails."""
    import av
    style.check()
    size = frame_size(style.size)
    items, bad = usable(items)
    if not items:
        raise LibraryError("None of the matching photos could be opened.")
    imaging.ensure_output_dir(out.parent)
    out = imaging.unique_path(out)
    part = out.with_name(f".{os.getpid()}-{out.name}.part")
    hold, fade = round(timing.seconds * FPS), round(timing.fade * FPS)
    try:
        with av.open(str(part), "w", format="mp4", options={"movflags": "faststart"}) as box:
            stream = box.add_stream("libx264", rate=FPS)
            codec = stream.codec_context
            codec.width, codec.height = size
            codec.pix_fmt = "yuv420p"
            codec.options = {"crf": "19", "preset": "veryfast"}

            def show(pixels, times=1):
                for _ in range(times):
                    box.mux(stream.encode(av.VideoFrame.from_ndarray(pixels, format="rgb24")))

            before = None
            for k, item in enumerate(items):
                progress(k, len(items), "photos added to the video")
                now = _still(item, size, style, timing.caption)
                if before is not None:
                    for f in range(1, fade + 1):
                        t = f / (fade + 1)
                        t = t * t * (3 - 2 * t)  # ease in and out
                        show(np.asarray(Image.blend(before, Image.fromarray(now), t)))
                # Pause longer on the first and last photo.
                show(now, max(1, hold) + (FPS // 2 if k in (0, len(items) - 1) else 0))
                before = Image.fromarray(now)
            box.mux(stream.encode())
        os.replace(part, out)
    finally:
        part.unlink(missing_ok=True)
    return out, bad
