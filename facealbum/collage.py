"""Collage layouts. Crops are placed around the chosen people's faces."""
from __future__ import annotations

import math
import random
import re
from dataclasses import dataclass
from pathlib import Path

from PIL import Image, ImageColor, ImageDraw, ImageFilter, ImageFont

from . import imaging
from .library import LibraryError

SIZES = {
    "square": (3000, 3000), "landscape": (3600, 2400), "portrait": (2400, 3600),
    "a4": (2480, 3508), "a4-landscape": (3508, 2480),
    "letter": (2550, 3300), "letter-landscape": (3300, 2550),
    "story": (1080, 1920), "wallpaper": (3840, 2160),
}
LAYOUTS = ("mosaic", "grid", "hero", "polaroid")


@dataclass
class Style:
    layout: str = "mosaic"
    size: str = "landscape"       # a name from SIZES, or WIDTHxHEIGHT in pixels
    title: str = ""
    background: str = "white"
    gap: int = 24
    per_page: int = 20
    seed: int = 1
    align_eyes: bool = False      # same eye position, size and level in every photo
    eye_x: int = 50               # where the eyes go, in % of each photo's frame
    eye_y: int = 50
    eye_size: int = 22            # distance between the eyes, in % of the frame's short side
    upscale: bool = False         # AI-sharpen photos that must be enlarged to fit
    upscale_strength: int = 60    # 100 is sharpest, lower looks more natural

    def pixels(self) -> tuple[int, int]:
        if self.size in SIZES:
            return SIZES[self.size]
        m = re.fullmatch(r"(\d{3,5})x(\d{3,5})", self.size.lower())
        if not m or not all(200 <= int(v) <= 12000 for v in m.groups()):
            raise LibraryError(f"Size must be one of {', '.join(SIZES)}, or WIDTHxHEIGHT "
                               "from 200 to 12000 pixels, such as 3000x2000.")
        return int(m[1]), int(m[2])

    def check(self):
        self.pixels()
        if self.layout not in LAYOUTS:
            raise LibraryError(f"Layout must be one of {', '.join(LAYOUTS)}.")
        if not 0 <= self.gap <= 200:
            raise LibraryError("Gap must be from 0 to 200.")
        if not 1 <= self.per_page <= 100:
            raise LibraryError("Photos per page must be from 1 to 100.")
        if not 1 <= self.upscale_strength <= 100:
            raise LibraryError("Upscale strength must be from 1 to 100.")
        if not (0 <= self.eye_x <= 100 and 0 <= self.eye_y <= 100 and 3 <= self.eye_size <= 80):
            raise LibraryError("Eye position must be 0-100 and eye size 3-80 (percent).")
        try:
            ImageColor.getrgb(self.background)
        except ValueError:
            raise LibraryError(f"Unknown colour '{self.background}'. Try white or #202020.") from None


# ---------------------------------------------------------------------- layout maths

def split_even(n: int, rows: int) -> list[int]:
    return [n // rows + (1 if r < n % rows else 0) for r in range(rows)]


def split_by_width(ratios: list[float], rows: int) -> list[int]:
    """Split photos, in order, into rows of similar total width."""
    counts, i, left = [], 0, sum(ratios)
    for r in range(rows):
        remaining = rows - r
        if remaining == 1:
            counts.append(len(ratios) - i)
            break
        target, total, n = left / remaining, 0.0, 0
        while i + n < len(ratios) - (remaining - 1):
            if n and total + ratios[i + n] / 2 > target:
                break
            total += ratios[i + n]
            n += 1
        counts.append(n)
        i += n
        left -= total
    return counts


def cells(ratios, box, gap, layout) -> list[tuple[int, int, int, int]]:
    """A rectangle (x0, y0, x1, y1) for each photo, exactly filling box."""
    x0, y0, x1, y1 = box
    w, h, n = x1 - x0, y1 - y0, len(ratios)
    if layout == "hero" and n > 1:
        if w >= h:
            cut = x0 + round((w - gap) * (0.6 if n > 2 else 0.5))
            a, b = (x0, y0, cut, y1), (cut + gap, y0, x1, y1)
        else:
            cut = y0 + round((h - gap) * (0.6 if n > 2 else 0.5))
            a, b = (x0, y0, x1, cut), (x0, cut + gap, x1, y1)
        return [a] + cells(ratios[1:], b, gap, "mosaic")

    best = None
    for rows in range(1, n + 1):
        counts = split_even(n, rows) if layout == "grid" else split_by_width(ratios, rows)
        i, heights = 0, []
        for c in counts:
            share = c * 1.0 if layout == "grid" else sum(ratios[i:i + c])
            heights.append(max(1.0, w - gap * (c - 1)) / share)
            i += c
        avail = h - gap * (rows - 1)
        if avail < rows:
            break
        # How far the natural height is from filling the page: 0 means no cropping needed.
        cost = abs(math.log(sum(heights) / avail))
        if best is None or cost < best[0]:
            best = (cost, counts, heights, avail)
    _, counts, heights, avail = best
    if layout == "grid":
        heights = [1.0] * len(counts)
    out, i, y, total = [], 0, float(y0), sum(heights)
    for r, c in enumerate(counts):
        bottom = float(y1) if r == len(counts) - 1 else y + heights[r] / total * avail
        shares = [1.0] * c if layout == "grid" else ratios[i:i + c]
        x, usable = float(x0), w - gap * (c - 1)
        for k in range(c):
            right = float(x1) if k == c - 1 else x + shares[k] / sum(shares) * usable
            out.append((round(x), round(y), max(round(x) + 1, round(right)),
                        max(round(y) + 1, round(bottom))))
            x = right + gap
        i += c
        y = bottom + gap
    return out


def even_cells(n, box, gap, shape=1.0) -> list[tuple[int, int, int, int]]:
    """Identical cells, close to the given width/height shape, with a centred last row."""
    x0, y0, x1, y1 = box
    best = None
    for cols in range(1, n + 1):
        rows = math.ceil(n / cols)
        w, h = (x1 - x0 - gap * (cols - 1)) // cols, (y1 - y0 - gap * (rows - 1)) // rows
        if min(w, h) < 1:
            continue
        # Prefer the right shape and few empty places.
        cost = abs(math.log(w / h / shape)) + 0.7 * (cols * rows - n) / n
        if best is None or cost < best[0]:
            best = (cost, cols, w, h)
    if best is None:
        raise LibraryError("Too many photos for this size. Use fewer per page or a smaller gap.")
    _, cols, w, h = best
    out = []
    for i in range(n):
        r, k = divmod(i, cols)
        in_row = min(cols, n - r * cols)
        left = x0 + (x1 - x0 - in_row * w - (in_row - 1) * gap) // 2 + k * (w + gap)
        top = y0 + r * (h + gap)
        out.append((left, top, left + w, top + h))
    return out


def crop_box(size, target_ratio, focus) -> tuple[float, float, float, float]:
    """Largest crop of the given shape, moved to keep the faces inside."""
    w, h = size
    cw, ch = (h * target_ratio, h) if w / h > target_ratio else (w, w / target_ratio)
    if focus:
        fx0, fy0 = min(f[0] for f in focus) * w, min(f[1] for f in focus) * h
        fx1, fy1 = max(f[0] + f[2] for f in focus) * w, max(f[1] + f[3] for f in focus) * h
        if fx1 - fx0 > cw or fy1 - fy0 > ch:  # not everyone fits: favour the largest face
            f = max(focus, key=lambda b: b[2] * b[3])
            fx0, fy0, fx1, fy1 = f[0] * w, f[1] * h, (f[0] + f[2]) * w, (f[1] + f[3]) * h
        cx, cy = (fx0 + fx1) / 2, (fy0 + fy1) / 2
    else:
        cx, cy = w / 2, h / 2
    left = min(max(0, cx - cw / 2), w - cw)
    top = min(max(0, cy - ch * 0.45), h - ch)
    return left, top, left + cw, top + ch


# -------------------------------------------------------------------------- drawing

def _font(px: int, text: str = ""):
    names = ["segoeuib.ttf", "Arial Bold.ttf", "DejaVuSans-Bold.ttf"]
    if any(ord(c) > 0x24F for c in text):  # scripts Segoe UI may lack
        names = ["Nirmala.ttc", "NirmalaB.ttf", "msyh.ttc"] + names
    for name in names:
        try:
            return ImageFont.truetype(name, px)
        except OSError:
            continue
    return ImageFont.load_default(px)


def _sharpen(im, factor, style):
    """Enlarge up to 4x when the style asks for it and it would make a visible difference."""
    if not style.upscale or factor < 1.15:
        return im
    from .upscale import upscale
    return upscale(im, min(4, factor), style.upscale_strength)


def _eye_aligned(photo, size, style):
    """Rotate, scale and shift so the eyes are level at the chosen spot. Where the photo
    ends inside the frame, a blurred copy of it fills the rest."""
    w, h = size
    im = imaging.load_image(photo["path"], 4000)
    ax, ay, bx, by, face_w = photo["eyes"]
    a, b = complex(ax * im.width, ay * im.height), complex(bx * im.width, by * im.height)
    # Eyes look close together on a turned head; the face width stops it being over-enlarged.
    spread = max(abs(b - a), 0.3 * face_w * im.width, 1.0)
    turn = (b - a) / abs(b - a) if abs(b - a) > 1e-6 else 1
    step = turn * spread / (min(w, h) * style.eye_size / 100)  # source pixels per output pixel
    mid = (a + b) / 2
    if abs(step) > 1:  # shrink first, for a smooth result
        small = im.resize((max(1, round(im.width / abs(step))), max(1, round(im.height / abs(step)))),
                          Image.Resampling.LANCZOS)
        mid = complex(mid.real * small.width / im.width, mid.imag * small.height / im.height)
        step, im = step / abs(step), small
    back = im.crop(tuple(round(v) for v in crop_box(im.size, w / h, []))).resize((w, h))
    back = back.filter(ImageFilter.GaussianBlur(max(4, min(w, h) // 20)))
    spot = complex(w * style.eye_x / 100, h * style.eye_y / 100)
    if style.upscale and abs(step) < 1:  # only the visible part, as upscaling is slow
        corners = [mid + step * (complex(x, y) - spot) for x in (0, w) for y in (0, h)]
        x0, y0 = (max(0, int(min(f(c) for c in corners)) - 4) for f in (lambda c: c.real, lambda c: c.imag))
        x1 = min(im.width, int(max(c.real for c in corners)) + 5)
        y1 = min(im.height, int(max(c.imag for c in corners)) + 5)
        part = im.crop((x0, y0, x1, y1))
        im = _sharpen(part, 1 / abs(step), style)
        grow = im.width / part.width
        mid, step = (mid - complex(x0, y0)) * grow, step * grow
    start = mid - step * spot
    matrix = (step.real, -step.imag, start.real, step.imag, step.real, start.imag)
    view = im.transform((w, h), Image.Transform.AFFINE, matrix, Image.Resampling.BICUBIC)
    mask = Image.new("L", im.size, 255).transform((w, h), Image.Transform.AFFINE, matrix)
    back.paste(view, (0, 0), mask)
    return back


def _fitted(photo, size, style):
    if style.align_eyes:
        return _eye_aligned(photo, size, style)
    w, h = size
    im = imaging.load_image(photo["path"], max(w, h) * 3)
    im = im.crop(tuple(round(v) for v in crop_box(im.size, w / h, photo["focus"])))
    im = _sharpen(im, w / im.width, style)
    return im.resize((w, h), Image.Resampling.LANCZOS)


def _polaroids(canvas, photos, box, style):
    rng = random.Random(style.seed)
    x0, y0, x1, y1 = box
    w, h, n = x1 - x0, y1 - y0, len(photos)
    cols = max(1, min(n, round(math.sqrt(n * w / h))))
    rows = math.ceil(n / cols)
    counts = split_even(n, rows)
    cw, ch = w / max(counts), h / rows
    side = max(20, int(min(cw, ch / 1.18) * 0.92))
    spots = [(x0 + (w - c * cw) / 2 + (k + 0.5) * cw, y0 + (r + 0.5) * ch)
             for r, c in enumerate(counts) for k in range(c)]
    for photo, (cx, cy) in zip(photos, spots):
        edge = max(2, side // 18)
        card = Image.new("RGBA", (side, int(side * 1.16)), (252, 252, 250, 255))
        card.paste(_fitted(photo, (side - 2 * edge, side - 2 * edge), style), (edge, edge))
        card = card.rotate(rng.uniform(-7, 7), Image.Resampling.BICUBIC, expand=True)
        blur = max(2, side // 40)
        shadow = Image.new("RGBA", (card.width + 6 * blur, card.height + 6 * blur), (0, 0, 0, 0))
        shadow.paste((0, 0, 0, 110), (3 * blur, 3 * blur), card.getchannel("A"))
        shadow = shadow.filter(ImageFilter.GaussianBlur(blur))
        px = min(max(0, round(cx - card.width / 2)), max(0, canvas.width - card.width))
        py = min(max(0, round(cy - card.height / 2)), max(0, canvas.height - card.height))
        canvas.paste(shadow, (px - 2 * blur, py - 2 * blur), shadow)
        canvas.paste(card, (px, py), card)


def _pairs(canvas, items, box, style, ink):
    """Two people side by side in each block, with their ages underneath."""
    draw = ImageDraw.Draw(canvas)
    inner = max(4, style.gap // 3)
    for item, (x0, y0, x1, y1) in zip(items, even_cells(len(items), box, max(style.gap, 8), 1.7)):
        w = (x1 - x0 - inner) // 2
        px = max(12, min((y1 - y0) // 11, w // 9))
        h = max(1, y1 - y0 - round(px * 1.6))
        for k, photo in enumerate(item["pair"]):
            left, size = x0 + k * (w + inner), px
            canvas.paste(_fitted(photo, (w, h), style), (left, y0))
            while size > 8 and draw.textlength(photo["caption"], _font(size, photo["caption"])) > w:
                size -= 1
            draw.text((left + w / 2, y0 + h + px * 0.8), photo["caption"], anchor="mm", fill=ink,
                      font=_font(size, photo["caption"]))


def render_page(photos, style: Style, title="") -> Image.Image:
    W, H = style.pixels()
    bg = ImageColor.getrgb(style.background)[:3]
    canvas = Image.new("RGB", (W, H), bg)
    margin = max(style.gap, 0)
    top = margin
    dark = 0.299 * bg[0] + 0.587 * bg[1] + 0.114 * bg[2] < 140
    ink = "white" if dark else "#222222"
    if title:
        px = max(24, min(W, H) // 16)
        draw = ImageDraw.Draw(canvas)
        while px > 14 and draw.textlength(title, font=_font(px, title)) > W * 0.92:
            px = int(px * 0.9)
        draw.text((W / 2, margin + px * 0.9), title, font=_font(px, title), anchor="mm",
                  fill=ink)
        top = margin + int(px * 1.8)
    box = (margin, top, W - margin, H - margin)
    if "pair" in photos[0]:
        _pairs(canvas, photos, box, style, ink)
        return canvas
    if style.layout == "polaroid":
        _polaroids(canvas, photos, box, style)
        return canvas
    if style.align_eyes and style.layout != "hero":  # equal frames, so the eyes line up
        for photo, (x0, y0, x1, y1) in zip(photos, even_cells(len(photos), box, style.gap)):
            canvas.paste(_fitted(photo, (x1 - x0, y1 - y0), style), (x0, y0))
        return canvas
    ratios = [min(3.0, max(0.4, p["width"] / p["height"])) for p in photos]
    for photo, (x0, y0, x1, y1) in zip(photos, cells(ratios, box, style.gap, style.layout)):
        canvas.paste(_fitted(photo, (x1 - x0, y1 - y0), style), (x0, y0))
    return canvas


def usable(photos) -> tuple[list, list]:
    """Split photos into those that still open and those that are missing or damaged."""
    good, bad = [], []
    for p in photos:
        try:
            for one in p.get("pair", [p]):
                current = one["path"]
                imaging.load_image(current, 64)
            good.append(p)
        except Exception:
            bad.append(current)
    return good, bad


def _per_page(photos, style) -> int:
    return max(1, style.per_page // 2) if "pair" in photos[0] else style.per_page


def pages(photos, style: Style):
    """Yield page images, spreading photos evenly so the last page isn't nearly empty."""
    style.check()
    n = math.ceil(len(photos) / _per_page(photos, style))
    i = 0
    for k, count in enumerate(split_even(len(photos), n)):
        yield render_page(photos[i:i + count], style, style.title if k == 0 else "")
        i += count


def make_collage(photos, out: Path, style: Style) -> tuple[list[Path], list[str]]:
    """Write a .jpg/.png per page, or a single multi-page .pdf. Never overwrites."""
    style.check()
    if out.suffix.lower() not in (".jpg", ".jpeg", ".png", ".pdf"):
        raise LibraryError("Collage file must end in .jpg, .png or .pdf.")
    photos, bad = usable(photos)
    if not photos:
        raise LibraryError("No matching photos could be opened.")
    imaging.ensure_output_dir(out.parent)
    if out.suffix.lower() == ".pdf":
        ims = list(pages(photos, style))
        out = imaging.unique_path(out)
        ims[0].save(out, save_all=True, append_images=ims[1:], resolution=300, quality=92)
        return [out], bad
    many = len(photos) > _per_page(photos, style)
    written = []
    for k, im in enumerate(pages(photos, style), 1):
        path = imaging.unique_path(out.with_name(f"{out.stem}-{k}{out.suffix}") if many else out)
        im.save(path, quality=93, dpi=(300, 300))
        written.append(path)
    return written, bad
