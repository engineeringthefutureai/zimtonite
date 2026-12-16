#!/usr/bin/env python3
"""Rasterize assets/icons/favicon.svg into the PNG/ICO icon set.

Stdlib only (no Pillow/Cairo): the favicon is a handful of <polygon>,
<polyline> and <line> elements, so this renders exactly that subset with
supersampled coverage. Re-run after editing favicon.svg:

    python3 contrib/icons/render_icons.py

Outputs (into assets/icons/):
  favicon.ico            16/32/48 px, PNG-encoded ICO entries
  favicon-32.png         32 px, transparent (PNG favicon fallback)
  apple-touch-icon.png   180 px, opaque background (iOS adds rounded corners)
  icon-192.png           192 px, transparent (web manifest, purpose "any")
  icon-512.png           512 px, transparent (web manifest, purpose "any")
  icon-maskable-512.png  512 px, opaque, art inside the 80% safe zone
"""

import math
import struct
import sys
import xml.etree.ElementTree as ET
import zlib
from pathlib import Path

ICONS_DIR = Path(__file__).resolve().parents[2] / "assets" / "icons"
SVG_PATH = ICONS_DIR / "favicon.svg"
NS = "{http://www.w3.org/2000/svg}"

# Brand teal "accent-soft" ground for icons that must be opaque.
OPAQUE_BG = (0xE6, 0xF3, 0xF3)


def parse_color(value):
    value = value.strip().lstrip("#")
    if len(value) == 3:
        value = "".join(c * 2 for c in value)
    return tuple(int(value[i : i + 2], 16) for i in (0, 2, 4))


def parse_points(text):
    nums = [float(n) for n in text.replace(",", " ").split()]
    return list(zip(nums[0::2], nums[1::2]))


def load_shapes(path):
    """Return draw ops in paint order: ("fill"|"stroke", pts, closed, rgb, alpha, width)."""
    root = ET.parse(path).getroot()
    vb = [float(n) for n in root.get("viewBox", "0 0 24 24").split()]
    ops = []

    def walk(el, inherited):
        style = dict(inherited)
        for key in ("fill", "stroke", "stroke-width", "stroke-opacity", "fill-opacity"):
            if el.get(key) is not None:
                style[key] = el.get(key)
        tag = el.tag.replace(NS, "")
        if tag in ("polygon", "polyline", "line"):
            if tag == "line":
                pts = [
                    (float(el.get("x1")), float(el.get("y1"))),
                    (float(el.get("x2")), float(el.get("y2"))),
                ]
            else:
                pts = parse_points(el.get("points"))
            closed = tag == "polygon"
            fill = style.get("fill", "#000")
            if closed and fill != "none":
                ops.append(("fill", pts, True, parse_color(fill),
                            float(style.get("fill-opacity", 1)), 0.0))
            stroke = style.get("stroke", "none")
            if stroke != "none":
                ops.append(("stroke", pts, closed, parse_color(stroke),
                            float(style.get("stroke-opacity", 1)),
                            float(style.get("stroke-width", 1))))
        for child in el:
            walk(child, style)

    walk(root, {})
    return vb, ops


def point_in_polygon(x, y, pts):
    inside = False
    n = len(pts)
    j = n - 1
    for i in range(n):
        xi, yi = pts[i]
        xj, yj = pts[j]
        if (yi > y) != (yj > y) and x < (xj - xi) * (y - yi) / (yj - yi) + xi:
            inside = not inside
        j = i
    return inside


def segments(pts, closed):
    segs = list(zip(pts, pts[1:]))
    if closed:
        segs.append((pts[-1], pts[0]))
    return segs


def dist2_to_segment(x, y, a, b):
    ax, ay = a
    bx, by = b
    dx, dy = bx - ax, by - ay
    len2 = dx * dx + dy * dy
    t = 0.0 if len2 == 0 else max(0.0, min(1.0, ((x - ax) * dx + (y - ay) * dy) / len2))
    px, py = ax + t * dx - x, ay + t * dy - y
    return px * px + py * py


def render(size, vb, ops, scale_frac=1.0, background=None, ss=None):
    """Render to a list of RGBA float pixels (premultiplied-free, 0..1)."""
    ss = ss or (8 if size <= 64 else 4)
    vx, vy, vw, vh = vb
    unit = size * scale_frac / max(vw, vh)
    off_x = (size - vw * unit) / 2 - vx * unit
    off_y = (size - vh * unit) / 2 - vy * unit

    if background:
        bg = tuple(c / 255 for c in background)
        px = [[bg[0], bg[1], bg[2], 1.0] for _ in range(size * size)]
    else:
        px = [[0.0, 0.0, 0.0, 0.0] for _ in range(size * size)]

    offsets = [(i + 0.5) / ss for i in range(ss)]
    for kind, pts, closed, rgb, alpha, width in ops:
        dpts = [(off_x + x * unit, off_y + y * unit) for x, y in pts]
        half = width * unit / 2
        segs = segments(dpts, closed) if kind == "stroke" else None
        half2 = half * half
        x0 = max(0, int(math.floor(min(p[0] for p in dpts) - half)))
        x1 = min(size, int(math.ceil(max(p[0] for p in dpts) + half)))
        y0 = max(0, int(math.floor(min(p[1] for p in dpts) - half)))
        y1 = min(size, int(math.ceil(max(p[1] for p in dpts) + half)))
        col = tuple(c / 255 for c in rgb)
        for py in range(y0, y1):
            for pxx in range(x0, x1):
                hits = 0
                for oy in offsets:
                    sy = py + oy
                    for ox in offsets:
                        sx = pxx + ox
                        if kind == "fill":
                            if point_in_polygon(sx, sy, dpts):
                                hits += 1
                        else:
                            for a, b in segs:
                                if dist2_to_segment(sx, sy, a, b) <= half2:
                                    hits += 1
                                    break
                if not hits:
                    continue
                cov = alpha * hits / (ss * ss)
                dst = px[py * size + pxx]
                out_a = cov + dst[3] * (1 - cov)
                for c in range(3):
                    dst[c] = (col[c] * cov + dst[c] * dst[3] * (1 - cov)) / out_a
                dst[3] = out_a
    return px


def encode_png(size, px):
    raw = bytearray()
    for y in range(size):
        raw.append(0)  # filter: none
        for x in range(size):
            r, g, b, a = px[y * size + x]
            raw += bytes(round(max(0.0, min(1.0, v)) * 255) for v in (r, g, b, a))

    def chunk(tag, data):
        body = tag + data
        return struct.pack(">I", len(data)) + body + struct.pack(">I", zlib.crc32(body))

    ihdr = struct.pack(">IIBBBBB", size, size, 8, 6, 0, 0, 0)
    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr)
            + chunk(b"IDAT", zlib.compress(bytes(raw), 9)) + chunk(b"IEND", b""))


def encode_ico(pngs):
    """ICO container with PNG-encoded images (supported by all current browsers/OSes)."""
    header = struct.pack("<HHH", 0, 1, len(pngs))
    offset = 6 + 16 * len(pngs)
    entries, data = b"", b""
    for size, png in pngs:
        dim = 0 if size >= 256 else size
        entries += struct.pack("<BBBBHHII", dim, dim, 0, 0, 1, 32, len(png), offset)
        offset += len(png)
        data += png
    return header + entries + data


def main():
    vb, ops = load_shapes(SVG_PATH)
    if not ops:
        sys.exit(f"no drawable shapes found in {SVG_PATH}")

    def png(size, **kw):
        return encode_png(size, render(size, vb, ops, **kw))

    outputs = {
        "favicon.ico": encode_ico([(s, png(s)) for s in (16, 32, 48)]),
        "favicon-32.png": png(32),
        "apple-touch-icon.png": png(180, scale_frac=0.78, background=OPAQUE_BG),
        "icon-192.png": png(192),
        "icon-512.png": png(512),
        # Maskable safe zone is a centered circle of radius 40% of the icon;
        # the crystal's farthest point sits ~10.8 of 24 units from center.
        "icon-maskable-512.png": png(512, scale_frac=0.78, background=OPAQUE_BG),
    }
    for name, data in outputs.items():
        (ICONS_DIR / name).write_bytes(data)
        print(f"wrote {name} ({len(data)} bytes)")


if __name__ == "__main__":
    main()
