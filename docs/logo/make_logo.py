"""Draw the AtoMosaic logo as SVG. The word uses outlines of Open Sans Semibold (Apache 2.0).

Run: python make_logo.py /path/to/OpenSansSemibold.ttf   (needs fontTools)
"""
import math
import sys
from pathlib import Path

# Blues: Science Blue #1C3177 and its sub-colour #7F96C2 (Institute of Science Tokyo), and steps between and above them.
LIGHT = ("#1C3177", "#4E64A0", "#7F96C2", "#F28C28")  # dark tile, middle tile, pale tile, defect
DARK = ("#7F96C2", "#A6B7D8", "#D5DEEE", "#F7A44C")  # the same for dark backgrounds
HERE = Path(__file__).parent


def hexagon(x, y, r, color):
    """Hexagon tile with rounded corners."""
    s = r * 0.86
    points = " ".join(f"{x + s * math.sin(k * math.pi / 3):.2f},{y - s * math.cos(k * math.pi / 3):.2f}" for k in range(6))
    return f'<polygon points="{points}" fill="{color}" stroke="{color}" stroke-width="{2 * (r - s):.2f}" stroke-linejoin="round"/>'


def ring(x, y, r, color, w=3.2):
    return f'<circle cx="{x:.2f}" cy="{y:.2f}" r="{r - w / 2:.2f}" fill="none" stroke="{color}" stroke-width="{w}"/>'


def letter_a(palette):
    """The letter A laid with hexagonal tiles: one tile is swapped, one is missing."""
    deep, mid, pale, defect = palette
    d, r, out = 23.0, 12.0, []
    h = d * math.sqrt(3) / 2
    rows = [[0], [-.5, .5], [-1, 0, 1], [-1.5, -.5, .5, 1.5], [-2, 2]]
    colors = [[deep], [deep, mid], [deep, None, mid], [deep, defect, mid, pale], [deep, pale]]
    for k, (row, tint) in enumerate(zip(rows, colors)):
        for x, c in zip(row, tint):
            px, py = 60 + x * d, 60 + (k - 2) * h
            out.append(hexagon(px, py, r, c) if c else ring(px, py, r * .8, defect))
    return "\n".join(out)


def word(font_path, text, size, x0, y0, colors):
    from fontTools.pens.svgPathPen import SVGPathPen
    from fontTools.pens.transformPen import TransformPen
    from fontTools.ttLib import TTFont
    font = TTFont(font_path)
    glyphs, cmap, scale, out = font.getGlyphSet(), font.getBestCmap(), size / font["head"].unitsPerEm, []
    for ch, color in zip(text, colors):
        pen = SVGPathPen(glyphs)
        glyphs[cmap[ord(ch)]].draw(TransformPen(pen, (scale, 0, 0, -scale, x0, y0)))
        out.append(f'<path d="{pen.getCommands()}" fill="{color}"/>')
        x0 += glyphs[cmap[ord(ch)]].width * scale
    return "\n".join(out), x0


def save(name, body, width=120, height=120, title="AtoMosaic"):
    (HERE / name).write_text(f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width:.0f} {height}" role="img" '
                             f'aria-label="{title}">\n<title>{title}</title>\n{body}\n</svg>\n')


if __name__ == "__main__":
    save("icon.svg", letter_a(LIGHT))
    for name, palette, first, rest in (("logo.svg", LIGHT, LIGHT[1], LIGHT[0]), ("logo_dark.svg", DARK, DARK[0], "#F5F7FB")):
        text, end = word(sys.argv[1], "AtoMosaic", 58, 128, 80, [first] * 3 + [rest] * 6)
        save(name, letter_a(palette) + "\n" + text, end + 10)
