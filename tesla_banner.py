"""The terminal wordmark and English quote strip."""

from collections import Counter

from rich import box
from rich.align import Align
from rich.console import Group
from rich.panel import Panel
from rich.text import Text

HEADER_BG = "#242630"
FACE_RED = "#fa526d"
NEAR_OUTLINE = "#f68ca0"
FAR_OUTLINE = "#c95773"
SHADOW_FILL = "#492838"
QUOTE_BG = "#203d48"
QUOTE_RULE = "#77dfdf"
WHITE = "#eff4f4"

# Each rectangle contains x, y, width, and height in quarter-block coordinates.
LETTERS = (
    ((0, 0, 22, 4), (7, 3, 8, 12)),
    ((0, 0, 7, 15), (0, 0, 22, 3), (0, 6, 18, 3), (0, 12, 22, 3)),
    ((0, 0, 22, 3), (0, 0, 7, 9), (0, 6, 22, 3), (15, 6, 7, 9), (0, 12, 22, 3)),
    ((0, 0, 7, 15), (0, 12, 22, 3)),
    ((5, 0, 12, 3), (2, 1, 18, 3), (0, 3, 7, 12), (15, 3, 7, 12), (0, 7, 22, 3)),
)
QUADRANTS = " ▘▝▀▖▌▞▛▗▚▐▜▄▙▟█"
LOGO_WIDTH = 140
LOGO_HEIGHT = 18


def shade(face, dx, dy):
    silhouette = {(x + dx, y + dy) for x, y in face}
    outline = {
        (x + ox, y + oy)
        for x, y in silhouette
        for ox, oy in ((-1, 0), (1, 0), (0, -1), (0, 1))
    } - silhouette
    return silhouette, outline


def wordmark(columns, colored):
    face = {
        (x + index * 28 + 1, y)
        for index, letter in enumerate(LETTERS)
        for left, top, width, height in letter
        for x in range(left, left + width)
        for y in range(top, top + height)
    }
    far_fill, far_edge = shade(face, 4, 2)
    near_fill, near_edge = shade(face, 2, 1)
    layers = (
        (far_fill, SHADOW_FILL), (far_edge, FAR_OUTLINE),
        (near_fill, SHADOW_FILL), (near_edge, NEAR_OUTLINE), (face, FACE_RED),
    )
    pixels = {point: color for positions, color in layers for point in positions}
    priority = {color: rank for rank, color in enumerate(
        (HEADER_BG, SHADOW_FILL, FAR_OUTLINE, NEAR_OUTLINE, FACE_RED)
    )}
    rows = max(4, round(LOGO_HEIGHT * columns / LOGO_WIDTH))
    logo = Text(no_wrap=True)
    for row in range(rows):
        if row:
            logo.append("\n")
        for column in range(columns):
            corners = [
                pixels.get((
                    (2 * column + dx) * LOGO_WIDTH // (2 * columns),
                    (2 * row + dy) * LOGO_HEIGHT // (2 * rows),
                ), HEADER_BG)
                for dy in range(2) for dx in range(2)
            ]
            if not colored:
                mask = sum(1 << index for index, color in enumerate(corners) if color == FACE_RED)
                logo.append(QUADRANTS[mask])
                continue
            shades = Counter(corners)
            if len(shades) == 1:
                logo.append(" ", style=f"on {corners[0]}")
                continue
            foreground = max(shades, key=priority.__getitem__)
            background = max(
                (color for color in shades if color != foreground), key=shades.__getitem__
            )
            mask = sum(1 << index for index, color in enumerate(corners) if color == foreground)
            if foreground in (FAR_OUTLINE, NEAR_OUTLINE) and mask in (3, 12):
                glyph = "▔" if mask == 3 else "▁"
            else:
                glyph = QUADRANTS[mask]
            logo.append(glyph, style=f"{foreground} on {background}")
    return logo


def render_banner(quote, width, colored=True):
    name = Align.center(Text("TESLA", style=f"bold {FACE_RED}"))
    subtitle = Align.center(Text("NVIDIA Model Checker", style=f"bold {WHITE}"))
    if width >= 36:
        title = Group(Align.center(wordmark(min(LOGO_WIDTH // 2, width - 4), colored)),
                      Text(), name, subtitle)
    else:
        title = Group(name, subtitle)
    header = Panel(title, box=box.SQUARE, width=width, padding=(1, 1),
                   style=f"{WHITE} on {HEADER_BG}", border_style=HEADER_BG)
    strip = Panel(Text(f'"{quote}"', style=f"bold {WHITE}"), box=box.HORIZONTALS,
                  width=width, padding=(0, 2),
                  style=f"{WHITE} on {QUOTE_BG}", border_style=QUOTE_RULE)
    return Group(header, strip)
