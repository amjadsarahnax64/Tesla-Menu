"""The terminal wordmark and English quote strip."""

from rich import box
from rich.align import Align
from rich.console import Group
from rich.panel import Panel
from rich.text import Text

HEADER_BG = "#242630"
FACE_RED = "#fb5876"
SHADOW_RED = "#ba627c"
QUOTE_BG = "#242424"
QUOTE_RULE = "#77dfdf"
WHITE = "#eff4f4"

# TESLA typeset with the ANSI Shadow FIGlet font.
WORDMARK = (
    '████████╗███████╗███████╗██╗      █████╗',
    '╚══██╔══╝██╔════╝██╔════╝██║     ██╔══██╗',
    '   ██║   █████╗  ███████╗██║     ███████║',
    '   ██║   ██╔══╝  ╚════██║██║     ██╔══██║',
    '   ██║   ███████╗███████║███████╗██║  ██║',
    '   ╚═╝   ╚══════╝╚══════╝╚══════╝╚═╝  ╚═╝',
)
WORDMARK_WIDTH = max(map(len, WORDMARK))


def wordmark():
    logo = Text(style=SHADOW_RED, no_wrap=True)
    for index, row in enumerate(WORDMARK):
        if index:
            logo.append("\n")
        for char in row:
            logo.append(char, style=FACE_RED if char == "█" else None)
    return logo


def render_banner(quote, width):
    name = Align.center(Text("TESLA", style=f"bold {FACE_RED}"))
    subtitle = Align.center(Text("NVIDIA Model Checker", style=f"bold {WHITE}"))
    if width >= WORDMARK_WIDTH + 4:
        title = Group(Align.center(wordmark()), Text(), name, subtitle)
    else:
        title = Group(name, subtitle)
    header = Panel(title, box=box.SQUARE, width=width, padding=(1, 1),
                   style=f"{WHITE} on {HEADER_BG}", border_style=HEADER_BG)
    strip = Panel(Text(f'"{quote}"', style=f"bold {WHITE}"), box=box.HORIZONTALS,
                  width=width, padding=(0, 2),
                  style=f"{WHITE} on {QUOTE_BG}", border_style=QUOTE_RULE)
    return Group(header, strip)
