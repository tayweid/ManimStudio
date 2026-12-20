"""Plot labels inherit the same typography as any other Text mobject."""

from __future__ import annotations

TICK_SIZE = 20
TITLE_SIZE = 26


def label(text: str, font_size: float = TICK_SIZE, **options):
    """A piece of text as a mobject of glyph outlines."""
    from manimstudio.mobject.svg.text_mobject import Text

    return Text(str(text), font_size=font_size, **options)


def number(value: float, step: float) -> str:
    """A tick value written with as many decimals as its step needs."""
    decimals = 0
    while decimals < 6 and abs(step * 10 ** decimals - round(step * 10 ** decimals)) > 1e-9:
        decimals += 1
    text = f"{value:.{decimals}f}"
    return "0" if float(text) == 0 else text
