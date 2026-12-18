"""Every piece of text a plot draws is made here, and nowhere else.

manims's text goes through manimpango, which publishes no Linux wheel:
it is the one thing that keeps these plots off Colab
(docs/plot_package_plan.md, "Keeping student install open"). With a
plot's labels all made by this one function, a second text route
(outlines read with fontTools, say) replaces it here without the plot
code changing.
"""

from __future__ import annotations

TICK_SIZE = 20
TITLE_SIZE = 26


def label(text: str, font_size: float = TICK_SIZE, **options):
    """A piece of text as a mobject of glyph outlines."""
    from manims.mobject.svg.text_mobject import Text

    return Text(str(text), font_size=font_size, **options)


def number(value: float, step: float) -> str:
    """A tick value written with as many decimals as its step needs."""
    decimals = 0
    while decimals < 6 and abs(step * 10 ** decimals - round(step * 10 ** decimals)) > 1e-9:
        decimals += 1
    text = f"{value:.{decimals}f}"
    return "0" if float(text) == 0 else text
