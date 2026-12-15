import json
from pathlib import Path

import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent
INK, SOFT, TEAL, GOLD, GRID = "#132b3e", "#415969", "#047567", "#a34c10", "#d7e1e6"
plt.rcParams.update({"font.family": "DejaVu Sans", "text.color": INK, "font.size": 13})


def label(x, y, text, size=13, color=INK, bold=False, align="left"):
    fig.text(
        x,
        y,
        text,
        fontsize=size,
        color=color,
        weight="bold" if bold else "normal",
        ha=align,
        va="center",
    )


def axis(y, height, limits, ticks):
    ax = fig.add_axes([0.29, y, 0.49, height])
    ax.set(xlim=limits, ylim=(-0.52, 1.52), yticks=[], xticks=ticks)
    ax.tick_params(axis="x", length=0, pad=5, labelsize=11, colors=SOFT)
    ax.spines[:].set_visible(False)
    ax.set_axisbelow(True)
    ax.grid(axis="x", color=GRID, lw=1)
    return ax


record = json.loads((ROOT / "03B.json").read_text())
qa, *outside = record["accuracy"]
change = 100 * (qa["correct"][1] - qa["correct"][0]) / qa["n"]
a, b = record["simulated_success"]["eval"]
fig = plt.figure(figsize=(11, 6.3), facecolor="white")
label(
    0.045,
    0.935,
    "QAB SMALL     /     STUDY 03B                                      GEMMA 4 31B IT",
    12,
    TEAL,
    True,
)
label(0.045, 0.851, "Better choices had a smaller effect on outcomes", 21, INK, True)
label(0.045, 0.783, "Change from the untuned model, in percentage points", 14, SOFT)
label(0.045, 0.679, "Fresh simulations of the same designs", 15, INK, True)
ax = axis(0.455, 0.178, (0, 32), [0, 10, 20, 30])
for y, title, gain in [(1, "Best choice", change), (0, "Operation success", 100 * (b - a))]:
    yy = 0.455 + 0.178 * (y + 0.52) / 2.04
    label(0.045, yy, title)
    ax.barh(y, gain, height=0.39, color=TEAL)
    label(0.81, yy, f"{gain:+.2f} pp", 14, TEAL, True)
label(0.045, 0.334, "Outside tests", 15, INK, True)
label(0.29, 0.334, "99.375% paired bootstrap intervals", 12, SOFT)
ax = axis(0.117, 0.171, (-1, 2), [-1, 0, 1, 2])
ax.axvline(0, color=INK, lw=1.3)
for y, item in zip((1, 0), outside, strict=True):
    title = item["name"]
    lo, hi = record["paired_intervals"]["outside_tests"][title]["interval"]
    gain = 100 * (item["correct"][1] - item["correct"][0]) / item["n"]
    assert lo <= 0 <= hi
    label(0.045, 0.117 + 0.171 * (y + 0.52) / 2.04, title)
    ax.plot([100 * lo, 100 * hi], [y, y], color=GOLD, lw=3, marker="|", ms=11)
    ax.scatter([gain], [y], color=GOLD, s=82, zorder=4)
    label(0.81, 0.117 + 0.171 * (y + 0.52) / 2.04, f"{gain:+.2f} pp", 14, GOLD, True)
label(
    0.045,
    0.028,
    "One training seed. Both outside intervals include zero. The panels use different scales.",
    11,
    SOFT,
)
fig.savefig(ROOT / "03B-outcomes.png", dpi=170)
