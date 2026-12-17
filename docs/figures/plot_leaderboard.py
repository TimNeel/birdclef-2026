"""Plot the public leaderboard score of every submission.

Reads leaderboard.csv next to this script and writes leaderboard-light.png and
leaderboard-dark.png, one for each of GitHub's colour themes:

    python docs/figures/plot_leaderboard.py
"""

from pathlib import Path

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.lines import Line2D

HERE = Path(__file__).parent

THEMES = {
    "light": {
        "surface": "#ffffff",
        "ink": "#191919",
        "ink_secondary": "#666666",
        "grid": "#e7e7e7",
        "axis": "#c2c2c2",
        "best": "#257de0",
        "other": "#8f8f8f",
    },
    "dark": {
        "surface": "#191919",
        "ink": "#efefef",
        "ink_secondary": "#9c9c9c",
        "grid": "#303030",
        "axis": "#474747",
        "best": "#338ced",
        "other": "#6e6e6e",
    },
}

# Where each milestone's label sits: offset from its marker in points, and alignment.
LABEL_PLACEMENT = {
    "EfficientNet-B0 baseline": ((8, -14), "left"),
    "Overlapping windows + smoothing": ((-10, 0), "right"),
    "Fine-tuned on its own pseudo-labels": ((-10, 4), "right"),
    "HGNetV2 + waveform MixUp": ((8, -14), "left"),
    "Distilled from Perch v2": ((8, -14), "left"),
    "Perch prototypes alone": ((-10, 0), "right"),
    "CNN + Perch blend": ((-10, 0), "right"),
    "× hour, month and site prior": ((0, 12), "center"),
}

REVIEW = pd.Timestamp("2026-04-15 07:00")
X_RANGE = (pd.Timestamp("2026-04-07 12:00"), pd.Timestamp("2026-05-01 00:00"))
Y_RANGE = (0.815, 0.915)


def load() -> pd.DataFrame:
    """Scored submissions in time order, with the best public score so far."""
    df = pd.read_csv(HERE / "leaderboard.csv", parse_dates=["submitted_utc"])
    df = df.dropna(subset=["public"]).sort_values("submitted_utc").reset_index(drop=True)
    df["best"] = df["public"].cummax()
    df["is_record"] = df["public"] > df["best"].shift(fill_value=0)
    return df


def plot(df: pd.DataFrame, theme: dict[str, str], path: Path) -> None:
    plt.rcParams["font.family"] = ["Helvetica Neue", "Arial", "DejaVu Sans"]
    fig, ax = plt.subplots(figsize=(10, 5.6), dpi=200)
    fig.patch.set_facecolor(theme["surface"])
    ax.set_facecolor(theme["surface"])
    fig.subplots_adjust(left=0.07, right=0.98, top=0.83, bottom=0.09)

    # The best score so far, carried on to the end of the work.
    steps_x = [*df["submitted_utc"], pd.Timestamp("2026-04-30 23:59")]
    steps_y = [*df["best"], df["best"].iloc[-1]]
    ax.step(steps_x, steps_y, where="post", color=theme["best"], lw=1.8, zorder=2)

    ring = {"edgecolors": theme["surface"], "linewidths": 1.6, "s": 58, "zorder": 3}
    others = df[~df["is_record"]]
    records = df[df["is_record"]]
    ax.scatter(others["submitted_utc"], others["public"], color=theme["other"], **ring)
    ax.scatter(records["submitted_utc"], records["public"], color=theme["best"], **ring)

    for row in df.dropna(subset=["milestone"]).itertuples():
        offset, align = LABEL_PLACEMENT[row.milestone]
        text = row.milestone
        if row.public == df["public"].max():
            text += f"\nbest: public {row.public:.3f}, private {row.private:.3f}"
        ax.annotate(
            text,
            xy=(row.submitted_utc, row.public),
            xytext=offset,
            textcoords="offset points",
            ha=align,
            va="bottom" if offset[1] > 8 else "center",
            fontsize=9.5,
            color=theme["ink"],
            linespacing=1.4,
        )

    ax.axvline(REVIEW, color=theme["ink_secondary"], lw=1.2, ls=(0, (6, 4)), zorder=1)
    ax.text(
        REVIEW + pd.Timedelta(hours=6),
        Y_RANGE[1] - 0.002,
        "15 Apr: review of the forum\nand public notebooks",
        fontsize=9,
        color=theme["ink_secondary"],
        va="top",
        linespacing=1.4,
    )

    ax.set_xlim(*X_RANGE)
    ax.set_ylim(*Y_RANGE)
    ax.xaxis.set_major_locator(mdates.DayLocator(bymonthday=[8, 12, 16, 20, 24, 28]))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%-d Apr"))
    ax.yaxis.set_major_formatter(lambda y, _: f"{y:.2f}")
    ax.grid(axis="y", color=theme["grid"], lw=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(theme["axis"])
    ax.tick_params(colors=theme["ink_secondary"], labelsize=9.5, length=0, pad=6)

    legend_marks = [
        Line2D(
            [],
            [],
            color=theme["best"],
            lw=1.8,
            marker="o",
            markersize=7,
            markeredgecolor=theme["surface"],
            label="New best score",
        ),
        Line2D(
            [],
            [],
            color=theme["other"],
            lw=0,
            marker="o",
            markersize=7,
            markeredgecolor=theme["surface"],
            label="Other submission",
        ),
    ]
    legend = ax.legend(
        handles=legend_marks,
        loc="upper left",
        frameon=False,
        fontsize=9.5,
        handlelength=1.8,
        borderaxespad=0.2,
    )
    for text in legend.get_texts():
        text.set_color(theme["ink"])

    left = ax.get_position().x0
    fig.text(
        left,
        0.945,
        "Public leaderboard score of every submission",
        fontsize=13,
        color=theme["ink"],
        weight="semibold",
    )
    fig.text(
        left,
        0.895,
        "BirdCLEF+ 2026, macro ROC-AUC on the hidden test soundscapes. "
        "Two submissions that failed to score aren't shown.",
        fontsize=9.5,
        color=theme["ink_secondary"],
    )

    fig.savefig(path, facecolor=theme["surface"])
    plt.close(fig)


if __name__ == "__main__":
    submissions = load()
    for name, theme in THEMES.items():
        plot(submissions, theme, HERE / f"leaderboard-{name}.png")
