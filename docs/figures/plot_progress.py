"""Plot the public test score of every scored submission, in the order submitted.

Reads progress.csv next to this script and writes progress-light.png and
progress-dark.png, one for each of GitHub's colour themes:

    python docs/figures/plot_progress.py
"""

from pathlib import Path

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
        "other": "#84b9f3",
    },
    "dark": {
        "surface": "#191919",
        "ink": "#efefef",
        "ink_secondary": "#9c9c9c",
        "grid": "#303030",
        "axis": "#474747",
        "best": "#338ced",
        "other": "#1757ac",
    },
}

# Where each milestone's label sits, in data coordinates (submission, score), and its
# horizontal alignment. Labels far from their marker get a thin leader line.
LABEL_PLACEMENT = {
    "EfficientNet-B0 baseline": ((1.4, 0.8165), "left"),
    "Overlapping windows + smoothing": ((0.6, 0.8745), "left"),
    "Fine-tuned on its own pseudo-labels": ((4.6, 0.8625), "left"),
    "HGNetV2 + waveform MixUp": ((9.4, 0.8495), "left"),
    "Distilled from Perch v2": ((10.4, 0.8715), "left"),
    "Perch prototypes alone": ((11.6, 0.8905), "right"),
    "CNN + Perch blend": ((12.6, 0.9065), "right"),
    "× spatiotemporal prior": ((16.0, 0.9145), "center"),
}
LEADER_MIN_DISTANCE = 0.0095

X_RANGE = (0.3, 19.7)
Y_RANGE = (0.81, 0.93)


def load_scored_submissions() -> pd.DataFrame:
    """Scored submissions in order, with the best public score so far and new-best flags."""
    df = pd.read_csv(HERE / "progress.csv").sort_values("submission").reset_index(drop=True)
    df["best_so_far"] = df["public"].cummax()
    df["is_new_best"] = df["public"] > df["best_so_far"].shift(fill_value=0)
    return df


def plot(df: pd.DataFrame, theme: dict[str, str], path: Path) -> None:
    plt.rcParams["font.family"] = ["Helvetica Neue", "Arial", "DejaVu Sans"]
    fig, ax = plt.subplots(figsize=(8, 4.4), dpi=200)
    fig.patch.set_facecolor(theme["surface"])
    ax.set_facecolor(theme["surface"])
    fig.subplots_adjust(left=0.08, right=0.98, top=0.83, bottom=0.12)

    # The best score so far, carried on to the last submission.
    steps_x = [*df["submission"], df["submission"].iloc[-1] + 0.5]
    steps_y = [*df["best_so_far"], df["best_so_far"].iloc[-1]]
    ax.step(steps_x, steps_y, where="post", color=theme["best"], lw=1.6, zorder=2)

    ring = {"edgecolors": theme["surface"], "linewidths": 1.4, "s": 44, "zorder": 3}
    others = df[~df["is_new_best"]]
    new_bests = df[df["is_new_best"]]
    ax.scatter(others["submission"], others["public"], color=theme["other"], **ring)
    ax.scatter(new_bests["submission"], new_bests["public"], color=theme["best"], **ring)

    for row in df.dropna(subset=["milestone"]).itertuples():
        (x, y), align = LABEL_PLACEMENT[row.milestone]
        text = row.milestone.replace("windows + ", "windows\n+ ")
        if row.public == df["public"].max():
            text += f"\nbest: {row.public:.3f} public, {row.private:.3f} private"
        far = abs(y - row.public) > LEADER_MIN_DISTANCE
        ax.annotate(
            text,
            xy=(row.submission, row.public),
            xytext=(x, y),
            ha=align,
            va="center",
            fontsize=8.5,
            color=theme["ink"],
            linespacing=1.35,
            arrowprops={
                "arrowstyle": "-",
                "color": theme["ink_secondary"],
                "lw": 0.7,
                "shrinkA": 3,
                "shrinkB": 5,
            }
            if far
            else None,
        )

    ax.set_xlim(*X_RANGE)
    ax.set_ylim(*Y_RANGE)
    ax.set_xticks(range(1, len(df) + 1))
    ax.set_xlabel("Submission", fontsize=8.5, color=theme["ink_secondary"], labelpad=6)
    ax.yaxis.set_major_formatter(lambda y, _: f"{y:.2f}")
    ax.grid(axis="y", color=theme["grid"], lw=0.7)
    ax.set_axisbelow(True)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(theme["axis"])
    ax.tick_params(colors=theme["ink_secondary"], labelsize=8.5, length=0, pad=5)

    legend_marks = [
        Line2D(
            [],
            [],
            color=theme["best"],
            lw=1.6,
            marker="o",
            markersize=6,
            markeredgecolor=theme["surface"],
            label="New best score",
        ),
        Line2D(
            [],
            [],
            color=theme["other"],
            lw=0,
            marker="o",
            markersize=6,
            markeredgecolor=theme["surface"],
            label="Other submission",
        ),
    ]
    legend = ax.legend(
        handles=legend_marks,
        loc="upper left",
        frameon=False,
        fontsize=8.5,
        handlelength=1.8,
        borderaxespad=0.2,
    )
    for text in legend.get_texts():
        text.set_color(theme["ink"])

    left = ax.get_position().x0
    fig.text(
        left,
        0.935,
        "Test score of each submission",
        fontsize=11.5,
        color=theme["ink"],
        weight="semibold",
    )
    fig.text(
        left,
        0.88,
        "Macro ROC-AUC on the public part of Kaggle's hidden test set, "
        "for the 19 submissions that scored.",
        fontsize=8.5,
        color=theme["ink_secondary"],
    )

    fig.savefig(path, facecolor=theme["surface"])
    plt.close(fig)


if __name__ == "__main__":
    submissions = load_scored_submissions()
    for name, theme in THEMES.items():
        plot(submissions, theme, HERE / f"progress-{name}.png")
