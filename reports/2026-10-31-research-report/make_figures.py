"""Draw every report figure from data.json (run with a Python that has matplotlib)."""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

HERE = Path(__file__).resolve().parent
OUT = HERE / "figures"

SURFACE, INK, INK2, MUTED = "#fcfcfb", "#0b0b0b", "#52514e", "#898781"
GRID, AXIS, CONTEXT = "#e1e0d9", "#c3c2b7", "#c3c2b7"
BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"
LINE, MARKER, RING, HAIR = 1.5, 6.0, 1.5, 0.75   # 2px line, 8px marker, 2px ring, 1px hairline

plt.rcParams.update({
    "font.family": ["Noto Sans", "DejaVu Sans", "sans-serif"], "font.size": 8.5,
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "text.color": INK, "axes.labelcolor": INK2, "axes.edgecolor": AXIS, "axes.linewidth": HAIR,
    "axes.spines.top": False, "axes.spines.right": False, "axes.titlesize": 9.5,
    "axes.titleweight": "semibold", "axes.titlecolor": INK, "axes.titlelocation": "left",
    "axes.titlepad": 8, "xtick.color": AXIS, "ytick.color": AXIS, "xtick.labelcolor": INK2,
    "ytick.labelcolor": INK2, "xtick.major.width": HAIR, "ytick.major.width": HAIR,
    "grid.color": GRID, "grid.linewidth": HAIR, "grid.linestyle": "-", "legend.frameon": False,
    "legend.fontsize": 8, "svg.fonttype": "none", "svg.hashsalt": "connectome-report",
})


def ring(**kwargs):
    return {"markersize": MARKER, "markeredgecolor": SURFACE, "markeredgewidth": RING, **kwargs}


def save(fig, name):
    OUT.mkdir(exist_ok=True)
    fig.savefig(OUT / f"{name}.svg", bbox_inches="tight", pad_inches=0.08, metadata={"Date": None})
    fig.savefig(OUT / f"{name}.png", dpi=200, bbox_inches="tight", pad_inches=0.08)
    plt.close(fig)
    print(f"wrote figures/{name}.svg and .png")


def ygrid(ax):
    ax.grid(axis="y")
    ax.set_axisbelow(True)


def xgrid(ax):
    ax.grid(axis="x")
    ax.set_axisbelow(True)


def public_progression(data):
    rows = data["public_submissions"]["rows"]
    first = data["leaderboard_reference"]["first"]
    fig, ax = plt.subplots(figsize=(7.2, 3.5))
    best, best_x, best_y, points = -1.0, [], [], []
    labels = {"gru128_diff": ("first GRU", (0, 10)), "gru128_rw1": ("mask-weighted rows", (-6, 10)),
              "lstm128_kd12": ("distilled LSTM (T12)", (0, -27)),
              "lstm128_kd12_ftall": ("validation fine-tune", (-8, 10)),
              "gru128_ens6e6": ("ENS6 student", (16, -27)),
              "gru128_ens6_ftall": ("ENS6 + fine-tune", (-22, 10)), "gru128_ens6_ftall_s2": ("seed 2", (8, -27))}
    for index, (_, name, kind, _, _, public, timing) in enumerate(rows, 1):
        if kind in ("organisers", "timing probe"):
            continue
        if public is None:
            ax.plot(index, 0.6462, marker="x", color=MUTED, markersize=5, markeredgewidth=1.2, linestyle="none")
            continue
        new = public > best
        if new:
            best = public
        points.append((index, public, new, name))
        best_x.append(index)
        best_y.append(best)
    ax.step(best_x, best_y, where="post", color=BLUE, linewidth=LINE, zorder=2, label="best so far")
    for index, public, new, name in points:
        ax.plot(index, public, "o", color=BLUE if new else MUTED, zorder=3, **ring())
        if new and name in labels:
            text, offset = labels[name]
            ax.annotate(f"{text}\n{public:.5f}", (index, public), xytext=offset,
                        textcoords="offset points", ha="center", va="bottom", fontsize=7, color=INK2)
    ax.axhline(first, color=INK2, linewidth=HAIR)
    ax.text(1, first + 0.0004, f"1st place {first:.5f} (last retrieved 29 Oct)", fontsize=7.5, color=INK2)
    ax.text(len(rows) + 0.3, 0.6462, "pair timeouts (x)", fontsize=7, color=MUTED, va="center", ha="right")
    dates = [row[0] for row in rows]
    starts = [i for i in range(len(dates)) if i == 0 or dates[i] != dates[i - 1]]
    for i in starts[1:]:
        ax.axvline(i + 0.5, color=GRID, linewidth=HAIR, zorder=0)
    ax.set_xticks([(s + (starts[k + 1] if k + 1 < len(starts) else len(dates))) / 2 + 0.5
                   for k, s in enumerate(starts)])
    ax.set_xticklabels([f"{int(dates[s][8:])} Oct" for s in starts])
    ax.tick_params(axis="x", length=0)
    ax.set_xlim(0.3, len(rows) + 0.7)
    ax.set_ylim(0.6450, 0.6770)
    ax.set_ylabel("Public leaderboard score")
    ygrid(ax)
    ax.set_title("Public score of every scored submission, in upload order")
    save(fig, "fig01_public_progression")


def gain_steps(data):
    steps = data["public_gain_steps"]["steps"]
    first = data["public_gain_steps"]["first_place"]
    labels = [s[0] for s in steps[1:]] + ["Remaining gap to 1st place (29 Oct)"]
    fig, ax = plt.subplots(figsize=(7.2, 2.9))
    for i, (label, value) in enumerate(steps[1:]):
        start = steps[i][1]
        y = len(labels) - 1 - i
        ax.barh(y, value - start, left=start, height=0.42, color=BLUE)
        ax.text(value + 0.0003, y, f"+{value - start:.5f}  ({value:.5f})", va="center", fontsize=7.5, color=INK2)
    gap_y = 0
    ax.barh(gap_y, first - steps[-1][1], left=steps[-1][1], height=0.42, color=CONTEXT, hatch="////",
            edgecolor=SURFACE, linewidth=0)
    ax.text(first + 0.0003, gap_y, f"+{first - steps[-1][1]:.5f}  ({first:.5f})", va="center", fontsize=7.5, color=INK2)
    ax.axvline(steps[0][1], color=INK2, linewidth=HAIR)
    ax.text(steps[0][1] + 0.0003, -0.62, f"start: first GRU, {steps[0][1]:.5f}", ha="left", va="center",
            fontsize=7.5, color=INK2)
    ax.set_ylim(-0.85, len(labels) - 0.5)
    ax.set_yticks(range(len(labels)))
    ax.set_yticklabels(list(reversed(labels)))
    ax.tick_params(axis="y", length=0)
    ax.set_xlim(0.6455, 0.6830)
    ax.set_xlabel("Public leaderboard score")
    xgrid(ax)
    ax.set_title("Where the public score came from, and what is left")
    save(fig, "fig02_public_gain_steps")


def transfer(data):
    by_name = {r[1]: r for r in data["public_submissions"]["rows"]}
    spec = data["transfer_fit"]
    xs = [by_name[n][3] for n in spec["points"]]
    ys = [by_name[n][5] for n in spec["points"]]
    n = len(xs)
    mx, my = sum(xs) / n, sum(ys) / n
    sxx = sum((x - mx) ** 2 for x in xs)
    sxy = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    syy = sum((y - my) ** 2 for y in ys)
    slope, intercept, r = sxy / sxx, my - sxy / sxx * mx, sxy / math.sqrt(sxx * syy)
    if abs(slope - spec["reported_slope"]) > 0.002 or abs(intercept - spec["reported_intercept"]) > 0.002 \
            or abs(r - spec["reported_r"]) > 0.002:
        sys.exit(f"transfer fit {slope:.4f} {intercept:.4f} {r:.4f} disagrees with the recorded fit")
    fig, ax = plt.subplots(figsize=(4.9, 3.4))
    grid_x = [0.6775, 0.6910]
    ax.plot(grid_x, [slope * x + intercept for x in grid_x], color=MUTED, linewidth=HAIR)
    ax.plot(xs, ys, "o", color=BLUE, linestyle="none", zorder=3, **ring())
    names = {"gru128_diff": ("first GRU", (6, -12), "left"), "ens_gru_rw1_lstm": ("GRU + LSTM pair", (-6, -13), "right"),
             "gru128_ens6e6": ("ENS6 student", (-6, 6), "right")}
    for name, x, y in zip(spec["points"], xs, ys):
        if name in names:
            text, offset, align = names[name]
            ax.annotate(text, (x, y), xytext=offset, textcoords="offset points", ha=align, fontsize=7.5, color=INK2)
    ax.text(0.6779, 0.6640, f"public = {slope:.3f} x all-valid {intercept:+.4f}\nr = {r:.3f}, n = {n} train-only submissions",
            fontsize=7.5, color=INK2, va="top")
    ax.set_ylim(0.6470, 0.6650)
    ax.set_xlim(*grid_x)
    ax.set_xlabel("Local score on all validation sequences")
    ax.set_ylabel("Public leaderboard score")
    ax.grid(True)
    ax.set_axisbelow(True)
    ax.set_title("Local-to-public transfer for train-only models")
    save(fig, "fig03_local_public_transfer")
    return slope, intercept, r


def lookahead(data):
    spec = data["lookahead"]
    fig, (left, right) = plt.subplots(1, 2, figsize=(7.2, 2.9), gridspec_kw={"wspace": 0.32})
    labels = ["0\ncausal" if row[1] == 0 else str(row[1]) for row in spec["teacher_B"]]
    values = [row[2] for row in spec["teacher_B"]]
    left.plot(range(len(values)), values, "-o", color=BLUE, linewidth=LINE, **ring())
    for i, v in enumerate(values):
        left.annotate(f"{v:.3f}", (i, v), xytext=(-5, 5), textcoords="offset points", ha="right",
                      fontsize=7.5, color=INK2)
    left.set_xticks(range(len(values)))
    left.set_xticklabels(labels)
    left.set_ylim(0.65, 1.0)
    left.set_xlabel("Future rows the teacher may see (L)")
    left.set_ylabel("Valid B score")
    left.text(0, 0.975, f"centred +/-512 rows: {spec['teacher_centred_pm512_B']:.3f}", fontsize=7.5, color=INK2)
    ygrid(left)
    left.set_title("a  Teacher: more future, much better")
    students = spec["student_B_four_epochs"]
    sv = [row[2] for row in students]
    right.plot(range(len(sv)), sv, "-o", color=BLUE, linewidth=LINE, **ring())
    for i, v in enumerate(sv):
        right.annotate(f"{v:.5f}", (i, v), xytext=(0, -15 if i == len(sv) - 1 else 8), textcoords="offset points",
                       ha="center", fontsize=7.5, color=INK2)
    right.axhline(spec["label_trained_B"], color=MUTED, linewidth=HAIR)
    right.text(3.15, spec["label_trained_B"] + 0.0002, f"trained on labels {spec['label_trained_B']:.5f}",
               ha="right", fontsize=7.5, color=INK2)
    right.set_xticks(range(len(sv)))
    right.set_xticklabels([str(row[1]) for row in students])
    right.set_xlim(-0.4, 3.4)
    right.set_ylim(0.6745, 0.6820)
    right.set_xlabel("Teacher lookahead L (rows)")
    right.set_ylabel("Causal student, valid B")
    ygrid(right)
    right.set_title("b  Causal student: gain peaks at L = 32")
    save(fig, "fig04_lookahead_teachers")


def scaling(data):
    rows = data["data_scaling"]["rows"]
    fig, ax = plt.subplots(figsize=(4.6, 2.7))
    xs, ys = [r[0] for r in rows], [r[1] for r in rows]
    ax.plot(xs, ys, "-o", color=BLUE, linewidth=LINE, **ring())
    for x, y in zip(xs, ys):
        ax.text(x, y + 0.0012, f"{y:.5f}", ha="center", fontsize=7.5, color=INK2)
    ax.set_xscale("log", base=2)
    ax.set_xticks(xs)
    ax.set_xticklabels(["2,500", "5,000", "~9,500"])
    ax.minorticks_off()
    ax.set_xlim(2000, 12500)
    ax.set_ylim(0.655, 0.680)
    ax.set_xlabel("Training sequences (log scale)")
    ax.set_ylabel("Valid B score")
    ygrid(ax)
    ax.set_title("More training sequences, diminishing returns")
    save(fig, "fig05_data_scaling")


def catalogue(data):
    rows = data["catalogue"]["rows"]
    lo, hi = -0.0040, 0.0060
    families = []
    for row in rows:
        if row[0] not in families:
            families.append(row[0])
    layout, y = [], 0
    for family in families:
        layout.append(("header", family, y))
        y += 1
        for row in [r for r in rows if r[0] == family]:
            layout.append(("row", row, y))
            y += 1
        y += 0.35
    fig, ax = plt.subplots(figsize=(7.2, 0.168 * y + 1.0))
    ax.axvspan(-0.0007, 0.0007, color=GRID, alpha=0.7, linewidth=0, zorder=0)
    ax.axvline(0, color=AXIS, linewidth=HAIR, zorder=1)
    ticks, labels = [], []
    for kind, item, ypos in layout:
        if kind == "header":
            ticks.append(ypos)
            labels.append(item.upper())
            continue
        _, name, delta, cohort, adopted, _ = item
        colour = BLUE if adopted else MUTED
        marker = "o" if cohort == "B" else "D"
        shown = min(max(delta, lo + 0.00012), hi - 0.00012)
        ax.plot(shown, ypos, marker=marker, color=colour, linestyle="none", zorder=3,
                **ring(markersize=MARKER if marker == "o" else MARKER - 0.8))
        if delta < lo:
            ax.annotate(f"{delta:+.4f}", (shown, ypos), xytext=(8, 0), textcoords="offset points",
                        va="center", fontsize=7, color=INK2)
            ax.plot(lo + 0.00002, ypos, marker="<", color=MUTED, markersize=4, linestyle="none")
        elif adopted:
            ax.annotate(f"{delta:+.5f}", (shown, ypos), xytext=(8, 0), textcoords="offset points",
                        va="center", fontsize=7, color=INK2)
        ticks.append(ypos)
        labels.append(name)
    ax.set_yticks(ticks)
    ax.set_yticklabels(labels, fontsize=7.4)
    for tick, (kind, _, _) in zip(ax.get_yticklabels(), layout):
        if kind == "header":
            tick.set_fontweight("semibold")
            tick.set_color(INK)
            tick.set_fontsize(7.2)
    ax.tick_params(axis="y", length=0)
    ax.set_ylim(y - 0.6, -1.4)
    ax.set_xlim(lo, hi)
    ax.set_xticks([-0.004, -0.002, 0, 0.002, 0.004, 0.006])
    ax.set_xticklabels(["-0.004", "-0.002", "0", "+0.002", "+0.004", "+0.006"])
    ax.xaxis.set_ticks_position("top")
    ax.xaxis.set_label_position("top")
    ax.set_xlabel("Change in mean weighted Pearson versus the matched control", labelpad=6)
    ax.spines["left"].set_visible(False)
    ax.spines["bottom"].set_visible(False)
    ax.spines["top"].set_visible(True)
    xgrid(ax)
    ax.text(0.0, -0.62, "seed-to-seed spread +/-0.0007", ha="center", fontsize=7, color=INK2)
    handles = [Line2D([], [], marker="o", color=BLUE, linestyle="none", **ring()),
               Line2D([], [], marker="o", color=MUTED, linestyle="none", **ring()),
               Line2D([], [], marker="o", color=INK2, linestyle="none", markerfacecolor="none", markersize=5),
               Line2D([], [], marker="D", color=INK2, linestyle="none", markerfacecolor="none", markersize=4.6)]
    ax.legend(handles, ["adopted in production", "not adopted", "valid B", "P3 train holdout / screen"],
              loc="lower right", ncol=1, fontsize=7.4, handletextpad=0.3, borderaxespad=0.2)
    save(fig, "fig06_experiment_catalogue")


def class_anatomy(data):
    rows = data["class_anatomy"]["rows"]
    fig, (left, right) = plt.subplots(1, 2, figsize=(7.2, 2.5), gridspec_kw={"width_ratios": [1.45, 1], "wspace": 0.45})
    names = [f"class {r[0]}  (tick {r[1]})" for r in rows]
    ys = list(range(len(rows)))[::-1]
    height = 0.32
    for y, r in zip(ys, rows):
        left.barh(y + height / 2 + 0.02, r[3], height=height, color=BLUE)
        left.barh(y - height / 2 - 0.02, r[4], height=height, color=ORANGE)
        left.text(r[3] + 1, y + height / 2 + 0.02, f"{r[3]:.1f}%", va="center", fontsize=7, color=INK2)
        left.text(r[4] + 1, y - height / 2 - 0.02, f"{r[4]:.1f}%", va="center", fontsize=7, color=INK2)
    left.set_yticks(ys)
    left.set_yticklabels(names)
    left.tick_params(axis="y", length=0)
    left.set_xlim(0, 80)
    left.set_xlabel("Share of the B total (%)")
    xgrid(left)
    left.legend([plt.Rectangle((0, 0), 1, 1, color=BLUE), plt.Rectangle((0, 0), 1, 1, color=ORANGE)],
                ["metric weight", "residual error"], loc="upper right", fontsize=7.4)
    left.set_title("a  Class 3 holds half the weight, two-thirds of the error")
    for y, r in zip(ys, rows):
        right.barh(y, r[2], height=0.42, color=BLUE)
        right.text(r[2] + 0.015, y, f"{r[2]:.3f}", va="center", fontsize=7.5, color=INK2)
    right.set_yticks(ys)
    right.set_yticklabels([f"class {r[0]}" for r in rows])
    right.tick_params(axis="y", length=0)
    right.set_xlim(0, 1)
    right.set_xlabel("Within-class weighted Pearson")
    xgrid(right)
    right.set_title("b  Within-class score")
    save(fig, "fig07_error_by_tick_class")


def value_of_information(data):
    spec = data["value_of_information"]
    base = spec["consensus_B"]
    rows = spec["rows"]
    fig, ax = plt.subplots(figsize=(7.2, 2.8))
    ys = list(range(len(rows)))[::-1]
    for i, (y, (name, _, with_consensus)) in enumerate(zip(ys, rows)):
        gain = with_consensus - base
        colour = BLUE if i >= 4 else MUTED   # the three facts about what the next i0 event is
        ax.barh(y, gain, height=0.42, color=colour)
        ax.text(gain + 0.002, y, f"+{gain:.4f}  (B {with_consensus:.4f})", va="center", fontsize=7.5, color=INK2)
    ax.set_yticks(ys)
    ax.set_yticklabels([r[0] for r in rows])
    ax.tick_params(axis="y", length=0)
    ax.set_xlim(0, 0.215)
    ax.set_xlabel(f"Gain over the calibrated causal consensus (B {base:.4f}) when one future fact is added")
    xgrid(ax)
    ax.set_title("Value of information: what the ideal model would need to know")
    save(fig, "fig08_value_of_information")


def ensembles(data):
    rows = data["ensembles"]["rows"]
    fig, ax = plt.subplots(figsize=(7.2, 2.5))
    ys = list(range(len(rows)))[::-1]
    for y, r in zip(ys, rows):
        ax.plot([r[2], r[3]], [y, y], color=AXIS, linewidth=HAIR, zorder=1)
        ax.plot(r[2], y, "D", color=ORANGE, zorder=3, **ring(markersize=MARKER - 0.6))
        ax.plot(r[4], y, "o", color=BLUE, zorder=4, **ring())
        ax.plot(r[3], y, "s", color=AQUA, zorder=3, **ring(markersize=MARKER - 0.4))
        ax.text(r[4], y + 0.24, f"{r[4]:.5f}", ha="center", fontsize=7, color=INK2)
        ax.text(r[3] + 0.0003, y, f"{r[3]:.5f}", va="center", fontsize=7, color=INK2)
        ax.text(r[2] - 0.0003, y, f"{r[2]:.4f}", va="center", ha="right", fontsize=7, color=INK2)
    ax.set_yticks(ys)
    ax.set_yticklabels([f"{r[0]} (n={r[1]})" for r in rows])
    ax.tick_params(axis="y", length=0)
    ax.set_xlim(0.667, 0.6875)
    ax.set_ylim(-0.6, len(rows) - 0.4)
    ax.set_xlabel("Valid B score")
    xgrid(ax)
    handles = [Line2D([], [], marker="D", color=ORANGE, linestyle="none", **ring(markersize=MARKER - 0.6)),
               Line2D([], [], marker="o", color=BLUE, linestyle="none", **ring()),
               Line2D([], [], marker="s", color=AQUA, linestyle="none", **ring(markersize=MARKER - 0.4))]
    ax.legend(handles, ["mean member", "equal-weight average", "best member"], loc="upper center",
              bbox_to_anchor=(0.5, 1.2), ncol=3, fontsize=7.6)
    ax.set_title("Averaging our models cannot reach the best member", pad=24)
    save(fig, "fig09_ensemble_limits")


def finetune(data):
    alpha = data["finetune_teacher_share"]["rows"]
    spec = data["finetune_interpolation"]
    lam = spec["lambda"]
    b = [(x + y) / 2 for x, y in zip(spec["B_seed0"], spec["B_seed1"])]
    h = [(x + y) / 2 for x, y in zip(spec["holdout_seed0"], spec["holdout_seed1"])]
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.5), gridspec_kw={"wspace": 0.45})
    a, bx, hx = axes
    a.plot([r[0] for r in alpha], [r[1] for r in alpha], "-o", color=BLUE, linewidth=LINE, **ring())
    for x, y in alpha:
        a.annotate(f"{y:.5f}", (x, y), xytext=(0, 7), textcoords="offset points", ha="center",
                   fontsize=7, color=INK2)
    a.set_xticks([0, 0.25, 0.5, 1.0])
    a.set_xticklabels(["0\nlabels", "0.25", "0.5", "1\nteacher"])
    a.set_xlim(-0.12, 1.12)
    a.set_ylim(0.6812, 0.6831)
    a.set_yticks([0.6815, 0.6820, 0.6825, 0.6830])
    a.set_xlabel("Teacher share of the target (alpha)")
    a.set_ylabel("Valid B")
    ygrid(a)
    a.set_title("a  Teacher/label mix (LA16)")
    for ax, values, label, title in ((bx, b, "Valid B", "b  Weight interpolation, B"),
                                     (hx, h, "P3 train holdout", "c  Weight interpolation, holdout")):
        ax.axvline(1.0, color=AXIS, linewidth=HAIR)
        ax.plot(lam, values, "-o", color=BLUE, linewidth=LINE, **ring(markersize=MARKER - 1))
        ax.set_xticks([0, 0.5, 1, 1.5, 2])
        ax.set_xlabel("lambda (1 = fine-tuned weights)")
        ax.set_ylabel(label)
        ygrid(ax)
        ax.set_title(title)
    best = max(range(len(lam)), key=lambda i: b[i])
    bx.text(lam[best], b[best] + 0.00025, f"{b[best]:.5f}", ha="center", fontsize=7, color=INK2)
    bx.set_ylim(0.6802, 0.6845)
    hx.set_ylim(0.6662, 0.6718)
    save(fig, "fig10_validation_fine_tune")


def cpu(data):
    spec = data["cpu_budget"]
    rows = spec["rows"]
    fig, ax = plt.subplots(figsize=(7.2, 2.7))
    ys = list(range(len(rows)))[::-1]
    for y, r in zip(ys, rows):
        minutes, low, high = r[2:5]
        ax.barh(y, minutes, height=0.42, color=BLUE if minutes <= spec["policy_conservative_min"] else MUTED)
        if high > low:
            ax.plot([low, high], [y, y], color=INK2, linewidth=1.0)
            for edge in (low, high):
                ax.plot([edge, edge], [y - 0.1, y + 0.1], color=INK2, linewidth=1.0)
        if minutes > spec["scorer_limit_min"]:
            ax.text(minutes + 1.5, y, f"{minutes:.0f} min", va="center", fontsize=7.5, color=INK2)
        else:
            ax.text(max(minutes, high) - 0.0, y + 0.33, f"{minutes:.0f} min", va="bottom", ha="right",
                    fontsize=7.2, color=INK2)
    for limit, text, align, dx in ((spec["policy_conservative_min"], "55 min planning limit", "right", -0.8),
                                   (spec["scorer_limit_min"], "60 min hard limit", "left", 0.8)):
        ax.axvline(limit, color=INK2, linewidth=HAIR)
        ax.text(limit + dx, len(rows) - 0.45, text, fontsize=7, color=INK2, va="bottom", ha=align)
    ax.set_yticks(ys)
    ax.set_yticklabels([f"{r[0]}  ·  {r[1]:g} µs/row" for r in rows])
    ax.tick_params(axis="y", length=0)
    ax.set_xlim(0, 140)
    ax.set_ylim(-0.6, len(rows) - 0.1)
    ax.set_xlabel("Scorer minutes for 39.4 million rows on one vCPU (official or projected); µs/row = local laptop")
    xgrid(ax)
    ax.set_title("Inference budget: what fits on the scorer")
    save(fig, "fig11_cpu_budget")


def latest(data):
    spec = data["latest_round"]
    panels = [("event_size_mse_reduction", "a  Event size (MSE)", "PASS", None),
              ("target_vs_state_wp", "b  Target WP vs state-only", "FAIL", 0.0005),
              ("target_vs_backbone_wp", "c  Target WP vs backbone", "FAIL", None)]
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.4), sharey=True, gridspec_kw={"wspace": 0.18})
    for ax, (key, title, verdict, threshold) in zip(axes, panels):
        for y, (cohort, label, marker) in enumerate((("B", "valid B", "o"), ("holdout", "holdout", "D"))):
            point, low, high = spec[key][cohort]
            yy = 1 - y
            ax.plot([low, high], [yy, yy], color=BLUE, linewidth=LINE)
            for edge in (low, high):
                ax.plot([edge, edge], [yy - 0.08, yy + 0.08], color=BLUE, linewidth=LINE)
            ax.plot(point, yy, marker, color=BLUE, zorder=3, **ring(markersize=MARKER - (0.8 if marker == "D" else 0)))
        ax.axvline(0, color=INK2, linewidth=HAIR)
        if threshold is not None:
            ax.axvline(threshold, color=MUTED, linewidth=HAIR)
            ax.text(threshold, 1.55, "B gate\n+0.0005", ha="center", fontsize=6.8, color=INK2)
        ax.set_yticks([1, 0])
        ax.set_yticklabels(["valid B", "holdout"])
        ax.tick_params(axis="y", length=0)
        ax.set_ylim(-0.6, 1.9)
        xgrid(ax)
        ax.set_title(f"{title}\n{'✓' if verdict == 'PASS' else '✕'} {verdict}", fontsize=8.2)
        ax.tick_params(axis="x", labelsize=7)
    axes[1].set_xlim(-0.00025, 0.00060)
    axes[0].set_xlim(-0.0005, 0.0090)
    axes[2].set_xlim(-0.0120, 0.0010)
    fig.supxlabel("Positive is better. Whiskers: paired whole-chain bootstrap intervals.", fontsize=7.5, color=INK2, y=-0.1)
    save(fig, "fig12_latest_round")


def main():
    data = json.loads((HERE / "data.json").read_text())
    public_progression(data)
    gain_steps(data)
    slope, intercept, r = transfer(data)
    lookahead(data)
    scaling(data)
    catalogue(data)
    class_anatomy(data)
    value_of_information(data)
    ensembles(data)
    finetune(data)
    cpu(data)
    latest(data)
    print(f"transfer fit reproduced: slope {slope:.4f}, intercept {intercept:.4f}, r {r:.4f}")


if __name__ == "__main__":
    main()
