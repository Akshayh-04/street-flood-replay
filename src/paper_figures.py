"""Draws the five figures in the paper."""
import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from year_test import both_years

INK, QUIET, PALE = "#17242d", "#8b99a3", "#dfe6ea"
LIST, MODEL, BEST = "#e2572b", "#86b6d6", "#0f5e96"
plt.rcParams.update({"font.family": "Avenir Next", "font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": QUIET, "text.color": INK, "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK,
                     "axes.linewidth": 0.8})
OUT = "docs/paper/"
NAMES = {"random forest": "Random forest", "blend of three": "Blend of three", "transformer network": "Transformer",
         "boosted trees": "Boosted trees", "logistic": "Logistic regression", "plain network": "Plain neural network",
         "memory network": "GRU network", "similar streets": "Similar corners"}


def save(figure, number):
    figure.savefig(f"{OUT}figure{number}.png", dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(figure)


def draw_city(axis):
    text = open("site/city.js").read()
    city = json.JSONDecoder().raw_decode(text[text.index("{"):])[0]
    for shape in city["land"]["coordinates"]:
        edge = np.array(shape[0])
        axis.fill(edge[:, 0], edge[:, 1], color="#edf1f3", ec="#cfd8dd", lw=0.4, zorder=0)
    axis.set(xlim=(-74.26, -73.69), ylim=(40.49, 40.92), aspect=1 / np.cos(np.radians(40.7)))
    axis.axis("off")


def out_of_100():
    """Figure 1: one square for each flood out of 100, over both test years."""
    pairs = both_years()
    floods = pairs.iloc[0]["all25"].sum() + pairs.iloc[0]["all26"].sum()
    pairs["share"] = [(row["caught25"].sum() + row["caught26"].sum()) / floods for _, row in pairs.iterrows()]
    panels = (("no history", MODEL, "Best model,\nno flood\nrecord"), ("list", LIST, "Plain list\nof past\nfloods"),
              ("with history", MODEL, "Best model,\nwith the\nrecord"), ("best case", BEST, "Best model,\nrecord and\nexact rain"))
    figure, axes = plt.subplots(1, 4, figsize=(7.1, 2.4))
    for axis, (key, color, title) in zip(axes, panels):
        found = round(pairs.loc[pairs["version"] == key, "share"].max() * 100)
        for number in range(100):
            row, column = divmod(number, 10)
            axis.add_patch(plt.Rectangle((column, 9 - row), 0.84, 0.84, color=color if number < found else PALE, lw=0))
        axis.set(xlim=(0, 10), ylim=(0, 15), aspect="equal")
        axis.axis("off")
        axis.text(0, 14.6, str(found), fontsize=23, weight="bold", color=color, va="top")
        axis.text(4.6, 14.4, title, fontsize=7.8, va="top", linespacing=1.25)
    figure.subplots_adjust(wspace=0.16)
    save(figure, 1)


def where():
    """Figure 2: the sensors, and how few corners and storms hold the floods."""
    table = pd.read_pickle("data/clean/table_all.pkl")
    corners = table.groupby("sensor_id").agg(floods=("flood", "sum"), x=("longitude", "first"), y=("latitude", "first"))
    figure, (left, right) = plt.subplots(1, 2, figsize=(7.1, 3.5), width_ratios=(1.25, 1))
    draw_city(left)
    dry, wet = corners[corners["floods"] == 0], corners[corners["floods"] > 0].sort_values("floods", ascending=False)
    left.scatter(dry["x"], dry["y"], s=5, color=QUIET, lw=0)
    left.scatter(wet["x"], wet["y"], s=wet["floods"] * 12, color=LIST, alpha=0.6, ec="white", lw=0.4)
    for place, (count, label) in enumerate(((0, "never flooded"), (1, "1 flood"), (5, "5 floods"), (18, "18 floods"))):
        height = 40.895 - place * 0.024
        left.scatter(-74.235, height, s=max(count * 12, 5), color=LIST if count else QUIET, alpha=0.6 if count else 1, lw=0)
        left.text(-74.205, height, label, va="center", fontsize=8)
    left.set_title("a  Floods at each sensor, 2021 to 2026", loc="left", fontsize=9.5, weight="bold")
    storms = table.groupby("storm")["flood"].sum().sort_values(ascending=False)
    for counts, color in ((storms, BEST), (corners["floods"].sort_values(ascending=False), LIST)):
        right.plot(np.arange(len(counts) + 1) / len(counts) * 100, np.r_[0, counts.cumsum()] / counts.sum() * 100, color=color, lw=2.2)
    right.plot([0, 100], [0, 100], color=QUIET, lw=0.9, ls="--")
    right.text(11, 103, "storms", color=BEST, weight="bold")
    right.text(27, 82, "corners", color=LIST, weight="bold")
    right.text(60, 51, "even spread", color="#66757f", fontsize=8)
    right.set(xlabel="Worst share of storms or corners (%)", ylabel="Share of all floods (%)", xlim=(0, 100), ylim=(0, 110))
    right.set_title("b  A few storms and corners do most of it", loc="left", fontsize=9.5, weight="bold")
    figure.subplots_adjust(wspace=0.24)
    save(figure, 2)


def models():
    """Figure 3: every model with three amounts of information, in each test year."""
    pairs = both_years()
    base = pairs[pairs["model"] == "LIST past floods"].iloc[0]
    results = pairs[pairs["version"] != "list"].copy()
    for year in ("25", "26"):
        results["share" + year] = [caught.sum() / base["all" + year].sum() * 100 for caught in results["caught" + year]]
    order = results[results["version"] == "with history"].set_index("model")["share26"].sort_values().index
    figure, axes = plt.subplots(1, 2, figsize=(7.1, 3.6), sharey=True)
    for axis, year in zip(axes, ("25", "26")):
        scores = results.pivot(index="model", columns="version", values="share" + year).loc[order]
        target = base["caught" + year].sum() / base["all" + year].sum() * 100
        axis.plot([target, target], [-0.5, len(scores) - 0.4], color=LIST, lw=3, zorder=0)
        axis.plot([20, 20], [-0.5, len(scores) - 0.4], color=QUIET, lw=0.9, ls=":")
        axis.text(target, len(scores) - 0.3, f"plain list: {target:.0f}%", color=LIST, weight="bold", ha="center", fontsize=8.5)
        for place, (name, row) in enumerate(scores.iterrows()):
            axis.plot([row.min(), row.max()], [place, place], color=PALE, lw=4, solid_capstyle="round", zorder=1)
            for version, face, edge in (("no history", "white", BEST), ("with history", MODEL, MODEL), ("best case", BEST, BEST)):
                axis.scatter(row[version], place, s=42, color=face, ec=edge, lw=1.3, zorder=3)
        axis.set_title(f"20{year}, {base['all' + year].sum()} floods", loc="left", fontsize=9.5, weight="bold", pad=12)
        axis.set_yticks(range(len(scores)), [NAMES[name] for name in scores.index])
        axis.tick_params(axis="y", length=0)
        axis.spines["left"].set_visible(False)
        axis.set(xlabel="Floods found by checking 20% of corners (%)", xlim=(14, 74), ylim=(-0.5, len(scores) + 0.1))
    handles = [axes[0].scatter([], [], s=42, color=face, ec=edge, lw=1.3, label=label) for face, edge, label in
               (("white", BEST, "no flood record"), (MODEL, MODEL, "with flood record"), (BEST, BEST, "with flood record and the exact rain"))]
    figure.legend(handles=handles, frameon=False, ncol=3, loc="lower center", bbox_to_anchor=(0.5, -0.14), handletextpad=0.1, fontsize=8.5)
    figure.subplots_adjust(wspace=0.08)
    save(figure, 3)


def one_storm(storm=826):
    """Figure 4: August 20, 2026, as the list and the best model without a flood record saw it."""
    table = pd.read_pickle("data/clean/table_all.pkl")
    table = table[table["start"] >= "2026-01-01"].reset_index(drop=True)
    results = pd.read_pickle("data/clean/history_test.pkl")
    table["model"] = results[(results["version"] == "no history") & (results["model"] == "boosted trees")]["guess"].iloc[0]
    part = table[table["storm"] == storm]
    checks, floods = int(len(part) * 0.2), int(part["flood"].sum())
    figure, axes = plt.subplots(1, 2, figsize=(7.1, 3.2))
    for axis, column, title in ((axes[0], "past_rate", "a  Plain list"), (axes[1], "model", "b  Best model, no flood record")):
        draw_city(axis)
        picked = part.index.isin(part.nlargest(checks, column).index)
        wet = part["flood"] == 1
        for mask, look in ((picked & ~wet, {"s": 9, "color": QUIET, "lw": 0}), (~picked & wet, {"s": 30, "color": "white", "ec": LIST, "lw": 1.3}),
                           (picked & wet, {"s": 34, "color": BEST, "ec": "white", "lw": 0.5})):
            axis.scatter(part["longitude"][mask], part["latitude"][mask], **look)
        axis.set_title(f"{title}: found {int((picked & wet).sum())} of {floods}", loc="left", fontsize=9.5, weight="bold")
        print(column, checks, int((picked & wet).sum()), floods)
    handles = [axes[0].scatter([], [], **look) for look in ({"s": 34, "color": BEST}, {"s": 30, "color": "white", "ec": LIST, "lw": 1.3}, {"s": 12, "color": QUIET})]
    figure.legend(handles, ["flooded, and on the check list", "flooded, but missed", "checked, stayed dry"], ncol=3, frameon=False,
                  loc="lower center", bbox_to_anchor=(0.5, -0.03), fontsize=8.5, handletextpad=0.2)
    figure.subplots_adjust(wspace=0.02)
    save(figure, 4)


def six_hours():
    """Figure 5: the forecast six hours ahead against how many corners flooded."""
    storms = pd.read_pickle("data/clean/early_storms.pkl")
    figure, axis = plt.subplots(figsize=(3.5, 3.1))
    for bad, size, color, label in ((0, 13, QUIET, "0 to 2 corners flooded"), (1, 30, LIST, "3 or more flooded")):
        part = storms[storms["bad"] == bad]
        axis.scatter(part["six_both_peak_near"] / 25.4, part["flood"], s=size, color=color, alpha=0.85, ec="white", lw=0.4, label=label)
    axis.set(xlabel="Heaviest hour in the forecast (inches)", ylabel="Corners that flooded")
    axis.set_yscale("symlog", linthresh=3)
    axis.set_yticks([0, 1, 3, 10, 30, 60], ["0", "1", "3", "10", "30", "60"])
    axis.minorticks_off()
    axis.legend(frameon=False, fontsize=8, loc="lower left", bbox_to_anchor=(-0.05, 1), ncol=2, handletextpad=0.1, columnspacing=0.8)
    save(figure, 5)


if __name__ == "__main__":
    out_of_100()
    where()
    models()
    one_storm()
    six_hours()
