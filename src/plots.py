"""One function per figure. Each takes a query result and returns a figure."""

import matplotlib

matplotlib.use("Agg")  # draw to files, no window needed

import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

INK, MUTED, GRID, BASELINE = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
BLUE, ORANGE = "#257de0", "#f47230"
BLUES = LinearSegmentedColormap.from_list("blues", ["#cce3fd", "#338ced", "#0e3d7e"])

FIELD_NAMES = {
    "room_type": "Room type", "room_size": "Room size", "room_size_sqm": "Room size",
    "num_beds": "Number of beds", "bed_size": "Bed size", "view": "View", "meals": "Meals",
    "refundable": "Refundable", "rating": "Rating", "price": "Price", "price_usd": "Price",
}

plt.rcParams.update({
    "font.family": "sans-serif", "font.size": 10, "text.color": INK,
    "axes.edgecolor": BASELINE, "axes.labelcolor": MUTED, "axes.axisbelow": True,
    "xtick.color": MUTED, "ytick.color": MUTED, "xtick.major.size": 0, "ytick.major.size": 0,
    "axes.spines.top": False, "axes.spines.right": False,
    "grid.color": GRID, "grid.linewidth": 0.8,
})


def new_figure(title, subtitle, width=8, height=4.5):
    """Create a figure with a left-aligned title and a muted subtitle."""
    fig, ax = plt.subplots(figsize=(width, height), layout="constrained")
    fig.suptitle(title, x=0.01, ha="left", fontsize=13, fontweight="bold")
    ax.set_title(subtitle, loc="left", fontsize=10, color=MUTED, pad=10)
    return fig, ax


def horizontal_bars(ax, names, values, label="{:,.0f}"):
    """Draw bars from top to bottom with the value at the end of each bar."""
    bars = ax.barh(list(names), list(values), color=BLUE, height=0.6)
    ax.bar_label(bars, labels=[label.format(v) for v in values], padding=4, color=INK)
    ax.invert_yaxis()
    ax.xaxis.set_visible(False)  # every bar already carries its value
    ax.spines["bottom"].set_visible(False)


def missing_values(table):
    grid = table.pivot(index="field", columns="supplier", values="missing_pct")
    grid = grid.loc[grid.mean(axis=1).sort_values(ascending=False).index]
    fig, ax = new_figure("Missing values by field and supplier",
                         "Share of listings where the structured field is empty (%)", 8, 5)
    ax.pcolormesh(grid.to_numpy(), cmap=BLUES, vmin=0, edgecolors="white", linewidth=2)
    middle = grid.to_numpy().max() / 2
    for row in range(grid.shape[0]):
        for col in range(grid.shape[1]):
            value = grid.iat[row, col]
            ax.text(col + 0.5, row + 0.5, f"{value:.0f}", ha="center", va="center",
                    color="white" if value > middle else INK)
    ax.set_xticks([i + 0.5 for i in range(grid.shape[1])], grid.columns)
    ax.set_yticks([i + 0.5 for i in range(grid.shape[0])], [FIELD_NAMES[f] for f in grid.index])
    ax.invert_yaxis()
    ax.spines[:].set_visible(False)
    return fig


def impossible_values(table):
    counts = table.groupby(["field", "problem"])["listings"].sum().sort_values(ascending=False)
    fig, ax = new_figure("Impossible values by rule",
                         "Number of listings, after converting units and currencies", 8, 4)
    horizontal_bars(ax, [f"{FIELD_NAMES[f]} {p}" for f, p in counts.index], counts)
    return fig


def hotels_per_country(table):
    fig, ax = new_figure("Hotels per country", "Number of hotels")
    horizontal_bars(ax, table["country"], table["hotels"])
    return fig


def rooms_per_hotel(table):
    counts = table["rooms"].value_counts().sort_index()
    fig, ax = new_figure("Rooms per hotel", "Number of hotels by how many rooms they have")
    ax.bar(counts.index, counts, color=BLUE, width=0.6)
    ax.set_xticks(range(counts.index.min(), counts.index.max() + 1))
    ax.yaxis.get_major_locator().set_params(integer=True)
    ax.set_xlabel("Rooms in the hotel")
    ax.set_ylabel("Hotels")
    ax.grid(axis="y")
    return fig


def room_type_mix(table):
    share = table.groupby("room_type")["rooms"].sum().sort_values(ascending=False)
    fig, ax = new_figure("Room type mix", "Share of all rooms")
    horizontal_bars(ax, share.index, 100 * share / share.sum(), "{:.0f}%")
    return fig


def price_ranges(table):
    fig, ax = new_figure("Price range in each hotel",
                         "USD per night, log scale. Line: lowest to highest. Dot: median.", 8.5, 16)
    names = table["hotel_name"] + ", " + table["city"]
    ax.hlines(names, table["min_price"], table["max_price"], color="#9dc8f7", linewidth=2)
    ax.scatter(table["median_price"], names, color=BLUE, s=36, zorder=3,
               edgecolor="white", linewidth=1)
    ax.set_xscale("log")
    ticks = [50, 100, 200, 400, 800, 1600]
    ax.set_xticks(ticks, [f"${t:,}" for t in ticks])
    ax.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
    ax.tick_params(axis="y", labelsize=8)
    ax.set_ylim(len(table) - 0.4, -0.6)
    ax.grid(axis="x")
    return fig


def supplier_rating_bias(table):
    fig, ax = new_figure(
        "Supplier rating bias",
        "Rating gap to other suppliers in the same hotel (points on a 0-10 scale)", 8, 4.2)
    rows = range(len(table))
    ax.axvline(0, color=MUTED, linewidth=1.5, linestyle=(0, (6, 4)))
    ax.hlines(rows, table["ci_low"], table["ci_high"], color=BLUE, linewidth=2)
    ax.scatter(table["rating_gap"], rows, color=BLUE, s=64, zorder=3, edgecolor="white",
               linewidth=1.5, label="Measured gap, with 95% interval")
    ax.scatter(table["expected_gap"], [r + 0.25 for r in rows], color=ORANGE, marker="^", s=50,
               label="Gap expected from the bias built into the data")
    for row, gap in zip(rows, table["rating_gap"]):
        ax.annotate(f"{gap:+.2f}", (gap, row), xytext=(0, 8), textcoords="offset points",
                    ha="center", bbox={"facecolor": "white", "edgecolor": "none", "pad": 1})
    ax.set_yticks(rows, table["supplier"])
    ax.set_ylim(len(table) - 0.4, -0.6)
    ax.grid(axis="x")
    fig.legend(loc="outside lower left", frameon=False, ncols=2)
    return fig


def paired_bars(ax, names, series, label):
    """Draw one bar per method for each name. `series` maps method -> values."""
    for i, ((method, values), color) in enumerate(zip(series.items(), (BLUE, ORANGE))):
        rows = [row + (i - 0.5) * 0.38 for row in range(len(names))]
        bars = ax.barh(rows, values, height=0.34, color=color, label=method)
        ax.bar_label(bars, labels=[label.format(v) for v in values], padding=4, fontsize=9)
    ax.set_yticks(range(len(names)), names)
    ax.invert_yaxis()
    ax.xaxis.set_visible(False)
    ax.spines["bottom"].set_visible(False)


def extraction_coverage(table):
    fig, ax = new_figure(
        "Values extracted from descriptions",
        f"Number of values found in the same {table['listings'].iloc[0]} listings", 8, 5.5)
    paired_bars(ax, [FIELD_NAMES[f] for f in table["field"]],
                {"Rules": table["found_by_rules"], "LLM": table["found_by_llm"]}, "{:.0f}")
    fig.legend(loc="outside lower left", frameon=False, ncols=2)
    return fig


def extraction_accuracy(dataset, unseen):
    """Overall precision and recall, on the dataset and on unseen wording."""
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.4), layout="constrained", sharex=True)
    fig.suptitle("Accuracy of each method", x=0.01, ha="left", fontsize=13, fontweight="bold")
    for ax, table, title in zip(axes, (dataset, unseen),
                                ("Descriptions in the dataset", "Wording new to the rules")):
        total = table.groupby("method")[["correct", "extracted", "in_text"]].sum()
        series = {m: [100 * total.loc[m, "correct"] / total.loc[m, "extracted"],
                      100 * total.loc[m, "correct"] / total.loc[m, "in_text"]]
                  for m in ("Rules", "LLM")}
        ax.set_title(title, loc="left", fontsize=10, color=MUTED, pad=10)
        paired_bars(ax, ["Precision", "Recall"], series, "{:.1f}%")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower left", frameon=False, ncols=2)
    return fig


def conflicts(table):
    totals = table.groupby("field")[["conflicts", "comparable"]].sum()
    rate = (100 * totals["conflicts"] / totals["comparable"]).sort_values(ascending=False)
    fig, ax = new_figure(
        "Field and description disagree",
        "Share of listings with a conflict, where both sources give a value", 8, 4.2)
    horizontal_bars(ax, [FIELD_NAMES[f] for f in rate.index], rate, "{:.1f}%")
    return fig


# --------------------------------------------------------------------------
# Step 6: model comparison
# --------------------------------------------------------------------------
FEATURE_NAMES = {
    "room_type_agree": "Room type", "bed_type_agree": "Bed size", "view_agree": "View",
    "bed_count_diff": "Number of beds", "room_size_diff": "Room size", "price_diff": "Price",
    "rating_diff": "Rating", "breakfast_agree": "Breakfast", "refund_agree": "Refund rule",
}


def confusion_matrices(metrics):
    """One matrix per model. Color shows the share of each true class (row)."""
    fig, axes = plt.subplots(1, len(metrics), figsize=(11, 3.5), layout="constrained")
    fig.suptitle("Confusion matrix of each model", x=0.01, ha="left", fontsize=13,
                 fontweight="bold")
    for ax, row in zip(axes, metrics.itertuples()):
        counts = [[row.true_match, row.missed_match], [row.false_match, row.true_non_match]]
        shares = [[value / sum(line) for value in line] for line in counts]
        ax.pcolormesh(shares, cmap=BLUES, vmin=0, vmax=1, edgecolors="white", linewidth=2)
        for i in range(2):
            for j in range(2):
                ax.text(j + 0.5, i + 0.5, f"{counts[i][j]:,}\n{shares[i][j]:.1%}", ha="center",
                        va="center", color="white" if shares[i][j] > 0.5 else INK)
        ax.set_title(row.model, loc="left", fontsize=10, color=MUTED, pad=8)
        ax.set_xticks([0.5, 1.5], ["Match", "No match"])
        ax.set_yticks([0.5, 1.5], ["Match", "No match"] if ax is axes[0] else ["", ""])
        ax.set_xlabel("Predicted")
        ax.set_aspect("equal")
        ax.invert_yaxis()
        ax.spines[:].set_visible(False)
    axes[0].set_ylabel("Truth")
    return fig


def model_metrics(metrics):
    """One panel per metric, every panel starting at zero."""
    panels = {"specificity": "Specificity", "precision": "Precision", "recall": "Recall",
              "f1": "F1", "pr_auc": "PR-AUC",
              "ms_per_1000_pairs": "Inference time (ms per 1,000 pairs)"}
    fig, axes = plt.subplots(2, 3, figsize=(12, 5), layout="constrained")
    fig.suptitle("Model comparison on unseen hotels", x=0.01, ha="left", fontsize=13,
                 fontweight="bold")
    for ax, (column, title) in zip(axes.flat, panels.items()):
        is_time = column == "ms_per_1000_pairs"
        horizontal_bars(ax, metrics["model"], metrics[column], "{:.2f}" if is_time else "{:.3f}")
        ax.set_xlim(0, metrics[column].max() * 1.2 if is_time else 1.15)
        ax.set_title(title, loc="left", fontsize=10, color=MUTED, pad=8)
        if ax not in axes[:, 0]:
            ax.set_yticklabels([])
    return fig


def feature_importance(table, model):
    drops = table[table["model"] == model].sort_values("pr_auc_drop", ascending=False)
    fig, ax = new_figure(f"{model}: which features matter",
                         "Drop in PR-AUC when the feature is shuffled", 8, 4.5)
    horizontal_bars(ax, drops["feature"].map(FEATURE_NAMES), drops["pr_auc_drop"], "{:.3f}")
    return fig


# --------------------------------------------------------------------------
# Step 7: business insights
# --------------------------------------------------------------------------

def wording(table):
    table = table.sort_values("raw_wordings", ascending=False)
    fig, ax = new_figure("Many wordings, few meanings",
                         "Different spellings in the listings, before and after normalization", 8, 4)
    paired_bars(ax, [FIELD_NAMES.get(f, f) for f in table["field"]],
                {"Raw wordings": table["raw_wordings"],
                 "Standard values": table["standard_values"]}, "{:.0f}")
    fig.legend(loc="outside lower left", frameon=False, ncols=2)
    return fig


def price_gaps(table, value):
    fig, ax = new_figure(
        "Price gap for the same room and offer",
        "Mean difference between two suppliers, USD per night.\n"
        f"Average room: \\${value['mean_gap_usd']:.2f}. Across "
        f"{value['rooms_with_several_listings']:,.0f} rooms: "
        f"\\${value['estimated_value_usd']:,.0f} per night.", 8, 5)
    horizontal_bars(ax, table["supplier_1"] + " / " + table["supplier_2"],
                    table["mean_gap_usd"], "${:.0f}".replace("$", r"\$"))
    return fig
