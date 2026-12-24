"""Step 2: one function per figure. Each takes a query result and returns a figure."""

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
