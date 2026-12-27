"""Step 7: Streamlit dashboard.

Run with:  streamlit run app.py

The dashboard only reads the saved results in data/ and output/. To refresh
them, run:  python -m src.run_all
"""

import altair as alt
import pandas as pd
import streamlit as st

from src import config as cfg
from src import rules
from src.plots import BLUE, FEATURE_NAMES, FIELD_NAMES, ORANGE

REPO_URL = "https://github.com/YuvalPartok/Hotel_room_match_new"
SUPPLIER_COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac"]
RAW_COLUMNS = {"room_type": "Room type", "room_size": "Size", "num_beds": "Beds",
               "bed_size": "Bed size", "view": "View", "meals": "Meals",
               "refundable": "Refund rule", "rating": "Rating", "price": "Price",
               "description": "Description"}
TEXT_FIELDS = ["room_type", "bed_size", "view", "meals", "refundable"]

st.set_page_config(page_title="Hotel room matching", page_icon="🏨", layout="wide")


# --------------------------------------------------------------------------
# Data
# --------------------------------------------------------------------------

@st.cache_data
def load_csv(path):
    return pd.read_csv(path, low_memory=False)


def table(name):
    return load_csv(cfg.TABLES_DIR / f"{name}.csv")


@st.cache_data
def listings_with_rooms():
    """Clean listings with the room the model found. No ground truth here."""
    return load_csv(cfg.CLEAN_CSV).merge(load_csv(cfg.MATCHES_CSV), on="listing_id")


@st.cache_data
def example_rooms():
    """Rooms listed once by all five suppliers, to show how the wording differs."""
    raw = load_csv(cfg.LISTINGS_CSV).merge(
        load_csv(cfg.LABELS_CSV)[["listing_id", "canonical_room_id"]], on="listing_id")
    size = raw.groupby("canonical_room_id")["supplier"].agg(["size", "nunique"])
    rooms = size.index[(size["size"] == 5) & (size["nunique"] == 5)][:12]
    return raw[raw["canonical_room_id"].isin(rooms)]


def as_text(values, unit=None):
    """Show numbers with their unit, and gaps as a dash."""
    text = values.map(lambda v: "–" if pd.isna(v) else f"{v:g}" if isinstance(v, float) else str(v))
    if unit is not None:
        text = text.where(values.isna(), text + " " + unit.fillna("(no unit)"))
    return text


def labelled_bars(data, x, y, title, number_format, height=300):
    """Horizontal bars with the value at the end of each bar."""
    base = alt.Chart(data).encode(
        x=alt.X(x, axis=None), y=alt.Y(y, sort="-x", title=None, axis=alt.Axis(labelLimit=220)))
    return (base.mark_bar(color=BLUE, cornerRadiusEnd=4, height={"band": 0.65})
            + base.mark_text(align="left", dx=5).encode(text=alt.Text(x, format=number_format))
            ).properties(title=title, height=height)


# --------------------------------------------------------------------------
# Tab 1: the problem
# --------------------------------------------------------------------------

def supplier_pie(listings):
    counts = listings["supplier"].value_counts().rename_axis("Supplier").reset_index(name="Listings")
    counts = counts.sort_values("Supplier")
    counts["Label"] = counts["Supplier"] + " " + counts["Listings"].map("{:,}".format)
    base = alt.Chart(counts).encode(
        theta=alt.Theta("Listings", stack=True), order=alt.Order("Supplier"),
        tooltip=["Supplier", alt.Tooltip("Listings", format=",")])
    pie = base.mark_arc(outerRadius=115, stroke="white", strokeWidth=2).encode(
        color=alt.Color("Supplier", legend=None, scale=alt.Scale(
            domain=counts["Supplier"].tolist(), range=SUPPLIER_COLORS)))
    return (pie + base.mark_text(radius=165, fontSize=13).encode(text="Label")).properties(
        height=350)


def wording_by_supplier():
    """One row per supplier: its usual wordings of the same five values.

    Wordings used in less than 10% of the cases (typos) are left out.
    """
    chosen = {"room_type": "Deluxe", "bed_size": "King", "view": "Sea",
              "meals": "Breakfast", "refundable": "Non-refundable"}
    raw = load_csv(cfg.LISTINGS_CSV)
    standard = load_csv(cfg.STANDARD_VALUES_CSV)
    columns = {}
    for field, value in chosen.items():
        words = standard[(standard["field"] == field) & (standard["standard_value"] == value)]
        used = raw[raw[field].isin(words["raw_value"])]
        columns[f"{FIELD_NAMES[field]}: {value}"] = used.groupby("supplier")[field].agg(
            lambda w: " · ".join(w.value_counts(normalize=True).loc[lambda s: s > 0.1].index))
    result = pd.DataFrame(columns).fillna("–")
    units = raw.groupby("supplier")[["room_size_unit", "currency"]].agg(lambda u: u.mode().iloc[0])
    result["Size unit"], result["Currency"] = units["room_size_unit"], units["currency"]
    return result.rename_axis("Supplier")


def problem_tab():
    listings = load_csv(cfg.LISTINGS_CSV)
    n_rooms = len(load_csv(cfg.CANONICAL_CSV))

    st.subheader("Five suppliers describe the same rooms, each in its own way")
    left, right = st.columns([3, 2], vertical_alignment="center")
    with left:
        st.altair_chart(supplier_pie(listings), width="stretch")
        st.markdown(f"<div style='text-align:center;font-size:1.3rem'><b>{len(listings):,} "
                    f"listings</b>, but only <b>{n_rooms:,} real rooms</b></div>",
                    unsafe_allow_html=True)
    with right:
        st.metric("Listings per real room", f"{len(listings) / n_rooms:.1f}")
        st.metric("Hotels", listings["hotel_id"].nunique())
        st.markdown("A traveller searching for a room sees the same one several times, at "
                    "different prices, with no sign that it is the same room.")

    st.subheader("One room, five descriptions")
    examples = example_rooms()
    names = (examples.drop_duplicates("canonical_room_id")
             .set_index("canonical_room_id")["hotel_name"])
    room = st.selectbox("Example room", names.index,
                        format_func=lambda r: f"{names[r]} (room {r})")
    shown = examples[examples["canonical_room_id"] == room].set_index("supplier").sort_index()
    st.dataframe(pd.DataFrame({
        label: as_text(shown[field], {"room_size": shown["room_size_unit"],
                                      "price": shown["currency"]}.get(field))
        for field, label in RAW_COLUMNS.items()}).rename_axis("Supplier"))
    st.caption("Raw supplier data. A dash means that the field is empty. The true rooms are used "
               "here only to pick the examples.")

    st.subheader("How each supplier writes the same value")
    st.dataframe(wording_by_supplier())

    st.subheader("Empty fields")
    missing = table("01_missing_values").groupby("field")[["missing", "listings"]].sum()
    missing = (100 * missing["missing"] / missing["listings"]).rename("pct").reset_index()
    missing["Attribute"] = missing["field"].map(FIELD_NAMES)
    st.altair_chart(labelled_bars(missing, "pct:Q", "Attribute:N",
                                  "Share of listings where the field is empty (%)", ".0f"),
                    width="stretch")


# --------------------------------------------------------------------------
# Tab 2: the solution
# --------------------------------------------------------------------------

def normalization_section():
    st.subheader("1. Normalization: many wordings become one value")
    summary = table("16_standard_wording")
    for column, row in zip(st.columns(len(summary)), summary.itertuples()):
        column.metric(FIELD_NAMES.get(row.field, row.field),
                      f"{row.raw_wordings} → {row.standard_values}")
    st.caption("Different raw wordings (typos included) → standard values")

    standard = load_csv(cfg.STANDARD_VALUES_CSV)
    field = st.segmented_control("Attribute", TEXT_FIELDS, default="room_type", required=True,
                                 format_func=FIELD_NAMES.get)
    words = standard[standard["field"] == field]
    grouped = words.groupby("standard_value").agg(
        raw=("raw_value", " · ".join), listings=("listings", "sum"))
    st.dataframe(grouped.rename_axis("Standard value").rename(
        columns={"raw": "Raw wordings, most common first", "listings": "Listings"}))
    st.caption("Sizes are converted to square meters and prices to US dollars (fixed rates).")


def extraction_chart():
    """Recall of both methods, on known and on new wording."""
    parts = []
    for name, texts in (("13_extraction_accuracy", "Dataset (400 listings)"),
                        ("15_accuracy_unseen_wording", "New wording (20 texts)")):
        total = table(name).groupby("method")[["correct", "in_text"]].sum()
        parts.append(pd.DataFrame({"Method": total.index, "Texts": texts,
                                   "Share": total["correct"] / total["in_text"]}))
    base = alt.Chart(pd.concat(parts)).encode(
        x=alt.X("Share:Q", axis=None, scale=alt.Scale(domain=[0, 1.12])),
        y=alt.Y("Texts:N", title=None, axis=alt.Axis(labelLimit=220)),
        yOffset=alt.YOffset("Method:N", sort=["Rules", "LLM"]))
    bars = base.mark_bar(cornerRadiusEnd=4).encode(
        color=alt.Color("Method:N", title=None, legend=alt.Legend(orient="top"),
                        scale=alt.Scale(domain=["Rules", "LLM"], range=[BLUE, ORANGE])),
        tooltip=["Method", "Texts", alt.Tooltip("Share", format=".1%")])
    labels = base.mark_text(align="left", dx=5).encode(text=alt.Text("Share:Q", format=".1%"))
    return (bars + labels).properties(
        height=230, title="Share of the values in the text that were read correctly")


def extraction_section():
    st.subheader("2. Extraction: reading the descriptions")
    st.markdown("Empty fields are filled from the free text, with hand-written **rules** or with "
                "a small **language model** (LLM) that runs locally.")
    llm = load_csv(cfg.LLM_CSV).set_index("listing_id")
    found = load_csv(cfg.RULES_CSV).set_index("listing_id")
    raw = load_csv(cfg.LISTINGS_CSV).set_index("listing_id")

    listing = st.selectbox("Listing read by both methods", llm.index[:50],
                           format_func=lambda i: f"{i}: {raw.at[i, 'description']}")
    unit = raw.at[listing, "room_size_unit"]
    unit = "no unit" if pd.isna(unit) else unit
    fields = [f for f in RAW_COLUMNS if f in found]
    st.dataframe(pd.DataFrame(
        {FIELD_NAMES[f]: [as_text(pd.Series([source.at[listing, f]], dtype=object)).iloc[0]
                          for source in (raw, found, llm)] for f in fields},
        index=["Supplier's field (raw)", "Rules, from the text", "LLM, from the text"]))
    st.caption(f"Extracted sizes are in square meters. The supplier's own size: {unit}.")

    left, right = st.columns([3, 2])
    left.altair_chart(extraction_chart(), width="stretch")
    with right:
        timing = table("14_extraction_timing").set_index("method")["minutes_for_all_listings"]
        st.metric("Rules, all listings", f"{60 * timing['Rules']:.1f} seconds")
        st.metric("LLM, all listings (estimate)", f"{timing['LLM'] / 60:.1f} hours")
        st.markdown("Rules are fast and exact on wording they know. "
                    "The LLM copes better with new wording.")

    st.markdown("**Try it: write a room description**")
    text = st.text_input("Description", "Dlx room, 1 king bed, 30 sqm, ocean view, breakfast included",
                         help="Read by the rules only, so no language model is needed.")
    values = {FIELD_NAMES[f]: v for f, v in rules.extract(text).items() if v is not None}
    if values:
        st.dataframe(pd.DataFrame([values]).astype(str), hide_index=True)
    else:
        st.info("The rules found nothing in this text. Try mentioning beds, a view or a size.")


def models_section():
    st.subheader("3. Models: is it the same room?")
    blocking = table("17_blocking_quality").iloc[-1]
    st.markdown(f"Listings are compared only inside a hotel, and only with the same room type or a "
                f"similar size. This skips {blocking['pairs_removed_pct']:.0f}% of the pairs and "
                f"keeps {blocking['matches_kept_pct']:.0f}% of the true matches. "
                f"The models then score {len(FEATURE_NAMES)} features of each pair.")
    names = {"specificity": "Specificity", "precision": "Precision", "recall": "Recall",
             "f1": "F1", "pr_auc": "PR-AUC", "ms_per_1000_pairs": "ms per 1,000 pairs"}
    metrics = table("19_model_metrics").set_index("model")[list(names)].rename(columns=names)
    quality = [name for name in metrics if not name.startswith("ms")]
    st.dataframe(metrics.rename_axis("Model").style
                 .format("{:.3f}", subset=quality).format("{:.2f}", subset=["ms per 1,000 pairs"])
                 .highlight_max(subset=quality, props="font-weight:bold;background-color:#cce3fd")
                 .highlight_min(subset=["ms per 1,000 pairs"],
                                props="font-weight:bold;background-color:#cce3fd"))
    st.caption("Measured on 20 hotels that were not used for training. Best value highlighted.")


# --------------------------------------------------------------------------
# Tab 3: business insights
# --------------------------------------------------------------------------

def hotel_explorer():
    st.subheader("Explore a hotel")
    data = listings_with_rooms()
    hotels = data.drop_duplicates("hotel_id").set_index("hotel_id").sort_values("hotel_name")
    hotel = st.selectbox("Hotel", hotels.index, format_func=lambda h:
                         f"{hotels.at[h, 'hotel_name']}, {hotels.at[h, 'city']}")
    chosen = data[data["hotel_id"] == hotel]
    size = chosen.groupby("matched_room_id")["listing_id"].transform("size")
    several = chosen[size > 1]
    st.markdown(f"{len(chosen)} listings, grouped into {chosen['matched_room_id'].nunique()} rooms. "
                f"{several['matched_room_id'].nunique()} rooms have more than one listing. "
                "The lowest price can belong to a different meal plan or refund rule.")

    for room, group in several.groupby("matched_room_id"):
        priced = group.sort_values("price_usd")
        best = priced.iloc[0]
        # The most frequent value of each attribute describes the room.
        parts = [group[c].mode().iloc[0] for c in ("room_type", "bed_size", "view")
                 if group[c].notna().any()]
        price = (f"from \\${best['price_usd']:,.0f} at {best['supplier']}"
                 if pd.notna(best["price_usd"]) else "no price")
        with st.expander(f"{room}: {', '.join(parts)} | {len(group)} listings, {price}"):
            st.dataframe(priced[["supplier", "price_usd", "meals", "refundable", "room_type",
                                 "room_size_sqm", "num_beds", "bed_size", "view", "listing_id"]],
                         hide_index=True, column_config={
                             "supplier": "Supplier", "meals": "Meals", "refundable": "Refund rule",
                             "price_usd": st.column_config.NumberColumn("Price", format="$%.2f"),
                             "room_type": "Room type", "room_size_sqm": "Size (sqm)",
                             "num_beds": "Beds", "bed_size": "Bed size", "view": "View",
                             "listing_id": "Listing"})


def insights_tab():
    value = table("26_business_value").iloc[0]
    truth = table("26_business_value").iloc[1]
    duplicates = table("24_duplicates_found").set_index("model")
    chosen = duplicates.loc[value["rooms_from"]]

    st.subheader("What is matching worth?")
    st.markdown(f"<div style='font-size:2rem'><b>Estimated value: "
                f"${value['estimated_value_usd']:,.0f} per night</b></div>",
                unsafe_allow_html=True)
    st.markdown(f"\\${value['mean_gap_usd']:.2f} mean price difference × "
                f"{value['rooms_with_several_listings']:,.0f} rooms with more than one listing")
    for column, (label, number) in zip(st.columns(3), {
            "Mean price difference, same room and offer": f"${value['mean_gap_usd']:.2f}",
            "Rooms with more than one listing": f"{value['rooms_with_several_listings']:,.0f}",
            "Duplicated listings found": f"{chosen['duplicate_listings']:,.0f}"}.items()):
        column.metric(label, number)
    with st.expander("How to read this number"):
        st.markdown(
            f"- It is the total price gap between suppliers if every matched room is booked once "
            f"for one night. It shows the size of the opportunity, **not** a profit forecast.\n"
            f"- Only listings with the same meal plan and refund rule are compared. This was "
            f"possible for {value['rooms_with_price_comparison']:,.0f} rooms; their average is "
            f"applied to all {value['rooms_with_several_listings']:,.0f}.\n"
            f"- With perfect matching the result would be \\${truth['estimated_value_usd']:,.0f}.\n"
            f"- The data is synthetic, so the amount is an illustration.")

    st.subheader("Price differences between suppliers")
    gaps = table("25_supplier_price_gaps")
    gaps = gaps.assign(Suppliers=gaps["supplier_1"] + " / " + gaps["supplier_2"])
    st.altair_chart(labelled_bars(gaps, "mean_gap_usd:Q", "Suppliers:N",
                                  "Mean difference for the same room and offer (USD per night)",
                                  "$.2f", 340), width="stretch")

    st.subheader("Duplicated listings found by each model")
    names = {"rooms_found": "Rooms found", "rooms_with_several_listings": "Rooms with 2+ listings",
             "duplicate_listings": "Duplicated listings", "matched_pairs": "Matched pairs",
             "pairs_correct_pct": "Pairs correct (%)", "true_pairs_found_pct": "True pairs found (%)"}
    st.dataframe(duplicates[list(names)].rename(columns=names).rename_axis("Model").style.format(
        "{:,.0f}").format("{:.1f}", subset=["Pairs correct (%)", "True pairs found (%)"]))
    st.caption(f"All {chosen['listings']:,.0f} listings, which describe "
               f"{len(load_csv(cfg.CANONICAL_CSV)):,} real rooms. A duplicated listing is any "
               f"listing beyond the first one of its room. {value['rooms_from']} is used for the "
               f"numbers above, because it did best in cross-validation.")

    hotel_explorer()


# --------------------------------------------------------------------------
# Page
# --------------------------------------------------------------------------

st.title("Hotel room matching")
st.markdown(f"[View the code on GitHub]({REPO_URL})")
st.caption("Semi-synthetic data: hotels, rooms and suppliers are fictional.")
problem, solution, insights = st.tabs(["The Problem", "The Solution", "The Business Insights"])
with problem:
    problem_tab()
with solution:
    normalization_section()
    extraction_section()
    models_section()
with insights:
    insights_tab()
