"""Market figures: grid and station map, top stations, payments by fuel, NESO cost by year, generation mix."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.collections import LineCollection
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.patheffects import withStroke
from matplotlib.path import Path as Outline
from pyproj import Transformer

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
OUT = ROOT / "results" / "figures"
plt.rcParams.update({"font.size": 9, "axes.titlesize": 10, "axes.titlelocation": "left",
                     "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False})

# Fuel code: label, colour, map marker.
WIND = ("Wind", "#009E73", "^")
GAS = ("Gas", "#D55E00", "s")
NUCLEAR = ("Nuclear", "#CC79A7", "D")
HYDRO = ("Hydro and pumped storage", "#0072B2", "o")
BIOMASS = ("Biomass", "#8C6D31", "P")
OTHER = ("Other or not labelled", "#999999", "X")
FUELS = {"WIND": WIND, "CCGT": GAS, "OCGT": GAS, "NUCLEAR": NUCLEAR, "PS": HYDRO, "NPSHYD": HYDRO, "BIOMASS": BIOMASS}

# Unit prefix to site name in the DESNZ planning database (REPD), for units the dictionary lacks.
REPD_SITES = {"T_SGRWO": "Seagreen", "T_MOWWO": "Moray West", "T_HOWBO": "Hornsea 2", "T_VKNGW": "Viking Wind",
              "T_CREAW": "Creag Riabhach", "T_GLNKW": "Glen Kyllachy", "T_SAKNW": "Sandy Knowe"}


def load_units():
    return pd.read_csv(RAW / "elexon_bm_units_2026-12-19.csv").drop_duplicates("elexonBmUnit")


def repd_positions():
    r = pd.read_csv(RAW / "repd_capacity" / "repd_q2_2026.csv", encoding_errors="replace")
    r = r[r["Development Status (short)"] == "Operational"]
    to_lonlat = Transformer.from_crs(27700, 4326, always_xy=True)
    out = {}
    for prefix, site in REPD_SITES.items():
        row = r[r["Site Name"].str.contains(site, case=False, na=False)].iloc[0]
        xy = [float(str(row[c]).replace(",", "")) for c in ("X-coordinate", "Y-coordinate")]
        out[prefix] = (site, *to_lonlat.transform(*xy))
    return out


def station_table(units):
    ids = pd.read_csv(RAW / "map" / "ids.csv").dropna(subset=["sett_bmu_id"])
    ids = ids.assign(unit=ids.sett_bmu_id.str.split(",")).explode("unit")
    ids["unit"] = ids.unit.str.strip()
    loc = pd.read_csv(RAW / "map" / "plant-locations.csv")
    known = ids[["dictionary_id", "name", "unit"]].merge(loc, on="dictionary_id")
    keadby = known[known.unit.str.startswith("T_KEAD")].iloc[0]
    extra = [{**keadby.to_dict(), "unit": "T_KEAD-2"}]
    for i, (prefix, (site, lon, lat)) in enumerate(repd_positions().items(), 1):
        extra += [{"dictionary_id": -i, "name": site, "unit": u, "longitude": lon, "latitude": lat}
                  for u in units.elexonBmUnit.astype(str) if u.startswith(prefix)]
    extra = pd.DataFrame(extra)
    return pd.concat([known, extra[~extra.unit.isin(known.unit)]], ignore_index=True)


def unit_totals():
    cash = pd.read_csv(RAW / "bm_cashflows" / "daily_unit_cashflows.csv")
    t = cash.pivot_table(index="bmUnit", columns="side", values="totalCashflow", aggfunc="sum", fill_value=0)
    t["net"] = t.bid + t.offer
    return t


def station_totals(units, stations):
    t = unit_totals().join(units.set_index("elexonBmUnit")[["fuelType", "bmUnitName"]])
    names = stations.drop_duplicates("unit").set_index("unit")["name"]
    t["station"] = [str(names.get(u) or (r.bmUnitName if isinstance(r.bmUnitName, str) else u)).replace("Power Station -", "").strip() for u, r in t.iterrows()]
    g = t.groupby("station").agg(net=("net", "sum"), fuel=("fuelType", "first"), units=("net", "size"))
    return g.sort_values("net", ascending=False), t.net.sum()


def save(fig, name, source):
    fig.text(0.01, -0.01, source, fontsize=7, color="#555555", va="top")
    fig.savefig(OUT / name, dpi=300, bbox_inches="tight")
    plt.close(fig)


CITIES = {"London": (-0.12, 51.51), "Birmingham": (-1.9, 52.48), "Manchester": (-2.24, 53.48), "Leeds": (-1.55, 53.8),
          "Newcastle": (-1.61, 54.98), "Glasgow": (-4.25, 55.86), "Edinburgh": (-3.19, 55.95), "Aberdeen": (-2.1, 57.15),
          "Inverness": (-4.22, 57.48), "Bristol": (-2.59, 51.45), "Cardiff": (-3.18, 51.48), "Southampton": (-1.4, 50.9)}
B6 = ((-3.6, 54.85), (-1.6, 55.9))
SEA_WIND = ("Wind at sea", "#1F4E9C", "v")


def north_of_b6(lon, lat):
    (x1, y1), (x2, y2) = B6
    return lat > y1 + (lon - x1) * (y2 - y1) / (x2 - x1)


def draw_map(units, stations):
    m = stations.merge(units, left_on="unit", right_on="elexonBmUnit")
    # The register still lists closed coal units and Hunterston B (closed January 2022).
    m = m[(m.fuelType != "COAL") & ~m.unit.str.contains("HUNB")].copy()
    m["name"] = m["name"].str.replace("Power Station -", "").str.strip()
    g = m.groupby("name").agg(lon=("longitude", "first"), lat=("latitude", "first"), mw=("generationCapacity", "sum"),
                              fuel=("fuelType", lambda s: s.mode().iat[0] if s.notna().any() else None))
    g = g[g.mw >= 50].copy()
    fig, (ax, side) = plt.subplots(1, 2, figsize=(13, 11), gridspec_kw={"width_ratios": [2.5, 1], "wspace": 0.05})
    geo = json.loads((RAW / "map" / "ne_10m_admin_0_map_subunits.geojson").read_text(encoding="utf-8"))
    tint = {"England": "#F3F0E8", "Scotland": "#E6EEF6", "Wales": "#EAF3E6"}
    land = []
    for f in geo["features"]:
        country = f["properties"]["SUBUNIT"]
        if country not in tint:
            continue
        shape = f["geometry"]
        polys = shape["coordinates"] if shape["type"] == "MultiPolygon" else [shape["coordinates"]]
        for poly in polys:
            land.append(Outline(poly[0]))
            ax.fill(*zip(*poly[0]), facecolor=tint[country], edgecolor="#9A9A9A", linewidth=0.5)
    grid = json.loads((RAW / "map" / "osm_grid.json").read_text(encoding="utf-8"))["elements"]
    for kv, colour, width in (("275000", "#A9A9A9", 0.5), ("400000", "#555555", 0.7)):
        segments = [[(p["lon"], p["lat"]) for p in w["geometry"]] for w in grid
                    if w["tags"]["voltage"].split(";")[0] == kv]
        # The download box also catches Irish and French lines.
        segments = [s for s in segments if any(shape.contains_points(s).any() for shape in land)]
        ax.add_collection(LineCollection(segments, colors=colour, linewidths=width, zorder=2))
    g["kind"] = [FUELS.get(x, OTHER)[0] for x in g.fuel]
    at_sea = [not any(shape.contains_point((r.lon, r.lat)) for shape in land) for r in g.itertuples()]
    at_sea = pd.Series(at_sea, index=g.index)
    g.loc[(g.kind == "Wind") & at_sea, "kind"] = SEA_WIND[0]
    styles = (("Wind on land", WIND[1], WIND[2]), SEA_WIND, GAS, NUCLEAR, BIOMASS, HYDRO, OTHER)
    g.loc[g.kind == "Wind", "kind"] = "Wind on land"
    for label, colour, marker in styles:
        s = g[g.kind == label]
        ax.scatter(s.lon, s.lat, s=14 + s.mw / 16, c=colour, marker=marker, edgecolors="white", linewidths=0.6, zorder=3)
    for city, (lon, lat) in CITIES.items():
        ax.plot(lon, lat, ".", color="black", markersize=4, zorder=4)
        left = city == "Cardiff"
        ax.text(lon - 0.08 if left else lon + 0.08, lat - 0.04, city, fontsize=8, zorder=4, va="top",
                ha="right" if left else "left",
                path_effects=[withStroke(linewidth=2.5, foreground="white")])
    for text, lon, lat in (("SCOTLAND", -5.0, 56.65), ("ENGLAND", -1.4, 52.95), ("WALES", -3.9, 52.35)):
        ax.text(lon, lat, text, fontsize=13, color="#444444", ha="center", zorder=4, alpha=0.8,
                path_effects=[withStroke(linewidth=3, foreground="white")])
    for text, lon, lat in (("North Sea", 1.6, 56.2), ("Irish Sea", -4.9, 53.75), ("English Channel", -1.6, 50.1),
                           ("Atlantic Ocean", -8.2, 57.9)):
        ax.text(lon, lat, text, fontsize=9, style="italic", color="#3A6EA5", ha="center")
    top, _ = station_totals(units, stations)
    for rank, name in enumerate(top.head(10).index, 1):
        if name in g.index:
            ax.annotate(str(rank), (g.lon[name], g.lat[name]), xytext=(7, -12) if rank == 3 else (7, 5),
                        textcoords="offset points", fontsize=7, fontweight="bold", zorder=5,
                        bbox={"boxstyle": "circle,pad=0.15", "fc": "white", "ec": "black", "lw": 0.6})
    ax.plot(*zip(*B6), color="#B00020", linestyle="--", linewidth=2, zorder=4)
    ax.annotate("B6: the network limit\nbetween Scotland\nand England", B6[1], xytext=(0.3, 56.9), fontsize=9,
                color="#B00020", arrowprops={"arrowstyle": "-", "color": "#B00020", "lw": 0.8})
    keys = [Line2D([], [], marker=mk, color=c, linestyle="", markersize=8, label=l) for l, c, mk in styles]
    keys += [Line2D([], [], color="#555555", label="400 kV grid line"), Line2D([], [], color="#A9A9A9", label="275 kV grid line"),
             Line2D([], [], marker="o", color="black", markerfacecolor="white", linestyle="", markersize=9,
                    label="1 to 10: most paid stations")]
    ax.legend(handles=keys, loc="upper left", fontsize=8.5)
    ax.set_xlim(-9.5, 3.4)
    ax.set_ylim(49.8, 60.9)
    ax.set_aspect(1.7)
    ax.axis("off")
    ax.set_title("Where GB electricity is made and how it travels", fontsize=13)

    g["north"] = [north_of_b6(r.lon, r.lat) for r in g.itertuples()]
    cap = g.groupby(["kind", "north"]).mw.sum().unstack(fill_value=0) / 1000
    order = [x[0] for x in styles if x[0] in cap.index]
    for i, where in enumerate((True, False)):
        base = 0
        for label, colour, _ in styles:
            if label in order:
                v = cap.loc[label, where] if where in cap.columns else 0
                side.bar(i, v, bottom=base, color=colour, width=0.7)
                if v >= 2:
                    side.text(i, base + v / 2, f"{v:.0f}", ha="center", va="center", color="white", fontsize=9)
                base += v
        side.text(i, base + 0.6, f"{base:.0f} GW", ha="center", fontsize=10, fontweight="bold")
    side.set_xticks([0, 1], ["North of B6\n(Scotland)", "South of B6\n(England, Wales)"])
    side.set_ylabel("Registered capacity of mapped stations, GW")
    side.set_title("How much is on each side\n(colours as on the map)")
    side.set_position([0.7, 0.2, 0.22, 0.5])
    save(fig, "gb_station_map.png",
         "Stations of 50 MW or more. Marker size increases with registered capacity, which is not output. Batteries, solar and "
         "interconnectors are mostly not shown.\nSources: Elexon; OSUKED; DESNZ REPD; grid lines (c) OpenStreetMap contributors (ODbL); "
         "outline Natural Earth. The B6 line is schematic.")
    print(cap.round(1).to_string())


PLACES = {"Seabank": "near Bristol", "Marchwood": "near Southampton", "Grain": "Kent", "Damhead Creek": "Kent",
          "South Humber Bank": "Lincolnshire", "Moray East": "at sea, north-east Scotland", "Connahs Quay": "north Wales",
          "Pembroke": "south Wales", "Rocksavage": "Cheshire", "West Burton": "Nottinghamshire"}


def draw_top10(units, stations):
    top, total = station_totals(units, stations)
    top = top.head(10)
    share = top.net / total
    fig, ax = plt.subplots(figsize=(9, 5.4))
    labels = [f"{i}. {n} ({PLACES.get(n, '')})" for i, n in enumerate(top.index, 1)]
    colours = [FUELS.get(f, OTHER)[1] for f in top.fuel]
    ax.barh(labels, top.net / 1e6, color=colours)
    for i, (v, p) in enumerate(zip(top.net, share)):
        ax.text(v / 1e6 + 4, i, f"£{v / 1e6:,.0f}m = {p:.1%}", va="center", fontsize=8)
    ax.invert_yaxis()
    ax.set_xlim(0, top.net.max() / 1e6 * 1.25)
    ax.set_xlabel("Net money received, £ million (received for changing output, minus money paid back)")
    ax.legend(handles=[Patch(color=GAS[1], label="Gas station: mainly paid to produce more"),
                       Patch(color=WIND[1], label="Wind farm: mainly paid to produce less")], loc="lower right")
    ax.set_title(f"Ten stations received £{top.net.sum() / 1e9:.2f}bn of the £{total / 1e9:.2f}bn net total ({share.sum():.0%})\n"
                 "All other stations and units share the rest. July 2023 to September 2025")
    save(fig, "top10_units_bm_cashflow.png", "Source: Elexon indicative BM cashflows (EBOCF). Units of one station are added together.")
    top.to_csv(ROOT / "results" / "285_top10_stations.csv")
    mapped = unit_totals().loc[lambda t: t.index.isin(stations.unit), "net"].sum() / total
    print(f"top10 {share.sum():.1%}, total net {total / 1e9:.2f}bn, mapped {mapped:.1%}")


MIX = [("wind", "Wind", WIND[1]), ("gas", "Gas", GAS[1]), ("nuclear", "Nuclear", NUCLEAR[1]), ("imports", "Imports", "#56B4E9"),
       ("biomass", "Biomass", BIOMASS[1]), ("solar", "Solar", "#E69F00"), ("hydro", "Hydro", HYDRO[1]),
       ("coal", "Coal", "#333333"), ("other", "Other", "#BBBBBB")]


def full_mix():
    m = pd.read_csv(RAW / "generation_mix_full" / "half_hourly_2019_2025.csv")
    return m.groupby(m["from"].str[:4])[[c for c, _, _ in MIX]].mean()


def draw_fuels(units):
    t = unit_totals().join(units.set_index("elexonBmUnit").fuelType)
    groups = {"Gas": ["CCGT", "OCGT"], "Wind": ["WIND"], "Nuclear": ["NUCLEAR"], "Biomass": ["BIOMASS"],
              "Hydro": ["NPSHYD"], "Pumped storage": ["PS"], "Batteries and other": ["OTHER"]}
    live = units[units.bmUnitType.isin(["T", "E"]) & ~units.elexonBmUnit.astype(str).str.contains("HUNB")]
    share = full_mix().loc["2024"]
    mix_key = {"Gas": "gas", "Wind": "wind", "Nuclear": "nuclear", "Biomass": "biomass", "Hydro": "hydro"}
    rows = {}
    for name, codes in groups.items():
        pick = t.fuelType.isin(codes) if name != "Batteries and other" else t.fuelType.isin(codes) | t.fuelType.isna()
        rows[name] = [live[live.fuelType.isin(codes)].generationCapacity.sum() / 1000,
                      share.get(mix_key.get(name), float("nan")), t[pick].offer.sum() / 1e9, t[pick].bid.sum() / 1e9]
    rows["Solar"] = [float("nan"), share.solar, 0, 0]
    rows["Imports"] = [float("nan"), share.imports, float("nan"), float("nan")]
    d = pd.DataFrame(rows, index=["gw", "share", "up", "down"]).T
    fig, axes = plt.subplots(1, 4, figsize=(12, 4.8), sharey=True)
    titles = ["Capacity in the market, GW", "Share of electricity, 2024, %",
              "Paid to turn up, £bn", "Turn down, net, £bn\n(below zero: paid back)"]
    colour = {"Gas": GAS[1], "Wind": WIND[1], "Nuclear": NUCLEAR[1], "Biomass": BIOMASS[1], "Hydro": HYDRO[1],
              "Pumped storage": "#56B4E9", "Batteries and other": "#999999", "Solar": "#E69F00", "Imports": "#6A9FB5"}
    for ax, col, title, fmt in zip(axes, d.columns, titles, ["{:.1f}", "{:.0f}", "{:.2f}", "{:.2f}"]):
        ax.barh(d.index, d[col].fillna(0), color=[colour[n] for n in d.index])
        span = d[col].abs().max()
        for i, v in enumerate(d[col]):
            text = "no data" if pd.isna(v) else fmt.format(v)
            ax.text(max(v, 0) + span * 0.02 if pd.notna(v) else span * 0.02, i, text, va="center", fontsize=8)
        ax.set_xlim(min(0, d[col].min() * 1.4), span * 1.3)
        ax.axvline(0, color="black", linewidth=0.6)
        ax.set_title(title, fontsize=9)
    axes[0].invert_yaxis()
    fig.suptitle("Every fuel side by side: how big it is, how much it supplies, what the Balancing Mechanism pays it", x=0.01, ha="left")
    fig.tight_layout()
    save(fig, "fuel_scorecard.png",
         "Capacity: Elexon register (transmission and embedded units). Share: NESO Carbon Intensity, half-hourly average. "
         "Money: Elexon EBOCF, July 2023 to September 2025.\nMost solar is outside the market. Interconnector trades mostly happen "
         "outside these cashflows. Coal closed in 2024.")
    print(d.round(3).to_string())


def draw_forecast():
    p = pd.read_parquet(ROOT / "results" / "265_nested_predictions.parquet")
    mae = json.loads((ROOT / "results" / "265_nested_manifest.json").read_text())["mae"]
    tests = pd.read_csv(ROOT / "results" / "266_nested_vs_baselines_tests.csv").set_index("benchmark")
    weekly = p.set_index("date")[["actual_gbp", "nested"]].resample("W").mean() / 1e6
    fig, (a, b) = plt.subplots(2, 1, figsize=(10, 7.5), gridspec_kw={"height_ratios": [1.2, 1]})
    a.plot(weekly.index, weekly.actual_gbp, color="black", linewidth=1, label="Actual")
    a.plot(weekly.index, weekly.nested, color="#D55E00", linewidth=1, label="Forecast (model chosen each month)")
    a.set_ylabel("Daily cost, £ million (weekly average)")
    a.set_title("Past forecasts against what happened, July 2023 to September 2025 (development test)")
    a.legend()
    bars = {"Same weekday and month average (B1)": mae["B1"], "Last 7 published days (B2)": mae["B2"],
            "Cash-flow proxy, 3 days old (B4)": mae["B4"], "Average of B1 and B4 (B6)": tests.loc["B6", "mae_benchmark"],
            "Ridge, wind and demand only (B3)": mae["B3"], "Model chosen each month": mae["nested"],
            "Ridge, all inputs, every month": mae["ridge"], "Boosted trees (HGB), every month": mae["hgb"]}
    values = [v / 1e6 for v in bars.values()]
    b.barh(list(bars), values, color=["#BBBBBB"] * 5 + ["#D55E00", "#0072B2", "#009E73"])
    for i, v in enumerate(values):
        b.text(v + 0.04, i, f"£{v:.2f}m", va="center", fontsize=8)
    b.invert_yaxis()
    b.set_xlim(0, max(values) * 1.12)
    b.set_xlabel("Average miss per day, £ million (mean absolute error; smaller is better)")
    fig.tight_layout()
    save(fig, "forecast_history.png",
         "779 days. Source: results/265 and 266. These are historical development results, not the live prospective test.")


def draw_by_fuel(units):
    t = unit_totals().join(units.set_index("elexonBmUnit").fuelType)
    t["group"] = [FUELS.get(f, OTHER)[0] for f in t.fuelType]
    g = t.groupby("group")[["offer", "bid"]].sum() / 1e9
    g = g.loc[(g.offer + g.bid).sort_values(ascending=False).index]
    series = [("Turn up: paid to the units", g.offer, "#D55E00", ""),
              ("Turn down: paid to the units", g.bid.clip(lower=0), "#0072B2", ""),
              ("Turn down: paid back by the units", (-g.bid).clip(lower=0), "#FFFFFF", "////")]
    fig, ax = plt.subplots(figsize=(7.5, 4.4))
    for k, (label, values, colour, hatch) in enumerate(series):
        ys = [i + (k - 1) * 0.27 for i in range(len(g))]
        ax.barh(ys, values, 0.27, color=colour, hatch=hatch, edgecolor="#0072B2" if hatch else colour, label=label)
        for y, v in zip(ys, values):
            if v >= 0.005:
                ax.text(v + 0.03, y, f"£{v:.2f}bn", va="center", fontsize=7)
    ax.set_yticks(range(len(g)), g.index)
    ax.invert_yaxis()
    ax.set_xlim(0, g.offer.max() * 1.15)
    ax.set_xlabel("£ billion")
    ax.legend(loc="lower right", fontsize=8)
    ax.set_title("Gas is mostly paid to turn up, wind is paid to turn down\nBM cashflows, July 2023 to September 2025")
    save(fig, "payments_by_fuel.png", "Source: Elexon indicative BM cashflows. Turn-down values are net within each fuel group.")
    print(g.round(3).to_string())


def draw_costs():
    d = pd.read_csv(RAW / "bsuos_daily_costs" / "bsuos_daily_costs_2018-2027.csv", parse_dates=["SETT_DATE"])
    d = d[d.SETT_DATE < "2026-04-01"]
    g = d.groupby(d.SETT_DATE.dt.year - (d.SETT_DATE.dt.month < 4)).sum(numeric_only=True) / 1e9
    parts = {"Constraints": g.Constraints, "Reserve": g["Positive Reserve"] + g["Negative Reserve"],
             "Frequency control": g["Frequency Control"], "Energy imbalance and other": g["Energy Imbalance"] + g.Other}
    fig, ax = plt.subplots(figsize=(7.5, 4.4))
    labels = [f"{y}/{str(y + 1)[2:]}" for y in g.index]
    base = 0 * g.Constraints
    for (name, v), colour in zip(parts.items(), ["#D55E00", "#0072B2", "#009E73", "#999999"]):
        # Small negative yearly sums are not drawn; the total label keeps them.
        v = v.clip(lower=0)
        ax.bar(labels, v, bottom=base, color=colour, label=name)
        base = base + v
    for i, total in enumerate(g.total_bsuos_cost):
        ax.text(i, base.iloc[i] + 0.04, f"£{total:.2f}bn", ha="center", fontsize=8)
    ax.set_ylabel("£ billion (cash prices, not adjusted for inflation)")
    ax.legend(fontsize=8)
    ax.set_title("Constraints are the largest part of the daily balancing cost\nFinancial years, April to March")
    save(fig, "neso_cost_by_year.png",
         "Source: NESO daily balancing cost feed, six categories. NESO's annual report totals are higher because they include\n"
         "further services (2024/25: about £2.7bn in the report, £2.08bn here).")


def draw_mix():
    # From 2025 the source reports almost no hydro, so later years are left out.
    g = full_mix().loc["2019":"2024"]
    fig, ax = plt.subplots(figsize=(9, 5))
    base = 0 * g.wind
    for col, name, colour in MIX:
        ax.bar(g.index, g[col], bottom=base, color=colour, label=name)
        for i, (v, at) in enumerate(zip(g[col], base)):
            if v >= 2.5:
                ax.text(i, at + v / 2, f"{v:.0f}%", ha="center", va="center", fontsize=7)
        base = base + g[col]
    ax.set_ylabel("Average half-hourly share, %")
    ax.set_ylim(0, 100)
    ax.legend(loc="center left", bbox_to_anchor=(1, 0.5), reverse=True)
    ax.set_title("GB electricity by source: all fuels")
    save(fig, "generation_mix_by_year.png",
         "Source: NESO Carbon Intensity API. Simple average of half-hourly shares, not energy weighted. Shares under 2.5% have no label. 2025 is left out: the source reports almost no hydro, which is a data fault.")
    print(g.round(1).to_string())


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    u = load_units()
    st = station_table(u)
    assert st.unit.is_unique or st.drop_duplicates(["unit", "name"]).shape == st.shape
    draw_map(u, st)
    draw_top10(u, st)
    draw_by_fuel(u)
    draw_costs()
    draw_mix()
    draw_fuels(u)
    draw_forecast()
