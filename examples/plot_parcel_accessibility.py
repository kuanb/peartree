"""Render the parcel accessibility example's map and coverage chart."""

from math import ceil

import matplotlib

matplotlib.use("Agg")

from matplotlib import pyplot as plt
from matplotlib.colors import BoundaryNorm
from matplotlib.lines import Line2D
from mpl_toolkits.axes_grid1.anchored_artists import AnchoredSizeBar
import numpy as np
import osmnx as ox
from shapely.geometry import box


AC_COLOR = "#08766e"
BART_COLOR = "#4c3f9b"
UNREACHABLE = "#9b9fa5"
UNSNAPPED = "#525964"


def _draw_map(network, points, access, *, limit, subtitle, output):
    streets = ox.graph_to_gdfs(network, nodes=False).to_crs(points.crs)
    west, south, east, north = points.total_bounds
    bounds = (west - 45, south - 45, east + 45, north + 45)
    streets = streets.clip(box(*bounds))
    fig, axes = plt.subplots(1, 2, figsize=(11, 5.6), layout="constrained")
    fig.suptitle(f"Transit access on foot\n{subtitle}", fontsize=15, fontweight="bold")

    for ax, field, title, cmap_name, label in (
        (axes[0], "ac_routes", "AC Transit routes within reach", "viridis", "Routes"),
        (axes[1], "bart_minutes", "Walk to the nearest BART station", "plasma_r", "Minutes"),
    ):
        if not streets.empty:
            streets.plot(ax=ax, color="#d9dde1", linewidth=0.45, zorder=1)
        ax.set_facecolor("#f7f8f9")
        ax.set_title(title, fontsize=12, loc="left")
        ax.set(xlim=(bounds[0], bounds[2]), ylim=(bounds[1], bounds[3]), aspect="equal")
        ax.set(xlabel="", ylabel="")
        ax.set_xticks([])
        ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_color("#e1e5e8")
        unsnapped = points.status.eq("unsnapped")
        reachable = points[field].notna() & ~unsnapped
        other = points[~unsnapped & ~reachable]
        ax.scatter(other.geometry.x, other.geometry.y, s=9, color=UNREACHABLE, linewidths=0, zorder=2)
        ax.scatter(points.geometry.x[unsnapped], points.geometry.y[unsnapped], s=19, marker="x",
                   color=UNSNAPPED, linewidths=0.8, zorder=4)

        style = {"vmin": 0, "vmax": max(limit, 1)}
        if field == "ac_routes":
            highest = max(int(points.ac_routes.max()), 1)
            colors = plt.get_cmap(cmap_name, highest)
            style = {"norm": BoundaryNorm(np.arange(0.5, highest + 1.5), colors.N), "cmap": colors}
        else:
            style["cmap"] = cmap_name
        color = ax.scatter(points.geometry.x[reachable], points.geometry.y[reachable],
                           c=points.loc[reachable, field], s=11, linewidths=0, zorder=3, **style)
        colorbar = fig.colorbar(color, ax=ax, shrink=0.76, pad=0.02, label=label)
        if field == "ac_routes":
            colorbar.set_ticks(np.unique(np.r_[1, np.arange(2, highest + 1, ceil(highest / 7)), highest]))
        ax.add_artist(AnchoredSizeBar(ax.transData, 200, "200 m", "lower left",
                                     frameon=True, color="#343a43", size_vertical=1))

    local_access = access.to_crs(points.crs).clip(box(*bounds))
    axes[1].scatter(local_access.geometry.x, local_access.geometry.y, marker="*", s=140,
                   color=BART_COLOR, edgecolors="white", linewidths=0.8, zorder=5)
    fig.legend(handles=[
        Line2D([], [], marker="o", color=UNREACHABLE, linestyle="none", label="No access within cutoff"),
        Line2D([], [], marker="x", color=UNSNAPPED, linestyle="none", label="Parcel outside snap limit"),
        Line2D([], [], marker="*", color=BART_COLOR, linestyle="none", label="BART access point"),
    ], loc="outside lower center", frameon=False, ncols=3, fontsize=9,
        title="One point per parcel · Street data © OpenStreetMap contributors", title_fontsize=9)
    fig.savefig(output, dpi=165)
    plt.close(fig)


def _draw_coverage(coverage, pairs, *, limit, subtitle, output):
    fig, (left, right) = plt.subplots(1, 2, figsize=(11, 4.9), layout="constrained")
    fig.suptitle(f"How many parcels can walk to transit?\n{subtitle}", fontsize=15, fontweight="bold")
    for agency, color in (("AC Transit", AC_COLOR), ("BART", BART_COLOR)):
        nearest = pairs[pairs.agency.eq(agency)].groupby("parcel_id").walk_seconds.min()
        minutes = np.sort(nearest.to_numpy() / 60)
        percent = np.arange(1, len(minutes) + 1) * 100 / len(coverage)
        left.step(np.r_[0, minutes, limit], np.r_[0, percent, percent[-1:]] if len(percent)
                  else [0, 0], where="post", color=color, linewidth=2.2,
                  label=f"{agency} · {len(nearest):,} parcels")
    left.set(xlim=(0, max(limit, 1)), ylim=(0, 104),
             xlabel="Maximum walk time (minutes)", ylabel="Share of all pilot parcels (%)")
    left.set_title("Access to any service by walk time", loc="left", fontsize=12)
    left.grid(axis="y", color="#e8ebed")
    left.legend(loc="upper left", frameon=False, fontsize=9)

    routes = pairs[pairs.agency.eq("AC Transit")].groupby("service_id").parcel_id.nunique().sort_values()
    bars = right.barh(routes.index, routes, color=AC_COLOR, height=0.68)
    right.bar_label(bars, labels=[f"{value:,}" for value in routes], padding=5, fontsize=8)
    right.set_xlim(0, max(1, routes.max() * 1.18) if not routes.empty else 1)
    right.set_xlabel("Parcels within the walk cutoff")
    right.set_title("AC Transit access by route", loc="left", fontsize=12)
    right.grid(axis="x", color="#e8ebed")
    for ax in (left, right):
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)
    fig.savefig(output, dpi=165)
    plt.close(fig)


def render_accessibility(network, points, access, coverage, pairs, *, parcel_id, report, output_dir):
    """Write two PNGs from the same modeled results used for the CSV files."""
    bart_pairs = pairs[pairs.agency.eq("BART")]
    bart_minutes = bart_pairs.groupby("parcel_id").walk_seconds.min() / 60
    points = points.merge(coverage, left_on=parcel_id, right_on="parcel_id", validate="one_to_one")
    points["bart_minutes"] = points.parcel_id.map(bart_minutes)
    points["ac_routes"] = points.ac_routes.where(points.ac_routes.gt(0))
    bart_access = access[access.agency.eq("BART") & access.service_id.isin(bart_pairs.service_id)]
    limit = report["walk_seconds"] / 60
    service_window = "–".join(f"{seconds // 3600:02d}:{seconds % 3600 // 60:02d}"
                              for seconds in report["window_seconds"])
    subtitle = f'{report["service_date"]} · {service_window} · {len(coverage):,} parcels · {limit:g}-minute cutoff'
    _draw_map(network, points, bart_access, limit=limit, subtitle=subtitle,
              output=output_dir / "parcel_access_map.png")
    _draw_coverage(coverage, pairs, limit=limit, subtitle=subtitle,
                   output=output_dir / "parcel_coverage_chart.png")
