"""Measure parcel access to AC Transit routes and BART stations on a walk graph."""

import argparse
from collections import defaultdict
import hashlib
import json
from math import isfinite
from pathlib import Path, PurePosixPath
import sys
from time import perf_counter
from zipfile import ZipFile

import geopandas as gpd
import networkx as nx
import numpy as np
import pandas as pd
from pyproj import Transformer

from peartree import get_representative_feed
from peartree.analysis import compile_graph


def _boardable(feed, start, end):
    times = feed.stop_times
    mask = times.departure_time.ge(start) & times.departure_time.lt(end)
    mask &= times.stop_sequence.lt(times.groupby("trip_id").stop_sequence.transform("max"))
    if "pickup_type" in times:
        mask &= pd.to_numeric(times.pickup_type).fillna(0).eq(0)
    return times.loc[mask, ["trip_id", "stop_id"]].merge(
        feed.trips[["trip_id", "route_id"]], on="trip_id", validate="many_to_one")


def _all_stops(path):
    # The service-day view only retains stops referenced by stop_times.
    # Entrance and parent-station rows are deliberately read from the full table.
    with ZipFile(path) as archive:
        filename, = [name for name in archive.namelist()
                     if PurePosixPath(name).name == "stops.txt"]
        with archive.open(filename) as stream:
            return pd.read_csv(stream, dtype=str, keep_default_na=False)


def transit_access_points(ac_path, bart_path, service_date, start, end):
    """Find boardable bus stops and active BART station entrances."""
    ac = get_representative_feed(ac_path, service_date=service_date)
    buses = (_boardable(ac, start, end)[["route_id", "stop_id"]].drop_duplicates()
             .merge(ac.stops[["stop_id", "stop_lat", "stop_lon"]], on="stop_id",
                    validate="many_to_one")
             .rename(columns={"route_id": "service_id", "stop_id": "access_id"})
             .assign(agency="AC Transit", kind="stop"))

    bart = get_representative_feed(bart_path, service_date=service_date)
    stops = _all_stops(bart_path)
    platforms = _boardable(bart, start, end).stop_id.unique()
    served = stops[stops.stop_id.isin(platforms)]
    stations = set(served.parent_station.where(served.parent_station.ne(""), served.stop_id))
    entrances = stops[stops.location_type.eq("2") & stops.parent_station.isin(stations)]
    entrances = entrances.assign(service_id=entrances.parent_station, kind="entrance")
    fallback = stops[stops.stop_id.isin(stations - set(entrances.service_id))]
    fallback = fallback.assign(service_id=fallback.stop_id, kind="station_point")
    rail = pd.concat([entrances, fallback], ignore_index=True).rename(
        columns={"stop_id": "access_id"}).assign(agency="BART")
    columns = ["agency", "service_id", "kind", "access_id", "stop_lat", "stop_lon"]
    access = pd.concat([buses[columns], rail[columns]], ignore_index=True)
    return gpd.GeoDataFrame(access, geometry=gpd.points_from_xy(
        pd.to_numeric(access.stop_lon), pd.to_numeric(access.stop_lat)), crs=4326)


def _snap(points, tree, limit):
    ids = [i for i, point in enumerate(points)
           if point is not None and not point.is_empty and isfinite(point.x) and isfinite(point.y)]
    if not ids:
        return {}
    coordinates = [(points.iloc[i].x, points.iloc[i].y) for i in ids]
    distances, neighbors = tree.query(coordinates)
    return {i: (int(node), float(distance))
            for i, node, distance in zip(ids, neighbors, distances) if distance <= limit}


def apply_pedestrian_direction(graph):
    """Honor explicit OSM foot directions on a bidirectional OSMnx walk graph."""
    blocked = []
    for u, v, key, data in graph.edges(keys=True, data=True):
        direction = data.get("oneway:foot")
        if "reversed" in data and (
            (direction in ("yes", "1", "true") and data["reversed"])
            or (direction in ("-1", "reverse") and not data["reversed"])
        ):
            blocked.append((u, v, key))
    graph.remove_edges_from(blocked)


def parcel_representative_points(parcels, parcel_id):
    """Return one projected interior point per unique parcel ID."""
    parcels = parcels[[parcel_id, parcels.geometry.name]].copy()
    parcels[parcel_id] = parcels[parcel_id].astype(str)
    parcels.geometry = parcels.geometry.make_valid()
    parcels = parcels.dissolve(by=parcel_id).reset_index()
    parcels = parcels.to_crs(parcels.estimate_utm_crs())
    return parcels.set_geometry(parcels.representative_point())


def parcel_accessibility(network, parcels, access, *, parcel_id, speed_kmph=4.5,
                         cutoff_seconds=600, max_snap_meters=75, backend="auto"):
    """Return coverage, reachable parcel-service pairs, and snap diagnostics."""
    from scipy.spatial import cKDTree

    if not isfinite(speed_kmph) or speed_kmph <= 0:
        raise ValueError("Walking speed must be finite and positive.")
    if not isfinite(max_snap_meters) or max_snap_meters < 0:
        raise ValueError("Snap distance must be finite and nonnegative.")
    if not network.is_directed() or not network:
        raise ValueError("Supply a nonempty directed pedestrian network.")
    if parcels.empty or parcels[parcel_id].isna().any():
        raise ValueError("Supply parcels with nonempty, stable identifiers.")
    if not isfinite(cutoff_seconds) or cutoff_seconds < 0:
        raise ValueError("Walk cutoff must be finite and nonnegative.")
    parcels = parcel_representative_points(parcels, parcel_id)
    access = access.to_crs(parcels.crs).reset_index(drop=True)
    street_ids = tuple(network)
    x, y = zip(*[(network.nodes[node]["x"], network.nodes[node]["y"]) for node in street_ids])
    project = Transformer.from_crs(network.graph["crs"], parcels.crs, always_xy=True)
    street_x, street_y = project.transform(x, y)
    tree = cKDTree(np.column_stack([street_x, street_y]))
    parcel_snaps = _snap(parcels.geometry, tree, max_snap_meters)
    access_snaps = _snap(access.geometry, tree, max_snap_meters)

    # Reverse the street arcs so each route or station is one bounded
    # multi-source search. In this direction parcels are sinks and access
    # points are sources, so their snap links never create shortcuts.
    meters_per_second = speed_kmph / 3.6
    reverse = nx.MultiDiGraph()
    reverse.add_nodes_from(street_ids)
    reverse.add_weighted_edges_from(
        ((v, u, float(data["length"]) / meters_per_second)
         for u, v, data in network.edges(data=True)), weight="length")
    parcel_tag, access_tag = object(), object()
    parcel_nodes = {(parcel_tag, i): parcels.at[i, parcel_id] for i in parcel_snaps}
    for i, (node, distance) in parcel_snaps.items():
        reverse.add_edge(street_ids[node], (parcel_tag, i), length=distance / meters_per_second)
    services = defaultdict(list)
    for i, (node, distance) in access_snaps.items():
        access_node = (access_tag, i)
        reverse.add_edge(access_node, street_ids[node], length=distance / meters_per_second)
        services[access.at[i, "agency"], str(access.at[i, "service_id"])].append(access_node)

    compiled = compile_graph(reverse, backend=backend)
    reachable = []
    for (agency, service), sources in sorted(services.items()):
        lengths = compiled.nearest_distances(sources, targets=parcel_nodes, cutoff=cutoff_seconds)
        reachable.extend((parcel_nodes[node], agency, service, seconds) for node, seconds in lengths.items())
    pairs = pd.DataFrame(reachable, columns=["parcel_id", "agency", "service_id", "walk_seconds"])
    coverage = pd.DataFrame({"parcel_id": parcels[parcel_id].tolist()})
    coverage["snap_meters"] = [parcel_snaps[i][1] if i in parcel_snaps else np.nan
                               for i in range(len(parcels))]
    for agency, name in (("AC Transit", "ac_routes"), ("BART", "bart_stations")):
        counts = pairs.loc[pairs.agency.eq(agency)].groupby("parcel_id").size()
        coverage[name] = coverage.parcel_id.map(counts).fillna(0).astype(int)
    has_service = coverage.ac_routes.gt(0) | coverage.bart_stations.gt(0)
    coverage["status"] = np.select(
        [coverage.snap_meters.isna(), has_service], ["unsnapped", "covered"], default="unreachable")
    details = {
        "backend": compiled.backend, "walk_nodes": len(network),
        "walk_edges": network.number_of_edges(), "searched_services": len(services),
        "snapped_access_points": len(access_snaps),
        "access_points": len(access),
        "snapped_bart_entrances": sum(access.at[i, "kind"] == "entrance" for i in access_snaps),
        "snapped_bart_station_points": sum(
            access.at[i, "kind"] == "station_point" for i in access_snaps),
    }
    return coverage, pairs, details


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--parcels", type=Path, required=True)
    parser.add_argument("--parcel-id", required=True)
    parser.add_argument("--walk-graph", type=Path, required=True, help="local OSMnx GraphML")
    parser.add_argument("--ac-gtfs", type=Path, required=True)
    parser.add_argument("--bart-gtfs", type=Path, required=True)
    parser.add_argument("--date", required=True)
    parser.add_argument("--start", type=int, default=7 * 3600)
    parser.add_argument("--end", type=int, default=10 * 3600)
    parser.add_argument("--walk-seconds", type=float, default=600)
    parser.add_argument("--speed-kmph", type=float, default=4.5)
    parser.add_argument("--snap-meters", type=float, default=75)
    parser.add_argument("--backend", choices=["auto", "scipy", "networkx"], default="auto")
    parser.add_argument("--plots", action="store_true", help="also write a parcel map and coverage chart")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if not 0 <= args.start < args.end:
        parser.error("The service window must be increasing and nonnegative.")

    import osmnx as ox

    total_start = perf_counter()
    inputs = (args.parcels, args.walk_graph, args.ac_gtfs, args.bart_gtfs)
    parcels = gpd.read_file(args.parcels, columns=[args.parcel_id])
    network = ox.load_graphml(args.walk_graph)
    apply_pedestrian_direction(network)
    access = transit_access_points(args.ac_gtfs, args.bart_gtfs, args.date, args.start, args.end)
    start = perf_counter()
    coverage, pairs, report = parcel_accessibility(
        network, parcels, access, parcel_id=args.parcel_id, speed_kmph=args.speed_kmph,
        cutoff_seconds=args.walk_seconds, max_snap_meters=args.snap_meters, backend=args.backend)
    report.update({
        "service_date": args.date, "window_seconds": [args.start, args.end],
        "walk_seconds": args.walk_seconds, "speed_kmph": args.speed_kmph,
        "snap_meters": args.snap_meters, "parcels": len(coverage),
        "parcel_rows": len(parcels), "coverage": coverage.status.value_counts().to_dict(),
        "ac_parcels": int(coverage.ac_routes.gt(0).sum()),
        "bart_parcels": int(coverage.bart_stations.gt(0).sum()),
        "by_agency_pairs": pairs.agency.value_counts().to_dict(),
        "pairs": len(pairs), "analysis_seconds": perf_counter() - start,
    })
    if sys.platform != "win32":
        import resource

        report["peak_rss_mib"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (
            2 ** 20 if sys.platform == "darwin" else 1024)
    report["inputs_sha256"] = {}
    for path in inputs:
        with path.open("rb") as stream:
            report["inputs_sha256"][path.name] = hashlib.file_digest(stream, "sha256").hexdigest()
    args.output.mkdir(parents=True, exist_ok=True)
    coverage.to_csv(args.output / "parcel_coverage.csv", index=False)
    pairs.to_csv(args.output / "reachable_services.csv", index=False)
    report["total_seconds"] = perf_counter() - total_start
    summary = json.dumps(report, indent=2, sort_keys=True)
    (args.output / "summary.json").write_text(summary + "\n")
    if args.plots:
        from .plot_parcel_accessibility import render_accessibility

        points = parcel_representative_points(parcels, args.parcel_id)
        render_accessibility(network, points, access, coverage, pairs, parcel_id=args.parcel_id,
                             report=report, output_dir=args.output)
    print(summary)


if __name__ == "__main__":
    main()
