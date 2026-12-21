"""Plot straight graph edges or GTFS route patterns with optional backgrounds."""

from dataclasses import dataclass

import networkx as nx
import numpy as np
from pyproj import CRS, Transformer
from shapely.geometry import LineString


@dataclass(frozen=True)
class Raster:
    """A north-up image with extent (west, east, south, north)."""

    data: np.ndarray
    extent: tuple[float, float, float, float]
    crs: object
    attribution: str = ''


def _transformed(coords, transform):
    coords = np.asarray(coords)
    x, y = transform.transform(coords[:, 0], coords[:, 1])
    return np.column_stack((x, y))


def _line_coords(graph, u, v, data, *, straight):
    geometry = data.get('geometry')
    if not straight and geometry is not None and geometry.geom_type == 'LineString':
        return tuple((x, y) for x, y, *_ in geometry.coords)
    a, b = graph.nodes[u], graph.nodes[v]
    return (a['x'], a['y']), (b['x'], b['y'])


def _set_extent(ax, coords, graph_crs):
    positions = np.concatenate(coords)
    xy_min, xy_max = positions.min(axis=0), positions.max(axis=0)
    span = (xy_max - xy_min).max()
    padding = span * 0.05 if span else (0.0005 if graph_crs.is_geographic else 10)
    ax.set_xlim(xy_min[0] - padding, xy_max[0] + padding)
    ax.set_ylim(xy_min[1] - padding, xy_max[1] + padding)
    latitude = (xy_min[1] + xy_max[1]) / 2
    ax.set_aspect(1 / max(0.01, np.cos(np.deg2rad(latitude))) if graph_crs.is_geographic else 'equal')


def _draw_raster(ax, raster, graph_crs, alpha, order):
    west, east, south, north = raster.extent
    if CRS.from_user_input(raster.crs) == graph_crs:
        ax.imshow(raster.data, extent=raster.extent, origin='upper', alpha=alpha, zorder=order)
    else:
        rows, columns = raster.data.shape[:2]
        x, y = np.meshgrid(np.linspace(west, east, columns + 1),
                           np.linspace(north, south, rows + 1))
        project = Transformer.from_crs(raster.crs, graph_crs, always_xy=True)
        x, y = project.transform(x, y)
        ax.pcolormesh(x, y, raster.data, shading='flat', alpha=alpha, zorder=order)
    if raster.attribution:
        ax.text(0.99, 0.01, raster.attribution, transform=ax.transAxes,
                va='bottom', ha='right', fontsize=7, zorder=10,
                bbox={'facecolor': 'white', 'edgecolor': 'none', 'alpha': 0.8})


def generate_plot(
        G: nx.MultiDiGraph, use_agg=False, *,
        style='graph', ax=None, walk_graph=None, raster=None, tile_provider=None,
        color='#24688c', mode_colors=None, route_colors=None, width=1.6, opacity=1.0,
        walk_color='#c2c5c7', walk_width=0.65, transfer_color='#7c8589',
        transfer_width=0.9, background_opacity=0.8, raster_opacity=0.7,
        casing_color='white', casing_width=2.9,
        transit_zorder=4, walk_zorder=2, transfer_zorder=3, raster_zorder=1,
        show_nodes=True, arrows=False, simplify_meters=0):
    """Return Matplotlib (figure, axes) with the selected transit representation.

    A tile_provider receives (west, east, south, north) and the plot CRS and
    must return a Raster. Rendering is offline unless the caller supplies a
    provider using a network. Route geometry is in EPSG:4326 and may be
    simplified only in a projected CRS with meter units.
    """
    try:
        import matplotlib
        if use_agg:
            matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        from matplotlib.collections import LineCollection
    except ImportError as exc:
        raise ImportError("Plotting requires the 'peartree[plot]' extra.") from exc

    if style not in ('graph', 'route'):
        raise ValueError("style must be 'graph' or 'route'.")
    if raster is not None and tile_provider is not None:
        raise ValueError('Supply raster or tile_provider.')
    if not np.isfinite(simplify_meters) or simplify_meters < 0:
        raise ValueError('simplify_meters must be finite and nonnegative.')
    if ax is None:
        fig, ax = plt.subplots(figsize=(10, 8))
    else:
        fig = ax.figure

    crs = CRS.from_user_input(G.graph.get('crs', 'EPSG:4326'))
    graphs = []
    transits = []
    transit_colors = []
    used_nodes = set()
    modes = mode_colors or {}
    routes = route_colors or {}
    street_lines = {}
    transfers = []
    for u, v, data in G.edges(data=True):
        mode = data.get('mode')
        if mode == 'walk':
            line = _line_coords(G, u, v, data, straight=False)
            if data.get('transfer'):
                transfers.append(line)
            else:
                street_lines[min(line, line[::-1])] = line
            continue
        graphs.append(_line_coords(G, u, v, data, straight=True))
        transit_colors.append(modes.get(mode, color))
        used_nodes.update((u, v))

    pattern_data = G.graph.get('route_patterns', ()) if style == 'route' else ()
    if pattern_data:
        project = Transformer.from_crs('EPSG:4326', crs, always_xy=True)
        if simplify_meters and (not crs.is_projected or
                               any(axis.unit_conversion_factor != 1 for axis in crs.axis_info[:2])):
            raise ValueError('Route simplification requires a projected CRS in meters.')
        transit_colors = []
        drawn = set()
        for record in pattern_data:
            coords = _transformed(record['geometry'].coords, project)
            if simplify_meters:
                coords = np.asarray(LineString(coords).simplify(simplify_meters).coords)
            route_color = routes.get(record['route_id'], record['color'] or color)
            signature = (record['feed'], record['route_id'], tuple(map(tuple, coords)))
            if signature not in drawn:
                transits.append(coords)
                transit_colors.append(route_color)
                drawn.add(signature)
    else:
        transits = graphs

    if walk_graph is not None:
        project = Transformer.from_crs(walk_graph.graph.get('crs', 'EPSG:4326'), crs, always_xy=True)
        for u, v, data in walk_graph.edges(data=True):
            line = _line_coords(walk_graph, u, v, data, straight=False)
            coords = tuple(map(tuple, _transformed(line, project)))
            street_lines[min(coords, coords[::-1])] = coords

    if transits:
        _set_extent(ax, transits, crs)
    elif G:
        _set_extent(ax, [[(d['x'], d['y']) for _, d in G.nodes(data=True)]], crs)
    limits = (*ax.get_xlim(), *ax.get_ylim())
    if tile_provider is not None:
        raster = tile_provider(limits, crs)
    if raster is not None:
        _draw_raster(ax, raster, crs, raster_opacity, raster_zorder)

    def add_lines(lines, colors, widths, alpha, order):
        if lines:
            ax.add_collection(LineCollection(lines, colors=colors, linewidths=widths,
                                             alpha=alpha, capstyle='round', joinstyle='round',
                                             zorder=order))

    add_lines(list(street_lines.values()), walk_color, walk_width, background_opacity, walk_zorder)
    # Symmetric transfer arcs have one visual representation.
    transfer_lines = list({min(line, line[::-1]): line for line in transfers}.values())
    add_lines(transfer_lines, transfer_color, transfer_width, opacity, transfer_zorder)
    if pattern_data and casing_width:
        add_lines(transits, casing_color, casing_width, opacity, transit_zorder - 0.1)
    add_lines(transits, transit_colors, width, opacity, transit_zorder)
    if show_nodes and (used_nodes or G):
        nodes = [data for node, data in G.nodes(data=True)
                 if node in used_nodes or ('boarding_cost' in data and not G.degree(node))]
        if nodes:
            ax.scatter([data['x'] for data in nodes], [data['y'] for data in nodes],
                       s=10, color=color, zorder=transit_zorder + 0.1)
    if arrows and style == 'graph':
        for (a, b), edge_color in zip(graphs, transit_colors):
            if a == b:
                continue
            midpoint = tuple((p + q) / 2 for p, q in zip(a, b))
            ax.annotate('', xy=b, xytext=midpoint, arrowprops={
                'arrowstyle': '->', 'color': edge_color, 'lw': width, 'alpha': opacity},
                zorder=transit_zorder + 0.15)
    ax.set_xlim(limits[:2])
    ax.set_ylim(limits[2:])
    ax.set_axis_off()
    return fig, ax
