"""Render comparable graph and route views from the offline Caltrain fixture."""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use('Agg')

import matplotlib.pyplot as plt
import networkx as nx

import peartree as pt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    feed_path = Path(__file__).parents[1] / 'tests/fixtures/caltrain-2017-07-24.zip'
    feed = pt.get_representative_feed(feed_path)
    graph = pt.load_feed_as_graph(feed, 25200, 36000, name='caltrain', include_route_geometry=True)
    street = nx.DiGraph(crs='EPSG:4326')
    coords = {
        'west': (-122.405, 37.769), 'center': (-122.392, 37.769),
        'east': (-122.382, 37.769), 'south': (-122.392, 37.748),
    }
    for name, (x, y) in coords.items():
        street.add_node(name, x=x, y=y)
    street.add_edges_from([('west', 'center'), ('center', 'east'), ('center', 'south')])
    # The supplied street directions are retained by the input graph.
    assert not nx.has_path(street, 'east', 'west')
    fig, axes = plt.subplots(1, 2, figsize=(9, 5), layout='constrained')
    pt.generate_plot(graph, ax=axes[0], style='graph', walk_graph=street)
    pt.generate_plot(graph, ax=axes[1], style='route', walk_graph=street, show_nodes=False)
    limits = (-122.48, -121.51), (36.95, 37.84)
    cities = [
        (-122.394, 37.777, 'San Francisco', 'left'),
        (-121.902, 37.329, 'San José', 'left'),
        (-121.568, 37.004, 'Gilroy', 'right'),
    ]
    for ax, title in zip(axes, ('Straight graph edges', 'GTFS route alignments')):
        ax.set_xlim(limits[0])
        ax.set_ylim(limits[1])
        ax.set_title(title, fontsize=13, color='#1d303b')
        for longitude, latitude, label, alignment in cities:
            offset = 6 if alignment == 'left' else -6
            ax.annotate(label, (longitude, latitude), xytext=(offset, 4),
                        textcoords='offset points', ha=alignment, fontsize=8,
                        color='#344752')
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output, dpi=150)


if __name__ == '__main__':
    main()
