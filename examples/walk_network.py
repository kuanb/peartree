"""Use an offline one-way walk network for the AC Transit example."""

import networkx as nx

from examples.raptor_ac_transit import FEED, ORIGIN, DESTINATION, TRANSFER_FROM, TRANSFER_TO
from peartree.routing import build_timetable, footpaths_from_street_graph, route


def main():
    streets = nx.MultiDiGraph()
    streets.add_edge('west', 'crosswalk', length=125.0)
    streets.add_edge('crosswalk', 'east', length=250.0)
    footpaths = footpaths_from_street_graph(
        streets, {TRANSFER_FROM: 'west', TRANSFER_TO: 'east'}, max_walk_seconds=300)
    assert footpaths == ((TRANSFER_FROM, TRANSFER_TO, 300.0),)
    timetable = build_timetable(FEED, footpaths=footpaths)
    journey, = route(timetable, ORIGIN, DESTINATION, 30600, max_transfers=1, max_walk_seconds=300)
    print(f'One-way walk {journey.walking_seconds:g} seconds, total {journey.elapsed:g} seconds')


if __name__ == '__main__':
    main()
