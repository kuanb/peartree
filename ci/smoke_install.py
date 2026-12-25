"""Exercise the installed package with a local feed."""

import sys
from importlib.metadata import version

import peartree
from peartree.routing import build_timetable, route

assert peartree.__version__ == version('peartree')
assert not {'osmnx', 'graph_tool', 'matplotlib'}.intersection(sys.modules)
feed = peartree.get_representative_feed(sys.argv[1])
graph = peartree.load_feed_as_graph(feed, 7 * 3600, 7 * 3600 + 600, name='tiny')
assert graph.is_directed() and graph.number_of_edges() == 2
backend = sys.argv[3] if len(sys.argv) > 3 else 'python'
table = build_timetable(sys.argv[2], footpaths=[('51a-alight', '1t-board', 300)], backend=backend)
assert table.backend == backend
journey, = route(table, 'santa-clara-mozart', '10th-avenue-sb', 30600, max_transfers=1)
assert journey.elapsed == 1980 and journey.transfers == 1
