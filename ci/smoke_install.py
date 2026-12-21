"""Exercise the installed package with a local feed."""

import sys
from importlib.metadata import version

import peartree

assert peartree.__version__ == version('peartree')
assert not {'osmnx', 'graph_tool', 'matplotlib'}.intersection(sys.modules)
feed = peartree.get_representative_feed(sys.argv[1])
graph = peartree.load_feed_as_graph(feed, 7 * 3600, 10 * 3600, name='caltrain')
assert graph.is_directed() and graph.number_of_edges() > 0
