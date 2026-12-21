import os

import pytest
from peartree.paths import get_representative_feed, load_feed_as_graph
from peartree.plot import generate_plot


def fixture(filename):
    return os.path.join(os.path.dirname(__file__), 'fixtures', filename)


def test_feed_to_graph_plot():
    pytest.importorskip('matplotlib')
    path = fixture('caltrain-2017-07-24.zip')
    feed = get_representative_feed(path)

    start = 7 * 60 * 60
    end = 10 * 60 * 60

    G = load_feed_as_graph(feed, start, end)

    fig, ax = generate_plot(G, use_agg=True)
    assert ax.figure is fig
    fig.canvas.draw()


@pytest.mark.parametrize('epsg', [4326, 3857])
def test_route_and_graph_rendering_share_axes_and_support_backgrounds(epsg):
    import networkx as nx
    import numpy as np
    plt = pytest.importorskip('matplotlib.pyplot')
    from pyproj import Transformer

    from peartree import reproject
    from peartree.plot import Raster

    feed = get_representative_feed(fixture('caltrain-2017-07-24.zip'))
    start, end = 25200, 36000
    plain = load_feed_as_graph(feed, start, end, name='caltrain')
    graph = load_feed_as_graph(feed, start, end, name='caltrain', include_route_geometry=True)
    assert dict(plain.nodes(data=True)) == dict(graph.nodes(data=True))
    assert list(plain.edges(data=True)) == list(graph.edges(data=True))
    assert {(pattern['direction_id']) for pattern in graph.graph['route_patterns']} == {0, 1}
    assert any(not pattern['fallback'] for pattern in graph.graph['route_patterns'])
    street = nx.MultiDiGraph(crs='EPSG:4326')
    street.add_node(1, x=-122.4, y=37.76)
    street.add_node(2, x=-122.39, y=37.70)
    street.add_edges_from([(1, 2), (2, 1)])
    raster = Raster(np.full((4, 4, 3), 0.92), (-122.5, -121.5, 36.9, 37.9),
                    'EPSG:4326', 'Local raster')
    if epsg != 4326:
        graph = reproject(graph, epsg)
    figure, axes = plt.subplots(1, 2)
    assert generate_plot(graph, ax=axes[0], style='graph', walk_graph=street) == (figure, axes[0])
    assert generate_plot(graph, ax=axes[1], style='route', walk_graph=street, raster=raster,
                         simplify_meters=30 if epsg == 3857 else 0) == (figure, axes[1])
    assert len(axes[0].collections[0].get_segments()) == 1
    assert [caption.get_text() for caption in axes[1].texts] == ['Local raster']
    lon, lat = Transformer.from_crs(epsg, 4326, always_xy=True).transform(
        list(graph.nodes(data='x'))[0][1], list(graph.nodes(data='y'))[0][1])
    assert -123 < lon < -121 and 36 < lat < 38
    figure.canvas.draw()
    plt.close(figure)


def test_shape_branch_loop_and_missing_shape_fallback():
    import numpy as np
    from types import SimpleNamespace

    import pandas as pd
    from peartree.geometry import route_patterns

    a, b, c = (-122.27, 37.80), (-122.26, 37.80), (-122.26, 37.81)
    feed = SimpleNamespace(
        stops=pd.DataFrame([(sid, *xy) for sid, xy in zip('ABC', (a, b, c))],
                           columns=['stop_id', 'stop_lon', 'stop_lat']),
        trips=pd.DataFrame(
            [('T1', 'R', 'S1', 0), ('T2', 'R', 'S2', 1), ('T3', 'B', 'S3', 0),
             ('T4', 'B', 'S3', 0)],
            columns=['trip_id', 'route_id', 'shape_id', 'direction_id']),
        routes=pd.DataFrame([('R', '123456'), ('B', None)], columns=['route_id', 'route_color']),
        stop_times=pd.DataFrame(
            [(tid, stop, i, 100 + i, 100 + i)
             for tid, sequence in [('T1', 'ABCA'), ('T2', 'BA'), ('T3', 'ABC'), ('T4', 'ABC')]
             for i, stop in enumerate(sequence)],
            columns=['trip_id', 'stop_id', 'stop_sequence', 'arrival_time', 'departure_time']),
        shapes=pd.DataFrame(
            [(sid, i, *point)
             for sid, coords in [('S1', [a, b, c, a]), ('S2', [b, (-122.265, 37.799), a])]
             for i, point in enumerate(coords)],
            columns=['shape_id', 'shape_pt_sequence', 'shape_pt_lon', 'shape_pt_lat']),
    )
    patterns = route_patterns(feed, 'routes', 0, 1000)
    assert len(patterns) == 3
    assert np.allclose(np.asarray(patterns[0]['geometry'].coords), [a, b, c, a])
    assert patterns[1]['direction_id'] == 1
    assert patterns[1]['color'] == '#123456'
    assert patterns[2]['fallback']
    assert list(patterns[2]['geometry'].coords) == [a, b, c]
