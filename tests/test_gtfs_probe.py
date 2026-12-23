from collections import defaultdict
from pathlib import Path

import pandas as pd
import pytest

from peartree import get_representative_feed, load_feed_as_graph
from performance.gtfs_probe import load_stop_times


def snapshot(graph):
    return dict(graph.nodes(data=True)), dict(((u, v, k), d)
                                             for u, v, k, d in graph.edges(keys=True, data=True))


@pytest.mark.parametrize('method', ['filtered-python', 'rust-probe'])
@pytest.mark.parametrize('service_date,window', [
    ('2025-01-06', (25200, 27000)),
    ('2025-01-08', (86400, 86600)),
])
def test_stop_times_probe_preserves_services_types_and_graph(method, service_date, window):
    if method == 'rust-probe':
        native = pytest.importorskip('_peartree_native')
        if not hasattr(native, 'read_stop_times'):
            pytest.skip('native wheel built without gtfs-probe')
    path = Path(__file__).parent / 'fixtures' / 'tiny_gtfs.zip'
    baseline = get_representative_feed(path, service_date=service_date)
    candidate = get_representative_feed(path, service_date=service_date)
    load_stop_times(candidate, method, defaultdict(float))
    pd.testing.assert_frame_equal(baseline.stop_times, candidate.stop_times)
    options = {'name': 'tiny', 'impute_walk_transfers': True}
    assert snapshot(load_feed_as_graph(baseline, *window, **options)) == snapshot(
        load_feed_as_graph(candidate, *window, **options))


def test_probe_preserves_string_ids_that_look_missing(tmp_path):
    from zipfile import ZipFile

    native = pytest.importorskip('_peartree_native')
    if not hasattr(native, 'read_stop_times'):
        pytest.skip('native wheel built without gtfs-probe')
    original = Path(__file__).parent / 'fixtures' / 'tiny_gtfs.zip'
    path = tmp_path / 'quoted-ids.zip'
    with ZipFile(original) as source, ZipFile(path, 'w') as modified:
        for filename in source.namelist():
            text = source.read(filename).decode()
            if filename in ('stops.txt', 'trips.txt', 'stop_times.txt'):
                text = text.replace('002', '" NA "')
            modified.writestr(filename, text)
    baseline = get_representative_feed(path, service_date='2025-01-06')
    candidate = get_representative_feed(path, service_date='2025-01-06')
    load_stop_times(candidate, 'rust-probe', defaultdict(float))
    assert 'NA' in set(candidate.stop_times.stop_id)
    assert 'NA' in set(candidate.stop_times.trip_id)
    pd.testing.assert_frame_equal(baseline.stop_times, candidate.stop_times)
