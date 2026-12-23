"""Benchmark-only stop-time readers for a selected Peartree service day."""

import numpy as np
import pandas as pd

from peartree.feed import _SourceFeed, detect_encoding

from .benchmark import timed


def _source_path(feed):
    source = feed._read.__self__
    if not isinstance(source, _SourceFeed) or 'stop_times.txt' not in source._pathmap:
        raise ValueError('The stop-time probe requires a Peartree feed with stop_times.txt.')
    return source._pathmap['stop_times.txt']


def _apply_converters(feed, frame, *, times_already_parsed):
    converters = feed._config.nodes['stop_times.txt'].get('converters', {})
    for name, converter in converters.items():
        if name in frame and not frame.empty:
            if times_already_parsed and name in ('arrival_time', 'departure_time'):
                continue
            frame[name] = converter(frame[name])
    return frame.reset_index(drop=True)


def load_stop_times(feed, method, timings):
    """Seed only stop_times in the selected feed, leaving graph assembly unchanged."""
    path = _source_path(feed)
    trip_ids = feed.trips.trip_id
    if method == 'filtered-python':
        with timed(timings, 'probe_csv_read'):
            with open(path, 'rb') as source:
                encoding = detect_encoding(source)
            frame = pd.read_csv(path, dtype=str, encoding=encoding, index_col=False,
                                keep_default_na=False, na_values=[''])
            frame.columns = frame.columns.str.strip()
        with timed(timings, 'probe_normalize_and_convert'):
            normalized_trips = frame.trip_id.str.strip()
            selected = normalized_trips.isin(trip_ids)
            frame = frame.loc[selected].copy()
            frame['trip_id'] = normalized_trips[selected]
            for name in frame.columns.drop('trip_id'):
                frame[name] = frame[name].str.strip()
            frame = _apply_converters(feed, frame, times_already_parsed=False)
    elif method == 'rust-probe':
        try:
            from _peartree_native import read_stop_times
        except ImportError as exc:
            raise ImportError('Build the native wheel with --features gtfs-probe to run this benchmark.') from exc
        with timed(timings, 'probe_csv_read'):
            columns = read_stop_times(path, set(trip_ids))
        with timed(timings, 'probe_normalize_and_convert'):
            converted = {}
            for name, dictionary, data in columns:
                if not data:
                    converted[name] = pd.Series(dtype=str)
                elif dictionary is None:
                    converted[name] = np.frombuffer(data, dtype='<f8')
                else:
                    values = np.asarray(dictionary, dtype=object)
                    values[0] = np.nan
                    converted[name] = pd.Series(values[np.frombuffer(data, dtype='<u4')], dtype=str)
            frame = _apply_converters(feed, pd.DataFrame(converted), times_already_parsed=True)
    else:
        raise ValueError(f'Unknown stop-time reader {method!r}.')
    feed.set('stop_times.txt', frame)
