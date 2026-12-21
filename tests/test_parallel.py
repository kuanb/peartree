import numpy as np
import pandas as pd
import pytest

from peartree.parallel import (
    InvalidTravelTimeWarning,
    NonUniqueSequenceSet,
    TripTimesInterpolator,
    generate_all_observed_edge_costs,
    generate_wait_times,
)
from peartree.paths import _calculate_means_default
from peartree.summarizer import generate_summary_edge_costs


@pytest.mark.parametrize(
    "trips_and_stop_times, expected",
    [
        # Unknown direction is counted only once.
        (
            pd.DataFrame({
                "stop_id": ["a", "a"],
                "arrival_time": [1, 2],
            }),
            {0: {"a": np.nan}, 1: {"a": np.nan}, None: {"a": 3}},
        ),
        # has direction id in GTFS, different wait times each way
        (
            pd.DataFrame({
                "stop_id": ["a", "a", "b"],
                "arrival_time": [1, 2, 10],
                "direction_id": [0, 0, 1],
            }),
            {0: {"a": 3, "b": np.nan}, 1: {"a": np.nan, "b": np.nan},
             None: {"a": np.nan, "b": np.nan}},
        )
    ])
def test_generate_wait_times(trips_and_stop_times, expected):
    time_start = 1
    time_end = 10
    # simple placeholder cost function for testing
    stop_coster = lambda a, b, c: sum(c)
    res = generate_wait_times(
        time_start,
        time_end,
        trips_and_stop_times,
        stop_coster)
    print("res", res)
    assert res == expected

def test_adjacent_edges_count_once_with_mixed_direction_and_dwell():
    rows = pd.DataFrame({
        'trip_id': ['1'] * 4 + ['2'] * 2,
        'stop_id': ['A', 'B', 'B', 'A', 'A', 'B'],
        'stop_sequence': [1, 3, 4, 6, 1, 2],
        'arrival_time': [86400, 86470, 86500, 86570, 86600, 86710],
        'departure_time': [86410, 86500, 86510, 86580, 86610, 86710],
        'direction_id': [0, 0, 0, 0, np.nan, np.nan],
    })
    costs = generate_all_observed_edge_costs(rows.sample(frac=1, random_state=1))
    assert costs.edge_cost.sort_values().tolist() == [0, 60, 60, 100]
    summary = generate_summary_edge_costs(costs).set_index(['from_stop_id', 'to_stop_id'])
    assert summary.loc[('A', 'B'), 'edge_cost'] == 80
    assert summary.loc[('B', 'B'), 'edge_cost'] == 0
    no_direction = generate_all_observed_edge_costs(rows.drop(columns='direction_id'))
    assert len(no_direction) == 4


def test_negative_leads_to_warning_and_missing_times_do_not_skip_stops():
    rows = pd.DataFrame({
        'trip_id': ['01'] * 4,
        'stop_id': ['A', 'B', 'C', 'D'],
        'stop_sequence': [1, 2, 3, 4],
        'arrival_time': [600, 540, np.nan, 720],
        'departure_time': [600, 540, np.nan, 720],
    })
    with pytest.warns(InvalidTravelTimeWarning, match='negative'):
        assert generate_all_observed_edge_costs(rows).empty
    rows.loc[3, 'stop_sequence'] = 2
    with pytest.raises(NonUniqueSequenceSet, match='01'):
        generate_all_observed_edge_costs(rows)


def test_interpolation_leaves_missing_end_anchors_missing():
    rows = pd.DataFrame({
        'trip_id': ['01'] * 5,
        'stop_id': list('ABCDE'),
        'stop_sequence': [1, 2, 3, 4, 5],
        'arrival_time': [np.nan, 60, np.nan, 180, np.nan],
        'departure_time': [np.nan, 80, np.nan, 200, np.nan],
    })
    filled = TripTimesInterpolator(rows).generate_infilled_times('01')
    assert filled.iloc[[0, 4]].arrival_time.isna().all()
    assert filled.iloc[2].arrival_time == 130
    assert filled.iloc[2].departure_time == 130


def test_wait_callback_receives_eligible_departures_by_direction():
    rows = pd.DataFrame({
        'stop_id': ['a'] * 7,
        'direction_id': [0, 0, 0, 1, np.nan, np.nan, 0],
        'arrival_time': [1] * 7,
        'departure_time': [0, 2, 10, 5, 3, 8, 6],
        'pickup_type': [0, 0, 0, 0, 0, 0, 1],
    })
    calls = []

    def callback(start, end, departures):
        assert (start, end) == (0, 10)
        calls.append(departures.tolist())
        return departures.sum()

    result = generate_wait_times(0, 10, rows, callback)
    assert calls == [[0, 2], [5], [3, 8]]
    assert result == {0: {'a': 2}, 1: {'a': 5}, None: {'a': 11}}
    assert _calculate_means_default(0, 10, [0, 2]) == pytest.approx(3.4)
    assert np.isnan(_calculate_means_default(0, 10, [0, 0, 10]))
