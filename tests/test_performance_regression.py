from performance.regression import compare


def test_small_changes_and_one_noisy_sample_do_not_fail():
    changes = compare(
        {'graph_build': [0.20, 0.21, 0.20, 0.20, 0.21], 'walking': [0.001] * 5},
        {'graph_build': [0.21, 0.22, 0.52, 0.21, 0.22], 'walking': [0.012] * 5},
    )
    assert changes['graph_build']['status'] == 'pass'
    assert changes['walking']['status'] == 'pass'


def test_sustained_slowdown_is_flagged_and_new_stages_are_reported():
    changes = compare(
        {'graph_build': [0.20, 0.21, 0.20, 0.20, 0.21]},
        {'graph_build': [0.30, 0.31, 0.29, 0.30, 0.28], 'timetable_index': [0.11] * 5},
    )
    assert changes['graph_build']['status'] == 'regression'
    assert changes['timetable_index']['baseline'] is None
    assert changes['timetable_index']['status'] == 'candidate only'


def test_high_variance_base_uses_its_observed_noise_floor():
    result = compare(
        {'stop_times': [0.10, 0.16, 0.20, 0.25, 0.32]},
        {'stop_times': [0.27, 0.28, 0.27, 0.26, 0.28]},
    )
    assert result['stop_times']['status'] == 'pass'
