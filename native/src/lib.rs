use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

#[cfg(feature = "gtfs-probe")]
mod stop_times;

const PICKUP: u8 = 1;
const DROP_OFF: u8 = 2;
const TIME_TOLERANCE: f64 = 1e-9;

type TripInput = (Vec<f64>, Vec<f64>, Vec<u8>);
type PatternInput = (Vec<usize>, Vec<TripInput>);
// Index of the Python predecessor label, earliest boarding, arrival, and walking.
type Boarding = (usize, f64, f64, f64);
type ReadyStops = Vec<(usize, Vec<Boarding>)>;
type EarlierStops = Vec<(usize, Vec<(f64, f64)>)>;
// Pattern index, trip index, predecessor index, departure, and arrival.
type RideOutput = (usize, usize, usize, f64, f64);
type RoundOutput = Vec<(usize, Vec<RideOutput>)>;

struct Trip {
    arrivals: Vec<f64>,
    departures: Vec<f64>,
    flags: Vec<u8>,
}

struct Pattern {
    stops: Vec<usize>,
    trips: Vec<Trip>,
}

struct Ride {
    output: RideOutput,
    walked: f64,
}

#[pyclass(frozen)]
struct NativeTimetable {
    patterns: Vec<Pattern>,
    stop_patterns: Vec<Vec<usize>>,
}

#[pymethods]
impl NativeTimetable {
    #[new]
    fn new(stop_count: usize, input: Vec<PatternInput>) -> PyResult<Self> {
        let mut patterns = Vec::with_capacity(input.len());
        let mut stop_patterns: Vec<Vec<usize>> = vec![Vec::new(); stop_count];
        for (index, (stops, input_trips)) in input.into_iter().enumerate() {
            for &stop in &stops {
                let matches = stop_patterns
                    .get_mut(stop)
                    .ok_or_else(|| PyValueError::new_err("Invalid timetable stop index"))?;
                if matches.last() != Some(&index) {
                    matches.push(index);
                }
            }
            let mut trips = Vec::with_capacity(input_trips.len());
            for (arrivals, departures, flags) in input_trips {
                let count = stops.len();
                if arrivals.len() != count || departures.len() != count || flags.len() != count {
                    return Err(PyValueError::new_err("Expected one event per trip stop"));
                }
                trips.push(Trip {
                    arrivals,
                    departures,
                    flags,
                });
            }
            patterns.push(Pattern { stops, trips });
        }
        Ok(Self {
            patterns,
            stop_patterns,
        })
    }

    fn scan_round(
        &self,
        py: Python<'_>,
        ready: ReadyStops,
        earlier: EarlierStops,
        target: usize,
        arrival_limit: f64,
    ) -> PyResult<RoundOutput> {
        let count = self.stop_patterns.len();
        if target >= count
            || ready.iter().any(|(stop, _)| *stop >= count)
            || earlier.iter().any(|(stop, _)| *stop >= count)
        {
            return Err(PyValueError::new_err("Invalid round stop index"));
        }
        Ok(py.allow_threads(|| self.scan(ready, earlier, target, arrival_limit)))
    }
}

impl NativeTimetable {
    fn scan(
        &self,
        ready: ReadyStops,
        earlier: EarlierStops,
        target: usize,
        mut arrival_limit: f64,
    ) -> RoundOutput {
        let count = self.stop_patterns.len();
        let mut available = vec![Vec::new(); count];
        let mut marked = vec![false; self.patterns.len()];
        for (stop, boardings) in ready {
            available[stop] = boardings;
            for &pattern in &self.stop_patterns[stop] {
                marked[pattern] = true;
            }
        }
        let mut previous = vec![Vec::new(); count];
        for (stop, labels) in earlier {
            previous[stop] = labels;
        }
        let mut reached: Vec<Vec<Ride>> = (0..count).map(|_| Vec::new()).collect();
        let mut stop_order = Vec::new();
        for (pattern_index, pattern) in self.patterns.iter().enumerate() {
            if !marked[pattern_index] {
                continue;
            }
            let pattern_limit = arrival_limit;
            let Some(first) = pattern.stops.iter().position(|&stop| {
                available[stop]
                    .iter()
                    .any(|&(_, ready, _, _)| ready <= pattern_limit)
            }) else {
                continue;
            };
            for (trip_index, trip) in pattern.trips.iter().enumerate() {
                let mut boarded: Option<(usize, f64, f64)> = None;
                for pos in first..pattern.stops.len() {
                    let stop = pattern.stops[pos];
                    let arrival = trip.arrivals[pos];
                    if arrival > arrival_limit {
                        break;
                    }
                    if let Some((label, departure, walked)) = boarded {
                        if trip.flags[pos] & DROP_OFF != 0
                            && !previous[stop]
                                .iter()
                                .any(|&(time, walk)| time <= arrival && walk <= walked)
                        {
                            let arrival = departure.max(arrival);
                            let rides = &mut reached[stop];
                            if !rides
                                .iter()
                                .any(|ride| ride.output.4 <= arrival && ride.walked <= walked)
                            {
                                if rides.is_empty() {
                                    stop_order.push(stop);
                                }
                                rides.retain(|ride| {
                                    !(arrival <= ride.output.4 && walked <= ride.walked)
                                });
                                rides.push(Ride {
                                    output: (pattern_index, trip_index, label, departure, arrival),
                                    walked,
                                });
                            }
                            if stop == target {
                                arrival_limit = arrival_limit.min(arrival);
                            }
                        }
                    }
                    if trip.flags[pos] & PICKUP != 0 {
                        let time = trip.departures[pos];
                        for &(label, ready, arrival, walked) in &available[stop] {
                            if ready <= pattern_limit
                                && (time >= ready || (time - ready).abs() <= TIME_TOLERANCE)
                                && boarded.is_none_or(|(_, _, walk)| walked < walk)
                            {
                                boarded = Some((label, arrival.max(time), walked));
                            }
                        }
                    }
                }
            }
        }
        stop_order
            .into_iter()
            .map(|stop| {
                let rides = std::mem::take(&mut reached[stop]);
                (stop, rides.into_iter().map(|ride| ride.output).collect())
            })
            .collect()
    }
}

#[pymodule]
fn _peartree_native(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<NativeTimetable>()?;
    #[cfg(feature = "gtfs-probe")]
    module.add_function(wrap_pyfunction!(stop_times::read_stop_times, module)?)?;
    Ok(())
}
