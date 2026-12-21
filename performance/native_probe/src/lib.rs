use numpy::{IntoPyArray, PyArray1, PyReadonlyArray1};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use rayon::prelude::*;

struct Events<'a> {
    stops: &'a [usize],
    arrivals: &'a [f64],
    departures: &'a [f64],
    flags: &'a [u8],
    ready: &'a [f64],
}

impl Events<'_> {
    fn scan_trip(&self, start: usize, end: usize, best: &mut [f64]) {
        let mut boarded = false;
        for event in start..end {
            let stop = self.stops[event];
            if boarded && self.flags[event] & 2 != 0 {
                best[stop] = best[stop].min(self.arrivals[event]);
            }
            if self.flags[event] & 1 != 0 && self.departures[event] >= self.ready[stop] {
                boarded = true;
            }
        }
    }

    fn scan(&self, offsets: &[usize], parallel: bool) -> Vec<f64> {
        let init = || vec![f64::INFINITY; self.ready.len()];
        if parallel {
            offsets
                .par_windows(2)
                .fold(init, |mut best, trip| {
                    self.scan_trip(trip[0], trip[1], &mut best);
                    best
                })
                .reduce(init, |mut left, right| {
                    for (out, value) in left.iter_mut().zip(right) {
                        *out = out.min(value);
                    }
                    left
                })
        } else {
            let mut best = init();
            for trip in offsets.windows(2) {
                self.scan_trip(trip[0], trip[1], &mut best);
            }
            best
        }
    }
}

/// Experimental scan of a single boarding round with one ready time per stop.
#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn scan_round<'py>(
    py: Python<'py>,
    offsets: PyReadonlyArray1<'py, usize>,
    stops: PyReadonlyArray1<'py, usize>,
    arrivals: PyReadonlyArray1<'py, f64>,
    departures: PyReadonlyArray1<'py, f64>,
    flags: PyReadonlyArray1<'py, u8>,
    ready: PyReadonlyArray1<'py, f64>,
    parallel: bool,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let offsets = offsets.as_slice()?;
    let events = Events {
        stops: stops.as_slice()?,
        arrivals: arrivals.as_slice()?,
        departures: departures.as_slice()?,
        flags: flags.as_slice()?,
        ready: ready.as_slice()?,
    };
    let n = events.stops.len();
    if offsets.first() != Some(&0)
        || offsets.last() != Some(&n)
        || offsets.windows(2).any(|w| w[0] > w[1])
        || events.arrivals.len() != n
        || events.departures.len() != n
        || events.flags.len() != n
        || events.stops.iter().any(|&stop| stop >= events.ready.len())
    {
        return Err(PyValueError::new_err("Inconsistent timetable arrays"));
    }
    let result = events.scan(offsets, parallel);
    Ok(result.into_pyarray(py))
}

#[pymodule]
fn _peartree_scan_probe(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_function(wrap_pyfunction!(scan_round, module)?)?;
    Ok(())
}
