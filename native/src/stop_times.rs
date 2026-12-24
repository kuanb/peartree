//! Experimental reader for selected UTF-8 GTFS stop-time rows.

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyBytes;
use std::collections::{HashMap, HashSet};
use std::path::PathBuf;

enum Values {
    Time(Vec<u8>),
    Encoded {
        codes: Vec<u8>,
        names: Vec<String>,
        lookup: HashMap<String, u32>,
    },
}

impl Values {
    fn new(name: &str) -> Self {
        if name == "arrival_time" || name == "departure_time" {
            Self::Time(Vec::new())
        } else {
            Self::Encoded {
                codes: Vec::new(),
                names: vec![String::new()],
                lookup: HashMap::new(),
            }
        }
    }

    fn append(&mut self, raw: &str) -> Result<(), String> {
        match self {
            Self::Time(data) => data.extend_from_slice(&parse_time(raw)?.to_le_bytes()),
            Self::Encoded {
                codes,
                names,
                lookup,
            } => {
                let value = raw.trim();
                let code = if raw.is_empty() {
                    0
                } else if let Some(&code) = lookup.get(value) {
                    code
                } else {
                    let code = u32::try_from(names.len())
                        .map_err(|_| "Too many distinct GTFS column values".to_owned())?;
                    names.push(value.to_owned());
                    lookup.insert(value.to_owned(), code);
                    code
                };
                codes.extend_from_slice(&code.to_le_bytes());
            }
        }
        Ok(())
    }
}

fn parse_time(value: &str) -> Result<f64, String> {
    let value = value.trim();
    if value.is_empty() {
        return Ok(f64::NAN);
    }
    let invalid = || format!("Invalid GTFS stop time {value:?}");
    let mut parts = value.split(':');
    let hours = parts
        .next()
        .and_then(|s| s.trim().parse::<i64>().ok())
        .ok_or_else(invalid)?;
    let minutes = parts
        .next()
        .and_then(|s| s.trim().parse::<i64>().ok())
        .ok_or_else(invalid)?;
    let seconds = parts
        .next()
        .and_then(|s| s.trim().parse::<i64>().ok())
        .ok_or_else(invalid)?;
    if parts.next().is_some() {
        return Err(invalid());
    }
    let total = i128::from(hours) * 3600 + i128::from(minutes) * 60 + i128::from(seconds);
    Ok(total as f64)
}

type EncodedColumns = Vec<(String, Option<Vec<String>>, Py<PyBytes>)>;

#[pyfunction]
pub fn read_stop_times(
    py: Python<'_>,
    path: PathBuf,
    selected_trips: HashSet<String>,
) -> PyResult<EncodedColumns> {
    let (names, columns) = py
        .allow_threads(|| parse(path, &selected_trips))
        .map_err(PyValueError::new_err)?;
    Ok(names
        .into_iter()
        .zip(columns)
        .map(|(name, values)| match values {
            Values::Time(data) => (name, None, PyBytes::new(py, &data).unbind()),
            Values::Encoded { codes, names, .. } => {
                (name, Some(names), PyBytes::new(py, &codes).unbind())
            }
        })
        .collect())
}

fn parse(path: PathBuf, trips: &HashSet<String>) -> Result<(Vec<String>, Vec<Values>), String> {
    let mut reader = csv::Reader::from_path(path).map_err(|error| error.to_string())?;
    let names: Vec<String> = reader
        .headers()
        .map_err(|error| error.to_string())?
        .iter()
        .map(|name| name.trim().to_owned())
        .collect();
    if names.iter().any(String::is_empty)
        || names.iter().collect::<HashSet<_>>().len() != names.len()
    {
        return Err("GTFS requires nonempty, unique stop_times.txt column names".to_owned());
    }
    for required in [
        "trip_id",
        "stop_id",
        "stop_sequence",
        "arrival_time",
        "departure_time",
    ] {
        if !names.iter().any(|name| name == required) {
            return Err(format!("Missing stop_times.txt column {required}"));
        }
    }
    let trip_col = names.iter().position(|name| name == "trip_id").unwrap();
    let mut columns: Vec<_> = names.iter().map(|name| Values::new(name)).collect();
    let mut row = csv::StringRecord::new();
    while reader
        .read_record(&mut row)
        .map_err(|error| error.to_string())?
    {
        if trips.contains(row[trip_col].trim()) {
            for (value, cell) in columns.iter_mut().zip(row.iter()) {
                value.append(cell)?;
            }
        }
    }
    Ok((names, columns))
}
