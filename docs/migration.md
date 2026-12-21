# Migrating from 0.6.x

- Use Python 3.11 through 3.13. For a checkout, use
  `python -m pip install -e '.[test,plot]'`. Packaging metadata and extras
  live in `pyproject.toml`.
- Use `[plot]` for Matplotlib, `[osm]` to obtain optional OSMnx tools, and
  `[notebooks]` for notebook work. Install graph-tool at the system or conda
  environment level.
- Remove `use_multiprocessing=True`. The argument is accepted during the
  transition and emits a deprecation warning. Grouped processing stays in
  one process.
- Recompute prior graph summaries. Graphs use half-open boarding windows,
  overlapping adjacent ride segments, and direction-aware wait estimates.
  Walk transfers can be traversed both ways. Negative ride durations now
  produce a warning and are excluded.
- Key downstream joins on the original `feed` and `stop_id` fields where
  appropriate. Do not reuse a feed name for a graph already containing its
  stop IDs. Mode-specific alternatives survive graph simplification.
- Legacy CSV ZIP graphs remain readable. Node IDs are read as strings and
  modes as lists. Legacy archives omit CRS, name and original edge keys.
  Their coordinates default to EPSG:4326. Reassign the CRS explicitly if a
  legacy archive is known to contain projected coordinates.
- The new ZIP archives preserve graph, node and edge attributes, parallel
  keys and CRS. Custom attributes must use finite scalar values, mappings,
  lists, tuples, Shapely geometries or pyproj CRS values. NumPy scalar
  values are stored as their Python equivalents.
