# Peartree's optional Rust backend

The optional PyO3 extension accelerates the boarding-round scans used by
`peartree.routing.route`. It compiles its event arrays once when the timetable
is built. The Python API, walking and transfer behavior, and itinerary objects
are shared with the default backend.

Install Peartree and the prebuilt extension together with
`python -m pip install 'peartree[native]'` or
`uv add 'peartree[native]'`. The extra is available from Peartree 1.1.1.
Wheels support CPython 3.11 through 3.13 on Apple Silicon macOS 11+ and
glibc 2.28+ Linux on x86-64 and ARM64.

Build a local wheel with Rust 1.86 or later and Maturin.

```sh
python -m pip install 'maturin>=1.8,<2'
maturin build --locked --release --manifest-path native/Cargo.toml --out native-wheels
python -m pip install native-wheels/*.whl
```

The wheel targets the CPython 3.11 stable ABI. Use a wheel built for your
operating system and architecture. Installing a compatible wheel needs no
Rust toolchain.

```python
from peartree.routing import build_timetable, route

table = build_timetable("gtfs.zip", service_date="2026-12-21", backend="auto")
print(table.backend)
print(route(table, "6164", "2488", 31200, max_transfers=2))
```

The default `backend="python"` uses Python throughout. `"auto"` opts into Rust
when the extension is available and otherwise falls back to Python.
`"rust"` requires the extension and raises an import error when the wheel is
missing or incompatible.

## Experimental graph reader

The `gtfs-probe` build feature exposes a UTF-8 stop-time reader to the benchmark.
It is separate from the normal GTFS loader. The probe reads only the chosen
day's trips, preserves string IDs, and returns encoded columns to Python for
DataFrame and NetworkX construction.

```sh
maturin build --locked --release --features gtfs-probe --manifest-path native/Cargo.toml --out probe-wheels
python -m pip install --force-reinstall probe-wheels/*.whl
python -m performance.benchmark /path/to/actransit.zip --date 2026-12-21 --stop-times-reader rust-probe
```
