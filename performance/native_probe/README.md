# Native scan probe

Build with Rust 1.86 and Python 3.13. The probe is an experiment outside the
Peartree distribution.

```sh
python -m pip install 'maturin>=1.8,<2'
maturin build --locked --release --manifest-path performance/native_probe/Cargo.toml --out /tmp/peartree-probe
python -m pip install /tmp/peartree-probe/*.whl
RAYON_NUM_THREADS=4 python -m performance.native_probe.compare tests/fixtures/tiny_gtfs.zip 001 24900
```

The scan operates on one ready-to-board time per stop. The production router
also tracks transfer context, journey legs and a cumulative walking budget.
The benchmark checks equality against a Python reference for the same reduced
problem, reports encoding time, and measures single-thread and Rayon runs
separately.
