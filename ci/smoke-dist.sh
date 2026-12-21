#!/usr/bin/env bash
set -euo pipefail

repository="$PWD"
artifacts="$(cd "${1:-dist}" && pwd)"
temp_dir="$(mktemp -d)"
trap 'rm -rf "$temp_dir"' EXIT

for artifact in "$artifacts"/*.whl "$artifacts"/*.tar.gz; do
    python -m venv "$temp_dir/$(basename "$artifact")"
    executable="$temp_dir/$(basename "$artifact")/bin/python"
    (cd "$temp_dir" && "$executable" -m pip install "$artifact")
    (cd "$temp_dir" && "$executable" -I "$repository/ci/smoke_install.py" \
        "$repository/tests/fixtures/tiny_gtfs.zip" \
        "$repository/examples/data/ac_transit_walkthrough.zip")
done
