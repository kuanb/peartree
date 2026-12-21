#!/usr/bin/env bash
set -euo pipefail

repository="$PWD"
temp_dir="$(mktemp -d)"
trap 'rm -rf "$temp_dir"' EXIT

for artifact in "$repository"/dist/*.whl "$repository"/dist/*.tar.gz; do
    python -m venv "$temp_dir/$(basename "$artifact")"
    executable="$temp_dir/$(basename "$artifact")/bin/python"
    (cd "$temp_dir" && "$executable" -m pip install "$artifact")
    (cd "$temp_dir" && "$executable" -I "$repository/ci/smoke_install.py" \
        "$repository/tests/fixtures/caltrain-2017-07-24.zip")
done
