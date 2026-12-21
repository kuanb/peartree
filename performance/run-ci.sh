#!/usr/bin/env bash
set -euo pipefail

target="${1:?target checkout required}"
output="${2:?output directory required}"
python_bin="${PYTHON_BIN:-3.11}"
candidate="$(cd "$(dirname "$0")/.." && pwd)"
target="$(cd "$target" && pwd)"
envs="$(mktemp -d)"
trap 'rm -rf "$envs"' EXIT

# The pre-1.0 graph code still calls pandas APIs removed in 2.x.
target_pandas=pandas==2.2.3
if [[ ! -f "$target/pyproject.toml" && -f "$target/setup.py" ]]; then
    target_pandas=pandas==1.5.3
fi

uv venv --python "$python_bin" "$envs/target"
uv venv --python "$python_bin" "$envs/candidate"
uv pip install --python "$envs/target/bin/python" -r "$candidate/performance/ci-requirements.txt" "$target_pandas"
uv pip install --python "$envs/candidate/bin/python" -r "$candidate/performance/ci-requirements.txt" pandas==2.2.3

"$envs/candidate/bin/python" "$candidate/performance/regression.py" compare \
    --baseline "$target" --baseline-python "$envs/target/bin/python" \
    --candidate "$candidate" --candidate-python "$envs/candidate/bin/python" \
    --output "$output"
