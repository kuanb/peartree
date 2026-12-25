"""Prepare a release manifest and compare exact distribution files with PyPI."""

import argparse
import hashlib
import json
import time
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import Request, urlopen


NATIVE_PLATFORMS = ("macosx_11_0_arm64", "manylinux_2_28_aarch64", "manylinux_2_28_x86_64")


def write_manifest(directory: Path, version: str, native_version: str | None) -> None:
    expected = {f"peartree-{version}-py3-none-any.whl", f"peartree-{version}.tar.gz"}
    if native_version:
        expected.update(
            f"peartree_native-{native_version}-cp311-abi3-{platform}.whl"
            for platform in NATIVE_PLATFORMS
        )

    actual = {path.name for path in directory.iterdir() if path.is_file()}
    if actual != expected:
        raise SystemExit(
            f"Unexpected distribution set. Missing: {sorted(expected - actual)}. "
            f"Extra: {sorted(actual - expected)}."
        )

    with (directory / "SHA256SUMS").open("w") as manifest:
        for name in sorted(expected):
            with (directory / name).open("rb") as artifact:
                digest = hashlib.file_digest(artifact, "sha256").hexdigest()
            manifest.write(f"{digest}  {name}\n")


def pypi_files(project: str, version: str) -> dict[str, str]:
    request = Request(
        f"https://pypi.org/pypi/{project}/{version}/json",
        headers={"Cache-Control": "no-cache"},
    )
    try:
        with urlopen(request, timeout=15) as response:
            entry = json.load(response)
    except HTTPError as exc:
        if exc.code == 404:
            return {}
        raise
    return {file["filename"]: file["digests"]["sha256"] for file in entry["urls"]}


def verify_index(directory: Path, project: str, version: str, allow_partial: bool) -> None:
    prefix = f"{project.replace('-', '_')}-{version}-"
    source = f"{project}-{version}.tar.gz"
    expected = {}
    for line in (directory / "SHA256SUMS").read_text().splitlines():
        digest, name = line.split()
        if name.startswith(prefix) or name == source:
            expected[name] = digest
    if not expected:
        raise SystemExit(f"No release files for {project} {version} in the manifest.")

    attempts = 1 if allow_partial else 12
    for attempt in range(attempts):
        actual = pypi_files(project, version)
        conflicts = sorted(name for name, digest in actual.items() if expected.get(name) != digest)
        if conflicts:
            raise SystemExit(f"PyPI has unexpected or different {project} files: {conflicts}")
        if allow_partial or actual == expected:
            print(f"Verified {len(actual)} of {len(expected)} {project} {version} files on PyPI.")
            return
        if attempt < attempts - 1:
            time.sleep(5)
    raise SystemExit(f"PyPI is missing {project} files: {sorted(expected.keys() - actual.keys())}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    manifest = commands.add_parser("manifest")
    manifest.add_argument("directory", type=Path)
    manifest.add_argument("version")
    manifest.add_argument("--native-version")
    verify = commands.add_parser("verify-index")
    verify.add_argument("directory", type=Path)
    verify.add_argument("project", choices=("peartree", "peartree-native"))
    verify.add_argument("version")
    verify.add_argument("--allow-partial", action="store_true")
    args = parser.parse_args()
    if args.command == "manifest":
        write_manifest(args.directory, args.version, args.native_version)
    else:
        verify_index(args.directory, args.project, args.version, args.allow_partial)


if __name__ == "__main__":
    main()
