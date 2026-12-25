# Peartree releases

Use a new major version when changing representative graph semantics or
public call signatures. Keep feature additions with backward-compatible
behavior in minor releases and compatible fixes in patch releases.

## Prepare the release PR

- Set the version in `peartree/__version__.py` and add its notes to `HISTORY.rst`.
- If releasing a new Rust companion, update `native/pyproject.toml`,
  `native/Cargo.toml`, and `native/Cargo.lock` together. Confirm the Python
  package’s `native` extra accepts the new companion version.
- Merge to protected `master` with all required checks green. The release
  workflow builds the exact commit selected by the dispatch.

## Rehearse and publish

Open **Release Peartree** in GitHub Actions or use the CLI. Pass the tag that
matches the version on `master`. Dry run is the default.

```sh
gh workflow run release.yml --repo kuanb/peartree --ref master -f tag=vX.Y.Z
```

The dry run builds the Python wheel and source archive, checks their metadata,
tests clean base and native installs, and rehearses the upload without
credentials. Download `verified-release` from the run to inspect the artifacts
and their checksums. This mode leaves Git tags, GitHub Releases, and PyPI
unchanged. An existing version can be used for a rehearsal.

When ready to publish, explicitly turn dry run off.

```sh
gh workflow run release.yml --repo kuanb/peartree --ref master \
  -f tag=vX.Y.Z -f dry_run=false
```

For a new companion version, add `-f native=true` to the rehearsal and the
production dispatch. This builds and imports the three supported wheels.
Routine releases use the companion version already published to PyPI.

The workflow creates a draft GitHub release, verifies the uploaded file hashes,
then publishes the release and dispatches **Publish GitHub release to PyPI**.
When building a companion, it publishes and verifies those wheels before
uploading the Python package. It compares PyPI hashes and tests fresh installs
afterward. The trusted `pypi` and `pypi-native` environments remain restricted
to `master`.

## Recover a partial release

Rerun failed jobs on the original run to reuse its verified artifacts.
GitHub assets and PyPI files with identical hashes are accepted on retry.
A version, tag, or hash mismatch stops the run.

If the verified GitHub release is already public, the upload workflow can
also be run on its own. Upload a changed companion first when applicable.

```sh
gh workflow run publish-pypi.yml --repo kuanb/peartree --ref master \
  -f tag=vX.Y.Z -f package=peartree
```

Keep published tags and artifacts immutable. If a bad version is live, yank
it on PyPI as needed and cut a new patch release.
