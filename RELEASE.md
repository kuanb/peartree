# Peartree release checklist

Use a new major version when changing representative graph semantics or
public call signatures. Keep feature additions with backward-compatible
behavior in minor releases and compatible fixes in patch releases.

## Before tagging

- [ ] Review the Peartree Linear tickets and the draft pull request. Record
  any deferred acceptance criteria.
- [ ] Pass the Python 3.11–3.13 GitHub Actions matrix, including minimum
  dependencies, headless plotting, Linux graph-tool and macOS.
- [ ] Review the migration guide and benchmark comparisons. Run the tiny
  quickstart and the 51A → 1T example outside the source checkout.
- [ ] Confirm GitHub Pages uses GitHub Actions as the publishing source.
  The project inherits the account domain and does not need a project
  CNAME. After deployment, verify the home page, migration deep link,
  navigation, and the gallery image over HTTPS.
- [ ] Set the release version in `peartree/__version__.py` and update
  `HISTORY.rst`. Confirm the installed metadata agrees.
- [ ] From a clean checkout, use an empty artifact directory and run the
  checks below. Repeat the release build after tagging the same commit.

```sh
python -m pip install build twine
python -m build --outdir /tmp/peartree-release
python -m twine check --strict /tmp/peartree-release/*
bash ci/smoke-dist.sh /tmp/peartree-release
shasum -a 256 /tmp/peartree-release/*
```

## Publishing and verification

1. Create a version tag that points to the verified commit on the default
   branch. Use the same version in the changelog and distribution metadata.
2. Attach the wheel, sdist and checksums to a draft GitHub release. Verify
   downloaded artifacts against the checksums before publishing.
3. Dispatch the **Publish GitHub release to PyPI** workflow from the
   protected default branch with the published release tag and package name.
   It verifies the release checksums and uploads through PyPI Trusted
   Publishing. Use `peartree` for the Python wheel and source archive or
   `peartree-native` for the companion wheels. The two PyPI projects trust
   `publish-pypi.yml` in the `pypi` and `pypi-native` GitHub environments,
   respectively.
4. When releasing a new version of the native companion, publish its
   verified wheels to the `peartree-native` PyPI project before releasing
   any Peartree version that depends on them. Publish wheels for the
   supported platforms so selecting `peartree[native]` needs no toolchain.
5. Verify clean installations of `peartree` and `peartree[native]` from
   PyPI. Build a timetable with `backend="auto"` after installing the extra
   and confirm that `timetable.backend == "rust"`. Check the GitHub release
   downloads and the public documentation links. Keep the release report
   and checksums with the GitHub release.

## Recovery

Before publication, replace the draft assets if their checksums fail.
After publication, yank a bad PyPI version if needed and cut a new patch
version. Keep released version tags and published artifacts immutable so
downstream consumers can identify exactly what they installed.
