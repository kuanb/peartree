#!/usr/bin/env bash
set -euo pipefail

if [[ "${DRY_RUN:-true}" != false || "${GITHUB_REF:-}" != refs/heads/master ||
      "${GITHUB_REPOSITORY:-}" != kuanb/peartree ]]; then
    echo 'A public release requires production mode on kuanb/peartree master.' >&2
    exit 1
fi

directory="$(cd "$1" && pwd)"
repo="$GITHUB_REPOSITORY"
tag="$RELEASE_TAG"
commit="$GITHUB_SHA"
temp_dir="$(mktemp -d)"
trap 'rm -rf "$temp_dir"' EXIT

[[ "$tag" =~ ^v[0-9]+\.[0-9]+\.[0-9]+$ ]]
(cd "$directory" && sha256sum --check --strict SHA256SUMS)

# An already-published tag must resolve to this run's exact commit.
refs="$(gh api "repos/$repo/git/matching-refs/tags/$tag")"
if jq -e --arg ref "refs/tags/$tag" 'any(.[]; .ref == $ref)' <<< "$refs" >/dev/null; then
    tagged_commit="$(gh api "repos/$repo/commits/$tag" --jq .sha)"
    if [[ "$tagged_commit" != "$commit" ]]; then
        echo "$tag points to $tagged_commit instead of $commit." >&2
        exit 1
    fi
fi

if ! gh release view "$tag" --repo "$repo" --json isDraft >/dev/null 2>&1; then
    gh release create "$tag" --repo "$repo" --draft --target "$commit" \
        --title "Peartree ${tag#v}" --generate-notes
fi

release="$(gh release view "$tag" --repo "$repo" --json isDraft,isPrerelease,targetCommitish,assets)"
jq -e '.isPrerelease == false' <<< "$release" >/dev/null
is_draft="$(jq -r .isDraft <<< "$release")"
if [[ "$is_draft" == true ]]; then
    jq -e --arg commit "$commit" '.targetCommitish == $commit' <<< "$release" >/dev/null
else
    test "$(gh api "repos/$repo/commits/$tag" --jq .sha)" = "$commit"
fi

mkdir "$temp_dir/existing"
if jq -e '.assets | length > 0' <<< "$release" >/dev/null; then
    gh release download "$tag" --repo "$repo" --dir "$temp_dir/existing"
fi

shopt -s nullglob
for file in "$temp_dir/existing/"*; do
    cmp "$file" "$directory/${file##*/}"
done

missing=()
for file in "$directory/"*; do
    if [[ ! -f "$temp_dir/existing/${file##*/}" ]]; then
        missing+=("$file")
    fi
done

if (("${#missing[@]}" > 0)); then
    test "$is_draft" = true
    gh release upload "$tag" --repo "$repo" "${missing[@]}"
fi

gh release download "$tag" --repo "$repo" --dir "$temp_dir/verified"
diff -qr "$directory" "$temp_dir/verified"
(cd "$temp_dir/verified" && sha256sum --check --strict SHA256SUMS)

if [[ "$is_draft" == true ]]; then
    gh release edit "$tag" --repo "$repo" --draft=false
fi
test "$(gh api "repos/$repo/commits/$tag" --jq .sha)" = "$commit"
