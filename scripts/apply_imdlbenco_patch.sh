#!/usr/bin/env bash
set -euo pipefail

readonly EXPECTED_COMMIT="7c4993e7cf13fdc3aa229e3e0867d4622b2e4ad7"
readonly IMDLBENCO_ROOT="${1:?usage: $0 /path/to/IMDLBenCo}"
readonly PATCH_PATH="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/patches/imdlbenco_compact_resume.patch"

actual_commit=$(git -C "$IMDLBENCO_ROOT" rev-parse HEAD)
if [[ "$actual_commit" != "$EXPECTED_COMMIT" ]]; then
    echo "IMDLBenCo commit mismatch: expected=$EXPECTED_COMMIT actual=$actual_commit" >&2
    exit 1
fi

if git -C "$IMDLBENCO_ROOT" apply --reverse --check "$PATCH_PATH" >/dev/null 2>&1; then
    echo "IMDLBenCo compact-resume patch already applied"
    exit 0
fi

git -C "$IMDLBENCO_ROOT" apply --check "$PATCH_PATH"
git -C "$IMDLBENCO_ROOT" apply "$PATCH_PATH"
echo "Applied IMDLBenCo compact-resume patch to commit $actual_commit"
