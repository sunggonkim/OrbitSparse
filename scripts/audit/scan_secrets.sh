#!/usr/bin/env bash
set -euo pipefail

repo_root=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
report=$(mktemp)
trap 'rm -f "${report}"' EXIT

pattern="-----BEGIN ([A-Z ]+ )?PRIVATE KEY-----|github_pat_[A-Za-z0-9_]{20,}|gh[pousr]_[A-Za-z0-9]{20,}|AKIA[0-9A-Z]{16}|AIza[0-9A-Za-z_-]{30,}|(password|passwd|token|secret|api[_-]?key)[[:space:]]*[:=][[:space:]]*['\"]?[^[:space:]'\"]{8,}"

set +e
rg --line-number --hidden --ignore-case \
  --glob '!build/**' --glob '!build-*/**' --glob '!data/raw/**' \
  --glob '!data/processed/**' --glob '!.git/**' \
  --glob '*.{c,cc,cpp,cu,h,hpp,cmake,json,md,py,sh,txt}' \
  -- "${pattern}" "${repo_root}" >"${report}"
status=$?
set -e

if (( status == 0 )); then
  echo "possible credential material detected:" >&2
  cat "${report}" >&2
  exit 1
fi
if (( status != 1 )); then
  echo "secret scan failed with rg status ${status}" >&2
  exit "${status}"
fi

echo "secret scan passed"
