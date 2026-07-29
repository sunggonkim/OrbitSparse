#!/usr/bin/env bash
set -euo pipefail

if (( $# > 1 )); then
  echo "usage: $0 [scan-root]" >&2
  exit 2
fi

if (( $# == 1 )); then
  repo_root=$(cd "$1" && pwd)
else
  repo_root=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
fi
report=$(mktemp)
scrubbed_report=$(mktemp)
filtered_report=$(mktemp)
trap 'rm -f "${report}" "${scrubbed_report}" "${filtered_report}"' EXIT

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
  # Ownership fencing tokens are monotonic protocol versions, not
  # authentication credentials. Keep the broad credential pattern while
  # removing only assignments to these exact, domain-specific identifiers.
  # Re-scan the remainder of every line so a real credential beside a benign
  # fencing-token assignment cannot be hidden.
  LC_ALL=C sed -E \
    's/(^|[^[:alnum:]_])(writer_fencing_token|next_fencing_token|fencing_token)[[:space:]]*=[^=][^;,]*(;|,|$)/\1/g' \
    "${report}" >"${scrubbed_report}"
  set +e
  rg --no-filename --ignore-case -- "${pattern}" \
    "${scrubbed_report}" >"${filtered_report}"
  filtered_status=$?
  set -e
  if (( filtered_status == 1 )); then
    echo "secret scan passed"
    exit 0
  fi
  if (( filtered_status != 0 )); then
    echo "secret scan filtering failed with rg status ${filtered_status}" >&2
    exit "${filtered_status}"
  fi
  echo "possible credential material detected:" >&2
  cat "${filtered_report}" >&2
  exit 1
fi
if (( status != 1 )); then
  echo "secret scan failed with rg status ${status}" >&2
  exit "${status}"
fi

echo "secret scan passed"
