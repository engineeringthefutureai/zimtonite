#!/usr/bin/env bash
# Embed a book on a Google Colab GPU end to end with one command.
#
#   contrib/colab/embed-book.sh BOOK [zimtonite index options] [-- zt_colab.py run options]
#
# Example:
#   ZIMTONITE_DATA_DIR=/data contrib/colab/embed-book.sh wikipedia_en_all_maxi_2026-08 \
#       --provider default-openai -- --gpu G4 --max-units 120
#
# Steps (each is resumable; just rerun the script):
#   1. zimtonite index BOOK --external-embed   Stage 1-2, export shards, pause
#   2. zt_colab.py run --book BOOK             embed missing shards on Colab
#   3. zimtonite index BOOK --external-embed   ingest vectors, build and activate
#
# Set the data directory with ZIMTONITE_DATA_DIR (not --data-dir) so both tools
# find the same spool. Set ZIMTONITE to use a specific binary.
set -euo pipefail

here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
zt="${ZIMTONITE:-zimtonite}"
py="${PYTHON:-python3}"

if [[ $# -lt 1 || $1 == -* ]]; then
    sed -n '2,17p' "$0" | sed 's/^# \{0,1\}//'
    exit 2
fi
book="$1"
shift
index_args=()
while [[ $# -gt 0 && $1 != "--" ]]; do
    index_args+=("$1")
    shift
done
[[ ${1:-} == "--" ]] && shift

echo "== 1/3 chunk, keyword index and export: $book"
"$zt" index "$book" --external-embed "${index_args[@]}"

rc=0
"$py" "$here/zt_colab.py" status --book "$book" >/dev/null 2>&1 || rc=$?
if [[ $rc -ne 0 && $rc -ne 3 ]]; then
    echo "no pending external export for '$book' (already completed?)"
    exit 0
fi

echo "== 2/3 embed on Colab"
rc=0
"$py" "$here/zt_colab.py" run --book "$book" "$@" || rc=$?
if [[ $rc -ne 0 ]]; then
    echo "Colab run incomplete (exit $rc); rerun this script to continue." >&2
    exit "$rc"
fi

echo "== 3/3 ingest vectors and activate"
"$zt" index "$book" --external-embed "${index_args[@]}"
