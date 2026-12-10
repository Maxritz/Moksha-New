#!/usr/bin/env bash
# Inspect every GGUF under the given folders and print one line per file.
cd "$(dirname "$0")/../build-cmake" || exit 1
out="$1"; shift
: > "$out"
for d in "$@"; do
  find "$d" -maxdepth 2 -iname '*.gguf' -print0 | while IFS= read -r -d '' f; do
    n=$(basename "$f")
    o=$(timeout 60 ./moksha_cli.exe --model "$f" --inspect 2>&1 | sed -n '2,3p' | tr '\n' ' ')
    printf '%s\t%s\t%s\n' "$d" "$n" "$o" >> "$out"
  done
done
