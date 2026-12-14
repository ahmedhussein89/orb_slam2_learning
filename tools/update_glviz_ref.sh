#!/usr/bin/env bash
# Sync GLVIZ_REF in ports/glviz/portfile.cmake with the thirdparty/glviz submodule HEAD (touches nothing else).
set -euo pipefail
root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
sha="$(git -C "$root/thirdparty/glviz" rev-parse HEAD)"
sed -i -E "s/^set\(GLVIZ_REF [0-9a-f]+\)/set(GLVIZ_REF ${sha})/" "$root/ports/glviz/portfile.cmake"
grep -q "^set(GLVIZ_REF ${sha})" "$root/ports/glviz/portfile.cmake" || { echo "GLVIZ_REF not updated" >&2; exit 1; }
echo "GLVIZ_REF = ${sha}"
