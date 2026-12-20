#!/bin/sh
# Ports a single commit from an upstream read-only remote (upstream-engine or upstream-app)
# into tritspeed-android, rewriting engine paths (vulkan_m1/ -> engine/vulkan_m1/, zig/ -> engine/zig/).
#
# Usage:
#   sh scripts/port-upstream.sh engine <commit-sha>
#   sh scripts/port-upstream.sh app <commit-sha>
set -eu

if [ "$#" -ne 2 ]; then
  echo "Usage: $0 <engine|app> <commit-sha>" >&2
  exit 2
fi

KIND="$1"
COMMIT="$2"
ROOT=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)
cd "$ROOT"

PATCH=$(mktemp /tmp/tritspeed-port-XXXXXX.patch)
trap 'rm -f "$PATCH"' EXIT HUP INT TERM

case "$KIND" in
  engine)
    git format-patch -1 --stdout "$COMMIT" \
      | sed -E \
          -e 's|^(--- a/)(vulkan_m1/\|zig/)|\1engine/\2|g' \
          -e 's|^(\+\+\+ b/)(vulkan_m1/\|zig/)|\1engine/\2|g' \
          -e 's|^(diff --git a/)(vulkan_m1/\|zig/)([^ ]+) b/(vulkan_m1/\|zig/)|\1engine/\2\3 b/engine/\4|g' \
          -e 's|^(rename from )(vulkan_m1/\|zig/)|\1engine/\2|g' \
          -e 's|^(rename to )(vulkan_m1/\|zig/)|\1engine/\2|g' \
      > "$PATCH"
    ;;
  app)
    git format-patch -1 --stdout "$COMMIT" > "$PATCH"
    ;;
  *)
    echo "First argument must be 'engine' or 'app'" >&2
    exit 2
    ;;
esac

git am -3 "$PATCH"
echo "Ported $KIND commit $COMMIT — remember to mention the upstream SHA in the commit message if squashing."
