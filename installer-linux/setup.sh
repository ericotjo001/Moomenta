#!/bin/sh
# Linux: run "installer-linux/setup.sh" (or "sh installer-linux/setup.sh").
cd "$(dirname "$0")/.." || exit 1
HERE="$(pwd)"
ARCH="$(uname -m)"; [ "$ARCH" = arm64 ] && ARCH=aarch64
if [ -f "$HERE/bin/linux-$ARCH/setup" ]; then
    chmod +x "$HERE/bin/linux-$ARCH/"* 2>/dev/null   # some unzip tools drop the exec bit
    exec "$HERE/bin/linux-$ARCH/setup" "$@"
fi
echo "This download has no Linux build for $ARCH (bin/linux-$ARCH/setup is missing)."
exit 1
