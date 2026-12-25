#!/bin/bash
# macOS: double-click in Finder (first time: right-click > Open).
cd "$(dirname "$0")/.." || exit 1
HERE="$(pwd)"
finish() {
    if [ "$1" = 0 ]; then   # success: close this Terminal window
        osascript -e 'tell application "Terminal" to close (every window whose name contains "setup.command")' >/dev/null 2>&1 &
        exit 0
    fi
    echo; read -r -p "Press Enter to close this window..." _; exit "$1"
}
# unsigned downloaded binaries are blocked by Gatekeeper until un-quarantined
xattr -dr com.apple.quarantine "$HERE" 2>/dev/null
ARCH="$(uname -m)"; [ "$ARCH" = arm64 ] && ARCH=aarch64
for a in "$ARCH" x86_64; do   # Apple silicon can run the Intel build (Rosetta)
    if [ -x "$HERE/bin/macos-$a/setup" ]; then "$HERE/bin/macos-$a/setup" "$@"; finish $?; fi
done
echo "This download has no macOS build (bin/macos-$ARCH/setup is missing)."
finish 1
