#!/usr/bin/env bash
# Builds the Linux tarball and AppImage from already built release binaries.
# Usage: packaging/linux.sh <release-bin-dir> <out-dir>
# Set APPIMAGETOOL to an existing appimagetool to skip the pinned download.
set -euo pipefail

readonly APPIMAGETOOL_VERSION="1.9.1"
readonly APPIMAGETOOL_X86_64_SHA256="ed4ce84f0d9caff66f50bcca6ff6f35aae54ce8135408b3fa33abfc3cb384eb0"

here="$(cd "$(dirname "$0")" && pwd)"
root="$(dirname "$here")"
bin_dir="$(realpath "$1")"
mkdir -p "$2"
out_dir="$(realpath "$2")"
version="$("$here/version.sh")"
arch="$(uname -m)"
name="trures-$version-linux-$arch"
work="$(mktemp -d)"
trap 'rm -rf "$work"' EXIT

install_docs() {
    install -m 644 "$root/LICENSE-MIT" "$root/LICENSE-APACHE" "$root/README.md" "$1"
}

# Tarball
stage="$work/$name"
mkdir -p "$stage"
install -m 755 "$bin_dir/trures-gui" "$bin_dir/trures" "$stage"
install -m 644 "$here/trures.desktop" "$here/trures.png" "$stage"
install_docs "$stage"
tar -C "$work" -czf "$out_dir/$name.tar.gz" "$name"

# AppImage. The GPU and windowing libraries are loaded from the host at run time,
# so nothing is bundled besides the two binaries.
appdir="$work/AppDir"
mkdir -p "$appdir/usr/bin" "$appdir/usr/share/doc/trures"
install -m 755 "$bin_dir/trures-gui" "$bin_dir/trures" "$appdir/usr/bin"
install -m 644 "$here/trures.desktop" "$here/trures.png" "$appdir"
install_docs "$appdir/usr/share/doc/trures"
cat > "$appdir/AppRun" <<'APPRUN'
#!/bin/sh
# Starts the GUI; `AppImage cli ARGS` runs the command-line tool instead.
here="$(dirname "$(readlink -f "$0")")"
if [ "${1:-}" = cli ]; then
    shift
    exec "$here/usr/bin/trures" "$@"
fi
exec "$here/usr/bin/trures-gui" "$@"
APPRUN
chmod 755 "$appdir/AppRun"

tool="${APPIMAGETOOL:-}"
if [ -z "$tool" ]; then
    [ "$arch" = x86_64 ] || { echo "no pinned appimagetool for $arch; set APPIMAGETOOL" >&2; exit 1; }
    tool="$work/appimagetool"
    curl -fsSL -o "$tool" \
        "https://github.com/AppImage/appimagetool/releases/download/$APPIMAGETOOL_VERSION/appimagetool-x86_64.AppImage"
    echo "$APPIMAGETOOL_X86_64_SHA256  $tool" | sha256sum --check --quiet
    chmod 755 "$tool"
fi
# Extract-and-run avoids needing FUSE on CI runners and containers.
APPIMAGE_EXTRACT_AND_RUN=1 ARCH="$arch" "$tool" "$appdir" "$out_dir/trures-$version-$arch.AppImage"
