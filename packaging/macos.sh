#!/usr/bin/env bash
# Builds the zipped, unsigned macOS app bundle from already built release binaries.
# Usage: packaging/macos.sh <release-bin-dir> <out-dir>
set -euo pipefail

here="$(cd "$(dirname "$0")" && pwd)"
root="$(dirname "$here")"
bin_dir="$(realpath "$1")"
mkdir -p "$2"
out_dir="$(realpath "$2")"
version="$("$here/version.sh")"
case "$(uname -m)" in
    arm64) arch=aarch64 ;;
    *) arch="$(uname -m)" ;;
esac
name="trures-$version-macos-$arch"
work="$(mktemp -d)"
trap 'rm -rf "$work"' EXIT

stage="$work/$name"
app="$stage/True Resolution.app"
mkdir -p "$app/Contents/MacOS" "$app/Contents/Resources"
install -m 755 "$bin_dir/trures-gui" "$app/Contents/MacOS"
install -m 644 "$here/trures.icns" "$app/Contents/Resources"
sed "s/@VERSION@/$version/g" "$here/Info.plist.in" > "$app/Contents/Info.plist"
# Arm64 binaries must carry at least an ad-hoc signature to run; stripping removes the linker's.
codesign --force --sign - "$app"

install -m 755 "$bin_dir/trures" "$stage"
install -m 644 "$root/LICENSE-MIT" "$root/LICENSE-APACHE" "$root/README.md" "$stage"
(cd "$work" && zip -qry "$out_dir/$name.zip" "$name")
