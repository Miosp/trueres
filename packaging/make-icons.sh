#!/usr/bin/env bash
# Regenerates trures.png, trures.ico and trures.icns from trures.svg.
# Needs rsvg-convert, ImageMagick and python3. The outputs are committed.
set -euo pipefail

here="$(cd "$(dirname "$0")" && pwd)"
work="$(mktemp -d)"
trap 'rm -rf "$work"' EXIT

for size in 16 32 48 64 128 256 512 1024; do
    rsvg-convert -w "$size" -h "$size" "$here/trures.svg" -o "$work/$size.png"
done

cp "$work/1024.png" "$here/trures.png"
magick "$work/16.png" "$work/32.png" "$work/48.png" "$work/64.png" "$work/128.png" "$work/256.png" "$here/trures.ico"

# ICNS is a header followed by typed PNG chunks: ic07=128, ic08=256, ic09=512, ic10=1024.
python3 - "$work" "$here/trures.icns" <<'PY'
import struct, sys
work, out = sys.argv[1:]
chunks = b""
for tag, size in ((b"ic07", 128), (b"ic08", 256), (b"ic09", 512), (b"ic10", 1024)):
    data = open(f"{work}/{size}.png", "rb").read()
    chunks += tag + struct.pack(">I", len(data) + 8) + data
open(out, "wb").write(b"icns" + struct.pack(">I", len(chunks) + 8) + chunks)
PY
