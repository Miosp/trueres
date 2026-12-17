# trures

Detects the original resolution of upscaled images and videos. Given a file that
was scaled up from a smaller source, trures estimates the size it had before scaling.

It comes as a desktop app (`trures-gui`) and a command-line tool (`trures`).

## Install

Download the archive for your platform from the
[Releases](../../releases) page and check it against `SHA256SUMS`.

### Windows

Unzip `trures-<version>-windows-x86_64.zip` and run `trures-gui.exe`. `trures.exe` is the
command-line tool. The executables are not signed, so SmartScreen may stop the first launch:
choose More info, then Run anyway.

### Linux

- AppImage: `chmod +x trures-<version>-x86_64.AppImage && ./trures-<version>-x86_64.AppImage`.
  Run `./trures-<version>-x86_64.AppImage cli --help` for the command-line tool.
- Tarball: unpack `trures-<version>-linux-x86_64.tar.gz` and run `trures-gui` or `trures`.

The app needs a Vulkan-capable GPU driver and a Wayland or X11 session.

### macOS

Unzip `trures-<version>-macos-<arch>.zip` and move `True Resolution.app` to Applications.
The app is not signed or notarized, so Gatekeeper blocks the first launch. Either
right-click the app and choose Open, or remove the quarantine flag:

```
xattr -dr com.apple.quarantine "True Resolution.app"
```

## Usage

Desktop app: start `trures-gui`, or pass one file to open on startup, optionally with
`--view analysis|downscale`. Drop a file on the window to replace the open one.

Command line:

```
trures analyze image.png other.jpg        # text report
trures analyze --json image.png           # machine-readable report
trures ffmpeg status                      # which ffmpeg would be used
trures ffmpeg download                    # fetch a verified ffmpeg (asks first)
trures --help
```

## ffmpeg

Images need nothing extra. Video analysis needs ffmpeg 6.1 or newer, which is not
shipped with trures. It is looked up in this order: the path in the `TRURES_FFMPEG`
environment variable, `PATH`, common install locations, then a copy trures downloaded
earlier. If none is found, the app and `trures ffmpeg download` offer to download a
verified static build into your user data directory. Nothing is downloaded without
your consent.

## Building from source

Requires Rust 1.90 or newer.

```
cargo build --release -p trures-gui -p trures-cli
```

The binaries are written to `target/release/`. On Linux the desktop app needs these
development packages (Debian/Ubuntu names): `pkg-config libwayland-dev libxkbcommon-dev
libxkbcommon-x11-dev libxcb1-dev libxcb-xkb-dev libx11-xcb-dev libfontconfig-dev
libfreetype-dev libvulkan-dev`.

Release archives are built by `.github/workflows/release.yml`; the packaging scripts live in
`packaging/` and can be run locally, for example
`packaging/linux.sh target/release dist`.

## Prior work

trures builds on methods published by these projects and papers:

- [resdet](https://github.com/0x09/resdet): source-resolution detection from the odd spectral
  extension that resampling leaves in the DCT spectrum. The main detector follows its method.
- [Descale](https://github.com/Irrational-Encoding-Wizardry/descale): least-squares inversion of
  a known resampling kernel, used to confirm a detected size.
- [getnative](https://github.com/Infiziert90/getnative): finding the native size as the dip in
  reconstruction error over a sweep of candidate sizes.
- A. Zakhor, "Iterative procedures for reduction of blocking effects in transform image coding",
  IEEE Trans. CSVT, 1992; Y. Yang, N. P. Galatsanos, A. K. Katsaggelos, "Projection-based
  spatially adaptive reconstruction of block-transform compressed images", IEEE Trans. Image
  Processing, 1995: projections onto JPEG quantization cells, used by the JPEG consistency test.
- [ffmpeg cropdetect](https://ffmpeg.org/ffmpeg-filters.html#cropdetect): black-bar detection by
  thresholding edge rows and columns.
- [jxl-oxide](https://github.com/tirr-c/jxl-oxide): JPEG XL decoding (vendored with a small
  patch, see `vendor/README.md`).

## License

Licensed under either of MIT or Apache-2.0, at your option. See `LICENSE-MIT` and
`LICENSE-APACHE`.
