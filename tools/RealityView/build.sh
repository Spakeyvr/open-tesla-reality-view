#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
repo="$(cd ../.. && pwd -P)"
work="$(cd "${REALITY_WORK:-$repo/../../work}" && pwd -P)"
weights="${OTRV_WEIGHTS:-$work/models/yolo26x-seg.pt}"
fast_weights="${OTRV_FAST_WEIGHTS:-}"
if [[ -n "$fast_weights" && ( "$fast_weights" != /* || ! -f "$fast_weights" || ! -r "$fast_weights" ) ]]; then
    echo "Use an absolute path to a readable local file for OTRV_FAST_WEIGHTS" >&2
    exit 1
fi
brush="${BRUSH:-$work/brush/brush-app-aarch64-apple-darwin/brush_app}"
hf="${HF_HOME:-$work/hf}"
browsers="${PLAYWRIGHT_BROWSERS_PATH:-$work/browsers}"
for path in "$weights" "$brush" "$hf" "$browsers"; do
    [[ "$path" = /* ]] || { echo "Use an absolute path for $path" >&2; exit 1; }
done
[[ -x "$repo/.venv/bin/python" && -r "$weights" && -d "$browsers" && -d "$hf/hub" ]] || {
    echo "Missing Python, weights, browser directory or offline Hugging Face cache" >&2
    exit 1
}
if [[ ! -x "$brush" ]]; then
    if [[ -n "${BRUSH:-}" ]]; then echo "Invalid BRUSH executable" >&2; exit 1; fi
    brush="$(cd "$repo" && .venv/bin/python -c 'from tsplat.brush import path; print(path())')"
    [[ -x "$brush" ]] || { echo "Set BRUSH to an installed brush_app" >&2; exit 1; }
fi
app="$repo/../HW4 Reality.app"
if [[ -e "$app" && ! -f "$app/Contents/MacOS/HW4Reality" ]]; then
    echo "Another app exists at $app" >&2
    exit 1
fi
mkdir -p "$work/importtest"
stage="$(mktemp -d "$work/importtest/build.XXXXXX")/HW4 Reality.app/Contents"
mkdir -p "$stage/MacOS"
export CLANG_MODULE_CACHE_PATH="$work/importtest/ModuleCache"
swiftc -swift-version 6 -target "$(uname -m)-apple-macosx13" -O main.swift -o "$stage/MacOS/HW4Reality"
cat > "$stage/Info.plist" <<'PLIST'
<?xml version="1.0" encoding="UTF-8"?>
<plist version="1.0"><dict>
<key>CFBundleName</key><string>HW4 Reality</string>
<key>CFBundleExecutable</key><string>HW4Reality</string>
<key>CFBundleIdentifier</key><string>local.otrview.HW4Reality</string>
<key>CFBundlePackageType</key><string>APPL</string>
<key>CFBundleVersion</key><string>1</string>
<key>CFBundleShortVersionString</key><string>1.0</string>
<key>LSMinimumSystemVersion</key><string>13.0</string>
<key>CFBundleDocumentTypes</key><array><dict>
<key>CFBundleTypeName</key><string>TeslaCam recording</string>
<key>CFBundleTypeRole</key><string>Viewer</string>
<key>LSHandlerRank</key><string>Alternate</string>
<key>LSItemContentTypes</key><array>
<string>public.folder</string><string>public.mpeg-4</string><string>public.zip-archive</string>
</array></dict></array>
</dict></plist>
PLIST
plutil -insert RealityRepo -string "$repo" "$stage/Info.plist"
plutil -insert RealityWork -string "$work" "$stage/Info.plist"
plutil -insert RealityWeights -string "$weights" "$stage/Info.plist"
if [[ -n "$fast_weights" ]]; then
    plutil -insert RealityFastWeights -string "$fast_weights" "$stage/Info.plist"
fi
plutil -insert RealityBrush -string "$brush" "$stage/Info.plist"
plutil -insert RealityHF -string "$hf" "$stage/Info.plist"
plutil -insert RealityBrowsers -string "$browsers" "$stage/Info.plist"
plutil -lint "$stage/Info.plist"
codesign --force --sign - "$(dirname "$stage")"
ditto "$(dirname "$stage")" "$app"
codesign --verify --strict "$app"
echo "$app"
