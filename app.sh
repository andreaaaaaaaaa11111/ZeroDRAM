#!/bin/bash
# Makes ZeroDRAM.app, for Apple chips and Intel: ./app.sh [OUTPUT DIRECTORY]. Needs a Mac with the command line tools.
#
# ARCHS=arm64 for one kind of Mac. SIGN='Developer ID Application: …' signs with a certificate; without it the app runs at
# once on the Mac where it was made, and elsewhere after "Open Anyway" in the settings.
set -eu
cd "$(dirname "$0")"
out=${1:-dist}
version=$(sed -n 's/^#define ZD_VERSION "\(.*\)"$/\1/p' include/zerodram.h)
[[ $version ]] || exit 1
read -ra archs <<<"${ARCHS:-arm64 x86_64}"
oldest=-mmacosx-version-min=12.0
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
for a in "${archs[@]}"; do
    ARCH=$a NVCC=none ./build.sh "$work/$a" "$oldest" >/dev/null
    c++ -std=c++20 -fobjc-arc -O2 -Wall -Wextra -arch "$a" "$oldest" src/app.mm -framework Cocoa -framework IOKit -framework WebKit -o "$work/$a/app"
done
rm -rf "$out/ZeroDRAM.app"
mkdir -p "$out/ZeroDRAM.app/Contents"/{MacOS,Helpers,Resources} "$work/icon.iconset"
cd "$out/ZeroDRAM.app/Contents"
join() { lipo -create "${archs[@]/%/$1}" -output "$2"; }
here=$PWD
cd "$work"
join /app "$here/MacOS/ZeroDRAM"
join /zerodram "$here/Helpers/zerodram"
join /zerodram-reader "$here/Helpers/zerodram-reader"
"$here/MacOS/ZeroDRAM" --icon "$work/icon.iconset"
iconutil -c icns "$work/icon.iconset" -o "$here/Resources/icon.icns"
cd - >/dev/null
cat >Info.plist <<PLIST
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0"><dict>
<key>CFBundleName</key><string>ZeroDRAM</string>
<key>CFBundleDisplayName</key><string>ZeroDRAM</string>
<key>CFBundleIdentifier</key><string>io.github.andreaaaaaaaaa11111.zerodram</string>
<key>CFBundleExecutable</key><string>ZeroDRAM</string>
<key>CFBundleIconFile</key><string>icon</string>
<key>CFBundlePackageType</key><string>APPL</string>
<key>CFBundleShortVersionString</key><string>$version</string>
<key>CFBundleVersion</key><string>$version</string>
<key>CFBundleDevelopmentRegion</key><string>en</string>
<key>CFBundleLocalizations</key><array><string>en</string><string>it</string></array>
<key>LSMinimumSystemVersion</key><string>12.0</string>
<key>LSApplicationCategoryType</key><string>public.app-category.productivity</string>
<key>NSHighResolutionCapable</key><true/>
<key>NSAppTransportSecurity</key><dict><key>NSAllowsLocalNetworking</key><true/></dict>
</dict></plist>
PLIST
plutil -lint -s Info.plist
for f in Helpers/zerodram Helpers/zerodram-reader ../../ZeroDRAM.app; do codesign --force --options runtime --timestamp=none -s "${SIGN:--}" "$f" 2>/dev/null; done
codesign --verify --deep --strict ../../ZeroDRAM.app
echo "$out/ZeroDRAM.app $version ${archs[*]}"
