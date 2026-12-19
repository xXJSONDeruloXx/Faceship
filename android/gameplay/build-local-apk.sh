#!/usr/bin/env bash
# SPDX-License-Identifier: GPL-3.0-or-later
set -euo pipefail
here=$(CDPATH= cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
root=$(cd "$here/../.." && pwd)
: "${ANDROID_HOME:?`ANDROID_HOME` must name an Android SDK with API 35 installed}"
lib=${1:?Pass your locally built Android libmain.so}
stamp=${2:?Pass the matching local JSON content identity}
content=${3:?Pass the already-extracted local folder for preflight}
archive=${4:?Pass the official SDL3-devel-3.4.0-android.zip}
output=${5:?Pass an absolute local output APK path}
case "$output" in /*.apk) ;; *) echo "Use an absolute output APK path." >&2; exit 2;; esac
test ! -e "$output"
python3 "$here/content_stamp.py" "$content" --check "$stamp"
printf '%s  %s\n' ed8e9278b4a944fc0ad93ece64cfc6d46693eaa4d47a5f87d891a3c24c783c21 "$archive" | shasum -a 256 -c
case "$(uname -s)" in Darwin) host=darwin-x86_64 ;; Linux) host=linux-x86_64 ;; *) exit 2;; esac
ndk="${ANDROID_NDK_HOME:-$ANDROID_HOME/ndk/27.3.13750724}/toolchains/llvm/prebuilt/$host/bin"
"$ndk/llvm-readelf" -h "$lib" | grep -E 'Machine:.*AArch64'
"$ndk/llvm-nm" -D --defined-only "$lib" | grep -E ' [Tt] SDL_main$'
tools="$ANDROID_HOME/build-tools/35.0.0"
sdk="$ANDROID_HOME/platforms/android-35/android.jar"
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
mkdir -p "$work"/{dex,classes,lib/arm64-v8a,assets/licenses}
unzip -p "$archive" SDL3-3.4.0.aar > "$work/sdl.aar"
unzip -p "$archive" LICENSE.txt > "$work/assets/licenses/SDL3.txt"
unzip -p "$work/sdl.aar" classes.jar > "$work/sdl.jar"
unzip -p "$work/sdl.aar" prefab/modules/SDL3-shared/libs/android.arm64-v8a/libSDL3.so > "$work/lib/arm64-v8a/libSDL3.so"
cp "$root/LICENSE" "$work/assets/licenses/FaceShip.txt"
cp "$stamp" "$work/assets/local-content-stamp.json"
cp "$lib" "$work/lib/arm64-v8a/libmain.so"
find "$here/src" -name '*.java' -print0 | xargs -0 javac --release 8 -cp "$sdk:$work/sdl.jar" -d "$work/classes"
jar cf "$work/launcher.jar" -C "$work/classes" .
"$tools/d8" --lib "$sdk" --min-api 26 --output "$work/dex" "$work/sdl.jar" "$work/launcher.jar"
"$tools/aapt2" link -I "$sdk" --manifest "$here/AndroidManifest.xml" -A "$work/assets" -o "$work/unsigned.apk"
(cd "$work/dex" && zip -q ../unsigned.apk classes.dex)
(cd "$work" && zip -q -0 unsigned.apk lib/arm64-v8a/*.so)
"$tools/zipalign" -P 16 -f 4 "$work/unsigned.apk" "$work/aligned.apk"
: "${FACESHIP_KEYSTORE:?`FACESHIP_KEYSTORE` must name your local signing keystore}"
: "${FACESHIP_KEY_ALIAS:?`FACESHIP_KEY_ALIAS` must name a key alias}"
"$tools/apksigner" sign --ks "$FACESHIP_KEYSTORE" --ks-key-alias "$FACESHIP_KEY_ALIAS" \
    --out "$work/local.apk" "$work/aligned.apk"
"$tools/apksigner" verify "$work/local.apk"
"$tools/zipalign" -c -P 16 4 "$work/local.apk"
# Keep outputs private: this may contain game-derived native code.
umask 077
set -o noclobber
cat "$work/local.apk" > "$output"
