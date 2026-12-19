#!/usr/bin/env bash
# SPDX-License-Identifier: GPL-3.0-or-later
set -euo pipefail
here=$(CDPATH= cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
root=$(cd "$here/../.." && pwd)
archive=${1:?Pass the official SDL3-devel-3.4.0-android.zip release asset}
case "$archive" in /*) ;; *) archive="$PWD/$archive" ;; esac
printf '%s  %s\n' ed8e9278b4a944fc0ad93ece64cfc6d46693eaa4d47a5f87d891a3c24c783c21 "$archive" | shasum -a 256 -c
ANDROID_HOME="${ANDROID_HOME:-${ANDROID_SDK_ROOT:-}}"
: "${ANDROID_HOME:?Set ANDROID_HOME or ANDROID_SDK_ROOT}"
case "$(uname -s)" in Darwin) host=darwin-x86_64 ;; Linux) host=linux-x86_64 ;; *) exit 2 ;; esac
ndk="${ANDROID_NDK_HOME:-$ANDROID_HOME/ndk/27.3.13750724}/toolchains/llvm/prebuilt/$host/bin"
export CC_aarch64_linux_android="$ndk/aarch64-linux-android26-clang"
export AR_aarch64_linux_android="$ndk/llvm-ar"
export CARGO_TARGET_AARCH64_LINUX_ANDROID_LINKER="$CC_aarch64_linux_android"
export CARGO_PROFILE_DEV_DEBUG=0 CARGO_INCREMENTAL=0
export RUSTC=$(rustup which rustc)
export CARGO_TARGET_DIR="$here/build/cargo"
cd "$here"
tools="$ANDROID_HOME/build-tools/35.0.0"
mkdir -p build/dex build/lib/arm64-v8a build/assets/licenses
unzip -p "$archive" SDL3-3.4.0.aar > build/sdl.aar
unzip -p "$archive" LICENSE.txt > build/assets/licenses/SDL3.txt
cp "$root/LICENSE" build/assets/licenses/FaceShip.txt
unzip -p build/sdl.aar classes.jar > build/sdl.jar
unzip -p build/sdl.aar prefab/modules/SDL3-shared/libs/android.arm64-v8a/libSDL3.so > build/lib/arm64-v8a/libSDL3.so
rustup run stable cargo rustc --manifest-path "$root/Cargo.toml" --locked -p faceship-android-smoke \
    --target aarch64-linux-android -- -Clink-arg=-Wl,-z,max-page-size=16384
cp "$CARGO_TARGET_DIR/aarch64-linux-android/debug/libmain.so" build/lib/arm64-v8a/libmain.so
"$ndk/llvm-strip" --strip-unneeded build/lib/arm64-v8a/libmain.so
"$tools/d8" --lib "$ANDROID_HOME/platforms/android-35/android.jar" --min-api 26 --output build/dex build/sdl.jar
rm -f build/unsigned.apk build/aligned.apk
"$tools/aapt2" link -I "$ANDROID_HOME/platforms/android-35/android.jar" --manifest AndroidManifest.xml -A build/assets -o build/unsigned.apk
(cd build/dex && zip -q ../unsigned.apk classes.dex)
(cd build && zip -q -0 unsigned.apk lib/arm64-v8a/*.so)
"$tools/zipalign" -P 16 -f 4 build/unsigned.apk build/aligned.apk
test -f build/debug.keystore || keytool -genkeypair -noprompt -keystore build/debug.keystore -alias smoke \
    -keyalg RSA -keysize 2048 -validity 3650 -dname 'CN=FaceShip local renderer smoke' -storepass android -keypass android
"$tools/apksigner" sign --ks build/debug.keystore --ks-pass pass:android --out build/faceship-renderer-smoke.apk build/aligned.apk
"$tools/apksigner" verify build/faceship-renderer-smoke.apk
"$tools/zipalign" -c -P 16 4 build/faceship-renderer-smoke.apk

echo "Built $here/build/faceship-renderer-smoke.apk"
