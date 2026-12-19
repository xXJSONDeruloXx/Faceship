#!/usr/bin/env bash
# SPDX-License-Identifier: GPL-3.0-or-later
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
ANDROID_HOME="${ANDROID_HOME:-${ANDROID_SDK_ROOT:-}}"
: "${ANDROID_HOME:?Set ANDROID_HOME or ANDROID_SDK_ROOT to your Android SDK}"
ndk="${ANDROID_NDK_HOME:-$ANDROID_HOME/ndk/27.3.13750724}"
tools="$ANDROID_HOME/build-tools/35.0.0"
platform="$ANDROID_HOME/platforms/android-35/android.jar"
case "$(uname -s)" in
  Darwin) host=darwin-x86_64 ;;
  Linux) host=linux-x86_64 ;;
  *) echo 'Use macOS or Linux with the Android NDK installed' >&2; exit 1 ;;
esac
cc="$ndk/toolchains/llvm/prebuilt/$host/bin/aarch64-linux-android26-clang++"
mkdir -p build/classes build/dex build/lib/arm64-v8a
"$cc" -std=c++17 -Wall -Wextra -Werror -O2 -shared -static-libstdc++ \
    probe.cpp present.cpp -Wl,-z,max-page-size=16384 -lvulkan -landroid -o build/lib/arm64-v8a/libfaceship_probe.so
javac --release 8 -classpath "$platform" -d build/classes src/org/faceship/probe/ProbeActivity.java
"$tools/d8" --lib "$platform" --min-api 26 --output build/dex build/classes/org/faceship/probe/ProbeActivity.class
rm -f build/unsigned.apk build/aligned.apk
"$tools/aapt2" link -I "$platform" --manifest AndroidManifest.xml -o build/unsigned.apk
(cd build/dex && zip -q ../unsigned.apk classes.dex)
(cd build && zip -q -0 unsigned.apk lib/arm64-v8a/libfaceship_probe.so)
"$tools/zipalign" -P 16 -f 4 build/unsigned.apk build/aligned.apk
test -f build/debug.keystore || keytool -genkeypair -noprompt -keystore build/debug.keystore \
    -alias probe -keyalg RSA -keysize 2048 -validity 3650 -dname 'CN=FaceShip local probe' \
    -storepass android -keypass android
"$tools/apksigner" sign --ks build/debug.keystore --ks-pass pass:android \
    --out build/faceship-probe.apk build/aligned.apk
"$tools/apksigner" verify build/faceship-probe.apk
"$tools/zipalign" -c -P 16 4 build/faceship-probe.apk
echo 'Built android/probe/build/faceship-probe.apk'
