# FaceShip renderer smoke test for Android

This APK launches the real Rust renderer through SDLActivity and draws a
synthetic moving rectangle for 30 seconds. It requires no game files and
does not test gameplay, audio, controller mapping, or imported drivers.

1. Get the official SDL 3.4.0 Android development ZIP from the
   [SDL release](https://github.com/libsdl-org/SDL/releases/tag/release-3.4.0).
   The script verifies the release asset before using its Java classes
   and ARM64 shared library. See [SDL's Android integration guidance](https://wiki.libsdl.org/SDL3/README-android).
2. Install JDK 17, Android SDK Platform and Build Tools 35, NDK
   27.3.13750724, and Rust's `aarch64-linux-android` target. Use a Rust
   toolchain that supports the locked workspace.
3. Run `bash android/renderer-smoke/build.sh /path/to/SDL3-devel-3.4.0-android.zip`
   from the checkout root. It produces a locally debug-signed APK under
   `android/renderer-smoke/build/`, including dependency license notices.
4. On a free Android test device, launch **FaceShip Renderer Smoke**.
   Check that the rectangle moves, then go Home and return before the
   30-second test ends. Logcat tag `FaceShipRendererSmoke` reports
   renderer initialization or failure; keep screenshots or video to
   confirm actual presentation. This debug app is not an installable
   game release.

The stock Vulkan probe under `android/probe` is independent. It is
useful to distinguish driver prerequisites or surface errors from SDL
or the Rust renderer. Neither app changes the device's driver.
