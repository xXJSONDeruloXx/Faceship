# FaceShip Android: stock Vulkan probe

This standalone ARM64 APK validates the Android Activity and native Vulkan
surface used as the starting point for an Android port. It does **not** start
the game or import a driver. It can submit a single solid-color Vulkan frame. It has no game code or
assets, internet permission, storage permissions, or system modifications.

## Build and check

Use JDK 17, Android SDK Platform 35, Build Tools 35.0.0, and NDK 27.3.13750724.
Set ANDROID_HOME (or ANDROID_SDK_ROOT) and run `bash android/probe/build.sh`
from the checkout. An optional ANDROID_NDK_HOME can select another NDK.
The script builds a standalone APK, locally signs it with a debug-only key,
and verifies the signature and alignment. It does not publish the APK.

Install `android/probe/build/faceship-probe.apk` on an available ARM64 Android
test device. Open **FaceShip Vulkan Probe**. The report should show the GPU,
Vulkan and driver versions, surface formats, and the renderer prerequisites.
`Stock frame present result: 0` means Vulkan accepted the one-shot frame;
confirm its visibility separately. The probe uses transfer clear, which can
be unsupported even when a game can render through color attachments.
The same report is written to the `FaceShipProbe` log tag. Background and
reopen the app to check that it can inspect a recreated surface. A device
without a compatible queue reports that fact rather than trying another driver.

Next: verify presentation on a handheld and connect FaceShip's Ash renderer to the Android
window, and validate per-app, opt-in driver loading separately. Keep the
system driver as default. Playable builds have a separate user-owned,
already-extracted game-input requirement; this probe does not accept game
input at all.

The diagnostics also report whether the stock loader advertises
[VK_LUNARG_direct_driver_loading](https://registry.khronos.org/vulkan/specs/latest/man/html/VK_LUNARG_direct_driver_loading.html).
The probe does not enable it, load any imported binary, or change system
settings. An advertised extension is a precondition, not a compatibility
result for any particular driver archive.
