# Local gameplay packaging preflight

The open-source Android renderer test does not link the generated
`sb4-code` crate. A stock APK with a file picker cannot run the game.
Keep any game-derived source, linked executable and imported assets
local to the owner. Public artifacts contain no game files.

The expected private build pairs two things from the same already-extracted,
user-owned folder: the generated native code and the matching content root.
Record a local identity stamp before generation, and check the same stamp
again immediately before building and before accepting the staged content.
This preflight checks the required files and program/boot identity only;
it does not authenticate every data asset or prove the game will run.

```sh
python3 android/gameplay/content_stamp.py /path/to/extracted > local-content-stamp.json
python3 android/gameplay/content_stamp.py /path/to/staged --check local-content-stamp.json
PYTHONDONTWRITEBYTECODE=1 python3 -m unittest discover -s android/gameplay
```

The setup screen uses Android's [document picker API](https://developer.android.com/reference/android/provider/DocumentsContract),
and the copy requires the build's four matching identity hashes. It copies
only `sys/` and `files/`, limits bytes, entries and nesting, checks
cancellation, and atomically publishes a pointer to the completed slot. A
previous complete slot stays intact if an import fails or is cancelled.
The setup screen serializes imports off the UI thread. Content, settings,
and saves stay in app-private storage excluded from Android backup; saves
and settings are outside disposable content slots. Old complete slots are
retained; do not remove one while the runtime may still be using it.

At Play, the setup screen rechecks the identity against the APK's build
stamp, then supplies absolute app-private paths via `--disc`, `--nand`,
and `--settings`. Do not uninstall a real local build unless its saves
have been exported separately; uninstall removes its app data. Save export
is not implemented. The staging tests use synthetic files; they do not run the Android picker,
export saves, compile the generated game, or test Android gameplay.

```sh
ANDROID_HOME=/path/to/android/sdk bash android/gameplay/test-staging.sh
```

The optional `android-entry` game feature builds an SDLActivity-compatible
ARM64 shared library from the same game code, without changing the default
desktop executable:

```sh
# In game/, with the generated code present only in this private checkout:
cargo rustc -p sb4-game --target aarch64-linux-android \
  --no-default-features --features android-entry --lib -- -Clink-arg=-Wl,-z,max-page-size=16384
```

Configure Cargo's Android linker and dependency toolchain with the Android
NDK before building; see `android/renderer-smoke/build.sh` for an example.
Android requires absolute `--disc`, `--nand`, and `--settings` paths. Create
the app-private settings TOML before starting the runtime. The setup Activity creates that TOML if missing. A compile/link
check with an empty synthetic guest table does not validate gameplay.

### Package locally, never publish

Supply your own matching already-extracted folder, the stamp from before
code generation, the ARM64 library from the private build, and SDL’s
[official Android 3.4.0 archive](https://github.com/libsdl-org/SDL/releases/tag/release-3.4.0).
Set `ANDROID_HOME`, `FACESHIP_KEYSTORE`, and `FACESHIP_KEY_ALIAS` for your
local SDK and signing key. The signing tool prompts for the password.

```sh
bash android/gameplay/build-local-apk.sh /path/to/libmain.so \
  /path/to/local-content-stamp.json /path/to/extracted \
  /path/to/SDL3-devel-3.4.0-android.zip /absolute/path/FaceShip-local.apk
```

Install this APK only on your own device. The APK does not bundle the
imported files but may contain local game-derived native code. Do not
publish it, the build stamp, or the extracted folder. The app uses the
system Vulkan driver and does not implement driver imports.

### What was tested on Android

A locally signed APK using the synthetic `tests/sdl-handoff.c` library
ran on the Pocket FIT Elite. The system folder picker accepted the test
folder, the app staged its synthetic files, and SDL passed the expected
content, save, and settings paths. The test library wrote a dummy save
and found it on the second launch. No game files or gameplay were tested.
The fixture library is not the real game. To repeat the handoff check,
use an extracted-tree fixture with nonempty synthetic files in `sys/`
and `files/sample.txt` containing one line, `fixture only`, then stamp it
with `content_stamp.py` before packaging. The fixture logs its result
under `FaceShipSetupFixture`.
