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

The Android document-tree adapter and staging core are ready to wire into
an Activity. The adapter uses Android's [document picker API](https://developer.android.com/reference/android/provider/DocumentsContract),
and the copy requires the build's four matching identity hashes. It copies
only `sys/` and `files/`, limits bytes, entries and nesting, checks
cancellation, and atomically publishes a pointer to the completed slot. A
previous complete slot stays intact if an import fails or is cancelled.
The calling Activity should run imports off the UI thread, use a dedicated
app-private content directory excluded from Android backup, check available
space, serialize imports and keep saves/settings outside that directory.
Remove an old content slot only after the runtime has released it.

Next, supply the resulting filesystem path via `--disc`,
and explicit app-private paths via `--nand` and `--settings`; do not
reuse the desktop working-directory defaults. Verify a disposable save
survives relaunch and offer export before making an uninstall or
reinstall instructional workflow. The staging tests use synthetic files; they do not run the Android picker,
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
the app-private settings TOML before starting the runtime. The Android
Activity that stages and validates content and supplies these paths is
not implemented yet. A compile/link check with an empty synthetic guest
table does not validate gameplay.
