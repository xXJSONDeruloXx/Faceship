//! SDL 3, loaded while the program runs: on Linux the game's window, keyboard, mouse, sound and
//! gamepads go through it, and the launcher reads the monitors with it. It is never linked:
//! each part of the program declares the functions it calls (SDL 3.2's, as its headers declare
//! them; `bool` is C's, one byte) and looks them up here.
//!
//! The library is the system's (`libSDL3.so.0`, as the distribution's SDL 3 package puts it),
//! unless one lies beside the program, which is taken first: a player whose system has no
//! SDL 3 yet can put a build of their own there.
//!
//! On Windows the game loads `SDL3.dll` for its gamepads in its own way (`sb4_input`), and
//! nothing here is used.

#[cfg(not(windows))]
mod unix {
    use std::ffi::{CStr, c_char, c_int, c_void};
    use std::sync::{Mutex, OnceLock};

    /// The library's name on Linux, as SDL's own build gives it.
    #[cfg(not(target_os = "android"))]
    pub const LIBRARY: &str = "libSDL3.so.0";
    /// The SDLActivity loads the packaged SDL shared library under this name.
    #[cfg(target_os = "android")]
    pub const LIBRARY: &str = "libSDL3.so";
    /// The oldest SDL whose functions are declared by the program: 3.2.0, as `SDL_GetVersion`
    /// packs it.
    pub const OLDEST: c_int = 3_002_000;

    struct Loaded {
        library: libloading::Library,
        version: c_int,
        get_error: unsafe extern "C" fn() -> *const c_char,
    }

    static LOADED: OnceLock<Result<Loaded, String>> = OnceLock::new();

    fn load() -> Result<Loaded, String> {
        let beside = std::env::current_exe().ok().and_then(|exe| exe.parent().map(|dir| dir.join(LIBRARY))).filter(|path| path.is_file());
        // SAFETY: SDL's constructors do nothing that could not be done at any time.
        let library = match beside {
            Some(path) => unsafe { libloading::Library::new(&path) }.map_err(|e| format!("{}: {e}", path.display()))?,
            None => unsafe { libloading::Library::new(LIBRARY) }
                .map_err(|e| format!("SDL 3 is not installed ({LIBRARY}: {e}); install your distribution's SDL 3 package (libsdl3, SDL3)"))?,
        };
        // SAFETY: both are declared as SDL's headers declare them.
        let get_version = unsafe { library.get::<unsafe extern "C" fn() -> c_int>(b"SDL_GetVersion\0") }.map_err(|e| format!("{LIBRARY} is not SDL 3: {e}"))?;
        let version = unsafe { get_version() };
        if version < OLDEST {
            return Err(format!("SDL {} is older than 3.2, which the game needs", words(version)));
        }
        let get_error = *unsafe { library.get::<unsafe extern "C" fn() -> *const c_char>(b"SDL_GetError\0") }.map_err(|e| format!("{LIBRARY}: {e}"))?;
        Ok(Loaded { library, version, get_error })
    }

    fn loaded() -> Result<&'static Loaded, String> {
        LOADED.get_or_init(load).as_ref().map_err(Clone::clone)
    }

    /// Loads SDL if it is not yet, and says which version it is (as `SDL_GetVersion` packs it),
    /// or why there is none.
    pub fn version() -> Result<c_int, String> {
        loaded().map(|l| l.version)
    }

    /// A version as SDL packs it, as words: `3.2.20`.
    pub fn words(version: c_int) -> String {
        format!("{}.{}.{}", version / 1_000_000, version / 1000 % 1000, version % 1000)
    }

    /// SDL's function `name` (with its closing zero), as type `F`.
    ///
    /// # Safety
    /// `F` must be the function's type as SDL's headers declare it.
    pub unsafe fn function<F: Copy>(name: &[u8]) -> Result<F, String> {
        let loaded = loaded()?;
        // SAFETY: the caller gives the function's true type.
        unsafe { loaded.library.get::<F>(name) }.map(|f| *f).map_err(|_| {
            format!("SDL {} has no {}", words(loaded.version), String::from_utf8_lossy(name.strip_suffix(b"\0").unwrap_or(name)))
        })
    }

    /// What SDL said of the last thing that failed on this thread.
    pub fn error() -> String {
        let Ok(loaded) = loaded() else { return String::new() };
        // SAFETY: SDL hands out a string of its own, valid until the next call on this thread.
        let text = unsafe { (loaded.get_error)() };
        text_of(text)
    }

    /// A string SDL hands out (UTF-8), as text; none for null.
    pub fn text_of(text: *const c_char) -> String {
        if text.is_null() { String::new() } else { unsafe { CStr::from_ptr(text) }.to_string_lossy().into_owned() }
    }

    /// `SDL_INIT_AUDIO`, `SDL_INIT_VIDEO` and `SDL_INIT_GAMEPAD` (each brings SDL's events with it).
    pub const INIT_AUDIO: u32 = 0x0000_0010;
    pub const INIT_VIDEO: u32 = 0x0000_0020;
    pub const INIT_GAMEPAD: u32 = 0x0000_2000;

    /// Held while SDL starts or ends a part: it counts them without a lock of its own.
    static STARTING: Mutex<()> = Mutex::new(());

    /// Starts SDL's parts `flags` (each start counted by SDL: as many [`quit`]s end it), one
    /// start at a time. The video is started on the program's main thread only, which SDL then
    /// takes for its main thread (the game's window, the launcher's monitor list); the
    /// gamepads and the sound start theirs on threads of their own.
    pub fn init(flags: u32) -> Result<(), String> {
        // SAFETY: as SDL's header declares it.
        let start = unsafe { function::<unsafe extern "C" fn(u32) -> bool>(b"SDL_InitSubSystem\0") }?;
        let _starting = STARTING.lock().unwrap_or_else(|e| e.into_inner());
        // SAFETY: one start at a time, under the lock.
        if !unsafe { start(flags) } {
            return Err(format!("SDL would not start: {}", error()));
        }
        Ok(())
    }

    /// Ends SDL's parts `flags` started by [`init`].
    pub fn quit(flags: u32) {
        // SAFETY: as SDL's header declares it.
        if let Ok(end) = unsafe { function::<unsafe extern "C" fn(u32)>(b"SDL_QuitSubSystem\0") } {
            let _starting = STARTING.lock().unwrap_or_else(|e| e.into_inner());
            unsafe { end(flags) };
        }
    }

    /// Takes in what the desktop has said since (the monitors, say) and throws SDL's events
    /// away: for a program whose windows are not SDL's (the launcher), which reads the monitors
    /// through it. Only on the main thread.
    pub fn catch_up() {
        // SAFETY: as SDL's headers declare them.
        unsafe {
            if let (Ok(pump), Ok(flush)) = (
                function::<unsafe extern "C" fn()>(b"SDL_PumpEvents\0"),
                function::<unsafe extern "C" fn(u32, u32)>(b"SDL_FlushEvents\0"),
            ) {
                pump();
                flush(0, u32::MAX);
            }
        }
    }

    /// `SDL_AUDIO_DEVICE_DEFAULT_PLAYBACK`: the system's default output, whichever it is now.
    pub const DEFAULT_PLAYBACK: u32 = 0xFFFF_FFFF;

    /// The sound output devices there are now, SDL's id for each and its name, in SDL's order.
    /// SDL's sound is started for it the first time, and kept; where it would not start (the
    /// desktop's sound server not up yet), it is tried again the next time.
    pub fn playback_devices() -> Result<Vec<(u32, String)>, String> {
        static STARTED: Mutex<bool> = Mutex::new(false);
        {
            let mut started = STARTED.lock().unwrap_or_else(|e| e.into_inner());
            if !*started {
                init(INIT_AUDIO)?;
                *started = true;
            }
        }
        // SAFETY: as SDL's headers declare them; SDL hands out an array of `count` ids, freed here.
        unsafe {
            let list = function::<unsafe extern "C" fn(*mut c_int) -> *mut u32>(b"SDL_GetAudioPlaybackDevices\0")?;
            let name = function::<unsafe extern "C" fn(u32) -> *const c_char>(b"SDL_GetAudioDeviceName\0")?;
            let free = function::<unsafe extern "C" fn(*mut c_void)>(b"SDL_free\0")?;
            let mut count: c_int = 0;
            let ids = list(&mut count);
            if ids.is_null() {
                return Err(format!("SDL lists no sound devices: {}", error()));
            }
            let found = std::slice::from_raw_parts(ids, count.max(0) as usize).iter().map(|&id| (id, text_of(name(id)))).collect();
            free(ids.cast());
            Ok(found)
        }
    }

    /// The name of sound device `id` (for the default one's id, the device it is on now).
    pub fn device_name(id: u32) -> String {
        // SAFETY: as SDL's header declares it.
        match unsafe { function::<unsafe extern "C" fn(u32) -> *const c_char>(b"SDL_GetAudioDeviceName\0") } {
            Ok(name) => text_of(unsafe { name(id) }),
            Err(_) => String::new(),
        }
    }

    /// SDL's `SDL_AudioSpec`.
    #[repr(C)]
    #[derive(Clone, Copy, Debug, Default)]
    struct AudioSpec {
        format: u32,
        channels: c_int,
        freq: c_int,
    }

    /// `SDL_AUDIO_F32`: 32-bit float samples, little-endian.
    const F32: u32 = 0x8120;
    /// Most frames asked of `fill` at a time.
    const CHUNK: usize = 1024;

    type SdlStream = *mut c_void;
    type Callback = unsafe extern "C" fn(*mut c_void, SdlStream, c_int, c_int);
    /// What a stream's sound is made by: handed room for whole frames, interleaved, to fill.
    pub type Fill = Box<dyn FnMut(&mut [f32]) + Send>;

    /// The functions a playing stream calls, as SDL's headers declare them.
    struct Sound {
        format: unsafe extern "C" fn(u32, *mut AudioSpec, *mut c_int) -> bool,
        open: unsafe extern "C" fn(u32, *const AudioSpec, Option<Callback>, *mut c_void) -> SdlStream,
        resume: unsafe extern "C" fn(SdlStream) -> bool,
        destroy: unsafe extern "C" fn(SdlStream),
        device: unsafe extern "C" fn(SdlStream) -> u32,
        put: unsafe extern "C" fn(SdlStream, *const c_void, c_int) -> bool,
    }

    fn sound() -> Result<&'static Sound, String> {
        static SOUND: OnceLock<Result<Sound, String>> = OnceLock::new();
        SOUND
            .get_or_init(|| {
                // SAFETY: each is the type SDL's header gives it.
                unsafe {
                    Ok(Sound {
                        format: function(b"SDL_GetAudioDeviceFormat\0")?,
                        open: function(b"SDL_OpenAudioDeviceStream\0")?,
                        resume: function(b"SDL_ResumeAudioStreamDevice\0")?,
                        destroy: function(b"SDL_DestroyAudioStream\0")?,
                        device: function(b"SDL_GetAudioStreamDevice\0")?,
                        put: function(b"SDL_PutAudioStreamData\0")?,
                    })
                }
            })
            .as_ref()
            .map_err(Clone::clone)
    }

    /// What SDL's device thread hands a stream's sound to be made.
    struct Feed {
        fill: Fill,
        channels: usize,
        put: unsafe extern "C" fn(SdlStream, *const c_void, c_int) -> bool,
        out: Vec<f32>,
    }

    /// SDL's device thread wants `additional` more bytes of sound.
    unsafe extern "C" fn feed(data: *mut c_void, stream: SdlStream, additional: c_int, _total: c_int) {
        if data.is_null() || additional <= 0 {
            return;
        }
        // SAFETY: `data` is the stream's `Feed`, which lives until the stream is let go of.
        let feed = unsafe { &mut *(data as *mut Feed) };
        // (A panic may not leave this function: SDL's thread would be torn through.)
        let fed = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let mut left = (additional as usize).div_ceil(4 * feed.channels);
            while left > 0 {
                let n = left.min(CHUNK);
                feed.out.clear();
                feed.out.resize(n * feed.channels, 0.0);
                (feed.fill)(&mut feed.out);
                // SAFETY: `out` holds the bytes said.
                unsafe { (feed.put)(stream, feed.out.as_ptr().cast(), (feed.out.len() * 4) as c_int) };
                left -= n;
            }
        }));
        if fed.is_err() {
            eprintln!("[audio] making the sound failed");
        }
    }

    /// A sound stream playing on a device: SDL's device thread asks its [`Fill`] for 32-bit
    /// float frames as the device needs them. Opened on the default device, SDL moves it when
    /// the system's default changes, or when the device goes. It stops when let go of.
    pub struct Playback {
        stream: SdlStream,
        feed: *mut Feed,
    }

    // SAFETY: SDL's streams may be used from any thread; the `Feed` is only ever touched by SDL's
    // device thread, and let go of after the stream is.
    unsafe impl Send for Playback {}

    impl Playback {
        /// The rate (frames a second) and channels sound device `id` plays at.
        pub fn format(id: u32) -> Result<(u32, u32), String> {
            let sound = sound()?;
            let (mut spec, mut frames) = (AudioSpec::default(), 0);
            // SAFETY: as SDL's header declares it.
            if !unsafe { (sound.format)(id, &mut spec, &mut frames) } {
                return Err(format!("reading the device's format failed: {}", error()));
            }
            Ok((if spec.freq > 0 { spec.freq as u32 } else { 48_000 }, spec.channels.max(1) as u32))
        }

        /// Plays on sound device `id` (or [`DEFAULT_PLAYBACK`]) at `rate` with `channels`, as
        /// `fill` makes the sound. SDL converts it to the device's own format.
        pub fn open(id: u32, rate: u32, channels: u32, fill: Fill) -> Result<Playback, String> {
            let sound = sound()?;
            let spec = AudioSpec { format: F32, channels: channels as c_int, freq: rate as c_int };
            let data = Box::into_raw(Box::new(Feed { fill, channels: channels.max(1) as usize, put: sound.put, out: Vec::with_capacity(CHUNK * channels as usize) }));
            // SAFETY: `data` lives until the stream is let go of (see `Drop`).
            let stream = unsafe { (sound.open)(id, &spec, Some(feed), data.cast()) };
            if stream.is_null() {
                drop(unsafe { Box::from_raw(data) });
                return Err(format!("opening the device failed: {}", error()));
            }
            let playback = Playback { stream, feed: data };
            if !unsafe { (sound.resume)(stream) } {
                return Err(format!("starting playback failed: {}", error()));
            }
            Ok(playback)
        }

        /// The name of the device the stream plays on now.
        pub fn device_name(&self) -> String {
            sound().map(|sound| device_name(unsafe { (sound.device)(self.stream) })).unwrap_or_default()
        }
    }

    impl Drop for Playback {
        fn drop(&mut self) {
            if let Ok(sound) = sound() {
                // SAFETY: after SDL lets go of the stream its thread asks nothing more of `feed`.
                unsafe {
                    (sound.destroy)(self.stream);
                    drop(Box::from_raw(self.feed));
                }
            }
        }
    }

    /// Sets SDL's hint `name` to `value`, before what it is for starts.
    pub fn hint(name: &CStr, value: &CStr) {
        // SAFETY: as SDL's header declares it.
        if let Ok(set) = unsafe { function::<unsafe extern "C" fn(*const c_char, *const c_char) -> bool>(b"SDL_SetHint\0") } {
            unsafe { set(name.as_ptr(), value.as_ptr()) };
        }
    }

    /// SDL's `SDL_Rect`.
    #[repr(C)]
    #[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
    pub struct Rect {
        pub x: c_int,
        pub y: c_int,
        pub w: c_int,
        pub h: c_int,
    }

    /// SDL's `SDL_DisplayMode`: a size in the desktop's units (`w` by `h`), `pixel_density`
    /// pixels to each of them.
    #[repr(C)]
    #[derive(Clone, Copy, Debug)]
    pub struct DisplayMode {
        pub display: u32,
        pub format: u32,
        pub w: c_int,
        pub h: c_int,
        pub pixel_density: f32,
        pub refresh_rate: f32,
        pub refresh_rate_numerator: c_int,
        pub refresh_rate_denominator: c_int,
        pub internal: *mut c_void,
    }

    impl DisplayMode {
        /// Its size in pixels.
        pub fn pixels(&self) -> (u32, u32) {
            let density = if self.pixel_density > 0.0 { self.pixel_density } else { 1.0 };
            ((self.w as f32 * density).round().max(0.0) as u32, (self.h as f32 * density).round().max(0.0) as u32)
        }

        /// Its refresh rate in whole hertz, if it has one.
        pub fn hertz(&self) -> Option<u32> {
            let hz = self.refresh_rate.round();
            (hz >= 1.0).then_some(hz as u32)
        }
    }

    /// One of the screens SDL's video knows.
    #[derive(Clone, Debug)]
    pub struct Screen {
        /// SDL's id for it, for this run.
        pub id: u32,
        /// Its name, as the system gives it (the monitor's own where it says it).
        pub name: String,
        pub primary: bool,
        /// Where it is on the desktop, and the part of it windows are put in, in the desktop's
        /// units.
        pub bounds: Rect,
        pub usable: Rect,
        /// The mode the desktop uses on it, and every mode it can be switched to.
        pub desktop: Option<DisplayMode>,
        pub current: Option<DisplayMode>,
        pub modes: Vec<DisplayMode>,
    }

    /// The window system SDL's video uses ("wayland", "x11"), once it is started; empty before.
    pub fn video_driver() -> String {
        // SAFETY: as SDL's header declares it; the name is SDL's own, or null.
        match unsafe { function::<unsafe extern "C" fn() -> *const c_char>(b"SDL_GetCurrentVideoDriver\0") } {
            Ok(driver) => text_of(unsafe { driver() }),
            Err(_) => String::new(),
        }
    }

    /// How much the desktop enlarges what is drawn on screen `id` (2.0 at 200%); 1.0 where it
    /// does not say.
    pub fn content_scale(id: u32) -> f32 {
        // SAFETY: as SDL's header declares it; 0.0 where it fails.
        let scale = unsafe { function::<unsafe extern "C" fn(u32) -> f32>(b"SDL_GetDisplayContentScale\0") }.map_or(0.0, |scale| unsafe { scale(id) });
        if scale > 0.0 { scale } else { 1.0 }
    }

    type GetDisplays = unsafe extern "C" fn(*mut c_int) -> *mut u32;
    type GetName = unsafe extern "C" fn(u32) -> *const c_char;
    type GetBounds = unsafe extern "C" fn(u32, *mut Rect) -> bool;
    type GetMode = unsafe extern "C" fn(u32) -> *const DisplayMode;
    type GetModes = unsafe extern "C" fn(u32, *mut c_int) -> *mut *const DisplayMode;

    /// The screens, primary first. Only on the main thread, with SDL's video started (see
    /// [`init`]).
    pub fn screens() -> Result<Vec<Screen>, String> {
        // SAFETY: each is declared as SDL's header declares it.
        let (get_displays, primary, name, bounds, usable, desktop, current, modes, free) = unsafe {
            (
                function::<GetDisplays>(b"SDL_GetDisplays\0")?,
                function::<unsafe extern "C" fn() -> u32>(b"SDL_GetPrimaryDisplay\0")?,
                function::<GetName>(b"SDL_GetDisplayName\0")?,
                function::<GetBounds>(b"SDL_GetDisplayBounds\0")?,
                function::<GetBounds>(b"SDL_GetDisplayUsableBounds\0")?,
                function::<GetMode>(b"SDL_GetDesktopDisplayMode\0")?,
                function::<GetMode>(b"SDL_GetCurrentDisplayMode\0")?,
                function::<GetModes>(b"SDL_GetFullscreenDisplayModes\0")?,
                function::<unsafe extern "C" fn(*mut c_void)>(b"SDL_free\0")?,
            )
        };
        let mut count: c_int = 0;
        // SAFETY: SDL hands out an array of `count` ids, freed here.
        let ids = unsafe { get_displays(&mut count) };
        if ids.is_null() {
            return Err(format!("SDL lists no screens: {}", error()));
        }
        let ids = unsafe {
            let listed = std::slice::from_raw_parts(ids, count.max(0) as usize).to_vec();
            free(ids.cast());
            listed
        };
        let primary = unsafe { primary() };
        let mut screens: Vec<Screen> = ids
            .into_iter()
            .map(|id| {
                let mut whole = Rect::default();
                let mut part = Rect::default();
                // SAFETY: SDL writes the rectangles, and hands out modes of its own (each
                // copied), and an array of pointers to its modes, ending in null (freed here).
                unsafe {
                    bounds(id, &mut whole);
                    if !usable(id, &mut part) {
                        part = whole;
                    }
                    let copy = |mode: *const DisplayMode| (!mode.is_null()).then(|| *mode);
                    let mut count: c_int = 0;
                    let list = modes(id, &mut count);
                    let mut all = Vec::new();
                    if !list.is_null() {
                        for i in 0..count.max(0) as usize {
                            all.extend(copy(*list.add(i)));
                        }
                        free(list.cast());
                    }
                    Screen {
                        id,
                        name: text_of(name(id)),
                        primary: id == primary,
                        bounds: whole,
                        usable: part,
                        desktop: copy(desktop(id)),
                        current: copy(current(id)),
                        modes: all,
                    }
                }
            })
            .collect();
        screens.sort_by_key(|s| !s.primary);
        Ok(screens)
    }
}

#[cfg(not(windows))]
pub use unix::*;
