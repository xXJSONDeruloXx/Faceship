//! The game's window and its Vulkan renderer.
//!
//! The guest thread hands finished frames to a [`FrameSink`]; the window's message loop, on the
//! process's main thread, draws them. Vulkan is the only graphics API: there is no fallback. The
//! window is Win32 on Windows and SDL 3 on Linux (X11 and Wayland).

#[macro_use(eprintln)]
extern crate sb4_runtime;

mod exact;
mod framegen;
mod gpu;
mod hd;
mod hold;
pub mod hdr;
mod interpolate;
mod moved;
mod overlay;
mod painter;
mod pairer;
#[cfg(windows)]
mod placement;
pub mod prompts;
mod renderer;
mod room;
mod settings_menu;
mod specialize;
mod trace;
mod stats;
#[cfg(windows)]
mod titlebar;
pub mod kits;
pub mod upscale;
#[cfg(not(target_os = "macos"))]
mod vr;
mod watch;
pub use watch::drawing_now;
mod window;

pub use renderer::{Dump, PathTracing, Settings};
use sb4_gx::FrameSink;

/// The renderer's settings as the game starts with them when nothing else is said, for the
/// examples that open a window or a layer of their own (`gpu_probe`, `window_smoke`).
#[doc(hidden)]
#[cfg(any(target_os = "macos", target_os = "android"))]
pub fn example_settings() -> Settings {
    use sb4_settings::{FrameGeneration, FramerateCap, Reflex, TextureFilter, UpscaleQuality, Upscaler, Vsync};
    Settings {
        aspect: 4.0 / 3.0,
        scale: 1.0,
        anisotropy: 1,
        texture_filter: TextureFilter::Game,
        msaa: 1,
        vsync: Vsync::Off,
        refresh_rate: None,
        lines: None,
        gpu: String::new(),
        reflex: Reflex::Off,
        upscaler: Upscaler::Off,
        upscale_quality: UpscaleQuality::Quality,
        frame_generation: FrameGeneration::Off,
        kits: None,
        hdr: false,
        ten_bit: false,
        scrgb: false,
        tone: hdr::Tone::default(),
        glow: 1.0,
        sharpen: 0.0,
        line_blend: false,
        interpolate: true,
        frame_cap: FramerateCap::Uncapped,
        frame_cap_custom: 144,
        dump: None,
        hd_pack: None,
        texture_pack: None,
        frame_log: None,
        covers_monitor: false,
        cache_dir: None,
        path_tracing: PathTracing::default(),
    }
}

/// Makes the renderer for a standalone `CAMetalLayer` with the default settings, the way the game
/// does, and says what the Vulkan setup came to. The layer must stay alive until this returns.
/// Only for the `gpu_probe` example.
#[doc(hidden)]
#[cfg(target_os = "macos")]
pub fn probe_vulkan(layer: *mut std::ffi::c_void, size: (u32, u32)) -> Result<Vec<String>, String> {
    let settings = example_settings();
    let overlay = overlay::Overlay::new(std::path::PathBuf::new(), sb4_settings::PerformanceOverlay::Off, None);
    let window = gpu::NativeWindow::Metal { layer };
    renderer::Renderer::new(window, size, false, settings, overlay, None).map(|renderer| renderer.probe_report())
}

#[derive(Clone, Debug)]
pub struct Options {
    pub title: String,
    pub settings: Settings,
    /// Give the picture the window's shape when it opens, in place of `settings.aspect`.
    pub aspect_from_window: bool,
    /// Window mode, size and monitor.
    pub display: sb4_settings::DisplaySettings,
    /// Load the Khronos validation layer (development aid).
    pub validation: bool,
    /// Open the window behind the others and without the focus (development aid).
    pub background: bool,
    /// What the performance overlay shows to start with.
    pub overlay: sb4_settings::PerformanceOverlay,
    /// The game's `files` folder, which the overlay's lettering and boxes, and VR's room, are
    /// read from.
    pub game_files: std::path::PathBuf,
    /// Play in a VR headset with these settings (the picture should then be 16:9).
    pub vr: Option<sb4_settings::VrSettings>,
    /// The settings file, which VR follows while the game runs.
    pub settings_file: Option<std::path::PathBuf>,
    /// The HD texture pack's keys, for VR's room to show its copies too.
    pub hd_keys: Option<std::sync::Arc<std::collections::HashSet<u64>>>,
    /// The HD texture pack has been built, whether or not this run shows it (the settings menu
    /// says so beside its switch).
    pub hd_pack_built: bool,
    /// How many textures the player's own texture pack folder has pictures for, when the game
    /// started with the pack switched on and a folder chosen: none at all for an empty or
    /// missing folder, which the settings menu says as the launcher does.
    pub texture_pack_files: Option<usize>,
    /// What the settings menu asks of the program around the window.
    pub menu_host: Option<MenuHostRef>,
    /// The window is opened only to calibrate HDR: the picture is HDR if the screen has it on,
    /// whatever the settings say, the settings menu opens on the calibration, and the program
    /// ends when that is closed.
    pub hdr_calibration: bool,
    /// Called once, with the picture's aspect ratio, as soon as the window's shape is known and
    /// before the renderer is made (which takes a second), so that the game can start meanwhile.
    /// Not called in a headset, whose picture has its own shape; the program starts the game
    /// itself after [`create`] then.
    pub early_start: Option<EarlyStart>,
}

/// The program's start of the game, to run before the renderer exists (see [`Options::early_start`]).
#[derive(Clone)]
pub struct EarlyStart(pub std::sync::Arc<dyn Fn(f64) + Send + Sync>);

impl std::fmt::Debug for EarlyStart {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("EarlyStart")
    }
}

/// How many times its own speed the game runs while it starts: its black screens and loading,
/// before anything is drawn, with no sound (see [`boot_fast`]).
pub const BOOT_SPEED: u32 = 8;

static BOOTING: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Runs the game at [`BOOT_SPEED`] times its own speed, or at its own again. The window keeps it
/// so, as it does a held fast-forward, until it is told otherwise; the caller sets the game's
/// clock at the same moment, which does not wait for the window's next look.
pub fn boot_fast(on: bool) {
    BOOTING.store(on, std::sync::atomic::Ordering::Relaxed);
    sb4_runtime::clock::set_speed(if on { BOOT_SPEED } else { 1 } * sb4_runtime::clock::NORMAL_SPEED);
}

#[cfg_attr(not(windows), allow(dead_code))]
pub(crate) fn booting() -> bool {
    BOOTING.load(std::sync::atomic::Ordering::Relaxed)
}

/// What the game's settings menu (F2) asks of the program the window is part of: the window
/// and the renderer apply what is theirs (frame pacing, the FPS counter, internal resolution,
/// filtering, the controls), the program the rest.
pub trait MenuHost: Send + Sync {
    /// The settings were changed in the menu from `before` to `after`: put in effect what of
    /// that change can take effect while the game runs (the HUD's placement, the sound's
    /// volumes and device), and nothing that was not changed.
    fn apply(&self, before: &sb4_settings::Settings, after: &sb4_settings::Settings);
    /// Plays one of the menu's interface sounds once, over the game's own sound: mono
    /// `samples` from -1 to 1, `rate` of them a second, at `level` (0 to 1) of the effects
    /// volume.
    fn play_sound(&self, samples: &std::sync::Arc<[f32]>, rate: f32, level: f32);
    /// The sound output devices there are now, by name.
    fn audio_devices(&self) -> Vec<String>;
    /// The sound output: whether it is open, and what to say about it.
    fn audio_status(&self) -> (bool, String);
    /// The game is about to be ended: waits for what must not be cut off (a save being written).
    fn before_exit(&self);
    /// Fades the game's own sound out, or back in: it is held still, or muted in the
    /// background. The menu's sounds ([`MenuHost::play_sound`]) are heard all the while.
    fn hush(&self, _hushed: bool) {}
    /// The game is fast-forwarded to `speed` times its own speed, or (1) runs at its own
    /// again: its sound is then thinned to what the time that passes takes.
    fn fast_forward(&self, _speed: u32) {}
    /// The player asked for the texture pack to be read again (its files changed): reads the
    /// folder `settings` name, if the pack is on, and puts it in place. (A change of the pack in
    /// the settings comes through [`MenuHost::apply`].)
    fn reload_texture_pack(&self, _settings: &sb4_settings::Settings) {}
    /// The player chose Restart Game, and said yes; the window and the renderer are gone.
    /// Starts the game again, or has whoever started it do so, and returns the exit code this
    /// process then ends with.
    fn restart(&self) -> i32 {
        0
    }
}

/// The last count of a texture pack folder's pictures, for the settings menu to show.
static PACK_COUNTED: std::sync::Mutex<Option<(std::path::PathBuf, usize)>> = std::sync::Mutex::new(None);

/// The texture pack in `folder` was read, and has pictures for `files` textures: the settings
/// menu says so under the pack's switch.
pub fn texture_pack_counted(folder: &std::path::Path, files: usize) {
    *PACK_COUNTED.lock().unwrap_or_else(|e| e.into_inner()) = Some((folder.to_path_buf(), files));
}

/// How many textures the pack in `folder` had pictures for when it was last read, if it was.
pub(crate) fn texture_pack_files(folder: Option<&std::path::Path>) -> Option<usize> {
    let counted = PACK_COUNTED.lock().unwrap_or_else(|e| e.into_inner());
    counted.as_ref().filter(|(at, _)| Some(at.as_path()) == folder).map(|(_, files)| *files)
}

/// A [`MenuHost`] to hand over with the [`Options`].
#[derive(Clone)]
pub struct MenuHostRef(pub std::sync::Arc<dyn MenuHost>);

impl std::fmt::Debug for MenuHostRef {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("MenuHost")
    }
}

/// Frames the game may run ahead of the screen before it waits as it hands one over.
const QUEUE: usize = 2;

/// Frames waiting for the renderer at which the game's next video field is held back (see
/// [`frames_full`]).
const GATE_AT: usize = 1;

/// Whether the renderer has a frame of the game's waiting still: the game is to wait for it to be
/// taken before it begins another (see `sb4_hw::set_field_gate`), and so reads its input as late
/// as it can. Held at two, as the queue takes, the game ran two frames ahead of a renderer that
/// could not keep up (path tracing at 5120x2160 on an RTX 5090, 17 ms a picture), and what the
/// player did came on screen 52 ms later, 32 of them in the queue: the pointer trailed the hand.
/// The renderer is not kept waiting for it: the game makes its next frame (3.5 ms there) while
/// the one taken is drawn. In a headset the game's frames are taken once a frame of the
/// headset's, up to 14 ms after they come at 72 Hz: two may wait there, or the game would slow.
pub fn frames_full() -> bool {
    window::waiting() >= if window::in_headset() { QUEUE } else { gate_at() }
}

/// [`GATE_AT`], or 1 or 2 as `SB4_FIELD_GATE` says (development aid, to compare; any other
/// number is the default).
fn gate_at() -> usize {
    static AT: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *AT.get_or_init(|| {
        std::env::var("SB4_FIELD_GATE").ok().and_then(|v| v.trim().parse().ok()).filter(|n| (1..=QUEUE).contains(n)).unwrap_or(GATE_AT)
    })
}
/// The game's own picture shape, which it keeps in a VR headset.
pub const NATIVE_ASPECT: f64 = 16.0 / 9.0;

pub use window::{Display, exit};

/// Opens the window, starts Vulkan on it, and returns it with the sink the game's frames go
/// into. Call on the thread that will run [`Display::run`].
pub fn create(options: Options) -> Result<(Display, FrameSink), String> {
    window::create(options)
}

/// What the program does with the message when the renderer ends it over an error, before it
/// ends: the game keeps a crash report of it.
static ON_FAILURE: std::sync::OnceLock<fn(&str)> = std::sync::OnceLock::new();

/// Sets what is done with the message when the renderer ends the program over an error.
pub fn on_failure(hook: fn(&str)) {
    let _ = ON_FAILURE.set(hook);
}

/// The renderer is ending the program over `message`.
pub(crate) fn failing(message: &str) {
    if let Some(hook) = ON_FAILURE.get() {
        hook(message);
    }
}

