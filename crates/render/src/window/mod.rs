//! The game's window, apart from the operating system's part of it.
//!
//! This half is the same on every system: what is drawn when, the settings menu, the pace of
//! the frames and what the keyboard and the mouse do. The back end (`win32`, `mac` or `sdl`) makes
//! the window, reads its input and runs its message loop, and calls what is here (see `Platform`,
//! `wake`, `finish_create` and the input functions at the end of this file).
//!
//! The guest thread wakes the window's thread when it queues a frame, and that thread draws
//! every queued frame. Handling that in the window's own message handling (not only the loop)
//! keeps frames flowing while the system runs a modal loop of its own, such as when the window is
//! being resized.

//! Between game frames the message loop draws frames of its own (see [`crate::interpolate`]):
//! the latest game frame, its transforms blended from the frame before by how far the time has
//! come towards the next one. A game frame is shown in full one game frame after it starts to
//! be drawn, so the picture runs that much behind the game. It starts at a steady time before
//! the console would show it, not when it comes: the game finishes some frames sooner than
//! others, and the console's display, not the game, sets the pace it is seen at. They are drawn
//! as fast as the screen takes them (vsync: also capped just above the refresh rate, as some
//! drivers present faster), or up to the frame-rate cap, or as fast as they can be.
//!
//! While the settings menu is open the game holds still (see [`crate::hold`]): no game frame
//! comes, and the last one is drawn again each time the menu's screen changes.

use crate::hold::{FastScript, Hold, fast_forward_held, other_stick};
use crate::interpolate::{Between, Motion, Pairing};
use crate::overlay::Overlay;
use crate::pairer::Pairer;
use crate::renderer::Renderer;
#[cfg(not(target_os = "macos"))]
use crate::vr::Vr;
use crate::settings_menu::{Effect, LookFiles, Pointer, Running, Script, SettingsMenu, Shape, World, frame_interval};
use crate::{Options, QUEUE};
use sb4_gx::frame::Blocks;
use sb4_gx::{Command, Frame, FrameSink};
use sb4_input::Nav;
use sb4_look::settings::Tab;
use sb4_settings::{DisplaySettings, Settings, SettingsError, WindowMode};
use std::cell::RefCell;
use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, OnceLock};
use std::sync::mpsc::{Receiver, sync_channel};
use std::time::{Duration, Instant};

#[cfg(windows)]
mod win32;
#[cfg(windows)]
use win32 as platform;
#[cfg(target_os = "macos")]
mod mac;
#[cfg(target_os = "macos")]
use mac as platform;
#[cfg(not(any(windows, target_os = "macos")))]
mod sdl;
#[cfg(not(any(windows, target_os = "macos")))]
use sdl as platform;

#[cfg(target_os = "android")]
pub(crate) use platform::android_window;
pub use platform::{Display, create};
use platform::{Platform, wake};

/// What a thread other than the window's asks of the window's thread, through [`wake`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Wake {
    /// Frames are waiting: draw them (see [`App::draw_pending`]).
    Frames,
    /// Shut down with this exit code (see [`exit`]).
    Exit(i32),
    /// The window was gained or lost by the app: settle what the game is held for.
    Settle,
    /// Put the window where the settings now say (see [`App::place`]).
    Place,
    /// Close the window, as the player closing it does.
    Close,
}

/// Where [`Platform::place`] put the window.
struct Placed {
    /// The name of the monitor it is on, for the log.
    monitor: String,
    /// The window now covers that monitor as the desktop has it, and is to cover it again when
    /// the desktop changes (see [`App::covers`]).
    covers: bool,
}

/// Where there is no headset runtime (macOS), a headset is never in use: this stands in for the
/// VR session so that the code around it is the same.
#[cfg(target_os = "macos")]
mod no_vr {
    use crate::renderer::Renderer;
    use sb4_settings::VrSettings;

    #[allow(dead_code)]
    pub(crate) struct Vr {
        pub settings: VrSettings,
        pub session: Session,
    }

    pub(crate) struct Session;

    impl Session {
        pub fn recenter(&self) {}
    }

    impl Vr {
        pub fn start(
            _xr: sb4_xr::Xr,
            _settings: VrSettings,
            _renderer: &mut Renderer,
            _game_files: std::path::PathBuf,
            _hd_keys: Option<std::sync::Arc<std::collections::HashSet<u64>>>,
            _settings_file: Option<std::path::PathBuf>,
        ) -> Result<Vr, String> {
            Err("there is no headset runtime on this system".into())
        }

        pub fn apply(&mut self, _new: VrSettings, _renderer: &mut Renderer) {}

        pub fn saw_settings_file(&mut self) {}
    }
}
#[cfg(target_os = "macos")]
use no_vr::Vr;

/// How long after the last change to the monitor, the resolution or the refresh rate the
/// window is put in its new place: a slider dragged moves it once, at the end.
const PLACE_AFTER: Duration = Duration::from_millis(400);

/// The program around the window, for [`shutdown`], which may be called while the app is in use.
static HOST: OnceLock<std::sync::Arc<dyn crate::MenuHost>> = OnceLock::new();

struct App {
    renderer: Renderer,
    frames: Receiver<Frame>,
    platform: Platform,
    title: String,
    /// Frames shown since `since`, for the title's frame rate.
    shown: u32,
    /// Development aid (`SB4_GX_TIMING`): when a frame was last shown, and the times between
    /// frames, in milliseconds, since they were last reported.
    intervals: Option<(Instant, Vec<f32>)>,
    since: Instant,
    pace: Pace,
    /// Playing in a VR headset: its runtime sets the pace, see [`App::vr_frame`].
    vr: Option<Vr>,
    /// Whether `vr` is in use: it is taken out of the app while a headset frame is drawn.
    in_vr: bool,
    /// Development aid: the theater room drawn without a headset, see [`Preview`].
    preview: Option<Preview>,
    /// The settings menu inside the game.
    menu: Menu,
    /// The window covers a monitor without a frame or a display mode of its own (borderless):
    /// the settings that chose the monitor, to cover it again when the desktop changes.
    covers: Option<DisplaySettings>,
    /// HDR: what Windows says of the window's screen while the game runs (nothing says it on
    /// Linux).
    screen_watch: Option<ScreenWatch>,
    /// What kind of window the game started with (see [`App::place`]).
    shape: WindowShape,
}

/// The kind of window the game is drawn in, fixed at its start.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum WindowShape {
    /// Framed, at the settings' size.
    Framed,
    /// Covering a monitor as it is (borderless).
    Covering,
    /// Covering a monitor switched to the settings' mode (fullscreen), or as it is, where it
    /// would not take the mode or had it already.
    Fullscreen,
}

/// HDR: asks Windows about the window's screen on a thread of its own, about once a second (the
/// question takes a few milliseconds, which would hold a picture up).
struct ScreenWatch {
    asks: std::sync::mpsc::Sender<String>,
    answers: std::sync::mpsc::Receiver<Option<sb4_look::hdr::Screen>>,
    /// An answer is on its way.
    waiting: bool,
    /// An answer unlike what the screen said before, and how many in a row have given it (see
    /// [`App::follow_screen`]).
    once: Option<(sb4_look::hdr::Screen, u32)>,
}

impl ScreenWatch {
    fn start() -> Option<ScreenWatch> {
        let (asks, asked) = std::sync::mpsc::channel::<String>();
        let (says, answers) = std::sync::mpsc::channel();
        std::thread::Builder::new()
            .name("hdr screen".into())
            .spawn(move || {
                while let Ok(device) = asked.recv() {
                    // (Timed for the frame log: Windows answers it under a lock of its display
                    // settings, which other calls into the window system may wait for.)
                    let asking = sb4_perf::timing();
                    let screen = sb4_look::hdr::screen(&device);
                    sb4_perf::slow("HDR screen asked about", asking);
                    if says.send(screen).is_err() {
                        break;
                    }
                }
            })
            .ok()?;
        Some(ScreenWatch { asks, answers, waiting: false, once: None })
    }
}

impl Drop for App {
    /// The headset's session and images go before the Vulkan device they were made on, once
    /// the GPU is done with them.
    fn drop(&mut self) {
        if self.vr.is_some() {
            let _ = self.renderer.wait_idle();
            self.vr = None;
        }
    }
}

/// Development aid, `SB4_VR_PREVIEW=<theme>` with `--dump-frames`: with no headset, the
/// theater room is drawn every two seconds as the left eye would see it from the seat, turned
/// 30° further each time, and written out as `room-NNNNNN.png` beside the frame dumps.
/// `SB4_VR_PREVIEW_STEP=<degrees>[,<milliseconds>[,<first degrees>[,<pitch degrees>[,<half view
/// degrees>]]]]` sets the turn between pictures, the time between them, the first picture's turn,
/// how far the eye looks up and half the width of the view (50 unless given; less looks closer):
/// small steps close together show what flickers as the head moves.
/// `SB4_VR_PREVIEW_AT=<right>,<up>,<back>` puts the eye that many metres from the seat (as a
/// headset's position is counted: back is away from where the seat faces), to look at one thing
/// from where the game's own camera saw it.
struct Preview {
    room: crate::room::Room,
    next: Instant,
    turns: u32,
    step: PreviewStep,
    at: [f32; 3],
}

/// How the preview's pictures follow one another.
#[derive(Clone, Copy, Debug, PartialEq)]
struct PreviewStep {
    turn_degrees: f32,
    every: Duration,
    first_degrees: f32,
    pitch_degrees: f32,
    half_wide_degrees: f32,
}

impl PreviewStep {
    const DEFAULT: PreviewStep =
        PreviewStep { turn_degrees: 30.0, every: Duration::from_secs(2), first_degrees: 0.0, pitch_degrees: -10.0, half_wide_degrees: 50.0 };

    /// From `SB4_VR_PREVIEW_STEP`'s text; what is left out or unreadable keeps its default.
    fn parse(text: &str) -> PreviewStep {
        let mut parts = text.split(',').map(|p| p.trim().parse::<f32>().ok().filter(|v| v.is_finite()));
        let mut next = || parts.next().flatten();
        let d = Self::DEFAULT;
        // Turns within ten times round: beyond that the sum of many steps is no angle any more.
        let turn = |degrees: f32| degrees.clamp(-3600.0, 3600.0);
        PreviewStep {
            turn_degrees: next().map_or(d.turn_degrees, turn),
            every: next().map_or(d.every, |ms| Duration::from_millis(ms.clamp(0.0, 60_000.0) as u64)),
            first_degrees: next().map_or(d.first_degrees, turn),
            pitch_degrees: next().unwrap_or(d.pitch_degrees).clamp(-89.0, 89.0),
            half_wide_degrees: next().unwrap_or(d.half_wide_degrees).clamp(1.0, 60.0),
        }
    }
}

impl Preview {
    const SIZE: (u32, u32) = (1600, 900);

    fn from_env(options: &Options, renderer: &mut Renderer) -> Option<Preview> {
        let theme = sb4_settings::VrTheme::from(std::env::var("SB4_VR_PREVIEW").ok()?);
        if let Err(e) = renderer.set_eyes(Some(Self::SIZE)) {
            eprintln!("[vr-preview] {e}");
            return None;
        }
        eprintln!("[vr-preview] drawing the {} theme", theme.label());
        let step = std::env::var("SB4_VR_PREVIEW_STEP").map_or(PreviewStep::DEFAULT, |text| PreviewStep::parse(&text));
        let at = std::env::var("SB4_VR_PREVIEW_AT").map_or([0.0; 3], |text| Self::place(&text));
        Some(Preview { room: crate::room::Room::new(options.game_files.clone(), theme, options.hd_keys.clone(), options.settings.texture_pack.clone()), next: Instant::now(), turns: 0, step, at })
    }

    /// From `SB4_VR_PREVIEW_AT`'s text: three numbers of metres, each within a kilometre;
    /// what is left out or unreadable is 0.
    fn place(text: &str) -> [f32; 3] {
        let mut parts = text.split(',').map(|p| p.trim().parse::<f32>().ok().filter(|v| v.is_finite()).map_or(0.0, |v| v.clamp(-1000.0, 1000.0)));
        [0; 3].map(|_| parts.next().unwrap_or(0.0))
    }

    /// The left eye `at` metres from the seat, turned `turns` steps to the left and looking a
    /// little down.
    fn view(turns: u32, step: &PreviewStep, at: [f32; 3]) -> sb4_xr::View {
        let yaw = (step.first_degrees + turns as f32 * step.turn_degrees).to_radians();
        let pitch = step.pitch_degrees.to_radians();
        let (sy, cy) = (yaw / 2.0).sin_cos();
        let (sp, cp) = (pitch / 2.0).sin_cos();
        let half_wide = step.half_wide_degrees.to_radians();
        let half_high = (half_wide.tan() * Self::SIZE.1 as f32 / Self::SIZE.0 as f32).atan();
        sb4_xr::View {
            pose: sb4_xr::Posef {
                orientation: sb4_xr::Quaternionf { x: cy * sp, y: cp * sy, z: -sy * sp, w: cy * cp },
                position: sb4_xr::Vector3f { x: at[0] - 0.032, y: at[1], z: at[2] },
            },
            fov: sb4_xr::Fovf { angle_left: -half_wide, angle_right: half_wide, angle_up: half_high, angle_down: -half_high },
        }
    }
}

/// The settings menu inside the game (see [`crate::settings_menu`]), opened with F2 or by
/// holding both sticks pressed: what changes is in effect at once where the running game can
/// change it, and saved to the settings file (the rest is for the next start, and the menu
/// says so).
struct Menu {
    menu: SettingsMenu,
    /// The settings file, and its settings as last read or changed here: what the menu opens
    /// on (with, in a headset, the session's VR settings, the ones in effect).
    file: Option<std::path::PathBuf>,
    settings: Settings,
    /// Closed with a button still held: the game hears nothing until it is let go, so the
    /// press that closed the menu does not reach the game too.
    quiet: bool,
    /// When the controls are next read (at most every [`MENU_POLL`]: the window's loop runs far
    /// more often at an uncapped frame rate).
    next_poll: Instant,
    /// The program around the window: it applies what is its own, and knows the sound.
    host: Option<std::sync::Arc<dyn crate::MenuHost>>,
    audio_devices: Vec<String>,
    audio_status: (bool, String),
    /// When the sound's state is next asked for.
    next_status: Instant,
    /// What the frame-rate cap is worked out from, and whether frame dumps set the pace.
    refresh_rate: Option<u32>,
    /// When the window is next put where the settings say, after a change to the monitor, the
    /// resolution or the refresh rate (see [`PLACE_AFTER`]).
    place_at: Option<Instant>,
    /// The frame-rate cap (and the custom one) and vsync in effect, which the command line may
    /// have set.
    paced: (sb4_settings::FramerateCap, u32, sb4_settings::Vsync),
    in_vr: bool,
    dumping: bool,
    /// A change not yet written to the file: the settings before it and after it. Changes
    /// that follow each other closely (a slider being dragged) are written together.
    unsaved: Option<(Settings, Settings)>,
    /// When the file is next written, if there is something to write; and whether the last
    /// try failed (it is tried again, and said once).
    next_save: Instant,
    save_failed: bool,
    /// Development aid, `SB4_MENU_KEYS`: presses to make, each so long after the menu first
    /// opened; and when that was.
    script: Script,
    script_start: Option<Instant>,
    /// The scripted press last written to the log, while it is held.
    script_said: Option<Nav>,
    /// Development aid, `SB4_MENU_TOGGLE=<seconds>,...`: the menu is opened or closed (as F2
    /// does) at each of these times after the window opened, soonest last.
    toggles: Vec<Instant>,
    /// When the game holds still or is silent, and what was last asked of it; and since when
    /// it has held still.
    hold: Hold,
    still_since: Option<Instant>,
    /// Quit Game or Restart Game was confirmed: the game stays held until the window closes.
    leaving: bool,
    /// How many times its own speed the game runs at now: more than 1 while the fast-forward
    /// input is held. And the development aid that holds it (`SB4_FAST`), with when the
    /// window opened.
    speed: u32,
    fast_script: FastScript,
    opened: Instant,
    /// The gamepad's fast-forward button, when it is a stick's click: held on its own (the two
    /// together open the settings menu). And the headset's controllers' fast-forward, as last
    /// read from them (their own reading guards it the same way).
    pad_alone: sb4_input::StickAlone,
    vr_fast_forward: bool,
    /// The menu's screen changed since a frame was last shown: with the game held still, the
    /// frame is drawn again for it.
    stale: bool,
    /// What Windows says of the window's screen's HDR: how bright it shows SDR white (what
    /// "automatic" paper white is) and how bright the screen says it gets (automatic max
    /// brightness).
    screen: Option<sb4_look::hdr::Screen>,
    /// The window was opened only for the HDR calibration: when the menu closes, however it
    /// does, the program ends.
    only_calibration: bool,
}

/// `SB4_MENU_TOGGLE`'s times, as seconds after `start`, soonest last; what cannot be read is
/// left out.
fn toggle_times(text: &str, start: Instant) -> Vec<Instant> {
    let mut seconds: Vec<f64> = text.split(',').filter_map(|t| t.trim().parse::<f64>().ok()).filter(|t| (0.0..=86_400.0).contains(t)).collect();
    seconds.sort_by(|a, b| b.total_cmp(a));
    seconds.into_iter().map(|t| start + Duration::from_secs_f64(t)).collect()
}

/// HDR: how the signal becomes light and how bright added light is, as `display` has them, on
/// `screen` (how bright Windows shows SDR white there, and the brightest the screen says it
/// shows: the automatic paper white and max brightness).
fn tone_of(display: &sb4_settings::DisplaySettings, screen: Option<sb4_look::hdr::Screen>) -> (crate::hdr::Tone, f32) {
    let peak = display.max_brightness(screen.and_then(|s| s.peak));
    let paper = display.paper_white(screen.and_then(|s| s.sdr_white));
    // (The automatic midpoint puts the world's white at paper white as shown: never past the
    // peak, as the interface's is not.)
    let (midpoint, highlights, saturation) = display.hdr_tone(paper.min(peak));
    let tone = crate::hdr::Tone::new(peak, paper, midpoint, highlights, saturation)
        .with_shadows(display.hdr_black_level as f32 / 100.0)
        .with_sustained(screen.and_then(|s| s.full_frame));
    // The glow strength is a share of light: the signal it multiplies is gamma encoded.
    (tone, (display.hdr_glow as f32 / 100.0).powf(1.0 / crate::hdr::GAMMA))
}

/// The HDR settings that change how the picture is turned into light, for telling a change.
fn tone_settings(d: &sb4_settings::DisplaySettings) -> (u32, u32, u32, u32, u32, u32, i32) {
    (d.hdr_paper_white, d.hdr_peak, d.hdr_midpoint, d.hdr_highlights, d.hdr_saturation, d.hdr_glow, d.hdr_black_level)
}

/// How often the settings menu reads the controls.
const MENU_POLL: Duration = Duration::from_millis(5);
/// Changes made in the menu are written to the settings file at most this often while they
/// keep coming, and when the menu closes.
const MENU_SAVE: Duration = Duration::from_millis(100);
/// A write that failed (the launcher was writing the file just then) is tried again after this.
const MENU_SAVE_AGAIN: Duration = Duration::from_secs(1);
/// How often the menu asks how the sound is doing while it is open.
const MENU_STATUS: Duration = Duration::from_millis(250);

/// The menu's interface sounds, played by the program around the window over the game's own
/// sound; unheard without one.
struct MenuSounds<'a>(Option<&'a dyn crate::MenuHost>);

impl sb4_look::ui::Sounds for MenuSounds<'_> {
    fn play(&self, sound: &sb4_look::assets::Sound, level: f32) {
        if let Some(host) = self.0 {
            host.play_sound(&sound.samples, sound.rate, level);
        }
    }
}

impl Menu {
    fn new(options: &Options, in_vr: bool, max_texture_side: usize, refresh_rate: Option<u32>, hdr_active: bool, gpus: Vec<String>) -> Menu {
        let file = options.settings_file.clone();
        let settings = file.as_deref().and_then(|f| Settings::load_from(f).ok()).unwrap_or_default();
        // The launcher's look, from the same files and overrides the launcher reads.
        let overrides = match &file {
            Some(f) => sb4_look::assets::ThemeOverrides::load(&f.with_file_name(sb4_look::assets::THEME_FILE_NAME)),
            None => sb4_look::assets::ThemeOverrides::default(),
        };
        let look = LookFiles { files: options.game_files.clone(), hd_pack: options.settings.hd_pack.clone(), overrides };
        // The VR page is for the headset alone. Development aid, `SB4_VR_MENU`: the menu as
        // the headset has it, without one, and open from the start, to see it in frame dumps.
        let as_headset = std::env::var_os("SB4_VR_MENU").is_some();
        // A game started to calibrate HDR shows the settings as if HDR were on in them.
        let mut started_with = settings.clone();
        started_with.display.hdr |= options.hdr_calibration && hdr_active;
        let running = Running {
            settings: started_with,
            vr_page: in_vr || as_headset,
            in_headset: in_vr,
            hd_pack: options.hd_pack_built,
            texture_pack_files: options.texture_pack_files,
            texture_dump: file.as_deref().map(Settings::texture_dump_dir).unwrap_or_default(),
            hdr_active,
            screen: None,
            gpus,
            kits: Default::default(),
        };
        let menu = SettingsMenu::new(running, Some(look), max_texture_side);
        let now = Instant::now();
        let mut menu = Menu {
            menu,
            file,
            settings,
            quiet: false,
            next_poll: now,
            host: options.menu_host.as_ref().map(|host| host.0.clone()),
            audio_devices: Vec::new(),
            audio_status: (false, String::new()),
            next_status: now,
            refresh_rate,
            place_at: None,
            paced: (options.settings.frame_cap, options.settings.frame_cap_custom, options.settings.vsync),
            in_vr,
            dumping: options.settings.dump.is_some(),
            unsaved: None,
            next_save: now,
            save_failed: false,
            script: std::env::var("SB4_MENU_KEYS").map(|text| Script::new(&text)).unwrap_or_default(),
            script_said: None,
            script_start: None,
            toggles: std::env::var("SB4_MENU_TOGGLE").map(|text| toggle_times(&text, now)).unwrap_or_default(),
            hold: Hold::new(sb4_settings::InBackground::default(), options.settings.dump.is_some() || options.background),
            still_since: None,
            leaving: false,
            speed: 1,
            fast_script: std::env::var("SB4_FAST").map(|text| FastScript::new(&text)).unwrap_or_default(),
            opened: now,
            pad_alone: sb4_input::StickAlone::default(),
            vr_fast_forward: false,
            stale: false,
            screen: None,
            only_calibration: options.hdr_calibration,
        };
        menu.hold.in_background = menu.settings.play.in_background;
        // Development aid, `SB4_MENU=<page>`: open from the start on that page (`display`,
        // `graphics`, `audio`, `controls`; anything else: the first).
        let page = std::env::var("SB4_MENU").ok();
        if let Some(tab) = page.as_deref().and_then(Tab::from_name) {
            menu.menu.start_on(tab);
        }
        if options.hdr_calibration {
            menu.menu.start_calibration();
        }
        if as_headset || page.is_some() || options.hdr_calibration {
            menu.menu.toggle(&menu.settings.clone());
        }
        menu
    }

    /// As the menu opens: takes the settings file as it is now (the launcher may have changed
    /// it) with what is in effect where the file is not what counts: in a headset the
    /// session's VR settings, and the FPS counter as F3 left it; and asks which sound devices
    /// there are.
    fn refresh(&mut self, vr: Option<&Vr>, renderer: &Renderer) {
        if let Some(read) = self.file.as_deref().and_then(|f| Settings::load_from(f).ok()) {
            self.settings = read;
        }
        if let Some(vr) = vr {
            self.settings.vr = vr.settings.clone();
        }
        self.settings.graphics.performance_overlay = renderer.overlay_mode();
        if let Some(host) = &self.host {
            self.audio_devices = host.audio_devices();
            self.audio_status = host.audio_status();
        }
    }

    /// F2: opens or closes it.
    fn toggle(&mut self, vr: Option<&mut Vr>, renderer: &Renderer) {
        let was_open = self.menu.is_open();
        if !was_open && !self.menu.is_pending() {
            self.refresh(vr.as_deref(), renderer);
        }
        self.menu.toggle(&self.settings);
        if was_open {
            // Closed: what it changed is written now, and the game hears nothing of what is
            // still held.
            self.save(vr);
            self.quiet = true;
            if self.only_calibration {
                self.end_calibration();
            }
        }
        // Drawn (or hidden) at the next step, straight away.
        self.next_poll = Instant::now();
        sb4_input::menu_open(self.menu.is_open() || self.quiet);
    }

    /// Holds the game still, lets it go on, or fades its sound, as the menu, the window's
    /// focus and the player's choice for the background now ask. `picture`: a frame of the
    /// game is there to draw the menu over; until one is, the menu does not hold the game
    /// (it could not be seen, and nothing would ever come to show it on).
    fn settle(&mut self, picture: bool) {
        // (A game started only for the HDR calibration goes on under it: its picture is what
        // the calibration is seen on.)
        self.hold.menu = (self.menu.is_open() && picture && !self.only_calibration) || self.leaving;
        self.hold.focused = FOCUSED.with(|f| f.get());
        self.hold.in_background = self.settings.play.in_background;
        if let Some(held) = self.hold.settle() {
            // Silent first: the fade plays out of what is queued while the clock stands.
            if let Some(host) = &self.host {
                host.hush(held.hushed);
            }
            // The rumble needs nothing here: it stops by itself while the menu is open or the
            // window is behind another (see `sb4_input::rumbling`).
            // The input host first: once the clock goes on, the game may read straight away.
            sb4_input::hold_changed();
            sb4_runtime::clock::set_held(held.still);
            match (held.still, self.still_since.take()) {
                (true, since) => {
                    self.still_since = since.or_else(|| Some(Instant::now()));
                    eprintln!("[hold] the game holds still ({})", if self.hold.menu { "the settings menu is open" } else { "its window is in the background" });
                }
                (false, Some(since)) => eprintln!("[hold] the game goes on after {:.2} s", since.elapsed().as_secs_f64()),
                (false, None) => {}
            }
            if !held.still {
                eprintln!("[hold] the game's sound is {}", if held.hushed { "off while its window is in the background" } else { "on" });
            }
        }
    }

    /// A window opened only for the HDR calibration has nothing left to show: it closes.
    fn end_calibration(&self) {
        wake(Wake::Close);
    }

    /// Reads what is held (with the headset's controllers' `vr_nav`) and the mouse, does what
    /// they ask, and gives the renderer the screen to show.
    fn step(&mut self, renderer: &mut Renderer, mut vr: Option<&mut Vr>, vr_nav: Nav, pace: &mut Pace) {
        let now = Instant::now();
        if now < self.next_poll {
            return;
        }
        let picture = pace.has_picture();
        while self.toggles.last().is_some_and(|at| now >= *at) {
            self.toggles.pop();
            self.toggle(vr.as_deref_mut(), renderer);
        }
        self.next_poll = now + MENU_POLL;
        // The game's button prompts follow the device in use and its bindings.
        crate::prompts::follow_input();
        for pointer in MENU_POINTER.with(|p| std::mem::take(&mut *p.borrow_mut())) {
            self.menu.pointer(pointer);
        }
        let was_open = self.menu.is_open();
        if was_open && self.script_start.is_none() {
            self.script_start = Some(now);
        }
        let scripted = self.script_start.map_or(Nav::default(), |start| self.script.nav(now.duration_since(start), now));
        let nav = sb4_input::nav().or(vr_nav).or(scripted);
        // The Controls page shows what is held; the Audio page how the sound is doing.
        let (held, pad) = if was_open { (sb4_input::held(), sb4_input::pad()) } else { (Vec::new(), None) };
        if was_open
            && now >= self.next_status
            && let Some(host) = &self.host
        {
            self.next_status = now + MENU_STATUS;
            self.audio_status = host.audio_status();
        }
        // Laid out for the sharpest place it is drawn: the window or the headset's screen.
        let aspect = PICTURE_ASPECT.get().copied().unwrap_or(16.0 / 9.0) as f32;
        let pixels_per_point = renderer.menu_pixels_per_point().unwrap_or(1.0);
        let world = World {
            current: &self.settings,
            shape: Shape { aspect, pixels_per_point },
            held: &held,
            pad,
            audio_devices: &self.audio_devices,
            audio_status: (self.audio_status.0, &self.audio_status.1),
            sounds: &MenuSounds(self.host.as_deref()),
        };
        let update = self.menu.update(nav, now, &world);
        if scripted != Nav::default() && self.script_said != Some(scripted) {
            eprintln!("[menu] SB4_MENU_KEYS: {scripted:?} -> {}", self.menu.whereabouts());
        }
        self.script_said = (scripted != Nav::default()).then_some(scripted);
        sb4_input::menu_read();
        if let Some(frame) = update.frame {
            renderer.set_menu(frame);
            self.stale = true;
        }
        // Opened by itself (both sticks held long enough, or its look was read at last): it
        // works on the settings as they are now, before anything in it is changed.
        if !was_open && self.menu.is_open() {
            self.refresh(vr.as_deref(), renderer);
            self.menu.set_current(&self.settings);
        }
        for effect in update.effects {
            match effect {
                Effect::Changed { before, after } => {
                    self.apply(&before, &after, renderer, vr.as_deref_mut(), pace);
                    // Written with the changes that follow closely: from before the first.
                    let from = self.unsaved.take().map_or(*before, |(first, _)| first);
                    self.settings = *after;
                    self.unsaved = Some((from, self.settings.clone()));
                }
                Effect::Recenter => {
                    if let Some(vr) = vr.as_deref_mut() {
                        vr.session.recenter();
                    }
                }
                Effect::ReloadTexturePack => {
                    if let Some(host) = &self.host {
                        host.reload_texture_pack(&self.settings);
                    }
                }
                // As closing the window does, once this is done: the window is in use here.
                // To restart, the game is then started again (see `shutdown`).
                Effect::Quit | Effect::Restart => {
                    sb4_perf::closing("Quit or Restart chosen");
                    self.leaving = true;
                    RESTART.with(|r| r.set(effect == Effect::Restart));
                    wake(Wake::Close);
                }
            }
        }
        if self.unsaved.is_some() && ((was_open && !self.menu.is_open()) || now >= self.next_save) {
            self.save(vr.as_deref_mut());
        }
        // Once the changes have stopped, and no mouse button holds a slider.
        if self.place_at.is_some_and(|at| now >= at) && MOUSE_HELD.with(|m| m.get()) == 0 {
            self.place_at = None;
            wake(Wake::Place);
        }
        if self.only_calibration && was_open && !self.menu.is_open() {
            self.end_calibration();
        }
        // Closing it, or holding both sticks to open or close it: the game hears none of that
        // hold, nor the buttons let go after it.
        if (was_open && !self.menu.is_open()) || nav.both_sticks {
            self.quiet = true;
        }
        if self.quiet && nav == Nav::default() && MOUSE_HELD.with(|m| m.get()) == 0 {
            self.quiet = false;
        }
        // The game hears nothing while it is open, and holds still.
        sb4_input::menu_open(self.menu.is_open() || self.quiet);
        MENU_SHOWN.with(|m| m.set(self.menu.is_open()));
        self.settle(picture);
        self.fast_forward(now, pace);
    }

    /// Runs the game faster while the fast-forward input is held (and the menu is closed):
    /// the guest's clock runs that many times as fast, so its tick, its animations and its
    /// sound all do; the window shows one frame in so many, and the sound output plays that
    /// share of the sound.
    fn fast_forward(&mut self, now: Instant, pace: &mut Pace) {
        let input = &self.settings.input;
        let bound = input.fast_forward_key.0.is_some() || input.fast_forward_button.0.is_some();
        let held = if self.menu.is_open() || self.quiet || self.leaving {
            false
        } else if !self.fast_script.is_empty() {
            self.fast_script.held(now.duration_since(self.opened).as_secs_f64())
        } else {
            let at = now.duration_since(self.opened).as_nanos() as i64;
            let alone = &mut self.pad_alone;
            let pad_held = |button| {
                let pad = sb4_input::pad();
                let this = pad.as_ref().is_some_and(|pad| pad.is_held(button, input.trigger_threshold));
                match other_stick(button) {
                    Some(other) => alone.read(this, pad.as_ref().is_some_and(|pad| pad.button(other)), at),
                    None => this,
                }
            };
            // Read only where something is bound: the gamepads are not asked for nothing.
            (bound && fast_forward_held(input, &sb4_input::held(), pad_held)) || self.vr_fast_forward
        };
        let speed = if held {
            self.settings.play.fast_forward_speed.max(1)
        } else if crate::booting() {
            crate::BOOT_SPEED
        } else {
            1
        };
        if speed != self.speed {
            self.speed = speed;
            sb4_runtime::clock::set_speed(speed * sb4_runtime::clock::NORMAL_SPEED);
            if let Some(host) = &self.host {
                host.fast_forward(speed);
            }
            pace.fast = speed > 1;
            eprintln!("[fast-forward] {}", if speed > 1 { format!("the game runs at {speed}x") } else { "the game runs at its own speed again".into() });
        }
    }

    /// Puts in effect what of a change the running game can take: the controls, the frame-rate
    /// cap, vsync and frames between the game's own, the FPS counter, the internal resolution
    /// and the filtering here; the monitor, the window's size and the fullscreen mode a little
    /// later (see [`App::place`]); in a headset the VR settings; the HUD's placement, the sound,
    /// the texture packs through the program around the window. The window's mode, the aspect
    /// ratio, anti-aliasing and the rest the menu says so of wait for the next start.
    fn apply(&mut self, before: &Settings, after: &Settings, renderer: &mut Renderer, vr: Option<&mut Vr>, pace: &mut Pace) {
        let place = |d: &sb4_settings::DisplaySettings| (d.monitor, d.monitor_name.clone(), d.monitor_id.clone(), d.width, d.height, d.refresh_rate);
        if place(&after.display) != place(&before.display) && !self.in_vr {
            self.place_at = Some(Instant::now() + PLACE_AFTER);
        }
        if after.vr != before.vr
            && let Some(vr) = vr
        {
            vr.apply(after.vr.clone(), renderer);
        }
        if after.input != before.input {
            sb4_input::configure(after.input.clone());
        }
        let (now, was) = (&after.graphics, &before.graphics);
        if now.performance_overlay != was.performance_overlay {
            renderer.set_overlay(now.performance_overlay);
        }
        if (now.internal(), now.anisotropy, now.texture_filter) != (was.internal(), was.anisotropy, was.texture_filter)
            && let Err(e) = renderer.set_quality(now.internal().0, now.internal().1, now.anisotropy, now.texture_filter)
        {
            eprintln!("[menu] the new filtering could not be put in effect: {e}");
        }
        // HDR's brightness settings: at once (HDR itself is for the next start).
        if tone_settings(&after.display) != tone_settings(&before.display) {
            let (tone, glow) = tone_of(&after.display, self.screen);
            renderer.set_tone(tone, glow);
        }
        if now.reflex != was.reflex {
            renderer.set_reflex(now.reflex);
        }
        if now.upscale_quality != was.upscale_quality {
            renderer.set_upscale_quality(now.upscale_quality);
        }
        if now.sharpening != was.sharpening {
            renderer.set_sharpening(now.sharpening as f32 / 100.0);
        }
        if now.console_line_blend != was.console_line_blend {
            renderer.set_line_blend(now.console_line_blend);
        }
        renderer.set_path_tracing(crate::PathTracing::of(now));
        // In a headset the window never waits for the monitor: it would hold the headset up.
        if now.vsync != was.vsync && !self.in_vr {
            let aspect = PICTURE_ASPECT.get().copied().unwrap_or(crate::NATIVE_ASPECT);
            renderer.set_shape(aspect, now.vsync);
        }
        if (now.framerate_cap, now.framerate_custom, now.vsync) != (was.framerate_cap, was.framerate_custom, was.vsync) {
            self.paced = (now.framerate_cap, now.framerate_custom, now.vsync);
            pace.min_interval = frame_interval(now.framerate_cap, now.framerate_custom, now.vsync, self.refresh_rate, VSYNC_MARGIN);
        }
        // Dumped frames are the game's own, whatever the settings say; and with frame
        // generation, the swapchain makes the pictures between.
        if now.frame_interpolation != was.frame_interpolation && !self.dumping {
            pace.interpolate = now.frame_interpolation && !renderer.generates_frames();
            pace.left_to_generation = now.frame_interpolation && renderer.generates_frames();
        }
        if let Some(host) = &self.host {
            host.apply(before, after);
        }
    }

    /// Writes the change not yet written into the settings file: only what was changed, so
    /// everything else in the file stays as it is (the launcher may have written it since).
    /// A write that fails (the launcher may be writing the file just then) is kept and tried
    /// again a little later.
    fn save(&mut self, vr: Option<&mut Vr>) {
        let Some((before, after)) = self.unsaved.take() else { return };
        self.next_save = Instant::now() + MENU_SAVE;
        let Some(file) = &self.file else { return };
        let written = match Settings::load_from(file) {
            Ok(settings) => Ok(settings),
            Err(_) if !file.exists() => Ok(Settings::default()),
            // Damaged: reading it again will not mend it. What it held is kept beside it.
            Err(SettingsError::Parse(_)) => {
                Settings::keep_unreadable(file);
                Ok(before.clone())
            }
            Err(e) => Err(format!("the settings file could not be read: {e}")),
        }
        .and_then(|mut settings| {
            settings.apply_changes(&before, &after).and_then(|()| settings.save_to(file)).map_err(|e| e.to_string())?;
            Ok(settings)
        });
        match written {
            Ok(settings) => {
                self.save_failed = false;
                self.menu.set_unsaved(false);
                // Where the file now says of VR what is in effect, there is nothing in it for
                // the headset to follow. (If the launcher wrote other VR settings meanwhile,
                // they are in the file still, and the headset takes them in as it would have.)
                if let Some(vr) = vr
                    && settings.vr == vr.settings
                {
                    vr.saw_settings_file();
                }
            }
            Err(e) => {
                if !std::mem::replace(&mut self.save_failed, true) {
                    eprintln!("[menu] the settings were not saved (trying again): {e}");
                }
                self.menu.set_unsaved(true);
                self.unsaved = Some((before, after));
                self.next_save = Instant::now() + MENU_SAVE_AGAIN;
            }
        }
    }
}

impl Drop for Menu {
    /// The game ends with a change still to be written.
    fn drop(&mut self) {
        self.save(None);
    }
}

/// What [`App::vr_frame`] did.
#[cfg(not(target_os = "macos"))]
enum VrStep {
    /// Drew a frame for the headset (the runtime set the pace).
    Drew,
    /// The headset is not showing the game yet: wait a little for it.
    Idle,
    /// The headset's runtime ended the session: quit.
    Exit,
    /// Drawing failed.
    Failed(String),
}

/// The game frames being drawn between, and when.
struct Pace {
    /// Draw frames between the game's own.
    interpolate: bool,
    /// They were wanted, and left to frame generation: drawn again should it stop.
    left_to_generation: bool,
    /// The least time between two frames drawn between the game's own (the frame-rate cap).
    min_interval: Option<Duration>,
    /// And at least this while the scene is path traced and pictures are made between those that
    /// are (`Renderer::traces_some`): one for each of the screen's refreshes. More, which the screen
    /// would not show, took the card from the next traced one, and the game waited for that.
    /// Where every picture shown is traced (`Renderer::traces_every`), half the time between game
    /// frames: one between each two.
    between_traced: Option<Duration>,
    /// How many pictures' cost must fit between game frames for frames between to come back (see
    /// [`Pace::keep_up`]): four, where a picture between costs less than one drawn as it came,
    /// and [`TRACED_BACK`] where each is traced, which costs as much.
    back_pictures: f64,
    /// The game frame before the one being shown, the one being shown, and how their draws pair.
    before: Option<Arc<Frame>>,
    current: Option<Arc<Frame>>,
    pairing: Option<Pairing>,
    /// Matches the draws of a frame that waits for its turn with those of `current`.
    pairer: Pairer,
    /// When drawing towards `current` started, and the time between it and the frame before
    /// (the console's, or a running average), in seconds.
    arrived: Instant,
    period: f64,
    /// When the console would show `current`.
    current_due: Option<Instant>,
    /// A game frame that came before its time to start (see [`Pace::start_time`]): the frame,
    /// that time and when it came.
    held: Option<(Arc<Frame>, Instant, Instant)>,
    /// How long before the console would show them the latest game frames came, in seconds
    /// (negative: after).
    leads: VecDeque<f64>,
    /// `current` has been shown in full: nothing to draw until the next game frame.
    settled: bool,
    /// `current` was last drawn as the game made it (shown or not), not blended: its
    /// framebuffer copies are then the game's own, for the next game frame to read.
    exact: bool,
    /// `current` has been drawn at all, blended or not.
    drawn: bool,
    /// Development aid: draw each game frame once, this share of the way from the one before.
    fixed: Option<f32>,
    /// The last frame received was not shown: a game frame cut in two. Its second part cannot
    /// be drawn again on its own.
    split: bool,
    /// When the frame-rate cap next lets a frame be shown.
    next_show: Instant,
    /// The game is fast-forwarded: its frames are drawn as they come, and one is shown about
    /// as often as at its own speed; and when one may next be shown.
    fast: bool,
    next_fast_show: Instant,
    /// Fast-forwarded, the last game frame was drawn and not shown (one was shown a moment
    /// before): if no other comes, it is shown when its turn does.
    fast_unshown: bool,
    /// The last game frame, when it is not `current` (drawn as it came, not blended) and came
    /// whole: kept to draw again under the settings menu while the game is held still. A frame
    /// cut in parts is not kept: its parts cannot be drawn again as they were the first time.
    whole: Option<Arc<Frame>>,
    /// Motion vectors for an upscaler (see [`Renderer::set_motion`]): where between `before` and
    /// `current` the picture shown last was (0: `before` itself, below 0: further back, as
    /// game frames come on); without drawing between game frames, the game frame shown last;
    /// and the blocks of the picture shown before the one being drawn.
    shown_at: Option<f32>,
    shown_frame: Option<Arc<Frame>>,
    /// `shown_frame` came whole and was drawn as it came: it is the one drawn again under the
    /// settings menu, `whole` being empty then (see [`App::draw_again`]).
    shown_whole: bool,
    motion_blocks: Vec<Blocks>,
    /// Drawing does not keep up with the game for frames between its own (see [`Pace::keep_up`]):
    /// its frames are drawn as they come, as without frame interpolation; how many game frames
    /// in a row have said otherwise, and how many there have been since it last changed; and how
    /// many in a row bring frames between back.
    behind: bool,
    turning: u32,
    since_turn: u32,
    again_after: u32,
    /// Behind, when the console would have shown the last game frame drawn as it came.
    behind_due: Option<Instant>,
}

/// How the camera moved between the two game frames `pairing` is of, which carries over to the next
/// for things with no partner there.
fn camera_before(pairing: &Option<Pairing>) -> Option<Motion> {
    pairing.as_ref().filter(|p| !p.cut).and_then(|p| p.camera)
}

/// The draws' register blocks of `current` as the game made them.
fn own_blocks(current: &Frame, out: &mut Vec<Blocks>) {
    out.clear();
    out.extend(current.commands.iter().map(|c| match c {
        Command::Draw(d) => d.blocks,
        _ => Blocks::default(),
    }));
}

/// For motion vectors: has `between` carry the picture shown before it, `shown_at` of the way
/// from its frame before, and puts that picture's blocks in `out`. Returns whether the upscaler
/// is to forget the pictures before: there is none to go by, the camera cut, or it was too long
/// ago (then `out` has the frame's own: nothing moved).
fn motion_from(between: &mut Between, shown_at: Option<f32>, out: &mut Vec<Blocks>) -> bool {
    between.shown = shown_at.filter(|t| !between.pairing.cut && (-1.5..=1.0).contains(t));
    match between.shown {
        Some(_) => between.shown_blocks(out),
        None => own_blocks(between.current, out),
    }
    between.shown.is_none()
}

impl Pace {
    fn new(interpolate: bool, min_interval: Option<Duration>, fixed: Option<f32>) -> Pace {
        Pace {
            interpolate,
            left_to_generation: false,
            min_interval,
            between_traced: None,
            before: None,
            current: None,
            pairing: None,
            pairer: Pairer::default(),
            arrived: Instant::now(),
            period: GAME_PERIOD,
            current_due: None,
            held: None,
            leads: VecDeque::with_capacity(LEAD_SAMPLES),
            settled: true,
            exact: true,
            drawn: true,
            fixed,
            split: false,
            next_show: Instant::now(),
            fast: false,
            next_fast_show: Instant::now(),
            fast_unshown: false,
            whole: None,
            shown_at: None,
            shown_frame: None,
            shown_whole: false,
            motion_blocks: Vec::new(),
            behind: false,
            turning: 0,
            since_turn: u32::MAX,
            again_after: KEEPS_UP_AGAIN_AFTER,
            behind_due: None,
            back_pictures: 4.0,
        }
    }

    /// A whole game frame drawn as it came for falling behind, which the console would show at
    /// `due`: the time between game frames is still the console's (as when frames between are
    /// drawn, see `draw_pending`), for [`Pace::keep_up`] to bring them back by.
    fn came_behind(&mut self, due: Option<Instant>) {
        let last = std::mem::replace(&mut self.behind_due, due);
        if let (Some(due), Some(last)) = (due, last)
            && let Some(gap) = due.checked_duration_since(last).map(|d| d.as_secs_f64())
            && gap > 0.0
            && gap < MAX_PERIOD
        {
            self.period = gap.max(MIN_PERIOD);
        }
    }

    /// Whether drawing keeps up with the game for frames between its own, from what a picture
    /// has cost lately (`cost`, in milliseconds, see [`Renderer::picture_cost`]; `None` where it
    /// is not measured, as without path tracing). A game frame that comes while a picture
    /// between is drawn waits for it; then the one before is drawn as the game made it (for the
    /// copies of its picture the next may read) and one between is shown: where three pictures
    /// take near the whole time between game frames, the game waits for its frames to be taken,
    /// and slows down (to 49 frames a second with path tracing at 1920x1080, a picture taking
    /// 6.2 ms of the card). Its frames are then drawn as they come, once each, until four
    /// pictures fit; some game frames in a row decide either way, and each time frames between
    /// do not keep up soon after coming back (a picture drawn as it came costs less than one
    /// between two), they wait twice as long to come back, up to a minute. Says when it changes.
    fn keep_up(&mut self, cost: Option<f32>) -> Option<bool> {
        let Some(cost) = cost.filter(|_| self.interpolate && self.fixed.is_none()) else {
            self.turning = 0;
            return std::mem::take(&mut self.behind).then_some(false);
        };
        self.since_turn = self.since_turn.saturating_add(1);
        let share = f64::from(cost) / 1000.0 / self.period;
        let turn = if self.behind { self.back_pictures * share < KEEPS_UP } else { 3.0 * share > KEEPS_UP };
        self.turning = if turn { self.turning + 1 } else { 0 };
        if self.turning < if self.behind { self.again_after } else { FALLS_BEHIND_AFTER } {
            return None;
        }
        if !self.behind {
            self.again_after =
                if self.since_turn < 2 * KEEPS_UP_AGAIN_AFTER { (2 * self.again_after).min(KEEPS_UP_AGAIN_MOST) } else { KEEPS_UP_AGAIN_AFTER };
        }
        (self.turning, self.since_turn) = (0, 0);
        self.behind = !self.behind;
        Some(self.behind)
    }

    /// A game frame drawn as it came (not blended between two) is kept: to draw again under the
    /// settings menu if it came whole, and with an upscaler (`for_motion`), as the picture
    /// before the next one, for its motion. One frame cannot be kept twice: for motion it is
    /// kept in `shown_frame` alone, and drawn again from there.
    fn keep_drawn(&mut self, frame: Arc<Frame>, whole: bool, for_motion: bool) {
        if for_motion {
            self.whole = None;
            self.shown_whole = whole;
            self.shown_frame = Some(frame);
        } else {
            self.shown_whole = false;
            self.whole = whole.then_some(frame);
        }
    }

    /// A frame of the game is there to draw again: the one being blended towards, or the last
    /// drawn as it came (kept as `whole`, or, with an upscaler, as `shown_frame`).
    fn has_picture(&self) -> bool {
        self.current.is_some() || self.whole.is_some() || (self.shown_whole && self.shown_frame.is_some())
    }

    /// When to start drawing towards `frame`, which came at `received`: as long before the
    /// console would show it as nearly all the latest frames came, so that the game finishing
    /// some frames sooner than others does not make the picture move unevenly; at once if it
    /// came later than that. Never longer after it came than the longest time between game
    /// frames: a frame said to be due much later (its clock running ahead) would otherwise
    /// hold the picture still that long.
    fn start_time(&mut self, frame: &Frame, received: Instant) -> Instant {
        // (Fast-forwarded, the game's frames come at another pace than the usual: counted, they
        // would hold the frames after it back, as they went past the 120, for seconds.)
        let (Some(due), None, false) = (frame.due, self.fixed, self.fast) else { return received };
        let lead = match due.checked_duration_since(received) {
            Some(early) => early.as_secs_f64(),
            None => -received.duration_since(due).as_secs_f64(),
        };
        if self.leads.len() >= LEAD_SAMPLES {
            self.leads.pop_front();
        }
        self.leads.push_back(lead);
        let mut sorted: Vec<f64> = self.leads.iter().copied().collect();
        sorted.sort_by(f64::total_cmp);
        // Drawn as it comes, a frame that misses its turn is shown late (nothing is drawn
        // between to carry the picture on): fewer may.
        let share = if !self.interpolate || self.behind { LEAD_SHARE_AS_IT_COMES } else { LEAD_SHARE };
        // (Not much later than the middle one: a few frames that came late after a stall would
        // otherwise hold every frame back for as long as they are counted.)
        let middle = sorted[(sorted.len() - 1) / 2];
        let usual = sorted[((sorted.len() - 1) as f64 * share) as usize].max(middle - LEAD_SPREAD).clamp(-MAX_PERIOD, MAX_PERIOD);
        let start = if usual >= 0.0 { due.checked_sub(Duration::from_secs_f64(usual)) } else { Some(due + Duration::from_secs_f64(-usual)) };
        start.map_or(received, |s| s.max(received)).min(received + Duration::from_secs_f64(MAX_PERIOD))
    }

    /// The least time from one picture shown to the next, if any.
    fn interval(&self) -> Option<Duration> {
        self.min_interval.max(self.between_traced.filter(|_| self.interpolate && !self.behind && !self.fast))
    }

    /// A frame was shown: the next may be one interval of the cap after this one was due, so
    /// waking a little late does not lower the frame rate; after a stall it starts afresh.
    fn shown_now(&mut self) {
        let Some(min) = self.interval() else { return };
        let now = Instant::now();
        let next = self.next_show + min;
        self.next_show = if next + min < now { now + min } else { next };
    }
}

/// The time between game frames is taken to be within these, in seconds.
const MIN_PERIOD: f64 = 1.0 / 120.0;
const MAX_PERIOD: f64 = 1.0 / 20.0;

/// How often a graphics device lost as the game starts is asked for again, and what Vulkan says then.
const DEVICE_TRIES: usize = 4;
const DEVICE_LOST: &str = "device has been lost";

/// With vsync, frames are capped this much above the refresh rate.
const VSYNC_MARGIN: f64 = 1.02;

/// Fast-forwarded, a frame is shown this often (a little under the console's sixtieth of a
/// second, so that a frame is not missed for coming a moment early).
const FAST_SHOW: Duration = Duration::from_millis(15);

/// The time between game frames to start from: the console's 60 a second.
const GAME_PERIOD: f64 = 1.0 / 60.0;

/// Frame interpolation is left (see [`Pace::keep_up`]) where three pictures take more than this
/// share of the time between game frames for this many game frames in a row, and taken up again
/// where four take less for this many.
const KEEPS_UP: f64 = 0.85;
const FALLS_BEHIND_AFTER: u32 = 10;
/// Where every picture shown is traced, frames between come back where three fit in this much
/// less than they are left at: a picture drawn as it came costs as much as one between, and four
/// never fit again (path tracing with no upscaler, or Ray Reconstruction as it was, every picture
/// traced, 5.2 ms a picture, left them for good).
const TRACED_BACK: f64 = 3.4;
const KEEPS_UP_AGAIN_AFTER: u32 = 120;
const KEEPS_UP_AGAIN_MOST: u32 = 3600;

/// The window's messages are looked at, input first, at least this often: game frames that come
/// as fast as they are drawn would otherwise keep it from them (and Windows, after five seconds,
/// takes the game for hung and closes it), and from the settings menu's steps between them.
const MESSAGES_EVERY: Duration = Duration::from_millis(50);

/// Game frames start this share of the latest ones later than they came (see
/// [`Pace::start_time`]), counting this many.
const LEAD_SHARE: f64 = 0.05;
const LEAD_SAMPLES: usize = 120;
/// As [`LEAD_SHARE`], for frames drawn as they come. In the levels with path tracing, the
/// game's frames came 11.9 ms before their time or more 99 times in 100, 12.2 ms 95 times: a
/// third of a millisecond later, and few are shown late.
const LEAD_SHARE_AS_IT_COMES: f64 = 0.01;
/// Game frames start at most this much later, in seconds, than the middle one of the latest
/// would (half a frame of the console's).
const LEAD_SPREAD: f64 = 0.008;

/// HDR: a screen that says it no longer knows its peak brightness is taken at its word after
/// it has said so this many times in a row, about a second apart (see [`App::follow_screen`]).
const PEAK_LOST_ANSWERS: u32 = 5;

thread_local! {
    static APP: RefCell<Option<App>> = const { RefCell::new(None) };
}

/// The picture's aspect ratio, once the window exists.
static PICTURE_ASPECT: OnceLock<f64> = OnceLock::new();

/// Ends the process with `code` after the renderer has finished with the GPU and released
/// it. Exiting while another thread is inside the Vulkan driver can leave the process unable
/// to terminate, so other threads hand the exit to the window thread.
pub fn exit(code: i32) -> ! {
    match platform::window_thread() {
        Some(thread) if thread != std::thread::current().id() => {
            wake(Wake::Exit(code));
            loop {
                std::thread::park();
            }
        }
        Some(_) => shutdown(code),
        None => std::process::exit(code),
    }
}

/// On the window thread: release the renderer, then exit; for Restart Game, with the game
/// started again once the window and the renderer are gone.
fn shutdown(code: i32) -> ! {
    // After a crash the thread that crashed may hold any lock there is: nothing is waited for but a
    // save being written. (101 is what a Rust program that panics ends with.)
    if code == 101 {
        // (A gamepad read through SDL would go on shaking.)
        sb4_input::stop_rumble_now();
        if let Some(host) = HOST.get() {
            host.before_exit();
        }
        std::process::exit(code);
    }
    sb4_perf::closing("the window is closing");
    sb4_input::stop_rumble();
    platform::leave_fullscreen();
    let app = APP.with(|app| app.try_borrow_mut().ok().and_then(|mut a| a.take()));
    let restart = RESTART.with(|r| r.get());
    let host = HOST.get();
    let mut fast = false;
    match app {
        // The program ends here, so the renderer's thousands of objects are not given back one by
        // one (which took more of a second where a level's textures are in the card): what must be
        // done is (see `Renderer::settle_for_exit`), beside the wait for a save the game is
        // writing, and the system takes the rest with the process.
        Some(mut app) if app.vr.is_none() && app.renderer.can_leave_to_exit() => {
            // The end the game sends its frames to goes, so the game does not wait for a frame to
            // be taken while it finishes what must not be cut off.
            app.frames = sync_channel(1).1;
            // The window is gone from the screen at once, not when the system has taken the
            // process apart (a tenth of a second and more, with the card's memory in it).
            app.platform.hide();
            let saving = host.cloned().map(|host| std::thread::spawn(move || host.before_exit()));
            app.renderer.settle_for_exit(true);
            if let Some(saving) = saving {
                let _ = saving.join();
            }
            std::mem::forget(app);
            fast = true;
        }
        app => {
            // With it goes the end the game sends its frames to, so the game does not wait for a
            // frame to be taken while it finishes what must not be cut off. (Where drawing
            // failed, the app is in use further up and stays.)
            drop(app);
            sb4_perf::closing("the renderer is let go");
            if let Some(host) = host {
                host.before_exit();
            }
        }
    }
    sb4_perf::closing("the save is whole on disk");
    let code = host.filter(|_| restart).map_or(code, |host| host.restart());
    // Everything is on disk, so on Windows and macOS the libraries are not told that the program
    // ends (the graphics driver's took a tenth of a second): the process is over at once.
    #[cfg(any(windows, target_os = "macos"))]
    if fast {
        platform::end_now(code);
    }
    #[cfg(not(any(windows, target_os = "macos")))]
    let _ = fast;
    std::process::exit(code);
}

fn fail(message: String) -> ! {
    if message.contains("device has been lost") {
        eprintln!("error: the graphics card was reset, or its driver was replaced, while the game ran: start the game again");
    }
    eprintln!("error: {message}");
    crate::failing(&message);
    exit(1);
}

/// The game's frames handed over and not yet taken by the window (see `crate::frames_full`).
static WAITING: AtomicUsize = AtomicUsize::new(0);

pub(crate) fn waiting() -> usize {
    WAITING.load(Ordering::Relaxed)
}

/// The game is shown in a headset, whose frames take the game's (see `crate::frames_full`).
static IN_HEADSET: AtomicBool = AtomicBool::new(false);

pub(crate) fn in_headset() -> bool {
    IN_HEADSET.load(Ordering::Relaxed)
}

/// A frame counted in [`WAITING`] was taken (or never went): one fewer, never below none (the
/// count is set to none when drawing fails, while a frame may still be on its way).
fn took_one() {
    let mut n = WAITING.load(Ordering::Relaxed);
    while n > 0 {
        match WAITING.compare_exchange_weak(n, n - 1, Ordering::Relaxed, Ordering::Relaxed) {
            Ok(_) => break,
            Err(now) => n = now,
        }
    }
}

fn shows(frame: &Frame) -> bool {
    frame.commands.iter().any(|c| matches!(c, Command::Present { .. }))
}

impl App {
    /// Ends the game because drawing failed. The app is in use here, so what its end would do is
    /// done first: a setting not yet written is, and the game is let go of where it waits for a
    /// frame to be taken, so that it can finish a save.
    fn fail(&mut self, message: String) -> ! {
        self.menu.save(None);
        self.frames = sync_channel(1).1;
        WAITING.store(0, Ordering::Relaxed);
        fail(message)
    }

    /// Draws every frame the game has queued whose turn has come, at least once each, in order, and shows it if
    /// the frame-rate cap lets it be shown now (or, between game frames, at the next tick).
    fn draw_pending(&mut self) {
        let began = Instant::now();
        let refresh = f64::from(self.menu.refresh_rate.unwrap_or(60).clamp(60, 1000));
        let every = self.renderer.traces_every();
        self.pace.between_traced = if self.renderer.traces_some() {
            Some(Duration::from_secs_f64(1.0 / refresh))
        } else if every {
            Some(Duration::from_secs_f64(self.pace.period / 2.0))
        } else {
            None
        };
        self.pace.back_pictures = if every { TRACED_BACK } else { 4.0 };
        // Pictures between the game's frames were left to frame generation: while it makes none
        // (it failed, and says why) they are FaceShip's own again, and its again once it does (a
        // swapchain made again). A minimised window, which has no swapchain, says nothing.
        if self.pace.left_to_generation
            && let Some(generating) = self.renderer.frames_generated_now()
            && generating == self.pace.interpolate
        {
            self.pace.interpolate = !generating;
            match generating {
                true => eprintln!("[pace] frame generation makes the pictures between the game's again"),
                false => eprintln!("[pace] frame generation has stopped: frames are drawn between the game's again"),
            }
        }
        loop {
            // Those left wait for a message of their own, after the window's others (see
            // `MESSAGES_EVERY`). Each game frame posts one, but a call may use a frame's message
            // up and take no frame (it drew the one held for its turn first, and ran out of
            // time, or held the next again): with as many left as the queue takes, the game,
            // waiting for room, posted no other, and nothing drew them; the game stood still
            // for good, its frames waiting (seen at a level's start with path tracing and the
            // driver's shader cache cold, a pipeline taking half a second).
            if began.elapsed() >= MESSAGES_EVERY {
                if waiting() > 0 {
                    wake(Wake::Frames);
                }
                break;
            }
            let (frame, start, received) = match self.pace.held.take() {
                Some(held) => held,
                None => match self.frames.try_recv() {
                    Ok(frame) => {
                        took_one();
                        let received = Instant::now();
                        let start = self.pace.start_time(&frame, received);
                        (Arc::new(frame), start, received)
                    }
                    Err(_) => break,
                },
            };
            // Until it is time to start towards the next frame, the one shown now goes on; not in
            // a modal loop (moving, sizing, a menu), where nothing would take it when its time
            // came, nor minimised, where nothing is drawn in between.
            let pace = &self.pace;
            let modal = MODAL.with(|m| m.get());
            let minimised = self.platform.is_minimised();
            // Drawn as it comes (no frames between, or drawing falls behind for them, as when
            // the light is traced), a game frame waits for its turn as well: the game finishes
            // some frames a few milliseconds sooner than others, and shown as they came, the
            // picture moved as unevenly. Not in VR, where the headset sets the pace.
            let as_it_comes = (!pace.interpolate || pace.behind) && !self.in_vr;
            let blending = pace.interpolate && pace.current.is_some();
            if (blending || as_it_comes) && !pace.fast && !pace.split && !modal && !minimised && shows(&frame) && start > Instant::now() {
                let pace = &mut self.pace;
                if let Some(current) = &pace.current {
                    pace.pairer.ask(current, &frame, camera_before(&pace.pairing));
                }
                pace.held = Some((frame, start, received));
                break;
            }
            // The frame before is drawn as the game made it before the next, shown or not: the
            // next may read its framebuffer copies, unless it cannot (see `exact::needed`).
            let needed = || !self.pace.drawn || self.pace.current.as_ref().is_some_and(|current| crate::exact::needed(current, &frame));
            if !self.pace.exact && needed() {
                self.draw_current(false);
            }
            if shows(&frame) && !self.pace.split && !self.pace.fast && !self.in_vr {
                let cost = self.renderer.picture_cost();
                match self.pace.keep_up(cost) {
                    Some(true) => eprintln!(
                        "[pace] drawing falls behind the game ({:.1} ms a picture): its frames are shown as they come, with none between them",
                        cost.unwrap_or(0.0)
                    ),
                    Some(false) => eprintln!("[pace] drawing keeps up with the game again: frames are drawn between its own"),
                    None => {}
                }
            }
            let pace = &mut self.pace;
            if !pace.interpolate || !shows(&frame) || pace.split || pace.fast || pace.behind {
                self.renderer.log_arrival(&frame, received, Duration::ZERO);
                let pace = &mut self.pace;
                // A whole game frame: it shows, and follows no part of itself.
                let whole = shows(&frame) && !pace.split;
                if pace.behind && whole {
                    pace.came_behind(frame.due);
                } else {
                    pace.behind_due = None;
                }
                pace.split = !shows(&frame) && !frame.commands.is_empty();
                (pace.before, pace.current, pace.pairing) = (None, None, None);
                pace.current_due = None;
                // In VR each game frame is shown as it comes: the headset's frames show the last.
                let mut show = self.in_vr || self.due().is_none();
                // Fast-forwarded, every frame is drawn (the next may read its copies) and one
                // is shown about sixty times a second.
                if self.pace.fast && show && shows(&frame) {
                    let now = Instant::now();
                    show = now >= self.pace.next_fast_show;
                    if show {
                        self.pace.next_fast_show = now + FAST_SHOW;
                    }
                    self.pace.fast_unshown = !show;
                } else {
                    self.pace.fast_unshown = false;
                }
                self.draw_as_it_came(frame, whole, show);
                continue;
            }
            pace.whole = None;
            pace.fast_unshown = false;
            pace.before = pace.current.take();
            if pace.before.is_some() {
                let shown_apart = match (frame.due, pace.current_due) {
                    (Some(due), Some(before)) => due.checked_duration_since(before).map(|d| d.as_secs_f64()),
                    _ => None,
                };
                match shown_apart {
                    // The console shows them this far apart: the frames between go at its pace.
                    Some(gap) if gap > 0.0 && gap < MAX_PERIOD => pace.period = gap.max(MIN_PERIOD),
                    // A stall (loading) says nothing about the game's pace, and frames that come
                    // together after one say little.
                    _ => {
                        let gap = start.saturating_duration_since(pace.arrived).as_secs_f64();
                        if gap < MAX_PERIOD {
                            pace.period = 0.9 * pace.period + 0.1 * gap.clamp(MIN_PERIOD, MAX_PERIOD);
                        }
                    }
                }
            }
            pace.current_due = frame.due;
            let camera = camera_before(&pace.pairing.take());
            // The picture shown last is a game frame further back now.
            pace.shown_at = pace.shown_at.map(|t| t - 1.0);
            pace.shown_frame = None;
            pace.shown_whole = false;
            let pairing = Instant::now();
            // (Made while the frame waited for its turn, if it had to.)
            pace.pairing = pace.before.as_ref().map(|before| pace.pairer.take(before, &frame).unwrap_or_else(|| Pairing::new(before, &frame, camera.as_ref())));
            self.renderer.log_arrival(&frame, received, pairing.elapsed());
            let pace = &mut self.pace;
            pace.current = Some(frame);
            pace.arrived = start;
            pace.settled = false;
            pace.exact = false;
            pace.drawn = false;
            if self.due().is_none() {
                self.draw_current(true);
            }
        }
        self.update_title();
    }

    /// How long until the frame-rate cap lets the next frame be shown, if it does not yet.
    fn due(&self) -> Option<Duration> {
        // In VR frames are shown when the headset asks for them, not as they come.
        if self.in_vr {
            return Some(Duration::from_secs(1));
        }
        self.pace.interval()?;
        self.pace.next_show.checked_duration_since(Instant::now()).filter(|wait| !wait.is_zero())
    }

    /// Draws the game frame being shown, as far towards it from the one before as the time
    /// says, and shows it if `show`; if not, it is drawn as it is (only so that it is drawn).
    fn draw_current(&mut self, show: bool) {
        // The picture shows the moment it can be begun, not the one it began to wait at.
        if show {
            self.renderer.wait_for_place();
        }
        self.draw_current_at(show, Instant::now());
    }

    /// As [`Self::draw_current`], blended as far as the time `at` says.
    fn draw_current_at(&mut self, show: bool, at: Instant) {
        if self.pace.current.is_none() {
            return;
        }
        if show {
            self.pace.shown_now();
        }
        let pace = &mut self.pace;
        let Some(current) = pace.current.as_ref() else { return };
        pace.drawn = true;
        if !show {
            pace.exact = true;
            if let Err(e) = self.renderer.render_blended(current, None, false) {
                self.fail(format!("rendering: {e}"));
            }
            return;
        }
        let t = match (&pace.before, &pace.pairing, pace.fixed) {
            (Some(_), Some(p), Some(t)) if !p.cut => t.min(0.999),
            (_, _, Some(_)) => 1.0,
            (Some(_), Some(p), None) if !p.cut => (at.saturating_duration_since(pace.arrived).as_secs_f64() / pace.period).min(1.0) as f32,
            _ => 1.0,
        };
        // A fixed share draws the frame once.
        pace.settled = pace.fixed.is_some();
        pace.exact = t >= 1.0;
        // Motion vectors for an upscaler: from the picture it made last.
        let moving = self.renderer.wants_motion();
        self.renderer.allow_between();
        let shown_at = pace.shown_at;
        let result = if t < 1.0 {
            let (Some(before), Some(pairing)) = (&pace.before, &pace.pairing) else { return };
            let mut between = Between { pairing, before, current, t: Some(t), shown: None };
            if moving {
                let reset = motion_from(&mut between, shown_at, &mut pace.motion_blocks);
                self.renderer.set_motion(Some(&mut pace.motion_blocks), reset);
            }
            self.renderer.log_blend(t);
            self.renderer.render_blended(current, Some(&between), true)
        } else if moving {
            // As the game made it (its own blocks; the picture shown before after its words).
            pace.settled = true;
            match (&pace.before, &pace.pairing) {
                (Some(before), Some(pairing)) => {
                    let mut between = Between { pairing, before, current, t: None, shown: None };
                    let reset = motion_from(&mut between, shown_at, &mut pace.motion_blocks);
                    self.renderer.set_motion(Some(&mut pace.motion_blocks), reset);
                    self.renderer.render_blended(current, Some(&between), true)
                }
                _ => {
                    own_blocks(current, &mut pace.motion_blocks);
                    self.renderer.set_motion(Some(&mut pace.motion_blocks), true);
                    self.renderer.render(current)
                }
            }
        } else {
            pace.settled = true;
            self.renderer.render(current)
        };
        // (Only once a picture is shown: an early return above draws none. With an upscaler, one
        // it made: the pictures between are made from that, and so is its own next one.)
        if self.renderer.upscaled_last() {
            pace.shown_at = Some(t);
        }
        if let Err(e) = result {
            self.fail(format!("rendering: {e}"));
        }
        self.menu.stale = false;
        self.count_shown();
        // Development aid: the same frame dumped again at other shares of the way to it.
        if self.pace.fixed.is_some()
            && let Ok(steps) = std::env::var("SB4_DUMP_STEPS")
        {
            for step in steps.split(',').filter_map(|s| s.trim().parse::<f32>().ok()) {
                let pace = &mut self.pace;
                let (Some(current), Some(before), Some(pairing)) = (pace.current.as_ref(), &pace.before, &pace.pairing) else { return };
                self.renderer.dump_as = Some(format!("-{step:.2}"));
                let t = if pairing.cut { 1.0 } else { step.clamp(0.0, 1.0) };
                let mut between = Between { pairing, before, current, t: Some(t), shown: None };
                // (With an upscaler, each from the one before, as when they are shown.)
                if moving {
                    let reset = motion_from(&mut between, pace.shown_at, &mut pace.motion_blocks);
                    self.renderer.set_motion(Some(&mut pace.motion_blocks), reset);
                    self.renderer.allow_between();
                }
                let result = self.renderer.render_blended(current, Some(&between), true);
                self.renderer.dump_as = None;
                if self.renderer.upscaled_last() {
                    self.pace.shown_at = Some(t);
                }
                if let Err(e) = result {
                    self.fail(format!("rendering: {e}"));
                }
            }
        }
    }

    /// Draws a game frame as it is, and shows it if `show`.
    fn draw(&mut self, frame: &Frame, show: bool) {
        if let Err(e) = self.renderer.render_blended(frame, None, show) {
            self.fail(format!("rendering: {e}"));
        }
        if show && shows(frame) {
            self.menu.stale = false;
            self.count_shown();
            self.pace.shown_now();
            self.draw_preview();
        }
    }

    fn draw_preview(&mut self) {
        let Some(preview) = &mut self.preview else { return };
        let now = Instant::now();
        if now < preview.next {
            return;
        }
        preview.next = now + preview.step.every;
        // Every frame the room makes is drawn: it carries the textures and models it uses
        // first, which it does not send again.
        let building = sb4_perf::timing();
        let frame = preview.room.frame(&Preview::view(preview.turns, &preview.step, preview.at), self.renderer.eye_units(), now);
        sb4_perf::slow_over("room frame built", building, Duration::ZERO);
        let Some(frame) = frame else { return };
        if preview.room.ready() {
            preview.turns += 1;
        }
        if let Err(e) = self.renderer.render_preview(&frame) {
            eprintln!("[vr-preview] {e}");
        }
    }

    /// Draws a game frame as it came (not blended between two), shown or not, and keeps it (see
    /// [`Pace::keep_drawn`]). With an upscaler, a shown one is given where its draws were in
    /// the game frame shown before.
    fn draw_as_it_came(&mut self, frame: Arc<Frame>, whole: bool, show: bool) {
        let moving = show && shows(&frame) && self.renderer.wants_motion();
        if moving {
            let pace = &mut self.pace;
            let pairing = pace.shown_frame.as_ref().map(|before| Pairing::new(before, &frame, None));
            let result = match (pace.shown_frame.as_ref(), pairing.as_ref()) {
                (Some(before), Some(pairing)) => {
                    let mut between = Between { pairing, before, current: &frame, t: None, shown: None };
                    let reset = motion_from(&mut between, Some(0.0), &mut pace.motion_blocks);
                    self.renderer.set_motion(Some(&mut pace.motion_blocks), reset);
                    self.renderer.render_blended(&frame, Some(&between), show)
                }
                _ => {
                    own_blocks(&frame, &mut pace.motion_blocks);
                    self.renderer.set_motion(Some(&mut pace.motion_blocks), true);
                    self.renderer.render_blended(&frame, None, show)
                }
            };
            if let Err(e) = result {
                self.fail(format!("rendering: {e}"));
            }
            self.count_shown();
            self.pace.shown_now();
            self.draw_preview();
        } else {
            self.draw(&frame, show);
        }
        self.pace.keep_drawn(frame, whole, moving);
    }

    /// Draws and shows the last game frame once more, as the game made it (for the settings
    /// menu over it, when no new frame comes).
    fn draw_again(&mut self) {
        // Not a frame of the game's: the frame rate shown does not count it.
        let shown = self.shown;
        if self.pace.current.is_some() {
            self.draw_current(true);
        } else if let Some(frame) = self.pace.whole.take() {
            self.draw(&frame, true);
            // Shown now (it may have been drawn and not shown: fast-forwarded, or held for its
            // turn): with an upscaler it is the picture before the next one, and drawn again
            // from there with nothing moved.
            let for_motion = self.renderer.wants_motion();
            self.pace.keep_drawn(frame, true, for_motion);
        } else if self.pace.shown_whole
            && let Some(frame) = self.pace.shown_frame.take()
        {
            // The picture shown last, drawn again: nothing in it has moved, so an upscaler
            // gathers it up over the pictures before instead of forgetting them each time.
            self.renderer.set_motion(Some(&mut Vec::new()), false);
            self.draw(&frame, true);
            self.pace.shown_frame = Some(frame);
        }
        self.shown = shown;
        self.menu.stale = false;
    }

    /// Draws the next frame between game frames if one is due. Returns how long to wait for
    /// the one after, or `None` if there is nothing to draw until the next game frame.
    fn tick(&mut self) -> Option<Duration> {
        self.menu.step(&mut self.renderer, self.vr.as_mut(), Nav::default(), &mut self.pace);
        if self.platform.is_minimised() {
            return None;
        }
        // The game frame waiting for its turn, if there is one, ends the wait for anything else.
        let turn = self.pace.held.as_ref().map(|(_, start, _)| start.saturating_duration_since(Instant::now()));
        if turn.is_some_and(|wait| wait.is_zero()) {
            self.draw_pending();
            return Some(Duration::ZERO);
        }
        if self.pace.current.is_none() || self.pace.settled {
            // Fast-forwarded, the game's last frame was drawn and not shown, and no other has
            // come since (the game began to load, or the input was let go): shown once a frame
            // is overdue. Not at its turn already: the game's next frame, a few milliseconds
            // away, is shown as it comes instead of this one being drawn a second time.
            if self.pace.fast_unshown && self.pace.whole.is_some() && turn.is_none() {
                let wait = (self.pace.next_fast_show + FAST_SHOW).saturating_duration_since(Instant::now());
                if !wait.is_zero() {
                    return Some(wait);
                }
                self.pace.fast_unshown = false;
                self.pace.next_fast_show = Instant::now() + FAST_SHOW;
                // A game frame shown for the first time: the frame rate counts it, and an
                // upscaler is given its motion.
                if let Some(frame) = self.pace.whole.take() {
                    self.draw_as_it_came(frame, true, true);
                }
                self.update_title();
                return Some(Duration::ZERO);
            }
            // Nothing new from the game (it is held still, or loading): its last frame again
            // when the settings menu's screen has changed, and until an upscaler has taken up a
            // window's new size.
            if (self.menu.stale || self.renderer.upscaler_waits()) && self.pace.has_picture() {
                if let Some(wait) = self.due() {
                    return Some(turn.map_or(wait, |turn| wait.min(turn)));
                }
                self.renderer.upscaler_tried_again();
                self.draw_again();
                self.update_title();
                return Some(turn.unwrap_or(MENU_POLL).min(MENU_POLL));
            }
            // The menu is looked at again soon while it is open: nothing else wakes the loop
            // while the game is held still.
            return if self.menu.menu.is_open() || self.menu.menu.is_pending() { Some(turn.unwrap_or(MENU_POLL).min(MENU_POLL)) } else { turn };
        }
        if let Some(wait) = self.due() {
            return Some(turn.map_or(wait, |turn| wait.min(turn)));
        }
        self.draw_current(true);
        self.update_title();
        Some(Duration::ZERO)
    }

    /// VR: waits for the headset to want a frame, then draws it: the game's picture as of when
    /// the frame will be seen (onto the screen, and the window), the room for each eye, and
    /// hands them to the headset with the screen in its place.
    #[cfg(not(target_os = "macos"))]
    fn vr_frame(&mut self) -> VrStep {
        let Some(mut vr) = self.vr.take() else { return VrStep::Idle };
        let step = self.vr_step(&mut vr);
        self.vr = Some(vr);
        step.unwrap_or_else(VrStep::Failed)
    }

    #[cfg(not(target_os = "macos"))]
    fn vr_step(&mut self, vr: &mut Vr) -> Result<VrStep, String> {
        let status = vr.session.poll()?;
        // In the headset's own menu, or with the headset off, the game is in the background.
        self.menu.hold.headset = Some(status == sb4_xr::Status::Running { focused: true });
        match status {
            sb4_xr::Status::Exit => {
                sb4_input::vr(None);
                self.menu.vr_fast_forward = false;
                return Ok(VrStep::Exit);
            }
            sb4_xr::Status::Waiting => {
                // Nothing read from the controllers now: let go of what was held.
                sb4_input::vr(None);
                self.menu.vr_fast_forward = false;
                let picture = self.pace.has_picture();
                self.menu.settle(picture);
                return Ok(VrStep::Idle);
            }
            sb4_xr::Status::Running { .. } => {}
        }
        vr.follow_settings(&mut self.renderer);
        let frame = vr.session.wait()?;
        // Game frames that came while waiting.
        self.draw_pending();
        if !frame.draw {
            sb4_input::vr(None);
            self.menu.vr_fast_forward = false;
            vr.session.end(&frame, None, None)?;
            return Ok(VrStep::Drew);
        }
        if vr.recenter_asked() {
            vr.session.recenter();
        }
        let views = vr.session.views(&frame)?;
        let reading = vr.session.controls(&frame, &vr.screen, sb4_input::rumbling());
        sb4_input::vr(reading.remote.map(|remote| (remote, reading.kind)));
        self.menu.vr_fast_forward = reading.fast_forward;
        if reading.recenter {
            vr.session.recenter();
        }
        self.menu.step(&mut self.renderer, Some(vr), reading.nav, &mut self.pace);
        // The game's picture, as far towards the next game frame as when this one is seen.
        if self.pace.current.is_some() && !self.pace.settled {
            self.draw_current_at(true, frame.shown_at);
            self.update_title();
        }
        let screen = self.renderer.screen_size();
        // The headset's images are made afresh at a new size: not while the GPU uses the old.
        if views.is_some() && vr.session.resizes(vr.eye_size, screen) {
            self.renderer.wait_idle()?;
        }
        let mut drawn = None;
        if let Some(views) = &views {
            let screen_image = match screen {
                Some(size) => Some(vr.session.screen_image(size)?),
                None => None,
            };
            let units = self.renderer.eye_units();
            let mut both = true;
            for (eye, view) in views.iter().enumerate() {
                let image = vr.session.eye_image(eye, vr.eye_size)?;
                let building = sb4_perf::timing();
                let room = vr.room.frame(view, units, frame.shown_at);
                sb4_perf::slow_over("room frame built", building, Duration::ZERO);
                match room {
                    Some(room) => self.renderer.render_eye(&room, eye, image, if eye == 0 { screen_image } else { None })?,
                    None => both = false,
                }
            }
            if both {
                drawn = Some(*views);
            }
        }
        vr.session.end(&frame, drawn.as_ref(), screen.map(|_| &vr.screen))?;
        Ok(VrStep::Drew)
    }

    fn count_shown(&mut self) {
        self.shown += 1;
        if let Some((last, times)) = &mut self.intervals {
            times.push(last.elapsed().as_secs_f32() * 1000.0);
            *last = Instant::now();
        }
    }

    fn update_title(&mut self) {
        let elapsed = self.since.elapsed();
        if elapsed >= Duration::from_secs(1) {
            if let Some((_, times)) = &mut self.intervals
                && !times.is_empty()
            {
                times.sort_by(f32::total_cmp);
                eprintln!(
                    "[frame-timing] {} frames shown in {:.2} s, 1% low {:.0} fps, slowest {:.1} ms",
                    times.len(),
                    elapsed.as_secs_f64(),
                    sb4_perf::stats::low_fps(times, 0.01),
                    times[times.len() - 1]
                );
                times.clear();
            }
            let fps = self.shown as f64 / elapsed.as_secs_f64();
            let title = format!("{} - {fps:.0} fps - Vulkan on {}", self.title, self.renderer.device_name());
            // (Timed for the frame log, like the other calls into the window system the game
            // waits behind: one that takes long holds every picture up.)
            let setting = sb4_perf::timing();
            self.platform.set_title(&title);
            sb4_perf::slow("window title set", setting);
            self.shown = 0;
            self.since = Instant::now();
            self.follow_monitor();
            self.follow_screen();
        }
    }

    /// HDR: takes up what Windows says of the window's screen now, where it has changed: how
    /// bright it shows its own windows (automatic paper white), how bright the screen says it
    /// gets (automatic max brightness), or whether HDR is on (the window may be on another
    /// screen, or the player may have turned HDR off in Windows and on again). Turned on in
    /// Windows after the game started without it, HDR is shown from the next start; the menu
    /// says so from now.
    fn follow_screen(&mut self) {
        let shown = self.renderer.hdr();
        if !shown && !self.menu.menu.is_open() {
            // (Answers in a row: none are read meanwhile.)
            if let Some(watch) = &mut self.screen_watch {
                watch.once = None;
            }
            return;
        }
        // (Nothing on Linux says what a screen does with HDR.)
        if self.screen_watch.is_none() && cfg!(any(windows, target_os = "macos")) {
            self.screen_watch = ScreenWatch::start();
        }
        let Some(watch) = &mut self.screen_watch else { return };
        let mut latest = None;
        while let Ok(screen) = watch.answers.try_recv() {
            watch.waiting = false;
            latest = screen.or(latest);
        }
        if !watch.waiting {
            let finding = sb4_perf::timing();
            let device = self.platform.monitor_device();
            sb4_perf::slow("window's monitor found", finding);
            watch.waiting = watch.asks.send(device).is_ok();
        }
        let Some(screen) = latest else { return };
        if Some(screen) == self.menu.screen {
            watch.once = None;
            return;
        }
        // A screen Windows is finding again (it does now and then, and everything that draws
        // stalls for half a second) says SDR white 80 nits and no peak for a moment, then what
        // it said before: taken up, the picture went dim for a second. What a screen says is
        // taken up when it says it twice in a row; that it no longer says its peak (with HDR
        // as it was), when it says so for some seconds.
        let seen = match watch.once {
            Some((once, times)) if once == screen => times + 1,
            _ => 1,
        };
        let needed = match self.menu.screen {
            None => 1,
            Some(was) if was.peak.is_some() && screen.peak.is_none() && was.on == screen.on => PEAK_LOST_ANSWERS,
            Some(_) => 2,
        };
        if seen < needed {
            watch.once = Some((screen, seen));
            return;
        }
        watch.once = None;
        let was = self.menu.screen.replace(screen);
        self.menu.menu.set_screen(Some(screen));
        if !shown {
            return;
        }
        let (tone, glow) = tone_of(&self.menu.settings.display, Some(screen));
        self.renderer.set_tone(tone, glow);
        eprintln!(
            "[render] HDR: the screen says HDR {}, SDR white {}, peak {}, full-frame {}: max brightness {:.0} nits, paper white {:.0} nits, the world's white {:.0} nits",
            if screen.on { "on" } else { "off" },
            screen.sdr_white.map_or("unknown".into(), |n| format!("{n:.0} nits")),
            screen.peak.map_or("unknown".into(), |n| format!("{n:.0} nits")),
            screen.full_frame.map_or("unknown".into(), |n| format!("{n:.0} nits")),
            tone.peak,
            tone.paper,
            tone.world_white()
        );
        if was.is_some_and(|w| w.on != screen.on) {
            self.renderer.screen_changed();
        }
    }

    /// Puts the window where the settings now say, as far as a running game can (the menu
    /// changed the monitor, the resolution or the refresh rate): a framed window takes the new
    /// size, in the middle of the chosen monitor; a borderless one covers that monitor; a
    /// fullscreen one switches it to the settings' mode, the desktop's mode going back on a
    /// monitor it leaves. Which of the three it is waits for the next start: each draws in
    /// another way (on Windows with the title bar, or on the window itself).
    fn place(&mut self) {
        let display = self.menu.settings.display.clone();
        let Some(placed) = self.platform.place(self.shape, &display) else { return };
        // (A framed window covers nothing, then or later.)
        if self.shape != WindowShape::Framed {
            self.covers = placed.covers.then(|| display.clone());
        }
        eprintln!("[window] put on {} at {}x{} ({:?}), as the settings menu now says", placed.monitor, display.width, display.height, self.shape);
        self.follow_monitor();
    }

    /// Takes up the refresh rate of the monitor the window is on now: it may have been moved to
    /// another, or the monitor's own mode changed.
    fn follow_monitor(&mut self) {
        let reading = sb4_perf::timing();
        let refresh_rate = self.platform.refresh_rate();
        sb4_perf::slow("window's refresh rate read", reading);
        if refresh_rate.is_none() || refresh_rate == self.menu.refresh_rate {
            return;
        }
        let was = std::mem::replace(&mut self.menu.refresh_rate, refresh_rate);
        self.renderer.set_refresh_rate(refresh_rate);
        // (In a headset there is none: its runtime sets the pace.)
        let (cap, custom, vsync) = self.menu.paced;
        let interval = |rate| frame_interval(cap, custom, vsync, rate, VSYNC_MARGIN);
        if self.pace.min_interval == interval(was) {
            self.pace.min_interval = interval(refresh_rate);
        }
    }
}

/// Runs `f` on the app unless it is already in use further up the stack (a message sent
/// while the renderer is busy).
fn with_app<T>(f: impl FnOnce(&mut App) -> T) -> Option<T> {
    APP.with(|app| app.try_borrow_mut().ok().and_then(|mut app| app.as_mut().map(f)))
}

thread_local! {
    /// The cursor in picture coordinates while it is over the window.
    static CURSOR: std::cell::Cell<Option<[f32; 2]>> = const { std::cell::Cell::new(None) };
    /// Mouse buttons held (for capturing the mouse while any is down).
    static MOUSE_HELD: std::cell::Cell<u8> = const { std::cell::Cell::new(0) };
    /// The system runs a modal loop of its own (moving or sizing the window, a menu): the message
    /// loop's ticks do not run. Set by the back end.
    static MODAL: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    /// The mouse, for the settings menu, since it last read it.
    static MENU_POINTER: RefCell<Vec<Pointer>> = const { RefCell::new(Vec::new()) };
    /// The settings menu is open (the window shows its own cursor for it).
    static MENU_SHOWN: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    /// The window is the one in use (it has the keyboard focus).
    static FOCUSED: std::cell::Cell<bool> = const { std::cell::Cell::new(true) };
    /// The window is closing to start the game again (Restart Game).
    static RESTART: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Client-area pixel → the settings menu's screen, in points: it fills the picture, which has
/// its shape, [`crate::settings_menu::PAGE_HEIGHT`] points tall. `client` is the client area's
/// size in pixels.
fn page_point((w, h): (u32, u32), x: i32, y: i32) -> [f32; 2] {
    let aspect = PICTURE_ASPECT.get().copied().unwrap_or(16.0 / 9.0);
    let (x0, y0, _, y1) = crate::renderer::letterbox(w, h, aspect);
    let scale = (y1 - y0).max(1) as f32 / crate::settings_menu::PAGE_HEIGHT;
    [(x as f32 + 0.5 - x0 as f32) / scale, (y as f32 + 0.5 - y0 as f32) / scale]
}

/// Notes the mouse for the settings menu (read at its next step). Kept short: only the latest
/// moves matter, and nothing reads it while the menu is closed.
fn menu_pointer(pointer: Pointer) {
    MENU_POINTER.with(|p| {
        let mut p = p.borrow_mut();
        if p.len() >= 256 {
            p.drain(..128);
        }
        p.push(pointer);
    });
}

/// Client-area pixel → picture coordinates (x right, y down, -1 to 1 across the picture).
fn picture_point((w, h): (u32, u32), x: i32, y: i32) -> [f32; 2] {
    let aspect = PICTURE_ASPECT.get().copied().unwrap_or(16.0 / 9.0);
    let (x0, y0, x1, y1) = crate::renderer::letterbox(w, h, aspect);
    let nx = ((x as f32 + 0.5) - x0 as f32) / (x1 - x0).max(1) as f32 * 2.0 - 1.0;
    let ny = ((y as f32 + 0.5) - y0 as f32) / (y1 - y0).max(1) as f32 * 2.0 - 1.0;
    [nx, ny]
}

fn inside(p: [f32; 2]) -> bool {
    p.iter().all(|v| (-1.0..=1.0).contains(v))
}

/// The window became the one in use, or stopped being it: the game holds still, goes silent
/// or goes on as the player chose for the background, at once (the message loop may be asleep
/// until the next message). With the app in use further up the stack, a message to the window does it next.
fn focus_changed(focused: bool) {
    FOCUSED.with(|f| f.set(focused));
    if settle_now().is_none() {
        // Done when the app is let go of: as a message, which also wakes the loop.
        wake(Wake::Settle);
    }
}

fn settle_now() -> Option<()> {
    with_app(|app| {
        let picture = app.pace.has_picture();
        app.menu.settle(picture);
    })
}


/// A key went down or up. `repeat` is a press the function keys do not act on: the key held
/// down and repeating, or pressed with Alt held (a system key, on Windows).
fn key_event(key: sb4_settings::Key, down: bool, repeat: bool) {
    sb4_input::key(key, down);
    // F2 opens and closes the settings menu (not when it repeats).
    if down && !repeat && key == sb4_settings::Key::F2 {
        with_app(|app| app.menu.toggle(app.vr.as_mut(), &app.renderer));
    }
    // F3 steps the performance overlay through off, on and dev (not when it repeats).
    if down && !repeat && key == sb4_settings::Key::F3 {
        with_app(|app| {
            let next = app.renderer.overlay_mode().next();
            app.renderer.set_overlay(next);
            eprintln!("[render] performance overlay: {}", next.name());
        });
    }
}

/// A mouse button went down or up with the cursor at `at`, in pixels of the client area, which
/// is `client` pixels across and high. Returns whether any button is still held, for the back end
/// to keep receiving the mouse (the release may happen outside the window) while one is.
fn mouse_button(button: sb4_settings::MouseButton, down: bool, at: (i32, i32), client: (u32, u32)) -> bool {
    use sb4_settings::MouseButton;
    sb4_input::mouse_button(button, down);
    let bit = 1u8 << MouseButton::ALL.iter().position(|&b| b == button).unwrap_or(0);
    let held = MOUSE_HELD.with(|m| {
        let v = if down { m.get() | bit } else { m.get() & !bit };
        m.set(v);
        v
    });
    // In the settings menu a right click clears a binding.
    let menu = match button {
        MouseButton::Left => Some(egui::PointerButton::Primary),
        MouseButton::Right => Some(egui::PointerButton::Secondary),
        _ => None,
    };
    if let Some(button) = menu {
        menu_pointer(Pointer::Button { at: page_point(client, at.0, at.1), button, down });
    }
    held != 0
}

/// The cursor moved to `at`, in pixels of the client area, which is `client` pixels across and high.
fn mouse_move(at: (i32, i32), client: (u32, u32)) {
    let p = picture_point(client, at.0, at.1);
    CURSOR.with(|c| c.set(Some(p)));
    sb4_input::cursor(Some(p));
    menu_pointer(Pointer::Moved(page_point(client, at.0, at.1)));
}

/// The cursor left the client area.
fn mouse_leave() {
    CURSOR.with(|c| c.set(None));
    sb4_input::cursor(None);
    menu_pointer(Pointer::Gone);
}

/// The wheel turned `notches` notches, up (turned away from the player) being positive.
fn wheel(notches: f32) {
    menu_pointer(Pointer::Wheel(-notches));
}

/// The window gained or lost the keyboard focus. (The back end first does what its system
/// asks of a window that is in use or not, such as keeping the screen awake.)
fn focus(focused: bool) {
    sb4_input::focus(focused);
    if !focused {
        MOUSE_HELD.with(|m| m.set(0));
        menu_pointer(Pointer::Lost);
    }
    focus_changed(focused);
}

/// Whether the system's cursor is to be hidden where it is: the game draws its own pointer over the
/// picture (but not over the settings menu).
fn cursor_hidden() -> bool {
    sb4_input::mouse_points() && !MENU_SHOWN.with(|m| m.get()) && CURSOR.with(|c| c.get()).is_some_and(inside)
}

/// What [`finish_create`] made, for the back end to build its `Display` from.
struct Made {
    /// The picture's aspect ratio, width over height.
    aspect: f64,
    /// The game is played in a VR headset.
    #[cfg_attr(target_os = "macos", allow(dead_code))]
    vr: bool,
    /// What the game's frames go into.
    sink: FrameSink,
}

/// The part of making the window that is the same on every system, for the back end to call once
/// the operating system's window exists, is shown and has its place: reads the settings the
/// window's state changes, starts Vulkan (and a headset, if there is one) on
/// `platform.native_window()`, makes the settings menu, and stores the app for the thread to draw
/// with. `framed` is whether the window has a frame (not borderless or fullscreen),
/// `exclusive_fullscreen` whether its monitor was switched to the settings' display mode,
/// `refresh_rate` the refresh rate of the monitor it is on and `device` that monitor's name for
/// the HDR query (empty where there is none). Call on the window's thread.
fn finish_create(
    options: &Options,
    platform: Platform,
    framed: bool,
    exclusive_fullscreen: bool,
    refresh_rate: Option<u32>,
    device: &str,
) -> Result<Made, String> {
    let display = &options.display;
    let size = platform.client_size();
    let mut settings = options.settings.clone();
    settings.covers_monitor = !framed;
    settings.refresh_rate = refresh_rate;
    // HDR needs it on for the window's screen in Windows; "automatic" paper white is how
    // bright Windows shows its own windows there. On Linux nothing says: the picture is HDR
    // where the desktop offers it (see `gpu::pick_format`), at the settings' brightness.
    let screen = sb4_look::hdr::screen(device);
    settings.hdr = display.hdr || options.hdr_calibration;
    settings.scrgb = display.hdr_signal == sb4_settings::HdrSignal::ScRgb;
    let screen_says = cfg!(any(windows, target_os = "macos"));
    if let (true, true, Some(why)) = (screen_says, settings.hdr, sb4_look::hdr::why_not(screen)) {
        eprintln!("[render] HDR is on in the settings, but the picture is SDR: {why}");
        settings.hdr = false;
    }
    settings.ten_bit = display.color_depth == sb4_settings::ColorDepth::Ten;
    (settings.tone, settings.glow) = tone_of(display, screen);
    if options.aspect_from_window && size.0 > 0 && size.1 > 0 {
        // Never narrower than 4:3: a narrower window shows that with bars above and below.
        settings.aspect = (f64::from(size.0) / f64::from(size.1)).max(f64::from(sb4_settings::NARROWEST_ASPECT));
    }
    let mut aspect = settings.aspect;
    // The game starts now, beside the renderer's making, where nothing about the picture
    // can change any more (a headset's has its own shape: the program starts the game then).
    if let (Some(early), None) = (&options.early_start, &options.vr) {
        sb4_input::picture_shape(aspect as f32);
        (early.0)(aspect);
    }
    let intervals = std::env::var_os("SB4_GX_TIMING").map(|_| (Instant::now(), Vec::new()));
    let pace = Pace::new(
        // Dumped frames are the game's own, unless asked to be blended.
        settings.dump.as_ref().map_or(settings.interpolate, |d| d.blend.is_some()),
        frame_interval(settings.frame_cap, settings.frame_cap_custom, settings.vsync, refresh_rate, VSYNC_MARGIN),
        settings.dump.as_ref().and_then(|d| d.blend),
    );
    // VR: the headset's runtime makes the Vulkan device. Without a headset, or where its
    // GPU cannot drive the window, the game is played on the monitor as the settings say.
    let mut xr = match &options.vr {
        #[cfg(not(target_os = "macos"))]
        Some(_) => sb4_xr::Xr::new().map_err(|e| eprintln!("VR: {e}; playing on the monitor")).ok(),
        #[cfg(target_os = "macos")]
        Some(_) => {
            eprintln!("VR: there is no headset runtime on this system; playing on the monitor");
            None
        }
        None => None,
    };
    let new_renderer = |host: Option<&dyn crate::gpu::VulkanHost>| {
        let overlay = Overlay::new(options.game_files.clone(), options.overlay, refresh_rate);
        Renderer::new(platform.native_window(), size, options.validation, settings.clone(), overlay, host)
    };
    // The graphics driver may lose its device just as the game starts (a driver being replaced or
    // set up again, or other programs coming and going on the card): a new one is asked for
    // before the game gives up.
    let new_renderer = |host: Option<&dyn crate::gpu::VulkanHost>| {
        let mut made = new_renderer(host);
        for _ in 0..DEVICE_TRIES {
            let Err(e) = &made else { break };
            if !e.contains(DEVICE_LOST) {
                break;
            }
            eprintln!("[render] {e}: trying again");
            std::thread::sleep(Duration::from_millis(500));
            made = new_renderer(host);
        }
        made
    };
    let mut renderer = match xr.as_ref().map(|x| new_renderer(Some(x as &dyn crate::gpu::VulkanHost))) {
        Some(Ok(renderer)) => renderer,
        Some(Err(e)) => {
            eprintln!("VR: {e}; playing on the monitor");
            xr = None;
            new_renderer(None)?
        }
        None => new_renderer(None)?,
    };
    let vr = match (xr, &options.vr) {
        (Some(xr), Some(vr_settings)) => {
            Vr::start(xr, vr_settings.clone(), &mut renderer, options.game_files.clone(), options.hd_keys.clone(), options.settings_file.clone())
                .map_err(|e| eprintln!("VR: {e}; playing on the monitor"))
                .ok()
        }
        _ => None,
    };
    let in_vr = vr.is_some();
    IN_HEADSET.store(in_vr, Ordering::Relaxed);
    if in_vr {
        // The game keeps its own 16:9 in the headset (native ultrawide is off), and the
        // window, which only mirrors it, must not hold the headset's frames up waiting for
        // the monitor.
        aspect = crate::NATIVE_ASPECT;
        renderer.set_shape(aspect, sb4_settings::Vsync::Off);
    }
    let _ = PICTURE_ASPECT.set(aspect);
    sb4_input::picture_shape(aspect as f32);
    let preview = if in_vr { None } else { Preview::from_env(&options, &mut renderer) };
    // With frame generation the swapchain makes the pictures between the game's: not
    // FaceShip's own interpolation too.
    let mut pace = pace;
    if renderer.generates_frames() {
        pace.left_to_generation = pace.interpolate;
        pace.interpolate = false;
    }
    let mut menu = Menu::new(&options, in_vr, renderer.max_texture_side(), refresh_rate, renderer.hdr(), renderer.gpu_names().to_vec());
    let upscalers = crate::kits::offered(options.settings.kits.as_deref());
    let generations = crate::kits::frame_generation_offered(options.settings.kits.as_deref());
    let fetched = |u| upscalers.contains(&u);
    menu.menu.set_kits(sb4_look::settings::Kits {
        reflex: renderer.has_reflex(),
        fsr: fetched(sb4_settings::Upscaler::Fsr),
        xess: fetched(sb4_settings::Upscaler::Xess),
        dlss: fetched(sb4_settings::Upscaler::Dlss) && renderer.gpu_names().iter().any(|g| g.contains("NVIDIA") || g.contains("GeForce")),
        fsr_frame_generation: generations.contains(&sb4_settings::FrameGeneration::Fsr),
        dlss_frame_generation: generations.contains(&sb4_settings::FrameGeneration::Dlss)
            && renderer.gpu_names().iter().any(|g| g.contains("NVIDIA") || g.contains("GeForce")),
        ray_tracing: renderer.has_ray_tracing(),
    });
    menu.screen = screen;
    menu.menu.set_screen(screen);
    let (tx, rx) = sync_channel::<Frame>(QUEUE);
    let ahead = renderer.staging_ahead();
    let app = App {
        renderer,
        frames: rx,
        platform,
        title: options.title.clone(),
        shown: 0,
        intervals,
        since: Instant::now(),
        pace,
        vr,
        in_vr,
        preview,
        menu,
        covers: (!framed && !exclusive_fullscreen).then(|| options.display.clone()),
        screen_watch: None,
        shape: match (framed, options.display.window_mode) {
            (true, _) => WindowShape::Framed,
            (false, WindowMode::Fullscreen) => WindowShape::Fullscreen,
            (false, _) => WindowShape::Covering,
        },
    };
    // From now on other threads can reach the window (see `exit`).
    app.platform.register();
    APP.with(|slot| *slot.borrow_mut() = Some(app));
    if let Some(host) = &options.menu_host {
        let _ = HOST.set(host.0.clone());
    }
    let mut handover = sb4_perf::Handover::default();
    let sink: FrameSink = Box::new(move |frame| {
        ahead.want(crate::renderer::staging_bytes(&frame));
        let shown = sb4_perf::measuring() && shows(&frame);
        handover.begin();
        let waiting = sb4_perf::timing();
        WAITING.fetch_add(1, Ordering::Relaxed);
        let sent = tx.send(frame).is_ok();
        if !sent {
            took_one();
        }
        // (While it waits, the game cannot queue its sound: see `Dsp::start_audio_buffer`.)
        sb4_perf::slow("game thread waited for the renderer", waiting);
        if sent {
            let posting = sb4_perf::timing();
            wake(Wake::Frames);
            sb4_perf::slow("game thread's frame message posted", posting);
        }
        handover.end(shown);
    });
    Ok(Made { aspect, vr: in_vr, sink })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Frame interpolation is left where two pictures do not fit between game frames, some game
    /// frames in a row, and taken up again where three do for longer; at once where nothing is
    /// measured any more, and never without it.
    #[test]
    fn drawing_that_falls_behind_shows_the_game_frames_as_they_come() {
        // 60 game frames a second: 16.7 ms between them.
        let mut pace = Pace::new(true, None, None);
        for _ in 1..FALLS_BEHIND_AFTER {
            assert_eq!(pace.keep_up(Some(9.0)), None);
        }
        assert_eq!(pace.keep_up(Some(9.0)), Some(true));
        assert!(pace.behind);
        // Pictures of which three do not fit between game frames do not bring it back.
        for _ in 0..200 {
            assert_eq!(pace.keep_up(Some(6.0)), None);
        }
        for _ in 1..KEEPS_UP_AGAIN_AFTER {
            assert_eq!(pace.keep_up(Some(3.0)), None);
        }
        assert_eq!(pace.keep_up(Some(3.0)), Some(false));
        // A slow picture now and then does not leave it.
        for _ in 0..20 {
            assert_eq!(pace.keep_up(Some(20.0)), None);
            assert_eq!(pace.keep_up(Some(3.0)), None);
        }
        assert!(!pace.behind);
        // Behind again soon after coming back: twice as long before the next try, each time.
        for _ in 0..FALLS_BEHIND_AFTER {
            pace.keep_up(Some(20.0));
        }
        assert!(pace.behind);
        assert_eq!(pace.again_after, 2 * KEEPS_UP_AGAIN_AFTER);
        for _ in 0..3 {
            for _ in 1..pace.again_after {
                assert_eq!(pace.keep_up(Some(3.0)), None);
            }
            assert_eq!(pace.keep_up(Some(3.0)), Some(false));
            for _ in 1..FALLS_BEHIND_AFTER {
                assert_eq!(pace.keep_up(Some(9.0)), None);
            }
            assert_eq!(pace.keep_up(Some(9.0)), Some(true));
        }
        assert_eq!(pace.again_after, 16 * KEEPS_UP_AGAIN_AFTER);
        // Keeping up for a while puts the wait back as it was.
        for _ in 0..pace.again_after {
            pace.keep_up(Some(3.0));
        }
        assert!(!pace.behind);
        for _ in 0..2 * KEEPS_UP_AGAIN_AFTER {
            assert_eq!(pace.keep_up(Some(3.0)), None);
        }
        for _ in 0..FALLS_BEHIND_AFTER {
            pace.keep_up(Some(9.0));
        }
        assert!(pace.behind && pace.again_after == KEEPS_UP_AGAIN_AFTER);
        // Behind, the time between game frames goes on being the console's: at 30 a second, four
        // pictures of 6 ms fit, and frames between come back.
        let start = Instant::now();
        for n in 0..4u32 {
            pace.came_behind(Some(start + Duration::from_millis(100) * n / 3));
        }
        assert!((pace.period - 1.0 / 30.0).abs() < 0.001);
        for _ in 1..pace.again_after {
            assert_eq!(pace.keep_up(Some(6.0)), None);
        }
        assert_eq!(pace.keep_up(Some(6.0)), Some(false));
        // (Not from a stall, nor going back.)
        pace.came_behind(Some(start + Duration::from_secs(5)));
        pace.came_behind(Some(start + Duration::from_secs(4)));
        assert!((pace.period - 1.0 / 30.0).abs() < 0.001);
        pace.period = GAME_PERIOD;
        for _ in 0..FALLS_BEHIND_AFTER {
            pace.keep_up(Some(9.0));
        }
        assert!(pace.behind);
        // Nothing measured any more (path tracing turned off): frames between at once.
        assert_eq!(pace.keep_up(None), Some(false));
        // Every picture traced: they come back where three fit with a little to spare (two traced
        // at 5.2 ms and one lit by the last light, at 1.3, a third of 11.7 ms each), though four
        // would not.
        pace.back_pictures = TRACED_BACK;
        for _ in 0..FALLS_BEHIND_AFTER {
            pace.keep_up(Some(9.0));
        }
        assert!(pace.behind);
        for _ in 1..pace.again_after {
            assert_eq!(pace.keep_up(Some(3.9)), None);
        }
        assert_eq!(pace.keep_up(Some(3.9)), Some(false));
        for _ in 0..200 {
            assert_eq!(pace.keep_up(Some(3.9)), None);
        }
        assert_eq!(pace.keep_up(None), None);
        // Without frame interpolation, or at a fixed share, never behind.
        for mut pace in [Pace::new(false, None, None), Pace::new(true, None, Some(0.5))] {
            for _ in 0..50 {
                assert_eq!(pace.keep_up(Some(30.0)), None);
            }
            assert!(!pace.behind);
        }
    }

    /// A game frame starts as long before its time as nearly all the latest came: a frame the
    /// game finished sooner waits, one that came later starts at once; a few that came late after
    /// a stall hold the others back half a frame at most, and none waits longer than the longest
    /// time between game frames.
    #[test]
    fn game_frames_start_evenly_however_soon_they_came() {
        let ms = |n: f64| Duration::from_secs_f64(n / 1000.0);
        let at = Instant::now();
        for (interpolate, behind) in [(true, false), (true, true), (false, false)] {
            let mut pace = Pace::new(interpolate, None, None);
            pace.behind = behind;
            let mut frame = Frame::default();
            // 120 frames that came 12 to 14 ms before their time.
            for n in 0..120u32 {
                let due = at + ms(100.0 + 16.7 * f64::from(n));
                frame.due = Some(due);
                let start = pace.start_time(&frame, due - ms(12.0 + f64::from(n % 5) / 2.0));
                // As long before as the soonest few: at most the frame came.
                assert!(start <= due - ms(11.9) && start >= due - ms(14.0), "{interpolate} {behind} {n}");
            }
            // One that came sooner waits for its time; one that came later starts at once.
            let due = at + ms(3000.0);
            frame.due = Some(due);
            assert!(pace.start_time(&frame, due - ms(14.0)) > due - ms(14.0));
            assert_eq!(pace.start_time(&frame, due - ms(5.0)), due - ms(5.0));
            // Frames that came late after a stall (40 ms after their time) hold the next back
            // half a frame at most.
            for n in 0..20u32 {
                let due = at + ms(4000.0 + 16.7 * f64::from(n));
                frame.due = Some(due);
                pace.start_time(&frame, due + ms(40.0));
            }
            let due = at + ms(5000.0);
            frame.due = Some(due);
            let start = pace.start_time(&frame, due - ms(13.0));
            assert!(start <= due - ms(12.0) + ms(1000.0 * LEAD_SPREAD) + ms(0.5), "{interpolate} {behind}");
            // A frame said to be due much later starts within the longest time between frames.
            frame.due = Some(at + Duration::from_secs(60));
            let received = at + ms(6000.0);
            assert_eq!(pace.start_time(&frame, received), received + Duration::from_secs_f64(MAX_PERIOD));
        }
        // At a fixed share (a development aid), or with no time to go by, at once.
        let mut pace = Pace::new(true, None, Some(0.5));
        let mut frame = Frame::default();
        frame.due = Some(at + ms(100.0));
        assert_eq!(pace.start_time(&frame, at), at);
        let mut pace = Pace::new(true, None, None);
        frame.due = None;
        assert_eq!(pace.start_time(&frame, at), at);
    }

    /// Frames that came while the game ran at another speed than its own say nothing of how soon
    /// the next come: they are not counted, or the first frames at its own speed after a
    /// fast-forward (or the game's start, which runs at one) would be held back for seconds.
    #[test]
    fn game_frames_that_came_fast_forwarded_do_not_hold_back_those_after() {
        let ms = |n: f64| Duration::from_secs_f64(n / 1000.0);
        let at = Instant::now();
        let mut pace = Pace::new(true, None, None);
        let mut frame = Frame::default();
        pace.fast = true;
        for n in 0..200u32 {
            let due = at + ms(2.0 * f64::from(n));
            frame.due = Some(due);
            // Each came a tenth of a second after its time, as frames do that were kept waiting.
            let received = due + ms(100.0);
            assert_eq!(pace.start_time(&frame, received), received);
        }
        pace.fast = false;
        for n in 0..10u32 {
            let due = at + ms(1000.0 + 16.7 * f64::from(n));
            frame.due = Some(due);
            let start = pace.start_time(&frame, due - ms(12.0));
            assert!(start <= due - ms(11.9), "frame {n} would be held back for the ones before it");
        }
    }

    /// The game frame last drawn as it came is kept once, where the settings menu finds it to
    /// draw again while the game is held still, with an upscaler as without.
    #[test]
    fn the_frame_drawn_last_is_there_to_draw_again_under_the_menu() {
        let mut pace = Pace::new(false, None, None);
        assert!(!pace.has_picture());
        // Without an upscaler: kept as `whole`.
        pace.keep_drawn(Arc::default(), true, false);
        assert!(pace.has_picture() && pace.whole.is_some() && !pace.shown_whole);
        // With one: kept for the next frame's motion, and drawn again from there.
        pace.keep_drawn(Arc::default(), true, true);
        assert!(pace.has_picture() && pace.whole.is_none() && pace.shown_whole && pace.shown_frame.is_some());
        // Fast-forwarded, one drawn and not shown goes back to `whole`; the upscaler keeps the
        // one shown before for the next one's motion.
        pace.keep_drawn(Arc::default(), true, false);
        assert!(pace.has_picture() && pace.whole.is_some() && !pace.shown_whole && pace.shown_frame.is_some());
        // A frame cut in parts is not kept to draw again, either way.
        for for_motion in [false, true] {
            pace.keep_drawn(Arc::default(), false, for_motion);
            assert!(!pace.has_picture(), "for motion: {for_motion}");
        }
    }

    /// An upscaler is given where the draws were in the picture shown before, and told to
    /// forget the pictures before where that is not known or too long ago: after the picture's
    /// own blended blocks, or after the frame's own words where it is drawn as the game made it.
    #[test]
    fn the_picture_before_is_blended_where_it_was_shown() {
        use crate::renderer::Blend;
        // The register words the renderer has: the frame's own, then those the blend writes.
        let words = |between: &Between| -> Vec<u32> {
            let mut extra = vec![0xDEAD_BEEF; between.words()];
            between.fill(&mut extra);
            // Each word alone, as the renderer asks for the camera's, the same as written.
            assert!((0..extra.len()).all(|at| between.word(at) == Some(extra[at])));
            assert_eq!(between.word(extra.len()), None);
            between.current.consts.iter().chain(&extra).copied().collect()
        };
        let x_of = |consts: &[u32], blocks: &[Blocks]| -> Vec<f32> { blocks.iter().map(|b| f32::from_bits(consts[b.matrices as usize + 3])).collect() };
        let a = crate::interpolate::tests::frame(&[(0x100, 0.0), (0x200, 10.0)]);
        let b = crate::interpolate::tests::frame(&[(0x100, 4.0), (0x200, 10.0)]);
        let pairing = Pairing::new(&a, &b, None);
        let (mut own, mut out) = (Vec::new(), Vec::new());
        own_blocks(&b, &mut own);
        for t in [None, Some(0.75)] {
            let mut between = Between { pairing: &pairing, before: &a, current: &b, t, shown: None };
            // Shown half-way before: the draw that moves was half-way.
            assert!(!motion_from(&mut between, Some(0.5), &mut out));
            let consts = words(&between);
            assert_eq!(x_of(&consts, &out), vec![2.0, 10.0], "t {t:?}");
            // The picture itself, blended or as the game made it, beside it.
            let drawn = if t.is_some() { between.blocks() } else { &own[..] };
            assert_eq!(x_of(&consts, drawn), if t.is_some() { vec![3.0, 10.0] } else { vec![4.0, 10.0] });
            // Shown at the earlier frame, as the window had it, then a game frame came (-1): the
            // same as having been shown at `a` less a step; further back than one and a half, forgotten.
            assert!(!motion_from(&mut between, Some(-1.0), &mut out));
            assert_eq!(x_of(&words(&between), &out), vec![-4.0, 10.0]);
            for shown_at in [Some(-2.0), None] {
                assert!(motion_from(&mut between, shown_at, &mut out));
                // Nothing moved: its own blocks, and no words for them.
                assert_eq!(between.words(), if t.is_some() { pairing.words() } else { 0 });
                assert_eq!(out, own);
            }
        }
    }

    #[test]
    fn the_preview_step_reads_what_is_given_and_keeps_the_rest() {
        let d = PreviewStep::DEFAULT;
        assert_eq!(PreviewStep::parse(""), d);
        assert_eq!(PreviewStep::parse("nonsense"), d);
        assert_eq!(PreviewStep::parse("0.05"), PreviewStep { turn_degrees: 0.05, ..d });
        let all = PreviewStep::parse(" 0.1, 50 ,120,15");
        assert_eq!(all, PreviewStep { turn_degrees: 0.1, every: Duration::from_millis(50), first_degrees: 120.0, pitch_degrees: 15.0, ..d });
        // The fifth value is half the view's width, kept to what a picture can show.
        assert_eq!(PreviewStep::parse("1,1,0,0,12.5").half_wide_degrees, 12.5);
        assert_eq!(PreviewStep::parse("1,1,0,0,0").half_wide_degrees, 1.0);
        assert_eq!(PreviewStep::parse("1,1,0,0,170").half_wide_degrees, 60.0);
        // Where the eye is put: metres from the seat, missing or unreadable ones 0.
        assert_eq!(Preview::place("-3, 0.2,-4.8"), [-3.0, 0.2, -4.8]);
        assert_eq!(Preview::place("1"), [1.0, 0.0, 0.0]);
        assert_eq!(Preview::place("x,2,nan,9"), [0.0, 2.0, 0.0]);
        assert_eq!(Preview::place("5e9,-5e9,0"), [1000.0, -1000.0, 0.0]);
        let moved = Preview::view(0, &d, [1.0, 2.0, 3.0]).pose.position;
        assert_eq!((moved.x, moved.y, moved.z), (1.0 - 0.032, 2.0, 3.0));
        // An unreadable part keeps its default; the ones after it are still read.
        assert_eq!(PreviewStep::parse("x,100"), PreviewStep { every: Duration::from_millis(100), ..d });
        // The menu's scripted opening and closing: soonest last, the unreadable left out.
        let start = Instant::now();
        let times = toggle_times("8, x, 2.5,-1,20", start);
        assert_eq!(times, [20.0, 8.0, 2.5].map(|t| start + Duration::from_secs_f64(t)));
        assert!(toggle_times("", start).is_empty());
        // Straight up or down has no turn to show.
        assert_eq!(PreviewStep::parse("1,1,0,500").pitch_degrees, 89.0);
        assert_eq!(PreviewStep::parse("inf,-5").every, Duration::ZERO);
        assert_eq!(PreviewStep::parse("inf,-5").turn_degrees, d.turn_degrees);
        assert_eq!(PreviewStep::parse("3e38,40,-3e38").turn_degrees, 3600.0);
        assert_eq!(PreviewStep::parse("3e38,40,-3e38").first_degrees, -3600.0);
    }
}
