//! The game executable: loads the game's code and boot state into guest memory, installs the
//! console layer, and runs the recompiled entry point.

#[cfg(not(all(target_os = "android", feature = "android-entry")))]
#[macro_use(eprintln)]
extern crate sb4_runtime;

mod hooks;
mod messages;
mod remote;
mod removed;
mod text;
mod warp;
mod widescreen;

use sb4_audio::oneshot::{OneShot, OneShots};
use sb4_dol::Dol;
use sb4_hw::{GuestOs, Paths, boot};
use sb4_runtime::{Mem, install_functions};
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, OnceLock};
use std::time::{Duration, Instant};

/// Guest calls nest as host calls, so the guest's first thread gets a deep host stack.
const MAIN_THREAD_STACK: usize = 256 << 20;

/// Guest OS routines the runtime calls into, for SB4E01.
const GUEST_OS: GuestOs = GuestOs { dispatch_interrupt: 0x805b_9ea0, decrementer_callback: 0x805b_4670 };

struct Options {
    /// `--disc`: the folder holding the game's `sys` and `files` (found when not given).
    disc: Option<PathBuf>,
    /// `--nand`: the console's internal storage (found when not given).
    nand: Option<PathBuf>,
    /// Stop after this many seconds and print where the guest is (for development).
    timeout: Option<u64>,
    verbosity: u32,
    /// Run without a window: draws are parsed but not rendered.
    headless: bool,
    /// `--replay`: instead of running the game, draw the frames recorded in this folder (or file).
    replay: Option<PathBuf>,
    /// `--mute`: play no sound. Runs without a window or with scripted presses or pointing are silent too,
    /// unless `--sound` asks for sound in a scripted run.
    mute: bool,
    sound: bool,
    /// Development aid: write the game's sound to this WAV file (whether or not it plays).
    dump_audio: Option<PathBuf>,
    render: sb4_render::Settings,
    /// `--scale`: internal resolution as a multiple of the picture's size on screen, over the
    /// settings file's.
    scale: Option<f32>,
    vk_validation: bool,
    /// Development aid: open the window behind the others, without taking the focus.
    background: bool,
    /// `--hdr-calibration`: open the window only to show the HDR calibration (the launcher
    /// starts the game so from its Display page); the game runs under it, silent and hearing
    /// nothing, for its title screen to be seen beside it.
    hdr_calibration: bool,
    /// The launcher's settings file; the default location when not given.
    settings: Option<PathBuf>,
    /// Development aid: Wii Remote buttons to press, and when.
    presses: Vec<(When, u32)>,
    /// Development aid: buttons held for a number of frames from a frame on.
    holds: Vec<Hold>,
    /// Development aid: the galaxy (and scenario) to go to from Starship Mario, and from which frame.
    stage: Option<(String, u32, u64)>,
    /// Development aid: put Mario here (the level's own coordinates) when this frame is shown.
    places: Vec<(u64, [f32; 3])>,
    /// Development aid: print where Mario is in these frames.
    trace_mario: Option<std::ops::RangeInclusive<u64>>,
    /// Development aid: where the remote points (picture coordinates) from a frame on.
    points: Vec<(u64, [f32; 2])>,
    /// Development aid: where the Nunchuk stick is held from a frame on.
    sticks: Vec<(u64, [f32; 2])>,
    /// Development aid: a second player, whose remote points here from a frame on, and the
    /// buttons it holds.
    points2: Vec<(u64, [f32; 2])>,
    holds2: Vec<Hold>,
    /// Development aid: the frame at which the second player leaves again.
    leave2: Option<u64>,
    /// Development aid: print the graphics commands of these frames.
    trace_gx: Option<std::ops::RangeInclusive<u64>>,
    /// `--aspect`: the picture's aspect ratio, over the settings file's.
    aspect: Option<f64>,
    /// `--window`: a framed window of this client size in pixels, over the settings file's mode.
    window: Option<(u32, u32)>,
    /// Development aid: print the layout panes' placement in this frame.
    trace_panes: Option<std::ops::RangeInclusive<u64>>,
    /// `--overlay`: the performance overlay shown to start with, over the settings file's.
    overlay: Option<sb4_settings::PerformanceOverlay>,
    /// `--from-launcher <process id>`: the launcher (that process) started the game and waits
    /// for it; Restart Game is left to it.
    from_launcher: Option<u32>,
}

/// Stands for a shake of the remote (the spin) among the bits of a scripted press: no button has it.
const SPIN: u32 = 1 << 31;

/// A button held for a number of frames from a frame on (`--hold`).
#[derive(Clone, Copy)]
struct Hold {
    bits: u32,
    at: u64,
    frames: u64,
}

impl Options {
    /// A second player is scripted (`--point2`, `--hold2`).
    fn second_player(&self) -> bool {
        !self.points2.is_empty() || !self.holds2.is_empty()
    }

    /// The run is meant to go the same, frame for frame, each time it is made (scripted, sent to a
    /// level, traced or dumped): the game's start then runs at its own speed, whose frames are
    /// counted by the time they take.
    fn frames_matter(&self) -> bool {
        self.scripted()
            || self.stage.is_some()
            || !self.places.is_empty()
            || self.trace_mario.is_some()
            || self.trace_gx.is_some()
            || self.trace_panes.is_some()
            || self.render.dump.is_some()
    }

    /// The run is scripted: only what its options say is pressed, pointed at and held counts.
    fn scripted(&self) -> bool {
        !self.presses.is_empty() || !self.points.is_empty() || !self.sticks.is_empty() || !self.holds.is_empty() || self.second_player()
    }
}

/// When a scripted press happens.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
enum When {
    /// This long after start.
    After(Duration),
    /// When this frame is shown (numbered as frame dumps are). Unlike a time, this lands at the
    /// same point in the game from run to run, however fast the run goes.
    Frame(u64),
}

fn parse_options(mut args: impl Iterator<Item = String>) -> Result<Options, String> {
    let mut options = Options {
        disc: None,
        nand: None,
        timeout: None,
        verbosity: 1,
        headless: false,
        replay: None,
        mute: false,
        sound: false,
        dump_audio: None,
        render: sb4_render::Settings {
            aspect: widescreen::NATIVE_ASPECT,
            scale: 1.0,
            anisotropy: 1,
            texture_filter: sb4_settings::TextureFilter::Game,
            msaa: 1,
            vsync: sb4_settings::Vsync::Off,
            refresh_rate: None,
            lines: None,
            gpu: String::new(),
            reflex: sb4_settings::Reflex::Off,
            upscaler: sb4_settings::Upscaler::Off,
            upscale_quality: sb4_settings::UpscaleQuality::Quality,
            frame_generation: sb4_settings::FrameGeneration::Off,
            kits: None,
            // HDR, 10-bit colour and their settings are the display settings': the window
            // takes them from there once it knows its screen.
            hdr: false,
            ten_bit: false,
            scrgb: false,
            tone: sb4_render::hdr::Tone::default(),
            glow: 1.0,
            sharpen: 0.0,
            line_blend: false,
            interpolate: true,
            frame_cap: sb4_settings::FramerateCap::Uncapped,
            frame_cap_custom: 144,
            dump: None,
            hd_pack: None,
            texture_pack: None,
            frame_log: None,
            covers_monitor: false,
            cache_dir: None,
            path_tracing: sb4_render::PathTracing::default(),
        },
        scale: None,
        vk_validation: false,
        background: false,
        hdr_calibration: false,
        settings: None,
        presses: Vec::new(),
        holds: Vec::new(),
        stage: None,
        places: Vec::new(),
        trace_mario: None,
        points: Vec::new(),
        sticks: Vec::new(),
        points2: Vec::new(),
        holds2: Vec::new(),
        leave2: None,
        trace_gx: None,
        aspect: None,
        window: None,
        trace_panes: None,
        overlay: None,
        from_launcher: None,
    };
    let (mut dump_every, mut dump_from, mut dump_to, mut dump_blend) = (60, 0, None, None);
    while let Some(arg) = args.next() {
        let mut value = || args.next().ok_or_else(|| format!("{arg} needs a value"));
        match arg.as_str() {
            "--disc" => options.disc = Some(PathBuf::from(value()?)),
            "--nand" => options.nand = Some(PathBuf::from(value()?)),
            "--timeout" => options.timeout = Some(value()?.parse().map_err(|_| "--timeout takes seconds".to_string())?),
            "--settings" => options.settings = Some(PathBuf::from(value()?)),
            "--press" => options.presses.push(parse_press(&value()?)?),
            "--hold" => options.holds.push(parse_hold(&value()?)?),
            "--place" => options.places.push(parse_place(&value()?)?),
            "--trace-mario" => options.trace_mario = Some(parse_frames(&value()?).map_err(|e| format!("--trace-mario {e}"))?),
            "--stage" => options.stage = Some(parse_stage(&value()?)?),
            "--point" => options.points.push(parse_point(&value()?)?),
            "--stick" => options.sticks.push(parse_stick(&value()?)?),
            "--point2" => options.points2.push(parse_point(&value()?)?),
            "--hold2" => options.holds2.push(parse_hold(&value()?)?),
            "--leave2" => {
                let text = value()?;
                let frame = text.strip_prefix(['f', 'F']).and_then(|f| f.parse().ok());
                options.leave2 = Some(frame.ok_or_else(|| format!("--leave2 takes f<frame>, not {text}"))?);
            }
            "--headless" => options.headless = true,
            "--replay" => options.replay = Some(PathBuf::from(value()?)),
            "--mute" => options.mute = true,
            "--sound" => options.sound = true,
            "--dump-audio" => options.dump_audio = Some(PathBuf::from(value()?)),
            "--scale" => {
                let text = value()?;
                let scale = text.parse::<f32>().ok().filter(|s| (0.25..=8.0).contains(s));
                options.scale = Some(scale.ok_or(format!("--scale takes a number from 0.25 to 8 (times the picture's size on screen), not {text}"))?);
            }
            "--vsync" => options.render.vsync = sb4_settings::Vsync::On,
            "--dump-frames" => {
                options.render.dump = Some(sb4_render::Dump { dir: PathBuf::from(value()?), every: 0, from: 0, to: None, blend: None })
            }
            "--dump-every" => dump_every = value()?.parse().map_err(|_| "--dump-every takes a frame count".to_string())?,
            "--dump-from" => dump_from = value()?.parse().map_err(|_| "--dump-from takes a frame number".to_string())?,
            "--dump-to" => dump_to = Some(value()?.parse().map_err(|_| "--dump-to takes a frame number".to_string())?),
            "--dump-blend" => {
                let text = value()?;
                let t = text.parse::<f32>().ok().filter(|t| (0.0..=1.0).contains(t));
                dump_blend = Some(t.ok_or(format!("--dump-blend takes a share from 0 to 1, not {text}"))?);
            }
            "--vk-validation" => options.vk_validation = true,
            "--frame-log" => options.render.frame_log = Some(PathBuf::from(value()?)),
            "--background" => options.background = true,
            "--hdr-calibration" => options.hdr_calibration = true,
            "--trace-gx" => options.trace_gx = Some(parse_frames(&value()?).map_err(|e| format!("--trace-gx {e}"))?),
            "--aspect" => options.aspect = Some(parse_aspect(&value()?)?),
            "--window" => {
                let text = value()?;
                let size = text.split_once('x').and_then(|(w, h)| Some((w.parse::<u32>().ok()?, h.parse::<u32>().ok()?)));
                options.window = Some(
                    size.filter(|&(w, h)| (320..=16384).contains(&w) && (240..=16384).contains(&h))
                        .ok_or(format!("--window takes a size like 1280x720, not {text}"))?,
                );
            }
            "--overlay" => {
                let text = value()?;
                options.overlay = Some(sb4_settings::PerformanceOverlay::from_name(&text).ok_or(format!("--overlay takes off, fps or dev, not {text}"))?);
            }
            "--trace-panes" => options.trace_panes = Some(parse_frames(&value()?).map_err(|e| format!("--trace-panes {e}"))?),
            sb4_settings::FROM_LAUNCHER => {
                options.from_launcher = Some(value()?.parse().map_err(|_| format!("{} takes the launcher's process id", sb4_settings::FROM_LAUNCHER))?)
            }
            "-v" => options.verbosity = 2,
            "-vv" => options.verbosity = 3,
            "-q" => options.verbosity = 0,
            other => return Err(format!("unknown option {other}")),
        }
    }
    if let Some(dump) = options.render.dump.as_mut() {
        dump.every = dump_every.max(1);
        dump.from = dump_from;
        dump.to = dump_to;
        dump.blend = dump_blend;
    } else if dump_blend.is_some() || dump_to.is_some() {
        return Err("--dump-blend and --dump-to go with --dump-frames".into());
    }
    // Without a window no frame is shown, so these would silently do nothing.
    if options.headless {
        if options.trace_gx.is_some() || options.trace_panes.is_some() || options.render.dump.is_some() || options.trace_mario.is_some() || !options.places.is_empty() {
            return Err("--trace-gx, --trace-panes, --trace-mario, --place and --dump-frames need the window: leave out --headless".into());
        }
        if options.presses.iter().any(|(when, _)| matches!(when, When::Frame(_))) {
            return Err("presses at a frame (<button>@f<frame>) need the window: leave out --headless".into());
        }
        if !options.points.is_empty() || !options.sticks.is_empty() || !options.holds.is_empty() || options.second_player() {
            return Err("--point, --stick, --hold, --point2 and --hold2 need the window: leave out --headless".into());
        }
        if options.replay.is_some() {
            return Err("--replay draws in the window: leave out --headless".into());
        }
    }
    Ok(options)
}

/// `<width>:<height>` (as in `21:9`) or a ratio (as in `2.39`).
fn parse_aspect(text: &str) -> Result<f64, String> {
    let bad = || format!("--aspect takes a ratio like 21:9 or 2.39, not {text}");
    let ratio = match text.split_once(':') {
        Some((w, h)) => w.trim().parse::<f64>().map_err(|_| bad())? / h.trim().parse::<f64>().map_err(|_| bad())?,
        None => text.trim().parse::<f64>().map_err(|_| bad())?,
    };
    if ratio.is_finite() && (0.5..=10.0).contains(&ratio) { Ok(ratio) } else { Err(bad()) }
}

/// `<frame>` or `<first>-<last>`, frames counting from 1.
fn parse_frames(text: &str) -> Result<std::ops::RangeInclusive<u64>, String> {
    let bad = || format!("takes a frame or a range of frames like 600-602, not {text}");
    let (first, last) = text.split_once('-').unwrap_or((text, text));
    let (first, last): (u64, u64) = (first.parse().map_err(|_| bad())?, last.parse().map_err(|_| bad())?);
    if first == 0 || last < first {
        return Err(bad());
    }
    Ok(first..=last)
}

/// `<button>@<seconds>` or `<button>@f<frame>`, e.g. `A@3.5` or `A@f3600`.
fn parse_press(text: &str) -> Result<(When, u32), String> {
    let bad = || {
        format!(
            "--press takes <button>@<seconds> or <button>@f<frame> with a button of A B 1 2 + - UP DOWN LEFT RIGHT Z C or SPIN (a shake of the remote), not {text}"
        )
    };
    let (name, at) = text.split_once('@').ok_or_else(bad)?;
    let bit = parse_button(name).ok_or_else(bad)?;
    let when = match at.strip_prefix(['f', 'F']) {
        Some(frame) => When::Frame(frame.parse().map_err(|_| bad())?),
        // A time from now: not negative, not NaN, and one a Duration can hold.
        None => When::After(at.parse().ok().and_then(|s: f64| Duration::try_from_secs_f64(s).ok()).ok_or_else(bad)?),
    };
    Ok((when, bit))
}

/// The bit of a button's name (or [`SPIN`]).
fn parse_button(name: &str) -> Option<u32> {
    use sb4_input::button;
    Some(match name.to_ascii_uppercase().as_str() {
        "SPIN" => SPIN,
        "A" => button::A,
        "B" => button::B,
        "1" => button::ONE,
        "2" => button::TWO,
        "+" | "PLUS" => button::PLUS,
        "-" | "MINUS" => button::MINUS,
        "UP" => button::UP,
        "DOWN" => button::DOWN,
        "LEFT" => button::LEFT,
        "RIGHT" => button::RIGHT,
        "Z" => button::Z,
        "C" => button::C,
        _ => return None,
    })
}

/// `<button>:<frames>@f<frame>`: from that frame on the button is held for that many frames.
fn parse_hold(text: &str) -> Result<Hold, String> {
    let bad = || format!("--hold takes <button>:<frames>@f<frame> with a button of A B 1 2 + - UP DOWN LEFT RIGHT Z C, not {text}");
    let (what, frame) = text.split_once('@').ok_or_else(bad)?;
    let at = frame.strip_prefix(['f', 'F']).and_then(|f| f.parse().ok()).ok_or_else(bad)?;
    let (name, frames) = what.split_once(':').ok_or_else(bad)?;
    let bits = parse_button(name).filter(|&bits| bits != SPIN).ok_or_else(bad)?;
    Ok(Hold { bits, at, frames: frames.parse().ok().filter(|&frames| frames > 0).ok_or_else(bad)? })
}

/// `--replay`: draws each frame recorded in `from` (see [`sb4_hw::gx::record`]) a few times over, the
/// last time as it was: the copies of the picture it reads before it makes them are then there.
/// Frame dumps number them: the n-th file's pictures are up to that many times n, and the names are
/// printed with the numbers. `SB4_REPLAYS` sets how many times (6 otherwise): HD textures are
/// loaded while a frame is drawn, and take some more.
fn replay(from: &Path) {
    let times = std::env::var("SB4_REPLAYS").ok().and_then(|n| n.parse::<u64>().ok()).unwrap_or(6).max(1);
    let mut files: Vec<PathBuf> = match std::fs::read_dir(from) {
        Ok(entries) => entries.flatten().map(|e| e.path()).filter(|p| p.extension().is_some_and(|e| e == "dff")).collect(),
        Err(_) => vec![from.to_path_buf()],
    };
    files.sort();
    let mut picture = 0;
    for file in &files {
        let Some(recording) = std::fs::read(file).ok().and_then(|bytes| sb4_hw::gx::record::Recording::load(&bytes)) else {
            eprintln!("[replay] {} is not a recorded frame", file.display());
            continue;
        };
        for _ in 0..times {
            sb4_hw::play_recording(&recording);
            // No faster than they are drawn.
            std::thread::sleep(Duration::from_millis(40));
        }
        picture += times;
        eprintln!("[replay] {picture:06} {}", file.display());
    }
    std::thread::sleep(Duration::from_secs(2));
    sb4_render::exit(0);
}

/// `<x>,<y>,<z>@f<frame>`: Mario is put at that place in the level when that frame is shown.
fn parse_place(text: &str) -> Result<(u64, [f32; 3]), String> {
    let bad = || format!("--place takes <x>,<y>,<z>@f<frame> with the level's coordinates (see --trace-mario), not {text}");
    let (at, frame) = text.split_once('@').ok_or_else(bad)?;
    let frame = frame.strip_prefix(['f', 'F']).and_then(|f| f.parse().ok()).ok_or_else(bad)?;
    let coords: Vec<f32> = at.split(',').map(|v| v.trim().parse::<f32>().ok().filter(|v| v.is_finite()).ok_or_else(bad)).collect::<Result<_, _>>()?;
    let [x, y, z] = coords[..] else { return Err(bad()) };
    Ok((frame, [x, y, z]))
}

/// `<name>[:<scenario>][@f<frame>]`: a galaxy's name (a folder of the game's `StageData`) and scenario (1 when not
/// given); the frame, counted in the game's own main loop frames, is the earliest it goes.
fn parse_stage(text: &str) -> Result<(String, u32, u64), String> {
    let bad = || format!("--stage takes <name>[:<scenario>][@f<frame>], like YosshiHomeGalaxy:2, not {text}");
    let (what, frame) = match text.split_once('@') {
        Some((what, frame)) => (what, frame.strip_prefix(['f', 'F']).and_then(|f| f.parse().ok()).ok_or_else(bad)?),
        None => (text, 0),
    };
    let (name, scenario) = match what.split_once(':') {
        Some((name, scenario)) => (name, scenario.parse().ok().filter(|s| (1..=99).contains(s)).ok_or_else(bad)?),
        None => (what, 1),
    };
    if name.is_empty() || name.len() > 40 || !name.chars().all(|c| c.is_ascii_alphanumeric() || c == '_') {
        return Err(bad());
    }
    Ok((name.to_string(), scenario, frame))
}

/// `<x>,<y>@f<frame>`: from that frame on, the remote points at (x, y), each from -1 to 1 across
/// the picture (x to the right, y down).
fn parse_point(text: &str) -> Result<(u64, [f32; 2]), String> {
    let bad = || format!("--point takes <x>,<y>@f<frame> with x and y from -1 to 1 (x right, y down), not {text}");
    let (at, frame) = text.split_once('@').ok_or_else(bad)?;
    let frame = frame.strip_prefix(['f', 'F']).and_then(|f| f.parse().ok()).ok_or_else(bad)?;
    let (x, y) = at.split_once(',').ok_or_else(bad)?;
    let coord = |v: &str| v.trim().parse::<f32>().ok().filter(|v| (-1.0..=1.0).contains(v)).ok_or_else(bad);
    Ok((frame, [coord(x)?, coord(y)?]))
}

/// `<x>,<y>@f<frame>`: from that frame on, the Nunchuk stick is held at (x, y), each from -1
/// to 1 (x right, y up); `0,0` lets go.
fn parse_stick(text: &str) -> Result<(u64, [f32; 2]), String> {
    parse_point(text).map_err(|_| format!("--stick takes <x>,<y>@f<frame> with x and y from -1 to 1 (x right, y up), not {text}"))
}

/// Moves the scripted remote's pointer or stick (`what`, by `apply`) to where `script` says
/// when their frames are shown.
fn script_positions(script: &[(u64, [f32; 2])], shown: Arc<AtomicU64>, what: &'static str, apply: fn([f32; 2])) {
    let mut script = script.to_vec();
    script.sort_by_key(|&(frame, _)| frame);
    std::thread::spawn(move || {
        for (frame, at) in script {
            while shown.load(Ordering::Relaxed) < frame {
                std::thread::sleep(Duration::from_millis(1));
            }
            apply(at);
            eprintln!("[input] scripted {what} at {},{} from frame {frame}", at[0], at[1]);
        }
    });
}

/// Presses the buttons in `bits` once, and shakes the remote if it has [`SPIN`].
fn tap(bits: u32) {
    if bits & SPIN != 0 {
        sb4_input::tap_shake();
    }
    sb4_input::tap(bits & !SPIN);
}

/// Holds the scripted buttons from their frame for their number of frames.
fn script_holds(holds: &[Hold], shown: Arc<AtomicU64>, what: &'static str, apply: fn(u32)) {
    if holds.is_empty() {
        return;
    }
    // Each change is (frame, bits, held from then on): a hold's start, and its end.
    let mut changes: Vec<(u64, u32, bool)> = holds.iter().flat_map(|h| [(h.at, h.bits, true), (h.at.saturating_add(h.frames), h.bits, false)]).collect();
    changes.sort_by_key(|&(frame, _, on)| (frame, on));
    std::thread::spawn(move || {
        // How many holds have each button down, so that a hold ending does not let go of a button another one still holds.
        let mut counts = [0u32; 32];
        for (frame, bits, on) in changes {
            while shown.load(Ordering::Relaxed) < frame {
                std::thread::sleep(Duration::from_millis(1));
            }
            for (_, count) in counts.iter_mut().enumerate().filter(|(bit, _)| bits >> bit & 1 != 0) {
                *count = if on { *count + 1 } else { count.saturating_sub(1) };
            }
            let held = counts.iter().enumerate().fold(0u32, |held, (bit, &count)| if count > 0 { held | 1 << bit } else { held });
            apply(held);
            eprintln!("[input] scripted {what} of {held:#x} from frame {frame}");
        }
    });
}

/// Presses the scripted buttons when their time or frame comes. `shown` is the number of the
/// last frame shown.
fn script_presses(presses: &[(When, u32)], shown: Arc<AtomicU64>) {
    let mut presses = presses.to_vec();
    presses.sort();
    // Buttons given the same time go in one tap, so the game sees them in the same frame.
    let mut taps: Vec<(When, u32)> = Vec::new();
    for (when, bit) in presses {
        match taps.last_mut() {
            Some((last, bits)) if *last == when => *bits |= bit,
            _ => taps.push((when, bit)),
        }
    }
    let (timed, framed): (Vec<_>, Vec<_>) = taps.into_iter().partition(|(when, _)| matches!(when, When::After(_)));
    if !timed.is_empty() {
        std::thread::spawn(move || {
            let start = std::time::Instant::now();
            for (when, bits) in timed {
                let When::After(at) = when else { continue };
                std::thread::sleep(at.saturating_sub(start.elapsed()));
                tap(bits);
                eprintln!("[input] scripted press at {} s", at.as_secs_f64());
            }
        });
    }
    if !framed.is_empty() {
        std::thread::spawn(move || {
            for (when, bits) in framed {
                let When::Frame(frame) = when else { continue };
                while shown.load(Ordering::Relaxed) < frame {
                    std::thread::sleep(Duration::from_millis(1));
                }
                tap(bits);
                eprintln!("[input] scripted press at frame {frame}");
            }
        });
    }
}

fn on_attention() {
    eprintln!("stopping after the requested time");
    sb4_render::exit(2);
}

/// The folder holding the game's `sys` and `files` within `dir`: `dir` itself, its `DATA` (a
/// Dolphin extraction), or, for a `files` folder, its parent. The launcher accepts the same.
fn game_files_in(dir: &Path) -> Option<PathBuf> {
    let mut bases = vec![dir.to_path_buf(), dir.join("DATA")];
    if dir.file_name().is_some_and(|name| name.eq_ignore_ascii_case("files")) {
        bases.extend(dir.parent().map(Path::to_path_buf));
    }
    bases.into_iter().find(|base| base.join("sys").join("main.dol").is_file())
}

/// The game workspace this program was built in (`<checkout>/game`, the program being
/// `game/target/<profile>/sb4-game`, with `.exe` on Windows), when it runs from there. On macOS
/// also from the app bundle that `sb4 build` makes in the checkout's `target/<profile>`.
fn checkout_game_dir() -> Option<PathBuf> {
    let exe = std::env::current_exe().ok()?;
    #[cfg(target_os = "macos")]
    if let Some(app) = sb4_settings::app_bundle(&exe) {
        let game = app.parent()?.parent()?.parent()?.join("game");
        return (game.join("app").is_dir() && game.join("Cargo.toml").is_file()).then_some(game);
    }
    let game = exe.parent()?.parent()?.parent()?;
    (game.join("app").is_dir() && game.join("Cargo.toml").is_file()).then(|| game.to_path_buf())
}

/// Where the game's files are: `--disc`, else the game folder chosen in the launcher, else
/// `extracted/` in this checkout, else `../extracted` from the working folder. The launcher
/// starts the game from the program's own folder, so the working folder alone is not enough.
fn find_disc(given: Option<&Path>, game: &sb4_settings::GameSettings) -> Result<PathBuf, String> {
    if let Some(dir) = given {
        return Ok(game_files_in(dir).unwrap_or_else(|| dir.to_path_buf()));
    }
    let mut places = Vec::new();
    let mut image_only = false;
    match game.source() {
        Some(sb4_settings::GameSource::Extracted(dir)) => places.push(dir),
        Some(sb4_settings::GameSource::Disc { .. }) => image_only = true,
        None => {}
    }
    if let Some(root) = checkout_game_dir().as_deref().and_then(Path::parent) {
        places.push(root.join("extracted"));
    }
    places.push(PathBuf::from("../extracted"));
    if let Some(found) = places.iter().find_map(|dir| game_files_in(dir)) {
        return Ok(found);
    }
    let looked = places.iter().map(|p| p.display().to_string()).collect::<Vec<_>>().join(", ");
    let image = if image_only { " The game cannot read the disc image itself yet: it needs the extracted files." } else { "" };
    Err(format!(
        "no game files (sys/main.dol) found; looked in {looked}.{image} Choose the extracted game folder in the launcher, or pass --disc <folder with sys and files>."
    ))
}

/// A finished HD texture pack and the keys of the textures it has: `hd/pack` in this checkout,
/// else `hd/pack` beside this program.
fn find_hd_pack() -> Option<(PathBuf, std::collections::HashSet<u64>)> {
    let dir = hd_pack_dir()?;
    let keys = std::fs::read_dir(&dir)
        .ok()?
        .flatten()
        .filter_map(|entry| {
            let name = entry.file_name();
            let hex = name.to_str()?.strip_suffix(".dds")?;
            (hex.len() == 16).then(|| u64::from_str_radix(hex, 16).ok()).flatten()
        })
        .collect();
    Some((dir, keys))
}

/// Where the finished HD texture pack is, if one has been built: in this checkout, else beside
/// this program. `SB4_HD_PACK=<folder>` names another first, for trying a pack out.
fn hd_pack_dir() -> Option<PathBuf> {
    // Said once: a folder named to try a pack out that holds no finished pack is passed over,
    // and the pack that loads in its place is not the one that was meant.
    static NAMED: std::sync::Once = std::sync::Once::new();
    let named = std::env::var_os("SB4_HD_PACK").filter(|dir| !dir.is_empty()).map(PathBuf::from);
    if let Some(dir) = named.as_ref().filter(|dir| !sb4_hd::is_complete(dir)) {
        NAMED.call_once(|| eprintln!("SB4_HD_PACK: no finished HD texture pack of this version in {}; looking in the usual places", dir.display()));
    }
    let places = [
        named,
        checkout_game_dir().and_then(|game| Some(sb4_hd::pack_dir_in_checkout(game.parent()?))),
        std::env::current_exe().ok().and_then(|exe| Some(sb4_hd::pack_dir_in_checkout(exe.parent()?))),
    ];
    places.into_iter().flatten().find(|dir| sb4_hd::is_complete(dir))
}

/// Where the upscaler kits were fetched (`sb4 build`): `hd/kits` in this checkout, else beside
/// this program.
fn kits_dir() -> Option<PathBuf> {
    let places = [
        checkout_game_dir().and_then(|game| Some(sb4_hd::kits_dir_in_checkout(game.parent()?))),
        std::env::current_exe().ok().and_then(|exe| Some(sb4_hd::kits_dir_in_checkout(exe.parent()?))),
    ];
    places.into_iter().flatten().find(|dir| dir.is_dir())
}

/// The console's internal storage (saves): `--nand`, else for a program in an app bundle the
/// `nand` folder of the settings (the signed bundle is not written to, and may be read-only),
/// else `game/nand` in this checkout (where runs from `game/` have always kept it), else `nand`
/// beside this program.
fn find_nand(given: Option<PathBuf>) -> PathBuf {
    #[cfg(target_os = "macos")]
    let in_bundle = std::env::current_exe().ok().filter(|exe| sb4_settings::app_bundle(exe).is_some()).map(|_| sb4_settings::Settings::bundle_nand_dir());
    #[cfg(not(target_os = "macos"))]
    let in_bundle = None;
    given
        .or(in_bundle)
        .or_else(|| checkout_game_dir().map(|game| game.join("nand")))
        .or_else(|| Some(std::env::current_exe().ok()?.parent()?.join("nand")))
        .unwrap_or_else(|| PathBuf::from("nand"))
}

/// The game's sound output, which the settings menu turns up and down and moves to another
/// device while the game runs, and plays its own interface sounds over.
struct Sound {
    /// The open output: none in a silent run, or when no device could be opened.
    output: Mutex<Option<sb4_audio::output::Output>>,
    /// The volumes and device wanted now.
    wanted: Mutex<sb4_audio::output::Settings>,
    /// With `--dump-audio`: the menu's sounds asked for and not yet written to its file.
    recorded: Option<Mutex<Vec<OneShot>>>,
    /// The run plays no sound at all (muted, windowless or scripted).
    silent: bool,
    /// Whether sound is playing, and what to say about it, as the launcher's Audio page says it;
    /// and the device that was said of.
    status: Mutex<(bool, String)>,
    said_of: Mutex<String>,
    /// A thread is moving the sound to the device wanted.
    moving: AtomicBool,
    /// `--dump-audio`'s second file: what the game sent to the Wii Remote's speaker.
    speaker_dump: Mutex<Option<SpeakerDump>>,
    /// The game's own sound is faded out: it is held still, or muted in the background.
    hushed: AtomicBool,
    /// How many times its own speed the game runs at (fast-forward), for the sound output.
    speed: std::sync::atomic::AtomicU32,
}

/// The sound sent to the remote's speaker, written as it plays: silence fills the time when
/// nothing was sent, so the file lines up with the run.
struct SpeakerDump {
    wav: sb4_audio::wav::WavFile,
    /// When the samples written so far end, by the clock.
    end: Instant,
}

static SOUND: OnceLock<Arc<Sound>> = OnceLock::new();

/// Plays what the game sends to the speaker of the Wii Remote on channel `chan` (`remote.rs`):
/// mono samples at `rate`, each times `gain`. The dump file takes the first player's as they are.
fn speaker_push(chan: u32, samples: &[i16], rate: u32, gain: f32) {
    let Some(sound) = SOUND.get() else { return };
    if let Some(output) = &*sound.output.lock().unwrap() {
        output.push_speaker(chan as usize, samples, rate, gain);
    }
    if chan != 0 {
        return;
    }
    let mut dump = sound.speaker_dump.lock().unwrap();
    if let Some(open) = dump.as_mut() {
        let now = Instant::now();
        let mut stereo: Vec<[i16; 2]> = Vec::new();
        // The samples are played end to end; a pause longer than a packet's jitter is silence.
        if now > open.end + Duration::from_millis(3) {
            let silence = (now - open.end).as_secs_f64() * rate as f64;
            stereo.resize(silence as usize, [0, 0]);
            open.end = now;
        }
        stereo.extend(samples.iter().map(|&s| [s, s]));
        open.end += Duration::from_secs_f64(samples.len() as f64 / rate as f64);
        if let Err(e) = open.wav.push(&stereo, rate) {
            eprintln!("error: writing the speaker's sound file: {e}; no more of it is written");
            *dump = None;
        }
    }
}

/// How many of the samples of the remote on channel `chan` are queued on the host, not yet played.
fn speaker_backlog(chan: u32) -> usize {
    SOUND.get().and_then(|sound| sound.output.lock().unwrap().as_ref().map(|output| output.speaker_backlog(chan as usize))).unwrap_or(0)
}

/// Stops the sound of the remote on channel `chan` (its speaker was switched off or muted).
fn speaker_clear(chan: u32) {
    if let Some(sound) = SOUND.get()
        && let Some(output) = &*sound.output.lock().unwrap()
    {
        output.clear_speaker(chan as usize);
    }
}

impl Sound {
    /// Where the sound plays, in words, `wanted` being the device asked for (none: the default).
    fn playing_on(device: &str, wanted: &str) -> String {
        if wanted.is_empty() || device == wanted { format!("Playing on {device}") } else { format!("\"{wanted}\" is not there or not working; playing on {device}") }
    }

    /// Opens the device `settings` names (the default one if it is not there) and says where
    /// the sound went.
    fn open(settings: &sb4_audio::output::Settings) -> (Option<sb4_audio::output::Output>, (bool, String)) {
        match sb4_audio::output::Output::open(settings) {
            Ok(output) => {
                let status = Sound::playing_on(&output.device(), &settings.device);
                (Some(output), (true, status))
            }
            Err(e) => (None, (false, format!("No sound: {e}"))),
        }
    }

    /// Plays one of the settings menu's sounds over the game's: on the device, and into
    /// `--dump-audio`'s file.
    fn play(&self, sound: OneShot) {
        if let Some(recorded) = &self.recorded {
            let mut recorded = recorded.lock().unwrap();
            if recorded.len() < sb4_audio::oneshot::MAX_VOICES {
                recorded.push(sound.clone());
            }
        }
        if let Some(output) = &*self.output.lock().unwrap() {
            output.play(sound);
        }
    }

    /// Fades the game's own sound out or back in, on the output open now and on any opened
    /// later.
    fn hush(&self, hushed: bool) {
        self.hushed.store(hushed, Ordering::Relaxed);
        if let Some(output) = &*self.output.lock().unwrap() {
            output.hush(hushed);
        }
    }

    /// The game runs at `speed` times its own speed from here on: the output plays that share
    /// of its sound (the one open now, and any opened later).
    fn set_speed(&self, speed: u32) {
        self.speed.store(speed, Ordering::Relaxed);
        if let Some(output) = &*self.output.lock().unwrap() {
            output.set_speed(speed);
        }
    }

    /// Puts the settings menu's volumes and device in effect. A new device is opened on a
    /// thread of its own (it takes a moment), and the old one plays until it is.
    fn apply(self: &Arc<Self>, audio: &sb4_settings::AudioSettings) {
        let device_changed = {
            let mut wanted = self.wanted.lock().unwrap();
            let changed = wanted.device != audio.output_device;
            wanted.volume = audio.master_volume;
            wanted.effects = audio.effects_volume;
            wanted.device = audio.output_device.clone();
            changed
        };
        if self.silent {
            return;
        }
        if let Some(output) = &*self.output.lock().unwrap() {
            output.set_volume(audio.master_volume);
            output.set_effects_volume(audio.effects_volume);
        }
        if !device_changed || self.moving.swap(true, Ordering::AcqRel) {
            // The thread already moving the sound takes the latest device wanted.
            return;
        }
        let sound = self.clone();
        let spawned = std::thread::Builder::new().name("audio-device".into()).spawn(move || sound.move_to_wanted());
        if spawned.is_err() {
            self.moving.store(false, Ordering::Release);
        }
    }

    /// Opens the device wanted and plays there from then on. For the thread that has set
    /// `moving`.
    fn move_to_wanted(&self) {
        loop {
            let wanted = self.wanted.lock().unwrap().clone();
            let (output, status) = Sound::open(&wanted);
            match output {
                Some(output) => {
                    // The old output stops outside the lock: stopping waits for its thread.
                    let old = self.output.lock().unwrap().replace(output);
                    drop(old);
                    // Turned up or down while it was being opened: the volumes wanted now,
                    // set once the new output is the one a later change reaches.
                    let (volume, effects) = {
                        let wanted = self.wanted.lock().unwrap();
                        (wanted.volume, wanted.effects)
                    };
                    if let Some(output) = &*self.output.lock().unwrap() {
                        output.set_volume(volume);
                        output.set_effects_volume(effects);
                        output.hush(self.hushed.load(Ordering::Relaxed));
                        output.set_speed(self.speed.load(Ordering::Relaxed));
                    }
                    *self.status.lock().unwrap() = status;
                }
                None => {
                    let playing = self.output.lock().unwrap().is_some();
                    let mut said = self.status.lock().unwrap();
                    *said = (playing, if playing { format!("{}; the sound stays where it was", status.1) } else { status.1 });
                }
            }
            self.moving.store(false, Ordering::Release);
            // Changed again meanwhile: once more, unless another thread has taken it up.
            if self.wanted.lock().unwrap().device == wanted.device || self.moving.swap(true, Ordering::AcqRel) {
                break;
            }
        }
    }

    /// There was no device to play on when the game started: looks for one now and then (one may
    /// be plugged in, or Windows' sound may have been slower to start than the game).
    fn wait_for_device(self: &Arc<Self>) {
        let sound = self.clone();
        let _ = std::thread::Builder::new().name("audio-wait".into()).spawn(move || {
            let mut pause = Duration::from_secs(2);
            loop {
                std::thread::sleep(pause);
                pause = (pause * 2).min(Duration::from_secs(16));
                if sound.output.lock().unwrap().is_some() {
                    break;
                }
                if !sound.moving.swap(true, Ordering::AcqRel) {
                    sound.move_to_wanted();
                }
            }
        });
    }
}

/// What the settings menu asks of this program: what only it can put in effect while the game
/// runs, and how its sound is doing.
struct MenuHost {
    sound: Arc<Sound>,
    /// The launcher's process id, when it started the game: it starts it again when asked to.
    from_launcher: Option<u32>,
    /// Where dumped textures go (see `Settings::texture_dump_dir`).
    dump_folder: PathBuf,
    /// The HD pack's keys, when the game started with the pack: it is switched off and on
    /// again at once. (Started without it, the renderer has no reader for its copies, and the
    /// pack comes on at the next start.)
    hd_keys: Option<Arc<std::collections::HashSet<u64>>>,
}

/// The last texture pack asked for while the game runs: a pack read after a later one was
/// asked for is not put in place.
static PACK_ASKED: std::sync::Mutex<u64> = std::sync::Mutex::new(0);

/// Reads the texture pack `graphics` name (none if it is off or has no folder) on a thread of
/// its own, and puts it in place: the game's texture cache takes it at its next frame, and the
/// frame takes it to the renderer (see `TextureCache::set_community_pack`).
fn load_texture_pack(graphics: &sb4_settings::GraphicsSettings) {
    let folder = graphics.texture_pack.then(|| graphics.texture_pack_folder.clone()).flatten();
    let asked = {
        let mut last = PACK_ASKED.lock().unwrap_or_else(|e| e.into_inner());
        *last += 1;
        *last
    };
    let read = move || {
        let pack = folder.map(|folder| {
            let pack = sb4_hd::community::Pack::scan(&folder);
            eprintln!("Texture pack: {} textures in {} (read while the game runs)", pack.len(), folder.display());
            sb4_render::texture_pack_counted(&folder, pack.len());
            pack
        });
        let last = PACK_ASKED.lock().unwrap_or_else(|e| e.into_inner());
        if *last == asked {
            sb4_hw::set_community_pack(pack.filter(|p| !p.is_empty()).map(Arc::new));
        }
    };
    if std::thread::Builder::new().name("texture-pack".into()).spawn(read).is_err() {
        eprintln!("Texture pack: could not start reading it");
    }
}

/// Whether the process `id` is still running.
#[cfg(windows)]
fn process_runs(id: u32) -> bool {
    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn OpenProcess(access: u32, inherit: i32, id: u32) -> *mut std::ffi::c_void;
        fn WaitForSingleObject(handle: *mut std::ffi::c_void, milliseconds: u32) -> u32;
        fn CloseHandle(handle: *mut std::ffi::c_void) -> i32;
    }
    const SYNCHRONIZE: u32 = 0x0010_0000;
    const WAIT_TIMEOUT: u32 = 0x102;
    // SAFETY: the handle is used only while it is open, and closed here.
    unsafe {
        let handle = OpenProcess(SYNCHRONIZE, 0, id);
        if handle.is_null() {
            return false;
        }
        let runs = WaitForSingleObject(handle, 0) == WAIT_TIMEOUT;
        CloseHandle(handle);
        runs
    }
}

/// Whether the process `id` is still running: signal 0 only asks, and a process of another
/// user answers that it is there but may not be signalled.
#[cfg(target_os = "macos")]
fn process_runs(id: u32) -> bool {
    // SAFETY: signal 0 sends nothing; the call only checks that the process can be signalled.
    unsafe { libc::kill(id as libc::pid_t, 0) == 0 || std::io::Error::last_os_error().raw_os_error() == Some(libc::EPERM) }
}

/// Linux: its `/proc` entry is there, and it has not ended (a process that has ended but not
/// been waited for is a zombie, `Z`, or dead, `X`).
#[cfg(not(any(windows, target_os = "macos")))]
fn process_runs(id: u32) -> bool {
    let Ok(stat) = std::fs::read_to_string(format!("/proc/{id}/stat")) else { return false };
    let state = stat.rsplit_once(')').and_then(|(_, rest)| rest.split_whitespace().next());
    !matches!(state, Some("Z" | "X") | None)
}

/// Tells the launcher `launcher` that this game is to be started again and has written all it
/// has to (see [`sb4_settings::restart_event_name`]). A launcher that does not look for it is not
/// harmed: it sees the process end.
#[cfg(windows)]
fn announce_leaving(launcher: u32) {
    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn OpenEventW(access: u32, inherit: i32, name: *const u16) -> *mut std::ffi::c_void;
        fn SetEvent(handle: *mut std::ffi::c_void) -> i32;
        fn CloseHandle(handle: *mut std::ffi::c_void) -> i32;
    }
    const EVENT_MODIFY_STATE: u32 = 0x0002;
    let name: Vec<u16> = sb4_settings::restart_event_name(launcher).encode_utf16().chain(Some(0)).collect();
    // SAFETY: the name ends in a zero, and the handle is used only while it is open.
    unsafe {
        let event = OpenEventW(EVENT_MODIFY_STATE, 0, name.as_ptr());
        if !event.is_null() {
            SetEvent(event);
            CloseHandle(event);
        }
    }
}

#[cfg(not(windows))]
fn announce_leaving(_launcher: u32) {}

impl sb4_render::MenuHost for MenuHost {
    fn apply(&self, before: &sb4_settings::Settings, after: &sb4_settings::Settings) {
        if after.display.hud != before.display.hud {
            widescreen::set_hud_at_edges(after.display.hud == sb4_settings::HudPlacement::Edges);
        }
        widescreen::set_path_tracing(after.graphics.path_tracing);
        let sound = |s: &sb4_settings::Settings| (s.audio.master_volume, s.audio.effects_volume, s.audio.output_device.clone());
        if sound(after) != sound(before) {
            self.sound.apply(&after.audio);
        }
        if after.play.text_speed != before.play.text_speed {
            text::set_speed(after.play.text_speed);
        }
        // The game's own mix of its music and its effects.
        let mix = |s: &sb4_settings::Settings| (s.audio.music_volume, s.audio.effects_volume);
        if mix(after) != mix(before) {
            hooks::VOLUMES.set(after.audio.music_volume, after.audio.effects_volume, Instant::now());
        }
        // The texture pack switched on or off (or, should the settings come to name another
        // folder, that one): read, and in place at once.
        let pack = |s: &sb4_settings::Settings| (s.graphics.texture_pack, s.graphics.texture_pack_folder.clone());
        if pack(after) != pack(before) {
            load_texture_pack(&after.graphics);
        }
        // HD textures off or on again, in a game that started with them: from the next frame.
        if after.graphics.hd_textures != before.graphics.hd_textures
            && let Some(keys) = &self.hd_keys
        {
            eprintln!("HD texture pack: {}", if after.graphics.hd_textures { "on again" } else { "off" });
            sb4_hw::switch_hd_pack(after.graphics.hd_textures.then(|| keys.clone()));
        }
        // Dumping started or stopped: at once. Started, every texture in use is decoded again
        // at the next frame, so the ones on screen are written too.
        if after.graphics.dump_textures != before.graphics.dump_textures {
            let dump = after.graphics.dump_textures.then(|| match sb4_hd::dump::Dumper::start(&self.dump_folder) {
                Ok(dump) => {
                    eprintln!("Dumping textures to {} ({} files there already)", self.dump_folder.display(), dump.known());
                    Some(dump)
                }
                Err(e) => {
                    eprintln!("Dumping textures: {} cannot be written to ({e})", self.dump_folder.display());
                    None
                }
            });
            if !after.graphics.dump_textures {
                eprintln!("Dumping textures: stopped");
            }
            sb4_hw::set_texture_dump(dump.flatten());
        }
    }

    fn reload_texture_pack(&self, settings: &sb4_settings::Settings) {
        load_texture_pack(&settings.graphics);
    }

    fn play_sound(&self, samples: &Arc<[f32]>, rate: f32, level: f32) {
        self.sound.play(OneShot { samples: samples.clone(), rate, level });
    }

    fn audio_devices(&self) -> Vec<String> {
        sb4_audio::output::devices()
    }

    fn audio_status(&self) -> (bool, String) {
        // The sound moves by itself when the system's default changes or a device goes.
        let device = self.sound.output.lock().unwrap().as_ref().map(|output| output.device());
        let wanted = self.sound.wanted.lock().unwrap().device.clone();
        let mut said = self.sound.status.lock().unwrap();
        let mut said_of = self.sound.said_of.lock().unwrap();
        if let Some(device) = device.filter(|device| *device != *said_of) {
            *said = (true, Sound::playing_on(&device, &wanted));
            *said_of = device;
        }
        said.clone()
    }

    fn before_exit(&self) {
        sb4_hw::finish_saving();
    }

    fn hush(&self, hushed: bool) {
        self.sound.hush(hushed);
    }

    fn fast_forward(&self, speed: u32) {
        self.sound.set_speed(speed);
    }

    #[cfg(target_os = "android")]
    fn restart(&self) -> i32 {
        eprintln!("reopen the Android activity to restart the game");
        0
    }

    #[cfg(not(target_os = "android"))]
    fn restart(&self) -> i32 {
        if let Some(launcher) = self.from_launcher.filter(|&launcher| process_runs(launcher)) {
            eprintln!("restarting: the launcher starts the game again");
            // Everything is on disk (`before_exit` came before): the launcher need not wait for
            // the system to be done with this process.
            sb4_hw::hand_over_saves();
            announce_leaving(launcher);
            return sb4_settings::RESTART_EXIT_CODE;
        }
        // Started on its own, or the launcher has been closed since: the same program with
        // the same options, once more.
        let started = std::env::current_exe().and_then(|exe| std::process::Command::new(exe).args(std::env::args_os().skip(1)).spawn());
        match started {
            Ok(_) => {
                eprintln!("restarting: the game was started again");
                0
            }
            Err(e) => {
                eprintln!("error: the game could not be started again: {e}");
                1
            }
        }
    }
}

/// Plays the game's sound on the output device chosen in the launcher, at its master volume,
/// unless the run is muted, windowless or scripted (without `--sound`); and writes it to
/// `--dump-audio`'s file. The music and effects volumes are the game's own to apply: its
/// sound system is given them (`hooks::VOLUMES`), so the sound arrives here with them in it,
/// and the file has them too. The settings menu's sounds are played over it, at the effects
/// volume; the file gets them as well, like the game's sound without the master volume.
fn start_sound(options: &Options, audio: &sb4_settings::AudioSettings) -> Result<Arc<Sound>, String> {
    let scripted = options.scripted() && !options.sound;
    let silent = options.mute || options.headless || scripted || options.hdr_calibration;
    hooks::VOLUMES.start(audio.music_volume, audio.effects_volume);
    let wanted = sb4_audio::output::Settings {
        volume: audio.master_volume,
        effects: audio.effects_volume,
        device: audio.output_device.clone(),
        rear: audio.speakers == sb4_settings::Speakers::Surround,
    };
    let (output, status) = if silent {
        (None, (false, "This run plays no sound".to_string()))
    } else {
        let (output, status) = Sound::open(&wanted);
        match &output {
            Some(output) if !audio.output_device.is_empty() && output.device() != audio.output_device => {
                eprintln!("sound device {:?} not found; using {}", audio.output_device, output.device())
            }
            Some(output) => eprintln!("sound on {}", output.device()),
            None => eprintln!("{}", status.1.replacen("No sound", "no sound", 1)),
        }
        (output, status)
    };
    let mut wav = match &options.dump_audio {
        Some(path) => Some(sb4_audio::wav::WavFile::create(path).map_err(|e| format!("{}: {e}", path.display()))?),
        None => None,
    };
    let speaker_dump = match &options.dump_audio {
        Some(path) => {
            let path = path.with_extension("speaker.wav");
            let wav = sb4_audio::wav::WavFile::create(&path).map_err(|e| format!("{}: {e}", path.display()))?;
            Some(SpeakerDump { wav, end: Instant::now() })
        }
        None => None,
    };
    let sound = Arc::new(Sound {
        output: Mutex::new(output),
        wanted: Mutex::new(wanted),
        recorded: wav.as_ref().map(|_| Mutex::new(Vec::new())),
        silent,
        status: Mutex::new(status),
        said_of: Mutex::default(),
        moving: AtomicBool::new(false),
        speaker_dump: Mutex::new(speaker_dump),
        hushed: AtomicBool::new(false),
        speed: std::sync::atomic::AtomicU32::new(1),
    });
    let _ = SOUND.set(sound.clone());
    if !silent && sound.output.lock().unwrap().is_none() {
        sound.wait_for_device();
    }
    if silent && wav.is_none() {
        return Ok(sound);
    }
    let path = options.dump_audio.clone();
    let playing = sound.clone();
    // The menu's sounds being written to the file.
    let mut over = OneShots::default();
    sb4_hw::set_audio_sink(Box::new(move |samples, rear, rate| {
        if let Some(output) = &*playing.output.lock().unwrap() {
            match rear.is_empty() {
                true => output.push(samples, rate),
                false => output.push_with_rear(samples, rear, rate),
            }
        }
        let Some(file) = wav.as_mut() else { return };
        // The file is stereo: the console's sounds behind are folded into it, as for a device
        // without rear speakers.
        let folded: Option<Vec<[i16; 2]>> = (!rear.is_empty()).then(|| sb4_audio::output::fold_rear(samples, rear));
        let samples = folded.as_deref().unwrap_or(samples);
        if let Some(recorded) = &playing.recorded {
            recorded.lock().unwrap().drain(..).for_each(|sound| over.start(sound));
        }
        let effects = playing.wanted.lock().unwrap().effects;
        // The game's samples as they are while no menu sound plays.
        let mixed = over.mixed(samples, rate, effects);
        if let Err(e) = file.push(mixed.as_deref().unwrap_or(samples), rate) {
            eprintln!("error: writing {}: {e}; no more sound goes to it", path.as_deref().unwrap_or(Path::new("")).display());
            wav = None;
        }
    }));
    Ok(sound)
}

/// The program's version as a crash report gives it: the package's, and the commit it was
/// built from when the build knew one.
fn version() -> String {
    match option_env!("SB4_COMMIT") {
        Some(commit) => format!("{} (commit {commit})", env!("CARGO_PKG_VERSION")),
        None => env!("CARGO_PKG_VERSION").to_string(),
    }
}

/// Ends the program over an error: its message, and a crash report of it.
fn fail(message: String) -> ExitCode {
    eprintln!("error: {message}");
    sb4_hw::crash::report_error(&message);
    ExitCode::FAILURE
}

/// Frames of the game's start before one shows anything (its black screens and loading draw 2 to
/// 4 things): from a frame with more on, the game is out of its start and runs at its own speed.
const BOOT_DRAWS: usize = 10;
/// The longest start, in game frames, which runs fast whatever it draws.
const BOOT_FRAMES: u64 = 600;

/// The frames the game hands over before the renderer exists, which come to the renderer in
/// order once it does: the game starts while the window and Vulkan are being made.
struct Late {
    /// The renderer's sink is there.
    ready: AtomicBool,
    sink: Mutex<Option<sb4_hw::gx::FrameSink>>,
    held_for_it: Condvar,
    /// Frames handed to the thread that passes them on and not yet passed.
    pending: AtomicUsize,
    /// The game's clock is held until the renderer is there (see [`Late::watch`]).
    holding: AtomicBool,
}

impl Late {
    /// The renderer is there: its sink takes the frames from now on.
    fn install(&self, sink: sb4_hw::gx::FrameSink) {
        *self.sink.lock().unwrap_or_else(|e| e.into_inner()) = Some(sink);
        self.ready.store(true, Ordering::Release);
        self.held_for_it.notify_all();
        if self.holding.swap(false, Ordering::AcqRel) {
            sb4_hw::set_held(false);
        }
    }

    /// Passes the frames kept from before the renderer was there to its sink, once it is, in
    /// order (on a thread of its own: it may have to wait for room in the renderer's queue, and
    /// the game, held by a frame it waits for the answer to, must not be the one waiting).
    fn pass_on(&self, kept: std::sync::mpsc::Receiver<sb4_hw::gx::Frame>) {
        for frame in kept {
            let mut sink = self.sink.lock().unwrap_or_else(|e| e.into_inner());
            while sink.is_none() {
                sink = self.held_for_it.wait(sink).unwrap_or_else(|e| e.into_inner());
            }
            if let Some(send) = sink.as_mut() {
                send(frame);
            }
            drop(sink);
            self.pending.fetch_sub(1, Ordering::AcqRel);
        }
    }

    /// The game's thread hands over a frame: to the renderer's sink where it is there and every
    /// frame before has gone to it, else kept (see [`Late::pass_on`]).
    fn hand_over(&self, kept: &std::sync::mpsc::Sender<sb4_hw::gx::Frame>, mut frame: sb4_hw::gx::Frame) {
        if self.ready.load(Ordering::Acquire) && self.pending.load(Ordering::Acquire) == 0 {
            if let Some(send) = self.sink.lock().unwrap_or_else(|e| e.into_inner()).as_mut() {
                send(frame);
            }
        } else {
            // It has no time to be shown at: the renderer is taking it long after its time, and
            // counted among the frames that came late it would hold every one after it back for
            // seconds (the window starts a frame as long after its time as nearly all of the
            // latest 120 came).
            frame.due = None;
            self.pending.fetch_add(1, Ordering::AcqRel);
            let _ = kept.send(frame);
        }
    }

    /// Whether the game's start is over: a frame shows something, or enough have gone. It runs at
    /// its own speed again from there, and where the renderer is not there yet the title that
    /// follows waits for it (held still), so that its first moments are not seen skipped.
    fn start_over(&self, frame: &sb4_hw::gx::Frame) -> bool {
        let draws = frame.commands.iter().filter(|c| matches!(c, sb4_hw::gx::Command::Draw(_))).count();
        if draws < BOOT_DRAWS && frame.picture < BOOT_FRAMES {
            return false;
        }
        sb4_render::boot_fast(false);
        if !self.ready.load(Ordering::Acquire) {
            self.holding.store(true, Ordering::Release);
            sb4_hw::set_held(true);
            // (It may have come meanwhile, which nobody would let go of.)
            if self.ready.load(Ordering::Acquire) && self.holding.swap(false, Ordering::AcqRel) {
                sb4_hw::set_held(false);
            }
        }
        true
    }
}

/// What starting the game takes once the window's shape is known, done once: from the window's
/// creation, beside the renderer's making, or after it where the shape is the headset's.
struct Start {
    mem: Mem,
    entry: u32,
    hud_at_edges: bool,
    /// The game's files, for the pictures and texts that follow the controller in use.
    files: PathBuf,
    /// Not from a recording (`--replay`), which has no game to run.
    guest: bool,
    /// A window and a renderer take the game's frames.
    window: bool,
    /// Run at speed until something is drawn (not in dumped frames, which come the same each time).
    fast_start: bool,
    hd_pack_dir: Option<PathBuf>,
    hd_keys: Option<Arc<std::collections::HashSet<u64>>>,
    texture_pack: Mutex<Option<Arc<sb4_hd::community::Pack>>>,
    texture_dump: Mutex<Option<Arc<sb4_hd::dump::Dumper>>>,
    trace_gx: Option<std::ops::RangeInclusive<u64>>,
    shown: Arc<AtomicU64>,
    late: Arc<Late>,
    once: std::sync::Once,
    guest_thread: Mutex<Option<std::thread::JoinHandle<()>>>,
}

impl Start {
    fn run(self: &Arc<Self>, aspect: f64) {
        self.once.call_once(|| self.begin(aspect));
    }

    fn begin(self: &Arc<Self>, aspect: f64) {
        sb4_hw::diag::milestone("window shape known");
        if self.window {
            // The game's button pictures become those of the controller in use, and the text that
            // speaks of the Wii Remote, that of the controller.
            if self.guest {
                sb4_hw::set_texture_replacements(Some(sb4_render::prompts::PromptTextures::start(self.files.clone(), self.hd_pack_dir.clone())));
                messages::start(self.files.clone());
            }
            if let Some(keys) = &self.hd_keys {
                sb4_hw::set_hd_pack(Some(keys.clone()));
            }
            sb4_hw::set_community_pack(self.texture_pack.lock().unwrap_or_else(|e| e.into_inner()).take());
            sb4_hw::set_texture_dump(self.texture_dump.lock().unwrap_or_else(|e| e.into_inner()).take());
            // The frames go to the renderer once it is made, and meanwhile are kept in order.
            let (early, kept) = std::sync::mpsc::channel::<sb4_hw::gx::Frame>();
            let late = self.late.clone();
            std::thread::Builder::new().name("early-frames".into()).spawn(move || late.pass_on(kept)).expect("spawn thread for the early frames");
            let (late, shown) = (self.late.clone(), self.shown.clone());
            let mut booting = self.fast_start && self.guest;
            sb4_hw::set_frame_sink(Box::new(move |mut frame| {
                shown.store(frame.picture, Ordering::Relaxed);
                frame.due = sb4_hw::next_field();
                if booting && late.start_over(&frame) {
                    booting = false;
                }
                late.hand_over(&early, frame);
            }));
            // (`SB4_FIELD_GATE=off`: development aid, the frames waited for as they are handed
            // over instead; `=2`, the field held only while two wait, as it was.)
            if std::env::var_os("SB4_FIELD_GATE").is_none_or(|v| v != "off") {
                sb4_hw::set_field_gate(sb4_render::frames_full);
            }
            if let Some(frames) = self.trace_gx.clone() {
                sb4_hw::trace_frames(frames);
            }
        }
        // The game reads its layout width while it starts, so this comes before it runs.
        widescreen::configure(&self.mem, aspect, self.hud_at_edges);
        if !self.guest {
            return;
        }
        if self.window && self.fast_start {
            sb4_render::boot_fast(true);
        }
        let entry = self.entry;
        let guest = std::thread::Builder::new()
            .name("guest-main".into())
            .stack_size(MAIN_THREAD_STACK)
            .spawn(move || {
                sb4_hw::diag::milestone("game code starts");
                sb4_hw::run_main_thread(entry);
                eprintln!("the guest entry point returned");
                sb4_render::exit(0);
            })
            .expect("spawn guest thread");
        *self.guest_thread.lock().unwrap_or_else(|e| e.into_inner()) = Some(guest);
    }
}

#[cfg(not(all(target_os = "android", feature = "android-entry")))]
fn main() -> ExitCode {
    run_game(std::env::args().skip(1))
}

pub(crate) fn run_game(args: impl Iterator<Item = String>) -> ExitCode {
    let options = match parse_options(args) {
        Ok(o) => o,
        Err(e) => {
            eprintln!("error: {e}\nusage: sb4-game [--settings <file>] [--press <button>@<s>|<button>@f<frame> (button: A B 1 2 + - UP DOWN LEFT RIGHT Z C SPIN)]... [--point <x>,<y>@f<frame>]... [--stick <x>,<y>@f<frame>]... [--hold <button>:<frames>@f<frame>]... [--point2 <x>,<y>@f<frame>]... [--hold2 <button>:<frames>@f<frame>]... [--leave2 f<frame>] [--stage <galaxy>[:<scenario>][@f<main loop frame>]] [--place <x>,<y>,<z>@f<frame>]... [--trace-mario <frame>[-<last>]] [--disc <folder with sys and files>] [--nand <dir>] [--timeout <s>] [--headless] [--mute] [--sound] [--dump-audio <file.wav>] [--scale <0.25-8>] [--vsync] [--dump-frames <dir> [--dump-every <n>] [--dump-from <frame>] [--dump-to <frame>] [--dump-blend <0-1>]] [--replay <folder|file.dff>] [--vk-validation] [--background] [--frame-log <file.csv>] [--trace-gx <frame>[-<last>]] [--trace-panes <frame>[-<last>]] [--aspect <w:h>] [--window <w>x<h>] [--overlay <off|fps|dev>] [--from-launcher <launcher's process id>] [-v|-vv|-q]");
            return ExitCode::FAILURE;
        }
    };
    #[cfg(target_os = "android")]
    if [&options.disc, &options.nand, &options.settings].into_iter()
        .any(|path| !path.as_deref().is_some_and(Path::is_absolute))
    {
        eprintln!("Android requires explicit absolute --disc, --nand and --settings paths");
        return ExitCode::FAILURE;
    }
    sb4_hw::diag::VERBOSITY.store(options.verbosity, std::sync::atomic::Ordering::Relaxed);
    sb4_hw::diag::milestone("arguments read");

    // Controls and the game folder come from the launcher's settings (its default file unless
    // one is named).
    let settings = match &options.settings {
        Some(path) => match sb4_settings::Settings::load_from(path) {
            Ok(s) => s,
            Err(e) => {
                eprintln!("error: {}: {e}", path.display());
                return ExitCode::FAILURE;
            }
        },
        None => sb4_settings::Settings::load_or_default(),
    };
    // From here on a failure leaves a report in `crashes` beside the settings file: a crash,
    // and an error the program ends itself over (the game's files are not there, the renderer
    // cannot go on). The guest's memory is added to it once it exists.
    let settings_file = options.settings.clone().unwrap_or_else(sb4_settings::Settings::default_path);
    sb4_hw::diag::milestone("settings read");
    sb4_hw::crash::install(
        sb4_hw::crash::Config {
            dir: settings_file.with_file_name("crashes"),
            version: version(),
            settings: settings.to_toml().unwrap_or_else(|e| format!("(could not be written out: {e})")),
        },
        None,
    );
    sb4_render::on_failure(sb4_hw::crash::report_error);
    sb4_input::configure(settings.input.clone());
    text::set_speed(settings.play.text_speed);
    let shown = Arc::new(AtomicU64::new(0));
    if options.scripted() {
        sb4_input::scripted_only();
        script_holds(&options.holds, shown.clone(), "hold", sb4_input::hold);
        script_holds(&options.holds2, shown.clone(), "hold by the second player", sb4_input::hold_second);
        script_positions(&options.points2, shown.clone(), "second pointer", |at| sb4_input::point_second(Some(at)));
        if let Some(frame) = options.leave2 {
            // After the last thing the second player is told to do, or it would come back.
            let shown = shown.clone();
            std::thread::spawn(move || {
                while shown.load(Ordering::Relaxed) < frame {
                    std::thread::sleep(Duration::from_millis(1));
                }
                sb4_input::leave_second();
                eprintln!("[input] scripted second player leaves at frame {frame}");
            });
        }
        script_presses(&options.presses, shown.clone());
        script_positions(&options.points, shown.clone(), "pointer", |at| sb4_input::point(Some(at)));
        script_positions(&options.sticks, shown.clone(), "stick", sb4_input::stick);
    }
    if let Some((stage, scenario, frame)) = &options.stage {
        warp::request(stage, *scenario, *frame);
    }
    for &(frame, at) in &options.places {
        warp::place(frame, at);
    }
    if let Some(frames) = options.trace_mario.clone() {
        warp::trace_mario(frames);
    }
    warp::follow(shown.clone());
    if let Some(frames) = options.trace_panes.clone() {
        let shown = shown.clone();
        std::thread::spawn(move || {
            // The game builds a frame while the one before it is shown.
            for (until, on) in [(frames.start().saturating_sub(1), true), (*frames.end(), false)] {
                while shown.load(Ordering::Relaxed) < until {
                    std::thread::sleep(Duration::from_millis(1));
                }
                widescreen::trace(on);
            }
        });
    }

    let disc = match find_disc(options.disc.as_deref(), &settings.game) {
        Ok(dir) => dir,
        Err(e) => return fail(e),
    };
    if let Some((stage, scenario, _)) = &options.stage {
        if let Err(e) = warp::check_stage(&disc, stage, *scenario) {
            eprintln!("error: {e}");
            return ExitCode::FAILURE;
        }
    }
    let nand = find_nand(options.nand.clone());
    eprintln!("game files from {}, saves in {}", disc.display(), nand.display());
    let dol_path = disc.join("sys").join("main.dol");
    let dol = match std::fs::read(&dol_path).map_err(|e| e.to_string()).and_then(|b| Dol::parse(b).map_err(|e| e.to_string())) {
        Ok(d) => d,
        Err(e) => return fail(format!("{}: {e}", dol_path.display())),
    };
    if dol.entry != sb4_code::ENTRY_POINT {
        return fail(format!(
            "this executable's entry point {:#010x} does not match the recompiled code ({:#010x}); run `sb4 recompile` again",
            dol.entry,
            sb4_code::ENTRY_POINT
        ));
    }
    let (boot_bin, bi2_bin, fst_bin, ios) = match boot::read_boot_files(&disc) {
        Ok(files) => files,
        // (Why comes first: the launcher shows this line.)
        Err(e) => return fail(e.to_string()),
    };

    sb4_hw::diag::milestone("game program and boot files read");
    let mem = Mem::new();
    sb4_hw::crash::attach_memory(mem);
    sb4_hw::crash::crash_on_request();
    for section in &dol.sections {
        mem.write_bytes(section.address, dol.section_bytes(section));
    }
    let image = boot::BootImage { boot_bin: &boot_bin, bi2_bin: &bi2_bin, fst_bin: &fst_bin, ios_version: ios.unwrap_or(56) };
    boot::setup(mem, &image);

    install_functions(&sb4_code::FUNCTIONS);
    // Where a crash ends the game: on the window's thread, as every other end.
    let _ = sb4_hw::EXIT.set(sb4_render::exit);
    // The save as it was is kept before the game replaces it, in the launcher's folder of
    // backups: `saves` beside the settings file.
    let paths = Paths {
        disc: disc.clone(),
        nand: nand.clone(),
        save_backups: Some((settings_file.with_file_name("saves"), "GameData.bin".into())),
        // The language chosen on the Game page: the game reads it once, as it starts.
        language: Some(settings.play.language.console_code()),
        // So is the console's sound setting, from the Audio page's speakers.
        surround: match settings.audio.speakers {
            sb4_settings::Speakers::Stereo => sb4_hw::Surround::Off,
            sb4_settings::Speakers::Surround => sb4_hw::Surround::Rear,
            sb4_settings::Speakers::ProLogic => sb4_hw::Surround::ProLogic,
        },
    };
    if let Err(e) = sb4_hw::install(mem, GUEST_OS, paths, on_attention) {
        return fail(e.to_string());
    }
    eprintln!(
        "{} functions, system software version {}, entering guest code at {:#010x}",
        sb4_code::FUNCTIONS.len(),
        image.ios_version,
        dol.entry
    );

    sb4_hw::diag::milestone("console set up");
    let sound = match start_sound(&options, &settings.audio) {
        Ok(sound) => sound,
        Err(e) => return fail(e),
    };
    sb4_hw::diag::milestone("sound opened");

    if let Some(seconds) = options.timeout {
        std::thread::spawn(move || {
            std::thread::sleep(Duration::from_secs(seconds));
            sb4_hw::request_state_dump();
            // If no guest thread reaches a poll point, give up anyway.
            std::thread::sleep(Duration::from_secs(3));
            eprintln!("no guest thread responded to the stop request; {}", sb4_render::drawing_now());
            sb4_render::exit(3);
        });
    }

    // The picture's shape: `--aspect`, else the settings' choice; "auto" takes the window's.
    // (In a VR headset the game keeps its own 16:9: the window decides that once one is found.)
    let fixed_aspect = options.aspect.map(|aspect| aspect.max(f64::from(sb4_settings::NARROWEST_ASPECT))).or(match settings.display.aspect_ratio {
        sb4_settings::AspectRatio::Auto => None,
        _ => Some(f64::from(settings.display.aspect(1, 1))),
    });

    // The HD texture pack, when the settings want it and `sb4 build` has made it.
    let hd_pack = if options.headless || !settings.graphics.hd_textures { None } else { find_hd_pack() }.map(|(dir, keys)| (dir, Arc::new(keys)));
    match &hd_pack {
        Some((dir, keys)) => {
            eprintln!("HD texture pack: {} textures in {}", keys.len(), dir.display());
            // The copies for painted mip levels (unless SB4_PAINTED_HD=0): said once when the
            // game and the pack are not of one mind about them.
            match (sb4_hd::painted_switch(), sb4_hd::has_painted_copies(dir)) {
                (true, false) => eprintln!(
                    "HD texture pack: this pack was built without copies for painted mip levels (`sb4 build` adds them); \
                     textures with painted levels keep the game's own"
                ),
                (false, true) => eprintln!(
                    "HD texture pack: SB4_PAINTED_HD=0: the pack's copies for painted mip levels are not shown, \
                     and textures with painted levels keep the game's own"
                ),
                _ => {}
            }
        }
        None if settings.graphics.hd_textures && !options.headless => {
            eprintln!("HD texture pack: none built (run `sb4 build` or `sb4 hd-pack`); showing the game's own textures")
        }
        None => {}
    }

    sb4_hw::diag::milestone("HD texture pack listed");
    // The player's own texture pack (in the Dolphin emulator's format), when the settings name
    // one: its pictures come before the HD pack's copies.
    let mut texture_pack_files = None;
    let texture_pack = if options.headless || !settings.graphics.texture_pack {
        None
    } else {
        match &settings.graphics.texture_pack_folder {
            None => {
                eprintln!("Texture pack: on, but no folder is chosen (the launcher's Graphics settings choose it)");
                None
            }
            Some(folder) => {
                let pack = sb4_hd::community::Pack::scan(folder);
                let twice = if pack.duplicates > 0 { format!(" ({} more files have a name another file has, and are left out)", pack.duplicates) } else { String::new() };
                eprintln!("Texture pack: {} textures in {}{twice}", pack.len(), folder.display());
                texture_pack_files = Some(pack.len());
                sb4_render::texture_pack_counted(folder, pack.len());
                (!pack.is_empty()).then(|| Arc::new(pack))
            }
        }
    };
    // Dumping textures: each one the game shows, once, to a folder beside the settings file.
    let texture_dump = if options.headless || !settings.graphics.dump_textures {
        None
    } else {
        let folder = sb4_settings::Settings::texture_dump_dir(&options.settings.clone().unwrap_or_else(sb4_settings::Settings::default_path));
        match sb4_hd::dump::Dumper::start(&folder) {
            Ok(dump) => {
                eprintln!("Dumping textures to {} ({} files there already)", folder.display(), dump.known());
                Some(dump)
            }
            Err(e) => {
                eprintln!("Dumping textures: {} cannot be written to ({e})", folder.display());
                None
            }
        }
    };

    sb4_hw::diag::milestone("texture packs read");
    // What starting the game takes, once the window's shape is known (see `Start`).
    let hud_at_edges = settings.display.hud == sb4_settings::HudPlacement::Edges;
    let start = Arc::new(Start {
        mem,
        entry: dol.entry,
        hud_at_edges,
        files: disc.join("files"),
        guest: options.replay.is_none(),
        window: !options.headless,
        fast_start: !options.frames_matter() && std::env::var_os("SB4_FAST").is_none() && !options.hdr_calibration,
        hd_pack_dir: hd_pack.as_ref().map(|(dir, _)| dir.clone()),
        hd_keys: hd_pack.as_ref().map(|(_, keys)| keys.clone()),
        texture_pack: Mutex::new(texture_pack.clone()),
        texture_dump: Mutex::new(texture_dump),
        trace_gx: options.trace_gx.clone(),
        shown,
        late: Arc::new(Late {
            ready: AtomicBool::new(false),
            sink: Mutex::new(None),
            held_for_it: Condvar::new(),
            pending: AtomicUsize::new(0),
            holding: AtomicBool::new(false),
        }),
        once: std::sync::Once::new(),
        guest_thread: Mutex::new(None),
    });
    // The window belongs to this (the process's main) thread; the guest runs on its own.
    let display = if options.headless {
        None
    } else {
        widescreen::set_path_tracing(settings.graphics.path_tracing);
        let render_options = sb4_render::Options {
            title: "FaceShip".into(),
            settings: sb4_render::Settings {
                aspect: fixed_aspect.unwrap_or(widescreen::NATIVE_ASPECT),
                scale: options.scale.unwrap_or(settings.graphics.internal().0),
                lines: if options.scale.is_some() { None } else { settings.graphics.internal().1 },
                vsync: if options.render.vsync.on() { options.render.vsync } else { settings.graphics.vsync },
                sharpen: settings.graphics.sharpening as f32 / 100.0,
                line_blend: settings.graphics.console_line_blend,
                path_tracing: sb4_render::PathTracing::of(&settings.graphics),
                gpu: settings.graphics.gpu.clone(),
                reflex: settings.graphics.reflex,
                upscaler: settings.graphics.upscaler,
                upscale_quality: settings.graphics.upscale_quality,
                frame_generation: settings.graphics.frame_generation,
                kits: kits_dir(),
                anisotropy: settings.graphics.anisotropy,
                texture_filter: settings.graphics.texture_filter,
                msaa: settings.graphics.msaa,
                interpolate: settings.graphics.frame_interpolation,
                frame_cap: settings.graphics.framerate_cap,
                frame_cap_custom: settings.graphics.framerate_custom,
                hd_pack: hd_pack.as_ref().map(|(dir, _)| dir.clone()),
                texture_pack: texture_pack.clone(),
                // Next to the settings file, wherever it is.
                cache_dir: Some(match &options.settings {
                    Some(path) => path.parent().map(PathBuf::from).unwrap_or_default(),
                    None => sb4_settings::Settings::default_dir(),
                }),
                ..options.render.clone()
            },
            aspect_from_window: fixed_aspect.is_none(),
            display: match options.window {
                Some((width, height)) => sb4_settings::DisplaySettings {
                    window_mode: sb4_settings::WindowMode::Windowed,
                    width,
                    height,
                    ..settings.display.clone()
                },
                None => settings.display.clone(),
            },
            validation: options.vk_validation,
            background: options.background,
            overlay: options.overlay.unwrap_or(settings.graphics.performance_overlay),
            game_files: disc.join("files"),
            // VR when the settings want it and a headset is there (else the monitor, as set).
            vr: settings.vr.enabled.then(|| settings.vr.clone()),
            settings_file: Some(options.settings.clone().unwrap_or_else(sb4_settings::Settings::default_path)),
            hd_keys: hd_pack.as_ref().map(|(_, keys)| keys.clone()),
            hd_pack_built: hd_pack.is_some() || hd_pack_dir().is_some(),
            texture_pack_files,
            menu_host: Some(sb4_render::MenuHostRef(Arc::new(MenuHost {
                sound,
                from_launcher: options.from_launcher,
                dump_folder: sb4_settings::Settings::texture_dump_dir(&options.settings.clone().unwrap_or_else(sb4_settings::Settings::default_path)),
                hd_keys: hd_pack.as_ref().map(|(_, keys)| keys.clone()),
            }))),
            hdr_calibration: options.hdr_calibration,
            // The game starts beside the renderer's making, where it can.
            early_start: options.replay.is_none().then(|| {
                let start = start.clone();
                sb4_render::EarlyStart(Arc::new(move |aspect| start.run(aspect)))
            }),
        };
        match sb4_render::create(render_options) {
            Ok((display, sink)) => {
                // (Where the game could not start before, it does now.)
                start.run(display.aspect());
                start.late.install(sink);
                Some(display)
            }
            Err(e) => return fail(e),
        }
    };
    sb4_hw::diag::milestone("window and renderer ready");

    // (A headless run has no window to take the shape from.)
    if display.is_none() {
        start.run(fixed_aspect.unwrap_or(widescreen::NATIVE_ASPECT));
    }
    if let (Some(recordings), true) = (&options.replay, display.is_some()) {
        let recordings = recordings.clone();
        std::thread::spawn(move || replay(&recordings));
        if let Some(display) = display {
            display.run();
        }
        return ExitCode::SUCCESS;
    }

    if let Some(display) = display {
        display.run();
    }
    let guest = start.guest_thread.lock().unwrap_or_else(|e| e.into_inner()).take();
    match guest.map(|guest| guest.join()) {
        Some(Ok(())) | None => {
            eprintln!("the guest entry point returned");
            ExitCode::SUCCESS
        }
        Some(Err(_)) => ExitCode::FAILURE,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn late() -> Arc<Late> {
        Arc::new(Late {
            ready: AtomicBool::new(false),
            sink: Mutex::new(None),
            held_for_it: Condvar::new(),
            pending: AtomicUsize::new(0),
            holding: AtomicBool::new(false),
        })
    }

    #[test]
    fn frames_handed_over_before_the_renderer_is_there_come_to_it_in_order() {
        let late = late();
        let (kept_tx, kept_rx) = std::sync::mpsc::channel();
        let passing = {
            let late = late.clone();
            std::thread::spawn(move || late.pass_on(kept_rx))
        };
        let frame = |number: u64| {
            let mut frame = sb4_hw::gx::Frame::default();
            frame.number = number;
            frame.due = Some(Instant::now());
            frame
        };
        for n in 1..=5 {
            late.hand_over(&kept_tx, frame(n));
        }
        // The renderer arrives with frames still waiting, and the game goes on handing over.
        let got = Arc::new(Mutex::new(Vec::new()));
        let seen = got.clone();
        let timed = Arc::new(Mutex::new(Vec::new()));
        let times = timed.clone();
        late.install(Box::new(move |frame| {
            times.lock().unwrap().push((frame.number, frame.due.is_some()));
            seen.lock().unwrap().push(frame.number)
        }));
        for n in 6..=60 {
            late.hand_over(&kept_tx, frame(n));
        }
        drop(kept_tx);
        passing.join().unwrap();
        assert_eq!(*got.lock().unwrap(), (1..=60).collect::<Vec<_>>());
        // Those that waited for the renderer have no time to be shown at.
        assert!(timed.lock().unwrap().iter().filter(|(number, _)| *number <= 5).all(|(_, timed)| !timed));
    }
}
