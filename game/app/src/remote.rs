//! A Wii Remote with a Nunchuk on channel 0, played with the keyboard, mouse or a gamepad, and
//! for a second player (the Co-Star Luma's) a remote alone on channel 1.
//!
//! The game reads its controllers each frame through the Wii Remote library's `KPADReadEx`
//! and learns about connections from callbacks. Here `KPADReadEx` is native: channel 0 returns
//! records built from the player's input (`sb4_input::kpad`), the other channels report no
//! remote. On the first read the game's own connect and Nunchuk callbacks are called, as the
//! library would when a remote pairs. A few WPAD functions answer for the virtual remote; the
//! Bluetooth stack underneath keeps seeing no remote at all and stays idle.
//!
//! The second player's remote is there while `sb4_input::sample_second` has one (the Co-Star
//! setting, with its gamepad connected): it is announced on channel 1 the same way, without a
//! Nunchuk, and taken away again through the same callback when the player leaves. The game
//! itself does the rest: it shows the second pointer and sends out the Co-Star Luma.
//!
//! The remote's speaker works too. The game mixes its remote sounds itself (16-bit, 6000 Hz, one
//! 40-sample packet every 6.7 ms while anything sounds), encodes each packet to 20 bytes of
//! ADPCM with the WENC library and hands it to `WPADSendStreamData`. Here the game's own
//! `WPADControlSpeaker` commands switch the virtual speaker on, answered through their
//! callbacks a little later (as the Bluetooth link would), and the clean mix is taken just
//! before it is encoded and played on the host.
//!
//! Addresses are for SB4E01 (see `game/sb4.cfg`).

use sb4_input::kpad::{self, Repeat, STATUS_SIZE, Synth};
use sb4_input::tilt::{Lever, Ride};
use sb4_runtime::{Cpu, Mem};
use std::collections::VecDeque;
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

unsafe extern "Rust" {
    safe fn orig_fn_80029f20(c: &mut Cpu);
    safe fn orig_fn_8054fb40(c: &mut Cpu);
    safe fn orig_fn_805eb410(c: &mut Cpu);
    safe fn orig_fn_805eb790(c: &mut Cpu);
    safe fn orig_fn_805eb9b0(c: &mut Cpu);
    safe fn orig_fn_805ec1c0(c: &mut Cpu);
    safe fn orig_fn_805ec210(c: &mut Cpu);
    safe fn orig_fn_805ed9e0(c: &mut Cpu);
    safe fn orig_fn_805eda70(c: &mut Cpu);
}

/// The video library's mark that no remote has been used since the last field (`VIResetRFIdle`
/// clears it). While it stands, the console counts towards dimming the picture.
const REMOTE_IDLE: u32 = 0x807d_6824;

/// The channels that can have a remote: the first player's and the second player's.
const REMOTES: usize = 2;
/// KPAD's block for channel 0; each channel's follows the one before (the library multiplies
/// the channel by this size, as at 80547f08).
const KPAD_CHANNEL0: u32 = 0x8075_0a00;
const KPAD_CHANNEL_SIZE: u32 = 1672;
/// In a channel's block: the game's connect callback, set with `KPADSetConnectCallback`.
const KPAD_CONNECT_CALLBACK: u32 = 0x63C;
/// In a channel's block: the auto-repeat state, four u16 in samples: count, threshold, then the
/// delay and pulse set with `KPADSetBtnRepeat` (which also resets the first two). Each read
/// advances it.
const KPAD_REPEAT: u32 = 0x5EC;
/// WPAD's block for channel 0, and its table of every channel's block (the library loads a
/// channel's from it, as at 805eb5e8).
const WPAD_CHANNEL0: u32 = 0x8079_2c40;
const WPAD_BLOCKS: u32 = 0x8079_1c10;
/// In a channel's block: the extension callback the game sets with `WPADSetExtensionCallback`.
const WPAD_EXTENSION_CALLBACK: u32 = 0x8E4;
/// The game's system object; its controller holder is at `[[this] + 0x20] + 0x24`.
const GAME_SYSTEM: u32 = 0x807d_0da4;
/// The console setting "Wii Remote rumble" as WPAD loaded it (a 32-bit BOOL).
const MOTOR_ENABLED: u32 = 0x807d_6b20;

/// The game's own speaker state, one 64-byte record per channel; the first 32 bytes after the
/// two flag bytes are the WENC encoder's state for the channel.
const SPEAKER_CHANNEL0: u32 = 0x8072_b728;
const SPEAKER_CHANNEL_SIZE: u32 = 64;
/// The speaker volume WPAD loaded from the console's settings (`BT.SPKV`, 0 to 127).
const SPEAKER_VOLUME: u32 = 0x807d_6b1f;
/// The speaker's sample rate: what the remote's configuration (rate value 2000) makes of its
/// 12 MHz clock, and the rate the game's waves are made for.
const SPEAKER_RATE: u32 = 6000;
/// Samples in a packet: 20 bytes of 4-bit ADPCM.
const PACKET_SAMPLES: usize = 40;
/// A packet is not accepted while this many samples (50 ms) wait to be played.
const MAX_BACKLOG: usize = 300;
/// How long the Bluetooth link takes over each speaker command.
const ENABLE_TIME: Duration = Duration::from_millis(100);
const COMMAND_TIME: Duration = Duration::from_millis(30);

const ERR_NONE: u32 = 0;
const ERR_NO_CONTROLLER: u32 = -2i32 as u32;
/// `WPADSendStreamData`'s answer when the packet cannot be taken.
const ERR_NOT_SENT: u32 = -2i32 as u32;
const WPAD_ERR_NO_CONTROLLER: u8 = -1i8 as u8;

/// Each channel's virtual remote has been announced to the game.
static CONNECTED: [AtomicBool; REMOTES] = [AtomicBool::new(false), AtomicBool::new(false)];

/// Whether `chan` has a virtual remote the game knows of.
fn connected(chan: u32) -> bool {
    CONNECTED.get(chan as usize).is_some_and(|c| c.load(Ordering::Acquire))
}

fn kpad_block(chan: u32) -> u32 {
    KPAD_CHANNEL0 + KPAD_CHANNEL_SIZE * chan
}

/// Which channel's speaker state `info` (the WENC encoder's state in it) belongs to.
fn speaker_channel(info: u32) -> Option<u32> {
    let offset = info.checked_sub(SPEAKER_CHANNEL0 + 2)?;
    (offset % SPEAKER_CHANNEL_SIZE == 0 && offset / SPEAKER_CHANNEL_SIZE < REMOTES as u32).then_some(offset / SPEAKER_CHANNEL_SIZE)
}

struct Reader {
    synth: Synth,
    last_read: Option<Instant>,
}

static READERS: Mutex<[Option<Reader>; REMOTES]> = Mutex::new([None, None]);

/// Where the game's read of the remote's acceleration (`MR::getCorePadAcceleration`) returns
/// to, for each of its four callers. Nothing else in the game reads it: the Star Ball's tilt
/// reader (through a jump, so the return is into the reader), the picture of the remote in the
/// Star Ball's lesson, Fluzzard's flight, and Fluzzard's lesson.
const TILT_OF_STAR_BALL: [u32; 2] = [0x8044_0974, 0x8044_80d0];
const TILT_OF_FLUZZARD: [u32; 2] = [0x8043_0808, 0x8043_2258];

/// The stick as the game last read it, and the tilt that follows it.
struct Tilt {
    stick: [f32; 2],
    /// How far the gamepad is leant, if it feels that and may tilt, and how it was held when
    /// the ride began (level for the ride).
    lean: Option<[f32; 2]>,
    rest: Option<[f32; 2]>,
    lever: Lever,
    moved: Option<Instant>,
}

static TILT: Mutex<Tilt> = Mutex::new(Tilt { stick: [0.0; 2], lean: None, rest: None, lever: Lever::new(), moved: None });

/// A ride whose tilt has not been read for this long begins again: how the gamepad is held
/// then is level (after a menu, a cutscene, another level).
const RIDE_BEGINS: f32 = 1.0;

/// Which ride a read of the acceleration is for, by where it returns to.
fn tilt_ride(caller: u32) -> Option<Ride> {
    if TILT_OF_STAR_BALL.contains(&caller) {
        Some(Ride::StarBall)
    } else if TILT_OF_FLUZZARD.contains(&caller) {
        Some(Ride::Fluzzard)
    } else {
        None
    }
}

/// `MR::getCorePadAcceleration(TVec3f* acceleration, s32 chan) -> bool`: the newest reading of
/// the remote's motion sensor. The virtual remote lies flat and still (or shakes), so the Star
/// Ball and Fluzzard, which are steered by tilting the remote, are given the acceleration of a
/// remote tilted as far as the stick is pushed (`sb4_input::tilt`), each held its own way. The
/// records the game reads keep saying "at rest", so a push of the stick is never taken for a
/// shake.
#[unsafe(no_mangle)]
pub fn hle_core_pad_acceleration(c: &mut Cpu) {
    let (acceleration, chan, caller) = (c.r[3], c.r[4], c.lr);
    orig_fn_80029f20(c);
    let Some(ride) = tilt_ride(caller).filter(|_| chan == 0 && Mem::is_ram(acceleration, 12)) else {
        return;
    };
    let tilt = {
        let mut tilt = TILT.lock().unwrap_or_else(|e| e.into_inner());
        let now = Instant::now();
        let elapsed = tilt.moved.map_or(f32::INFINITY, |t| (now - t).as_secs_f32());
        tilt.moved = Some(now);
        // (Or the first read the gamepad has a lean for: one just put in, its sense of up just
        // settled, or tilting just switched on.)
        if elapsed > RIDE_BEGINS || tilt.lean.is_none() || tilt.rest.is_none() {
            tilt.rest = tilt.lean;
        }
        // The stick and the gamepad's lean together, as far as a full push.
        let leant = match (tilt.lean, tilt.rest) {
            (Some(lean), Some(rest)) => sb4_input::tilt::stick_of_lean(lean, rest),
            _ => [0.0; 2],
        };
        let stick = [0, 1].map(|i| (tilt.stick[i] + leant[i]).clamp(-1.0, 1.0));
        tilt.lever.follow(stick, if elapsed.is_finite() { elapsed } else { 0.0 })
    };
    for (i, g) in sb4_input::tilt::acceleration(ride, tilt).into_iter().enumerate() {
        c.mem.wf32(acceleration + 4 * i as u32, g);
    }
    c.r[3] = 1;
}

fn r32(mem: Mem, addr: u32) -> Option<u32> {
    Mem::is_ram(addr, 4).then(|| mem.r32(addr))
}

/// Calls a guest function with two arguments, leaving every register as it was.
fn call_guest(c: &mut Cpu, function: u32, a: u32, b: u32) {
    let saved = c.save_registers();
    c.r[3] = a;
    c.r[4] = b;
    c.lr = 0;
    c.call_indirect(function);
    c.restore_registers(&saved);
}

/// Tells the game a remote is on `chan`, through the callbacks it registered: with a Nunchuk
/// on channel 0, alone on the second player's. Waits until its controller objects exist.
fn announce(c: &mut Cpu, chan: u32) {
    let mem = c.mem;
    let holder = r32(mem, GAME_SYSTEM)
        .filter(|&p| p != 0)
        .and_then(|p| r32(mem, p + 0x20))
        .filter(|&p| p != 0)
        .and_then(|p| r32(mem, p + 0x24))
        .unwrap_or(0);
    let connect = r32(mem, kpad_block(chan) + KPAD_CONNECT_CALLBACK).unwrap_or(0);
    if holder == 0 || connect == 0 {
        return;
    }
    // Set first: the connect handler asks for battery information, answered below.
    CONNECTED[chan as usize].store(true, Ordering::Release);
    // Remote connected (reason 0): the game marks it connected, asks for battery level,
    // re-registers its extension callback and starts the remote's speaker.
    call_guest(c, connect, chan, 0);
    // What is plugged into it: device type 1 is the Nunchuk, 0 nothing.
    let (block, device) = match chan {
        0 => (WPAD_CHANNEL0, kpad::DEV_NUNCHUK),
        _ => (r32(mem, WPAD_BLOCKS + 4 * chan).unwrap_or(0), kpad::DEV_CORE),
    };
    if let Some(extension) = Some(block).filter(|&b| b != 0).and_then(|b| r32(mem, b + WPAD_EXTENSION_CALLBACK)).filter(|&f| f != 0) {
        call_guest(c, extension, chan, device as u32);
    }
    match chan {
        0 => eprintln!("[input] Wii Remote with Nunchuk connected on channel 0"),
        _ => eprintln!("[input] second player's Wii Remote connected on channel {chan}"),
    }
}

/// Tells the game the remote on `chan` is gone (the second player left), as the library does
/// when a remote's link drops, and forgets what was kept for it.
fn withdraw(c: &mut Cpu, chan: u32) {
    CONNECTED[chan as usize].store(false, Ordering::Release);
    READERS.lock().unwrap_or_else(|e| e.into_inner())[chan as usize] = None;
    *link(chan) = Link::new();
    // Its motor stops with it: the game's later word to stop it goes to the remote that is
    // not there, and the player's pad would shake when it comes back.
    if chan == 1 {
        sb4_input::rumble_second(false);
    }
    if let Some(connect) = r32(c.mem, kpad_block(chan) + KPAD_CONNECT_CALLBACK).filter(|&f| f != 0) {
        call_guest(c, connect, chan, WPAD_ERR_NO_CONTROLLER as i8 as i32 as u32);
    }
    eprintln!("[input] second player's Wii Remote on channel {chan} is gone");
}

/// `KPADReadEx(chan, KPADStatus* records, u32 length, s32* result) -> count`: fills
/// `records` newest first.
#[unsafe(no_mangle)]
pub fn hle_kpad_read_ex(c: &mut Cpu) {
    let (chan, records, length, result) = (c.r[3], c.r[4], c.r[5], c.r[6]);
    let mem = c.mem;
    // The first player's remote is always there; the second player's while there is one.
    let remote = match chan {
        0 => Some(sb4_input::sample()),
        1 => sb4_input::sample_second(),
        _ => None,
    };
    match remote {
        Some(_) if !connected(chan) => announce(c, chan),
        None if connected(chan) => withdraw(c, chan),
        _ => {}
    }
    // (The first player's records are made from the first read on, announced or not.)
    let Some(remote) = remote.filter(|_| chan == 0 || connected(chan)) else {
        // No remote: what KPAD writes when the probe finds nothing.
        if length > 0 {
            mem.w8(records + 0x5C, kpad::DEV_NONE);
            mem.w8(records + 0x5D, WPAD_ERR_NO_CONTROLLER);
            mem.w8(records + 0x5F, 0);
        }
        if result != 0 {
            mem.w32(result, ERR_NO_CONTROLLER);
        }
        c.r[3] = 0;
        return;
    };
    finish_speaker_commands(c, chan);
    // The console dims the picture five minutes after a remote was last used, against burn-in,
    // and the game turns its sound down with it: music to a third, effects and voices to a
    // quarter. The Wii Remote library, which sees no remote here, never says that one is used:
    // the sound went down in the middle of play, and stayed down. Nothing dims here, so the
    // remote always counts as used.
    mem.w32(REMOTE_IDLE, 0);

    if chan == 0 {
        let mut tilt = TILT.lock().unwrap_or_else(|e| e.into_inner());
        tilt.stick = remote.stick;
        tilt.lean = remote.lean;
    }
    let repeat_at = kpad_block(chan) + KPAD_REPEAT;
    let mut repeat = Repeat {
        count: mem.r16(repeat_at),
        threshold: mem.r16(repeat_at + 2),
        delay: mem.r16(repeat_at + 4),
        pulse: mem.r16(repeat_at + 6),
    };
    let samples = {
        let mut readers = READERS.lock().unwrap_or_else(|e| e.into_inner());
        let synth = || if chan == 0 { Synth::new() } else { Synth::core() };
        let reader = readers[chan as usize].get_or_insert_with(|| Reader { synth: synth(), last_read: None });
        let now = Instant::now();
        let elapsed = reader.last_read.map_or(0.0, |t| (now - t).as_secs_f64());
        reader.last_read = Some(now);
        reader.synth.read(&remote, elapsed, length as usize, &mut repeat)
    };
    mem.w16(repeat_at, repeat.count);
    mem.w16(repeat_at + 2, repeat.threshold);
    for (i, record) in samples.iter().enumerate() {
        mem.write_bytes(records + (i * STATUS_SIZE) as u32, &record.to_bytes());
    }
    if result != 0 {
        mem.w32(result, ERR_NONE);
    }
    c.r[3] = samples.len() as u32;
}

/// `WPADProbe(chan, u32* type) -> s32`: channel 0 has a remote with a Nunchuk, the second
/// player's channel a remote alone.
#[unsafe(no_mangle)]
pub fn hle_wpad_probe(c: &mut Cpu) {
    if connected(c.r[3]) {
        if c.r[4] != 0 {
            c.mem.w32(c.r[4], if c.r[3] == 0 { kpad::DEV_NUNCHUK } else { kpad::DEV_CORE } as u32);
        }
        c.r[3] = ERR_NONE;
    } else {
        orig_fn_805eb410(c);
    }
}

/// `WPADGetInfoAsync(chan, WPADInfo* info, callback) -> s32`: a virtual remote answers at once
/// with a full battery, pointer on, and a Nunchuk attached if it is the first player's.
#[unsafe(no_mangle)]
pub fn hle_wpad_get_info_async(c: &mut Cpu) {
    let (chan, info, callback) = (c.r[3], c.r[4], c.r[5]);
    if !connected(chan) {
        orig_fn_805eb790(c);
        return;
    }
    if info != 0 {
        let mem = c.mem;
        // dpd, speaker, attach, lowBat, nearempty (BOOL); battery 0-4, led, protocol, firmware.
        let speaker = link(chan).enabled as u32;
        let nunchuk = (chan == 0) as u32;
        for (offset, value) in [(0x00, 1), (0x04, speaker), (0x08, nunchuk), (0x0C, 0), (0x10, 0)] {
            mem.w32(info + offset, value);
        }
        mem.write_bytes(info + 0x14, &[4, 0x1, 0, 0]);
    }
    if callback != 0 {
        call_guest(c, callback, chan, ERR_NONE);
    }
    c.r[3] = ERR_NONE;
}

/// `WPADControlMotor(chan, cmd)`: channel 0's motor is the gamepads' rumble, channel 1's the
/// second player's gamepad's.
#[unsafe(no_mangle)]
pub fn hle_wpad_control_motor(c: &mut Cpu) {
    if !connected(c.r[3]) {
        orig_fn_805eb9b0(c);
        return;
    }
    let on = c.r[4] == 1 && c.mem.r32(MOTOR_ENABLED) != 0;
    match c.r[3] {
        0 => sb4_input::rumble(on),
        1 => sb4_input::rumble_second(on),
        _ => {}
    }
}

// ---- The speaker -------------------------------------------------------------------------------

/// What a `WPADControlSpeaker` command asks of the remote's speaker.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Order {
    Disable,
    Enable,
    Mute,
    Unmute,
    Play,
}

impl Order {
    fn from_command(command: u32) -> Option<Order> {
        match command {
            0 => Some(Order::Disable),
            1 | 5 => Some(Order::Enable),
            2 => Some(Order::Mute),
            3 => Some(Order::Unmute),
            4 => Some(Order::Play),
            _ => None,
        }
    }
}

/// A speaker command on its way over the Bluetooth link.
struct Command {
    order: Option<Order>,
    callback: u32,
    due: Instant,
}

/// A command that has taken effect: the callback to call, and whether the speaker went quiet.
#[derive(Debug, PartialEq, Eq)]
struct Done {
    callback: u32,
    silenced: bool,
}

/// The virtual remote's speaker: switched on and off by the game's commands, each answered a
/// little later and in order, as the real link would.
struct Link {
    enabled: bool,
    playing: bool,
    muted: bool,
    commands: VecDeque<Command>,
    /// The samples of the packet being encoded, taken from the game just before.
    packet: Option<[i16; PACKET_SAMPLES]>,
}

static LINKS: [Mutex<Link>; REMOTES] = [Mutex::new(Link::new()), Mutex::new(Link::new())];

impl Link {
    const fn new() -> Link {
        Link { enabled: false, playing: false, muted: false, commands: VecDeque::new(), packet: None }
    }

    /// Takes a command. Switching off a speaker that is off is answered at once (the returned
    /// `Done`), as the library does; the rest finish after the link's time.
    fn order(&mut self, command: u32, callback: u32, now: Instant) -> Option<Done> {
        let order = Order::from_command(command);
        if order == Some(Order::Disable) && !self.enabled && self.commands.is_empty() {
            return Some(Done { callback, silenced: false });
        }
        let time = if order == Some(Order::Enable) { ENABLE_TIME } else { COMMAND_TIME };
        let start = self.commands.back().map_or(now, |last| last.due.max(now));
        self.commands.push_back(Command { order, callback, due: start + time });
        None
    }

    /// Applies the commands whose time has come, oldest first.
    fn finish(&mut self, now: Instant) -> Vec<Done> {
        let mut done = Vec::new();
        while self.commands.front().is_some_and(|command| command.due <= now) {
            let command = self.commands.pop_front().unwrap();
            let mut silenced = false;
            match command.order {
                Some(Order::Enable) => (self.enabled, self.playing, self.muted) = (true, false, false),
                Some(Order::Play) => self.playing = self.enabled,
                Some(Order::Unmute) => self.muted = false,
                Some(Order::Mute) => (self.muted, silenced) = (true, true),
                Some(Order::Disable) => {
                    (self.enabled, self.playing, self.muted) = (false, false, false);
                    silenced = true;
                }
                None => {}
            }
            done.push(Done { callback: command.callback, silenced });
        }
        done
    }

    /// Whether sound sent now would be played.
    fn streaming(&self) -> bool {
        self.enabled && self.playing && !self.muted
    }
}

/// The speaker of the virtual remote on `chan` (one of the [`REMOTES`]).
fn link(chan: u32) -> std::sync::MutexGuard<'static, Link> {
    LINKS[chan as usize].lock().unwrap_or_else(|e| e.into_inner())
}

/// Calls the callbacks of the speaker commands that have finished, from the game's own
/// controller read (its frame loop, with interrupts as that thread has them).
///
/// Each remote's speaker is heard, the second player's too: each has its own queue on the PC,
/// mixed together, so that two remotes' sounds at once do not stretch and cut each other.
fn finish_speaker_commands(c: &mut Cpu, chan: u32) {
    let done = link(chan).finish(Instant::now());
    for done in done {
        if done.silenced {
            super::speaker_clear(chan);
        }
        if done.callback != 0 {
            call_guest(c, done.callback, chan, ERR_NONE);
        }
    }
}

/// `WPADControlSpeaker(chan, command, callback) -> s32`: a virtual remote takes the command and
/// answers through the callback a little later.
#[unsafe(no_mangle)]
pub fn hle_wpad_control_speaker(c: &mut Cpu) {
    let (chan, command, callback) = (c.r[3], c.r[4], c.r[5]);
    if !connected(chan) {
        orig_fn_805ec210(c);
        return;
    }
    let answered = link(chan).order(command, callback, Instant::now());
    if let Some(done) = answered.filter(|done| done.callback != 0) {
        call_guest(c, done.callback, chan, ERR_NONE);
    }
    c.r[3] = ERR_NONE;
}

/// `WPADIsSpeakerEnabled(chan) -> BOOL`.
#[unsafe(no_mangle)]
pub fn hle_wpad_is_speaker_enabled(c: &mut Cpu) {
    if !connected(c.r[3]) {
        orig_fn_805ec1c0(c);
        return;
    }
    c.r[3] = link(c.r[3]).enabled as u32;
}

/// `WPADCanSendStreamData(chan) -> BOOL`: the speaker is on, and the host is not already
/// holding more than it should (the console's queue to the remote is short too).
#[unsafe(no_mangle)]
pub fn hle_wpad_can_send_stream_data(c: &mut Cpu) {
    if !connected(c.r[3]) {
        orig_fn_805ed9e0(c);
        return;
    }
    let chan = c.r[3];
    let streaming = link(chan).streaming();
    c.r[3] = (streaming && super::speaker_backlog(chan) < MAX_BACKLOG) as u32;
}

/// `WENCGetEncodeData(info, first, pcm, samples, out)`: the game encodes each 40-sample
/// packet of its remote sound mix to 4-bit ADPCM just before sending it. The clean samples are
/// kept for the send that follows; the encoding runs as ever, so the game's own state stays
/// as it was.
#[unsafe(no_mangle)]
pub fn hle_wenc_get_encode_data(c: &mut Cpu) {
    let (info, pcm, count) = (c.r[3], c.r[5], c.r[6]);
    if let Some(chan) = speaker_channel(info).filter(|_| count as usize == PACKET_SAMPLES && Mem::is_ram(pcm, 2 * count)) {
        let mut samples = [0i16; PACKET_SAMPLES];
        for (i, sample) in samples.iter_mut().enumerate() {
            *sample = c.mem.r16(pcm + 2 * i as u32) as i16;
        }
        link(chan).packet = Some(samples);
    }
    orig_fn_8054fb40(c);
}

/// `WPADSendStreamData(chan, data, length) -> s32`: the packet's 20 bytes of ADPCM are not
/// needed; the samples they were made from went to the host's speakers instead.
#[unsafe(no_mangle)]
pub fn hle_wpad_send_stream_data(c: &mut Cpu) {
    let (chan, length) = (c.r[3], c.r[5]);
    if !connected(chan) {
        orig_fn_805eda70(c);
        return;
    }
    let packet = {
        let mut link = link(chan);
        let packet = link.packet.take();
        packet.filter(|_| link.streaming() && length as usize == PACKET_SAMPLES / 2)
    };
    c.r[3] = match packet {
        Some(samples) => {
            // The remote's volume register is set from the console's speaker volume.
            let gain = c.mem.r8(SPEAKER_VOLUME) as f32 / 127.0;
            super::speaker_push(chan, &samples, SPEAKER_RATE, gain);
            ERR_NONE
        }
        None => ERR_NOT_SENT,
    };
}

#[cfg(test)]
mod tests {
    use super::*;

    fn after(start: Instant, ms: u64) -> Instant {
        start + Duration::from_millis(ms)
    }

    #[test]
    fn each_channel_has_its_own_blocks() {
        assert_eq!(kpad_block(0) + KPAD_CONNECT_CALLBACK, 0x8075_103c);
        assert_eq!(kpad_block(1), 0x8075_1088);
        assert_eq!(kpad_block(1) + KPAD_REPEAT, 0x8075_1674);
        // The encoder's state is two bytes into a channel's 64-byte speaker record.
        assert_eq!(speaker_channel(SPEAKER_CHANNEL0 + 2), Some(0));
        assert_eq!(speaker_channel(SPEAKER_CHANNEL0 + 66), Some(1));
        for info in [SPEAKER_CHANNEL0, SPEAKER_CHANNEL0 + 3, SPEAKER_CHANNEL0 + 130, 0, 0x8000_0000] {
            assert_eq!(speaker_channel(info), None, "{info:#010x}");
        }
        // Only the two players' channels can have a virtual remote.
        assert!(!connected(0) && !connected(1) && !connected(2) && !connected(u32::MAX));
    }

    #[test]
    fn only_the_star_ball_and_fluzzard_are_given_a_tilt() {
        // The Star Ball's tilt reader and its lesson's picture; Fluzzard's flight and lesson.
        assert_eq!(tilt_ride(0x8044_0974), Some(Ride::StarBall));
        assert_eq!(tilt_ride(0x8044_80d0), Some(Ride::StarBall));
        assert_eq!(tilt_ride(0x8043_0808), Some(Ride::Fluzzard));
        assert_eq!(tilt_ride(0x8043_2258), Some(Ride::Fluzzard));
        // The instruction before one of them, a call from native code, anything else.
        for caller in [0x8044_0970, 0, 0x8002_9f48, 0x804c_e9ec] {
            assert_eq!(tilt_ride(caller), None, "{caller:#010x}");
        }
    }

    /// Runs the commands the game sends to bring the speaker up, returning when each ended.
    fn bring_up(link: &mut Link, start: Instant) -> Instant {
        assert_eq!(link.order(1, 0x1000, start), None);
        assert!(link.finish(after(start, 99)).is_empty(), "the link is not instant");
        let done = link.finish(after(start, 100));
        assert_eq!(done, [Done { callback: 0x1000, silenced: false }]);
        assert!(link.enabled && !link.playing);
        let later = after(start, 100);
        assert_eq!(link.order(4, 0x2000, later), None);
        assert_eq!(link.finish(after(start, 130)), [Done { callback: 0x2000, silenced: false }]);
        after(start, 130)
    }

    #[test]
    fn the_speaker_comes_up_through_enable_then_play() {
        let (mut link, start) = (Link::new(), Instant::now());
        assert!(!link.streaming());
        bring_up(&mut link, start);
        assert!(link.streaming());
    }

    #[test]
    fn commands_finish_in_the_order_they_were_given() {
        let (mut link, start) = (Link::new(), Instant::now());
        // A quick command after a slow one does not overtake it.
        assert_eq!(link.order(1, 1, start), None);
        assert_eq!(link.order(4, 2, start), None);
        assert!(link.finish(after(start, 110)).len() == 1);
        let done = link.finish(after(start, 200));
        assert_eq!(done.iter().map(|d| d.callback).collect::<Vec<_>>(), [2]);
        assert!(link.streaming());
    }

    #[test]
    fn switching_off_a_speaker_that_is_off_is_answered_at_once() {
        let (mut link, start) = (Link::new(), Instant::now());
        assert_eq!(link.order(0, 7, start), Some(Done { callback: 7, silenced: false }));
        assert!(link.commands.is_empty());
        bring_up(&mut link, start);
        assert_eq!(link.order(0, 8, after(start, 200)), None, "a speaker that is on takes its time");
        assert_eq!(link.finish(after(start, 230)), [Done { callback: 8, silenced: true }]);
        assert!(!link.enabled && !link.streaming());
    }

    #[test]
    fn muting_silences_and_unmuting_resumes() {
        let (mut link, start) = (Link::new(), Instant::now());
        let at = bring_up(&mut link, start);
        link.order(2, 0, at);
        assert_eq!(link.finish(after(at, 30)), [Done { callback: 0, silenced: true }]);
        assert!(link.enabled && link.muted && !link.streaming());
        link.order(3, 0, after(at, 30));
        link.finish(after(at, 60));
        assert!(link.streaming());
    }

    #[test]
    fn enabling_again_needs_a_new_play_and_clears_the_mute() {
        let (mut link, start) = (Link::new(), Instant::now());
        let at = bring_up(&mut link, start);
        link.order(2, 0, at);
        link.order(1, 0, at);
        link.finish(after(at, 500));
        assert!(link.enabled && !link.playing && !link.muted);
        assert!(!link.streaming());
    }

    #[test]
    fn unknown_commands_are_answered_and_change_nothing() {
        let (mut link, start) = (Link::new(), Instant::now());
        link.order(9, 5, start);
        assert_eq!(link.finish(after(start, 30)), [Done { callback: 5, silenced: false }]);
        assert!(!link.enabled);
    }

    #[test]
    fn play_without_enable_does_nothing() {
        let (mut link, start) = (Link::new(), Instant::now());
        link.order(4, 0, start);
        link.finish(after(start, 30));
        assert!(!link.streaming());
    }
}
