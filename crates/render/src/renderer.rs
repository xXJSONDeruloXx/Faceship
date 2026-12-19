//! Draws [`Frame`]s: the game's embedded framebuffer becomes a Vulkan render target, and each
//! display copy is scaled onto the window.
//!
//! The game draws a 640×456 picture (in a 640×528 framebuffer) that the console shows at 16:9;
//! the port shows it at any aspect ratio, the game having widened what it draws to match (see
//! the game's `widescreen` module). So the render target is scaled separately across and down:
//! its picture has the size, and so the shape, the picture has on screen, times the internal
//! resolution setting.

use crate::gpu::{Allocator, Arena, Gpu, HostBuffer, Image, Result, Signal, StagingAhead, Swapchain, TRACED_SAMPLERS, TRACED_TEXTURES, Wanted, barrier, barriers};
use crate::hdr::{self, Tone};
use crate::overlay::{self, Canvas, Facts, Overlay};
use crate::painter::Patch;
use crate::specialize::{self, Job, Pool, Words};
use crate::trace;
use crate::watch::{self, Stage};
use ash::vk;
use sb4_gx::frame::{Blocks, CONSTANT_ALPHA, COPY_ID, Command, CopyDetail, CopyFilter, CopyRead, Draw, Frame, Rect, RenderState, TextureBinding, TextureCopy, Topology, copy_format, sampler};
use sb4_gx::hash::{FastMap, FastSet};
use sb4_gx::peek::{Answers, Peek};
use sb4_gx::texture::PaintedMips;
use sb4_settings::TextureFilter;
use sb4_gx::vertex::{VERTEX_SIZE, Vertex};
use crate::hd::{HdLoader, Loaded};
use crate::stats::{self, FrameLog};
use crate::upscale::{self, Camera, MotionTargets, Upscale};
use std::collections::VecDeque;
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};
use std::time::{Duration, Instant};

pub(crate) const FRAMES_IN_FLIGHT: usize = 2;
pub const EFB_WIDTH: u32 = 640;
pub const EFB_HEIGHT: u32 = 528;
/// The framebuffer lines the picture shows.
const PICTURE_LINES: u32 = 456;
/// Limits on the internal resolution, as a multiple of the picture's size on screen.
const MIN_SCALE: f32 = 0.25;
const MAX_SCALE: f32 = 8.0;
/// The game's textures, and the render target as the console has it: 8 bits a channel.
const COLOR_FORMAT: vk::Format = vk::Format::R8G8B8A8_UNORM;
/// The render target where colour is kept finer (10-bit output, HDR). A normalised format, not
/// a float one: sums stop at its top and differences at zero, as the console's do, and GX's
/// logic operations still apply to it.
const DEEP_FORMAT: vk::Format = vk::Format::R16G16B16A16_UNORM;
pub(crate) const DEPTH_FORMAT: vk::Format = vk::Format::D32_SFLOAT;

/// How the render target keeps colour.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Color {
    /// 8 bits a channel: the console's picture, bit for bit.
    Eight,
    /// 16 bits a channel, shown with 10 where the screen takes them: nothing is rounded to 8
    /// bits between one blend and the next.
    Ten,
    /// HDR: 16 bits a channel, the colour channels holding the signal divided by
    /// [`hdr::HEADROOM`], so that light added to light can pass white (see [`crate::hdr`]).
    Hdr,
}

impl Color {
    fn format(self) -> vk::Format {
        match self {
            Color::Eight => COLOR_FORMAT,
            Color::Ten | Color::Hdr => DEEP_FORMAT,
        }
    }

    /// The format of the textures colour copies of the framebuffer are kept in. Only HDR keeps
    /// them finer: a copy is made in one of the console's formats, 8 bits at most, and with HDR
    /// carries what the picture held over white besides.
    fn copy_format(self) -> vk::Format {
        match self {
            Color::Hdr => DEEP_FORMAT,
            Color::Eight | Color::Ten => COLOR_FORMAT,
        }
    }
}

/// What a draw with blend-mode register `blend` multiplies the colour it writes by on an HDR
/// render target, whose colour channels hold the signal divided by [`hdr::HEADROOM`]: that
/// division, but for a draw whose colour is multiplied by the framebuffer's (blend source
/// factor 2), which is divided already. `light` is how much brighter the light a draw adds is
/// drawn (the glow setting), for a draw that adds its colour to the framebuffer's.
fn hdr_out_scale(blend: u32, light: f32) -> f32 {
    let blending = blend & 1 != 0;
    let subtract = blend >> 11 & 1 != 0;
    if blending && !subtract && blend >> 8 & 7 == 2 {
        1.0
    } else if adds_light(blend) {
        light / hdr::HEADROOM
    } else {
        1.0 / hdr::HEADROOM
    }
}

/// Whether a draw with blend-mode register `blend` adds its colour (all of it, or as much as
/// its alpha says) to what the framebuffer holds: how the game draws glows, sparkles and flames.
fn adds_light(blend: u32) -> bool {
    let blending = blend & 1 != 0;
    let subtract = blend >> 11 & 1 != 0;
    let (src, dst) = (blend >> 8 & 7, blend >> 5 & 7);
    blending && !subtract && dst == 1 && matches!(src, 1 | 4)
}

/// HDR: how a flat draw with blend-mode register `blend` would be drawn if it were the game's
/// interface, as `fs_cover` marks it: 1, solid; 2, over what is there by its alpha; 3, added on
/// (4 more: by its alpha). 0 where it draws no colour, or draws in a way the interface does not
/// (subtracting, multiplying by the framebuffer, a logic operation): those are effects on the
/// world, such as its shadows.
fn hud_kind(blend: u32) -> u8 {
    let (on, subtract, writes) = (blend & 1 != 0, blend >> 11 & 1 != 0, blend >> 3 & 1 != 0);
    let logic = !on && blend >> 1 & 1 != 0 && blend >> 12 & 0xF != 3;
    let (src, dst) = (blend >> 8 & 7, blend >> 5 & 7);
    match () {
        _ if !writes || logic || on && subtract => 0,
        _ if !on => 1,
        _ if src == 4 && dst == 5 => 2,
        _ if dst == 1 && src == 1 => 3,
        _ if dst == 1 && src == 4 => 3 | 4,
        _ => 0,
    }
}

/// HDR: a frame's command as the marking of its interface sees it (see [`Renderer::hud_kinds`]).
#[derive(Clone, Copy, Debug, PartialEq)]
enum Seen {
    /// A draw in perspective.
    World,
    /// A flat draw of a copy of the framebuffer: an effect, or a picture of the world.
    Copy,
    /// Another flat draw, and how it would mark as interface ([`hud_kind`]).
    Flat(u8),
    /// The picture is shown.
    Shown,
    /// Anything else: no colour is drawn.
    Nothing,
}

/// With a kind of [`hud_kind`]'s: the draw is a pane over the picture ([`is_pane`]), marked half
/// as large.
const PANE: u8 = 8;

/// Whether a flat draw is a pane laid over the picture: a quad over all of its viewport, so that
/// it has no edges but the viewport's, which shows over at least half of the picture.
fn is_pane(frame: &Frame, draw: &Draw) -> bool {
    let [x, y, w, h] = draw.state.viewport.map(f32::from_bits);
    let cut = draw.state.scissor;
    // What the scissor leaves of the viewport, across and down (the framebuffer's own pixels).
    let left = |from: f32, size: f32, cut: i32, cut_size: i32| (from.max(from + size).min((cut + cut_size) as f32) - from.min(from + size).max(cut as f32)).max(0.0);
    let shown = left(x, w, cut.x, cut.width) * left(y, h, cut.y, cut.height);
    [x, y, w, h].iter().all(|v| v.is_finite()) && shown >= (EFB_WIDTH * PICTURE_LINES / 2) as f32 && pane_share(frame, draw) > 0.999
}

/// How much of its viewport (0 to 1) a flat draw of a single quad or triangle covers; 0 for any
/// other draw, and where it cannot be said. (Exact for a quad over all of it, and for an upright
/// one; other quads that pass the viewport's edges come out a little off, but never whole.)
fn pane_share(frame: &Frame, draw: &Draw) -> f32 {
    if draw.geometry != 0 || draw.index_count > 6 || draw.topology != Topology::Triangles {
        return 0.0;
    }
    let float = |at: u32| frame.consts.get(at as usize).map(|&w| f32::from_bits(w));
    // Where a vertex is in the viewport, -1 to 1 each way (as the shader's `eye_position` and
    // `clip_position` have it; which way is up does not matter here).
    let place = |index: u32| -> Option<[f32; 2]> {
        let v = frame.vertices.get(index as usize * VERTEX_SIZE..)?.get(..VERTEX_SIZE)?;
        let at = |i: usize| f32::from_le_bytes([v[i], v[i + 1], v[i + 2], v[i + 3]]);
        let first = u32::from(v[std::mem::offset_of!(Vertex, matrix)]);
        let mut place = [0.0; 2];
        for (axis, out) in (0..).zip(&mut place) {
            let row = draw.blocks.matrices + (first + axis).min(63) * 4;
            let eye = float(row)? * at(0) + float(row + 1)? * at(4) + float(row + 2)? * at(8) + float(row + 3)?;
            let projection = draw.blocks.xf_regs + 0x20 + 2 * axis;
            *out = (float(projection)? * eye + float(projection + 1)?).clamp(-1.0, 1.0);
        }
        Some(place)
    };
    let indices = frame.indices.get(draw.first_index as usize..).and_then(|i| i.get(..draw.index_count as usize));
    let area = indices.unwrap_or(&[]).chunks_exact(3).map(|t| {
        let (Some(a), Some(b), Some(c)) = (place(t[0]), place(t[1]), place(t[2])) else { return 0.0 };
        ((b[0] - a[0]) * (c[1] - a[1]) - (c[0] - a[0]) * (b[1] - a[1])).abs() / 2.0
    });
    // (The viewport is 2 by 2. What is not a number covers nothing.)
    (area.sum::<f32>() / 4.0).max(0.0)
}

/// The words a row of the interface's coverage has for a render target of `extent`: one for
/// each two pixels.
fn cover_stride(extent: vk::Extent2D) -> u32 {
    extent.width.div_ceil(2)
}

/// The same part of a picture half as large: every pixel it touches there.
fn halved_rect(r: vk::Rect2D) -> vk::Rect2D {
    let (x, y) = (r.offset.x.max(0), r.offset.y.max(0));
    let (right, bottom) = (r.offset.x + r.extent.width as i32, r.offset.y + r.extent.height as i32);
    let extent = vk::Extent2D { width: ((right + 1) / 2 - x / 2).max(0) as u32, height: ((bottom + 1) / 2 - y / 2).max(0) as u32 };
    vk::Rect2D { offset: vk::Offset2D { x: x / 2, y: y / 2 }, extent }
}

/// The same viewport on a picture half as large, its edges taken out to whole pixels there: what
/// fills it covers every pixel it touches. (`h` is negative where it is upside down.)
fn halved_viewport([x, y, w, h]: [f32; 4]) -> vk::Viewport {
    // (A hair over a whole pixel is that pixel: the sizes are products of fractions.)
    let (down, up) = (|v: f32| (v * 0.5 + 1e-3).floor(), |v: f32| (v * 0.5 - 1e-3).ceil());
    let (left, right) = (down(x), up(x + w));
    let (from, to) = if h < 0.0 { (up(y), down(y + h)) } else { (down(y), up(y + h)) };
    vk::Viewport { x: left, y: from, width: right - left, height: to - from, min_depth: 0.0, max_depth: 1.0 }
}

/// How far around its own place in the render target (in pixels there, across and down) what a
/// pixel of the window shows was read from, with `scale` render-target pixels to one of the
/// window's: nowhere else where the picture is shown as large as it is; where it is scaled, as far
/// as the filter reads; where it is sharpened, to the neighbours it is held against; and `beside`,
/// how far what made the picture itself had read.
fn cover_reach(scale: [f32; 2], sharpened: bool, beside: [f32; 2]) -> [f32; 2] {
    std::array::from_fn(|i| {
        let filter = if (scale[i] - 1.0).abs() < 1e-5 { 0.0 } else { 0.5 };
        let neighbours = if sharpened { scale[i].max(1.0) } else { 0.0 };
        filter + neighbours + beside[i]
    })
}

/// For each command, how it marks as the game's interface (0: not at all): flat draws after the
/// last draw in perspective before the picture is shown; and for each picture shown, 1 where
/// nothing of the world was drawn for it, in perspective or from a copy: all of it is interface.
fn mark_interface(seen: &[Seen]) -> Vec<u8> {
    let mut kinds = vec![0u8; seen.len()];
    // Back to front: the flat draws with none in perspective after them.
    let mut world_after = false;
    for (i, &s) in seen.iter().enumerate().rev() {
        match s {
            Seen::Shown => world_after = false,
            Seen::World => world_after = true,
            Seen::Flat(kind) if !world_after => kinds[i] = kind,
            _ => {}
        }
    }
    // Front to back: the pictures with no world. (A copy of the framebuffer shows the world too:
    // a picture frozen behind a menu, or fading into another.)
    let mut any_world = false;
    for (i, &s) in seen.iter().enumerate() {
        match s {
            Seen::World | Seen::Copy => any_world = true,
            Seen::Shown => {
                kinds[i] = u8::from(!any_world);
                any_world = false;
            }
            _ => {}
        }
    }
    kinds
}

/// A frame's command as the split of the interface from the picture sees it (see [`split_run`]).
#[derive(Clone, Copy, Debug, PartialEq)]
enum Part {
    /// A draw of the game's interface that can be drawn after the picture is made: flat, writing
    /// colour, blended as the interface is, and held against no depth.
    Interface,
    /// The same, but held against depth that something drew before, or writing depth for what
    /// comes after: the interface draws some of its parts, with depth, over a depth the game
    /// writes anew with a flat draw first (`Fills`).
    Deep,
    /// A draw that [`mark_interface`] takes for the interface but that cannot be drawn later.
    Marked,
    /// Any other draw, or a clear of colour: it is part of the picture.
    Picture,
    /// A copy of the framebuffer, or the game reading it: it takes the picture whole, and so
    /// would take it without the interface.
    Takes,
    /// A draw that writes depth and no colour.
    Depth,
    /// A draw that writes depth and no colour, over all of the picture, whatever the depth was.
    Fills,
    /// A command that leaves colour and depth as they are, or clears depth.
    Nothing,
    /// The picture is shown.
    Shown,
}

/// With an upscaler, the interface's draws that are left out of the scene and drawn over the
/// upscaled picture: the commands from `first` up to the one that shows the picture, `shown`.
/// Where `deep`, the draws that write depth from `start` on are drawn again with them.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Split {
    start: usize,
    first: usize,
    shown: usize,
    deep: bool,
}

/// Whether the first picture shown has its interface left out of the scene, and which draws that
/// is. That is when the interface is a run of draws that ends where the picture is shown (draws of
/// depth alone and clears of it may be among them), with nothing marked as the interface before
/// it, and nothing after its first draw takes the framebuffer: a copy of it (the pixels the game
/// asked for before a command, `peeks`, are such a read) would be of a picture without its
/// interface. Draws held against depth need the run to write all of it first. `plain`: the
/// display copy leaves the picture as it is, so that the interface goes over it afterwards just
/// the same.
fn split_run(parts: &[Part], peeks: &[usize], plain: bool) -> Option<Split> {
    let shown = parts.iter().position(|&p| p == Part::Shown)?;
    let (mut start, mut first) = (None, None);
    for (i, &part) in parts[..shown].iter().enumerate().rev() {
        match part {
            Part::Interface | Part::Deep => (start, first) = (Some(i), Some(i)),
            Part::Depth | Part::Fills => start = Some(i),
            Part::Nothing => {}
            _ => break,
        }
    }
    let (start, first) = start.zip(first).filter(|_| plain)?;
    // (Nothing marked before the run: it would be drawn with the picture, and marked as its own.)
    let marked_before = parts[..first].iter().any(|p| matches!(p, Part::Interface | Part::Deep | Part::Marked));
    let taken_after = parts[first..].contains(&Part::Takes) || peeks.iter().any(|&at| at > first);
    // The depth each deep draw is held against is one the run wrote before it, over all the picture.
    let mut filled = false;
    let mut deep = false;
    for &part in &parts[start..shown] {
        match part {
            Part::Fills => filled = true,
            Part::Deep if !filled => return None,
            Part::Deep => deep = true,
            _ => {}
        }
    }
    (!marked_before && !taken_after).then_some(Split { start, first, shown, deep })
}

/// Whether a draw of depth alone covers all of the picture `source` and writes the depth of all of
/// it, passing wherever it is: a quad over the viewport, which is over the picture.
fn fills_picture(frame: &Frame, draw: &Draw, source: Rect) -> bool {
    let s = &draw.state;
    let [x, y, w, h] = s.viewport.map(f32::from_bits);
    let covers = |from: f32, size: f32, need: i32| from.min(from + size) <= 0.0 && from.max(from + size) >= need as f32;
    let cut = s.scissor;
    let scissor = cut.x <= 0 && cut.y <= 0 && cut.x + cut.width >= source.width && cut.y + cut.height >= source.height;
    s.depth & 1 != 0 && s.depth >> 1 & 7 == 7 && s.depth >> 4 & 1 != 0 && covers(x, w, source.width) && covers(y, h, source.height) && scissor && pane_share(frame, draw) > 0.999
}

/// The commands of `frame` as [`split_run`] sees them, `hud` having how each marks as interface.
fn interface_parts(frame: &Frame, hud: &[u8]) -> Vec<Part> {
    let source = frame.commands.iter().find_map(|c| if let Command::Present { source, .. } = c { Some(*source) } else { None });
    let parts = frame.commands.iter().enumerate().map(|(i, command)| match command {
        Command::Present { .. } => Part::Shown,
        Command::CopyToTexture(_) | Command::ReadCopy(_) => Part::Takes,
        Command::Clear(clear) if clear.clear_color || clear.clear_alpha => Part::Picture,
        Command::Clear(_) => Part::Nothing,
        Command::Draw(draw) => {
            let s = &draw.state;
            let marked = hud.get(i).is_some_and(|&kind| kind != 0);
            let writes_depth = s.depth & 1 != 0 && s.depth >> 4 & 1 != 0;
            // Held against no depth: the test is off, or always passes and writes nothing.
            let free = s.depth & 1 == 0 || (s.depth >> 1 & 7 == 7 && !writes_depth);
            match () {
                _ if s.blend >> 3 & 3 == 0 && writes_depth => match source {
                    Some(source) if fills_picture(frame, draw, source) => Part::Fills,
                    _ => Part::Depth,
                },
                _ if s.blend >> 3 & 3 == 0 => Part::Nothing,
                _ if marked && s.depth_from_texture => Part::Marked,
                _ if marked && free => Part::Interface,
                _ if marked => Part::Deep,
                _ => Part::Picture,
            }
        }
    });
    parts.collect()
}

/// The words the interface's coverage takes for a picture of `extent`.
fn cover_words(extent: vk::Extent2D) -> u64 {
    u64::from(cover_stride(extent)) * u64::from(extent.height.div_ceil(2))
}

/// Timestamp queries a frame writes (see `PerFrame::queries`).
const QUERIES: u32 = 6;


/// Compiled from `shaders/uber.wgsl` by `cargo run -p sb4-shaders`.
static SHADER: &[u8] = include_bytes!("../shaders/uber.spv");
/// Compiled from `shaders/copy.wgsl` the same way.
#[cfg(not(target_os = "android"))]
static COPY_SHADER: &[u8] = include_bytes!("../shaders/copy.spv");
/// And from `shaders/present.wgsl`.
static PRESENT_SHADER: &[u8] = include_bytes!("../shaders/present.spv");

/// Push constants of the copy shader.
#[repr(C)]
struct CopyParams {
    /// Source region in normalized framebuffer coordinates: left, top, right, bottom.
    source: [f32; 4],
    format: u32,
    /// Bit 0: intensity; bit 1: the framebuffer has no alpha; bits 2 and 3: the filter stays
    /// within the copy at its top and bottom; bits 4 and 5: a display copy's gamma; bit 6: a
    /// display copy's lines are not mixed; bits 8 to 11 and 12 to 15: where not 0, each texel
    /// is the average of this many places across and down.
    flags: u32,
    /// The copy filter's three weights, a byte each.
    weights: u32,
    /// One framebuffer line, in `source`'s units.
    line: f32,
    /// The middles of the copy's first and last line.
    rows: [f32; 2],
    /// HDR: what the source's colour is multiplied by to read the signal (0: the source is an
    /// ordinary picture), and what the copy's colour is multiplied by to store it.
    scales: [f32; 2],
    /// How much of the source one texel covers (read when places are averaged).
    texel: [f32; 2],
    /// To a whole number of 16 bytes, as the shader's block is.
    _pad: [u32; 2],
}

impl CopyParams {
    /// For a copy of the framebuffer region `r` through `filter`, where a framebuffer line is
    /// `line` high in the units of `source`'s y.
    fn new(r: Rect, source: [f32; 4], line: f32, format: u32, flags: u32, filter: &CopyFilter, scales: [f32; 2]) -> CopyParams {
        let [above, at, below] = filter.weights.map(u32::from);
        CopyParams {
            source,
            format,
            flags: flags | (filter.clamp_top as u32) << 2 | (filter.clamp_bottom as u32) << 3,
            weights: above | at << 8 | below << 16,
            line,
            rows: [(r.y as f32 + 0.5) * line, ((r.y + r.height) as f32 - 0.5) * line],
            scales,
            texel: [0.0; 2],
            _pad: [0; 2],
        }
    }

    fn bytes(&self) -> &[u8] {
        unsafe { std::slice::from_raw_parts((self as *const CopyParams).cast(), std::mem::size_of::<CopyParams>()) }
    }
}

#[derive(Clone, Debug)]
pub struct Settings {
    /// The picture's aspect ratio, width over height.
    pub aspect: f64,
    /// Internal resolution as a multiple of the picture's size on screen.
    pub scale: f32,
    /// Anisotropic filtering: 1 (off) to 16.
    pub anisotropy: u8,
    /// Texture filtering: the game's own, or forced.
    pub texture_filter: sb4_settings::TextureFilter,
    /// Multisample anti-aliasing: samples a pixel, 1 (off) to 8; the most the GPU offers if
    /// fewer.
    pub msaa: u8,
    /// Whether frames wait for the screen, and for how many of its refreshes; and the screen's
    /// refresh rate in Hz, if known, which a frame for every second refresh is timed by.
    pub vsync: sb4_settings::Vsync,
    pub refresh_rate: Option<u32>,
    /// The picture is drawn with this many lines, whatever its size on screen, in place of
    /// `scale` times that.
    pub lines: Option<u32>,
    /// The graphics card to draw with, by name; empty: the fastest kind there is.
    pub gpu: String,
    /// NVIDIA Reflex Low Latency, where the graphics card has it.
    pub reflex: sb4_settings::Reflex,
    /// An upscaler that works over time, where its kit is there (not in a headset), and how
    /// much smaller than the window it has the game drawn. While one is on it is the
    /// anti-aliasing: `msaa` is not used.
    pub upscaler: sb4_settings::Upscaler,
    pub upscale_quality: sb4_settings::UpscaleQuality,
    /// Frame generation, where its kit is there and it goes with the upscaler (see
    /// [`crate::framegen`]).
    pub frame_generation: sb4_settings::FrameGeneration,
    /// Where the upscaler kits were fetched to (`hd/kits`), if anywhere.
    pub kits: Option<std::path::PathBuf>,
    /// Show the picture in HDR, where the window's screen offers an HDR picture format (not in
    /// a headset); and without HDR, keep colour finer than 8 bits a channel and show it with 10
    /// where the screen takes them (see [`Color`]).
    pub hdr: bool,
    pub ten_bit: bool,
    /// HDR: sent as scRGB rather than HDR10, where the screen takes both.
    pub scrgb: bool,
    /// HDR: how the signal becomes light, and what the signal of the light its 3D scenes add is
    /// multiplied by (1: as the game draws it).
    pub tone: Tone,
    pub glow: f32,
    /// Sharpening of the picture shown, 0 (none) to 1.
    pub sharpen: f32,
    /// Display copies mix their lines as their copy filter says, as the console does (see
    /// `Renderer::mix_shown_lines`).
    pub line_blend: bool,
    /// Draw frames between the game's own by blending its transforms (see [`crate::interpolate`]).
    pub interpolate: bool,
    /// What caps the frames drawn between the game's own: nothing, the monitor's refresh rate,
    /// or `frame_cap_custom` frames a second.
    pub frame_cap: sb4_settings::FramerateCap,
    pub frame_cap_custom: u32,
    /// Write shown frames as PNGs (development aid). Frames are drawn as the game made them.
    pub dump: Option<Dump>,
    /// The HD texture pack folder whose copies replace the game's textures, if they do.
    pub hd_pack: Option<PathBuf>,
    /// The player's own texture pack, whose files replace the textures they are named after,
    /// if one is used.
    pub texture_pack: Option<Arc<sb4_hd::community::Pack>>,
    /// The window covers its whole monitor (borderless or fullscreen); set by the window.
    pub covers_monitor: bool,
    /// Development aid: write a timing log of every frame here when the game ends (see
    /// [`crate::stats`]).
    pub frame_log: Option<PathBuf>,
    /// Where the pipeline cache is kept between runs (none: not at all).
    pub cache_dir: Option<PathBuf>,
    /// Path tracing, where the graphics card traces rays (not in a headset).
    pub path_tracing: PathTracing,
}

/// How the game's 3D scenes are lit: as the game lights them, or by path tracing (see
/// [`crate::trace`]): the light of its lights, its sky and its glowing surfaces followed as it
/// bounces off the scene's surfaces, with their shadows and reflections.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PathTracing {
    pub on: bool,
    /// Times the light bounces off a surface, 1 to 4.
    pub bounces: u8,
    /// Denoise with DLSS Ray Reconstruction where it can (an NVIDIA card, its kit there, DLSS the
    /// upscaler); else, or off, with the game's own denoiser.
    pub ray_reconstruction: bool,
}

impl Default for PathTracing {
    fn default() -> PathTracing {
        PathTracing::of(&sb4_settings::GraphicsSettings::default())
    }
}

impl PathTracing {
    /// As the graphics settings have it.
    pub fn of(graphics: &sb4_settings::GraphicsSettings) -> PathTracing {
        PathTracing { on: graphics.path_tracing, bounces: graphics.path_tracing_bounces, ray_reconstruction: graphics.ray_reconstruction }
    }
}

/// Whether a texture shows a larger copy (the HD pack's or the player's own pack's), and how the
/// copy's levels are laid out. The number is how far above the texture's own the copy's largest
/// level is, in eighths of a mip level (see [`crate::hd::lod_shift`]): 16 for a copy four times
/// the size, as the HD pack's are, 8 for twice, 24 for eight times.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum HdShown {
    No,
    /// More levels than the game's at the top: the game's level n is its level n + the shift.
    Plain(i8),
    /// A copy of each of the game's painted levels, each as much larger as the shift says.
    Painted(i8),
}

/// The levels a sampler for the game's sampler word `word` may pick and how: the least and
/// the most level of detail, the bias, and whether it blends between levels. `mip_linear` and
/// `min_linear` are the filtering in force; `painted_colour` is for a texture whose colour mip
/// levels are painted; `hd` says whether the texture shows its HD copy, and which kind.
fn levels_of_detail(word: u32, mip_linear: bool, min_linear: bool, painted_colour: bool, hd: HdShown) -> (f32, f32, f32, bool) {
    let one_level = sampler::mip_mode(word) == 0;
    let (mut min_lod, mut max_lod) = if one_level { (0.0, 0.0) } else { (sampler::min_lod(word), sampler::max_lod(word).max(sampler::min_lod(word))) };
    let (mut bias, mut mip_linear) = (sampler::lod_bias(word), mip_linear);
    match hd {
        HdShown::No => {}
        HdShown::Plain(shift) => {
            // A larger copy has more levels at the top: the game's level n is its level
            // n + extra. A copy four times the size adds two, one twice the size one, one three
            // times the size a level and a half and a bit.
            let extra = f32::from(shift) / 8.0;
            if one_level {
                // The game samples its one level: blend from the new levels down to that one.
                max_lod = extra.max(0.0);
                mip_linear = min_linear;
            } else {
                if min_lod > 0.0 {
                    min_lod = (min_lod + extra).max(0.0);
                }
                max_lod = (max_lod + extra).max(min_lod);
            }
        }
        // A copy of each painted level, each larger by the shift (four times, for the HD
        // pack's): the game's level n is its level n. Where the colour is painted the shader
        // asks for the level a console pixel would get of the game's texture, which so large a
        // texture answers that much further down: the bias takes that back. Where only the
        // alpha is, the shader names its level itself, and the colour's own level, that much
        // further down, is the copy of the level it had.
        HdShown::Painted(shift) if painted_colour => bias -= f32::from(shift) / 8.0,
        HdShown::Painted(_) => {}
    }
    (min_lod, max_lod, bias, mip_linear)
}

/// `SB4_TEX_LOG`: log where slow frames' texture uploads went (read once).
fn tex_log() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("SB4_TEX_LOG").is_some())
}

/// `SB4_TEX_LOG`: a frame that takes longer than this has its steps' times logged; 50 ms, or
/// as many milliseconds as `SB4_TEX_LOG_MS` says.
fn tex_log_over() -> Duration {
    static OVER: std::sync::OnceLock<Duration> = std::sync::OnceLock::new();
    *OVER.get_or_init(|| {
        let ms = std::env::var("SB4_TEX_LOG_MS").ok().and_then(|v| v.trim().parse::<f64>().ok()).filter(|ms| ms.is_finite() && *ms >= 0.0);
        Duration::from_secs_f64(ms.unwrap_or(50.0) / 1000.0)
    })
}

/// `SB4_TEX_LOG`: a command that takes this long is a step of its own in a slow frame's line.
const SLOW_STEP: Duration = Duration::from_millis(2);

/// What kind of command `command` is, for a slow frame's line.
fn command_kind(command: &Command) -> &'static str {
    match command {
        Command::Draw(_) => "a draw",
        Command::Clear(_) => "a clear",
        Command::Present { .. } => "the picture shown (upscaling, HDR, interface)",
        Command::CopyToTexture(_) => "a framebuffer copy",
        Command::ReadCopy(_) => "a copy read back",
    }
}

/// `SB4_UPSCALE_TIMER`: the frame log times the upscaler's work on the graphics card apart
/// (its `upscale_us`). Not always: each timestamp waits for the work before it, which costs
/// a GPU-bound frame a little, and the frame log is to measure frames as they are drawn.
fn upscale_timer() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("SB4_UPSCALE_TIMER").is_some())
}

/// The words after a picture's own and its blended ones: its jitter, and two zeros.
const JITTER_WORDS: usize = 4;

/// Whether scenes are kept (see [`SceneKey`]), while frames are dumped or not. Development aid:
/// `SB4_KEEP_SCENES=0` records every picture from its start; `=dumps` keeps them for dumped frames
/// too, which are otherwise recorded from their start.
fn keeps_scenes(dumping: bool) -> bool {
    static SET: std::sync::OnceLock<Option<String>> = std::sync::OnceLock::new();
    match SET.get_or_init(|| std::env::var("SB4_KEEP_SCENES").ok()).as_deref() {
        Some("0") => false,
        Some("dumps") => true,
        _ => !dumping,
    }
}

/// A texture LOD bias in 32nds of a level, as a signed byte (see `Renderer::upscale_take_back`).
fn take_back_byte(bias: f32) -> u32 {
    u32::from((bias * 32.0).round().clamp(-128.0, 127.0) as i8 as u8)
}

/// What the upscaler gives every draw of a picture alike: its texture LOD bias (also as the
/// byte that takes it back) and this picture's jitter. Worked out as a pass starts and again
/// after the upscaler has run (which moves it on to the next jitter, and may stop it), instead
/// of for each draw and texture unit.
#[derive(Clone, Copy, Default)]
struct UpscaleNow {
    bias: f32,
    take_back: u32,
    jitter: [f32; 2],
}

/// A texture with painted mip levels takes its HD copy when the picture is at least this many
/// times the console's across and down (see where the copies are asked for).
const PAINTED_HD_SCALE: f32 = 1.75;

/// Bytes of new textures, kept geometry and HD texture copies put in place in a frame, as far as
/// the HD copies go: they wait for a frame with room, so a level's worth arriving at once is
/// spread over some frames instead of stalling one (an HD copy takes about 0.4 ms a megabyte).
/// A frame takes one copy at least, and no more than `HD_UPLOADS_PER_FRAME`.
const HD_UPLOAD_BUDGET: usize = 6 << 20;
const HD_UPLOADS_PER_FRAME: usize = 16;

/// What the HD copies (the built pack's and a texture pack's) may take of the graphics card's
/// memory together: half of its largest heap of its own, and no less than 256 MiB. `SB4_HD_MEMORY`
/// (in MiB) sets another figure. A texture whose copy would take them past it keeps its original
/// (until it is put in place again, when its copy is asked for anew). The built pack takes about
/// 130 MB in a level; a texture pack at eight times the console's size can take gigabytes.
fn hd_memory_cap(heaps: &[(u64, bool)], set: Option<&str>) -> usize {
    if let Some(mib) = set.and_then(|v| v.trim().parse::<u64>().ok()) {
        return usize::try_from(mib.saturating_mul(1 << 20)).unwrap_or(usize::MAX);
    }
    let own = heaps.iter().filter(|(_, local)| *local).map(|(size, _)| *size).max().unwrap_or(0);
    usize::try_from(own / 2).unwrap_or(usize::MAX).max(256 << 20)
}
/// The most staging room a frame slot keeps once frames need no more than a quarter of it.
const STAGING_KEPT: u64 = 64 << 20;

/// A staging buffer bigger than this is let go when it has carried no more than this for
/// [`STAGING_IDLE`]: a level's textures arriving make each frame slot's as big as the biggest
/// frame of them (tens of megabytes of the system's memory, with the HD pack), and between
/// loads frames bring a few kilobytes, for which a small one is made.
const STAGING_KEEP: u64 = 4 << 20;
const STAGING_IDLE: Duration = Duration::from_secs(10);

/// Whether a staging buffer of `size` bytes that last carried more than [`STAGING_KEEP`]
/// `idle` ago is let go.
fn staging_is_spare(size: u64, idle: Duration) -> bool {
    size > STAGING_KEEP && idle >= STAGING_IDLE
}

/// Which shown frames to write as PNGs, and where.
#[derive(Clone, Debug)]
pub struct Dump {
    pub dir: PathBuf,
    /// Every n-th frame…
    pub every: u64,
    /// …from this frame on.
    pub from: u64,
    /// …up to and including this frame (none: to the end).
    pub to: Option<u64>,
    /// Development aid: draw each frame this share of the way from the frame before, as
    /// frames between game frames are, rather than as the game made it.
    pub blend: Option<f32>,
}

struct PerFrame {
    cmd: vk::CommandBuffer,
    /// The game frame's drawing up to where the picture is shown, recorded apart to be handed over
    /// again for the next picture of the same frame, and what it was recorded for.
    scene: vk::CommandBuffer,
    /// What the interface over the upscaled picture is recorded into, for the scene kept (a
    /// secondary buffer, executed inside the pass that draws it).
    ui_scene: vk::CommandBuffer,
    kept: Option<KeptScene>,
    fence: vk::Fence,
    acquired: vk::Semaphore,
    vertices: HostBuffer,
    indices: HostBuffer,
    consts: HostBuffer,
    staging: HostBuffer,
    /// When the staging buffer last carried more than [`STAGING_KEEP`].
    staged: Instant,
    /// Images to destroy once this frame's commands have finished.
    garbage: Vec<Image>,
    /// Geometry to let go of once this frame's commands have finished.
    geometry_garbage: Vec<Placement>,
    /// The game frame whose vertices, indices and register words the buffers hold (0: none).
    holds: u64,
    /// Timestamps of the work recorded for this frame, for the overlay's GPU time: when it
    /// starts, just before and just after the picture is put on the swapchain image, and when
    /// it ends; then, for the frame log, before and after the upscaler's work (copies, barriers
    /// and the kit's own passes). Null when the device cannot write timestamps.
    queries: vk::QueryPool,
    /// Set when the queries hold a frame that was shown: when it was shown, in `sb4_perf::now_us` time.
    timed_at: Option<u64>,
    /// The last two queries were written: the frame went through the upscaler.
    upscale_timed: bool,
    /// The queries were written for a game picture (see [`Renderer::gpu_time`]).
    timed: bool,
    /// It was one that is not traced while path tracing (see [`Renderer::picture_cost`]).
    between: bool,
    /// Its commands were handed over since its fence was last reset (the fence will be signalled).
    submitted: bool,
    /// Pixels read back for the game's own code, and which: the frame that asked, its pixels and
    /// where they are handed back, until they are (see [`Renderer::answer_peeks`]).
    peeked: HostBuffer,
    peeks: Option<(u64, Vec<Peek>, Arc<Answers>)>,
}

/// What the commands of a picture depend on, besides the words in the frame slot's buffer that are
/// written anew for each: pictures alike in this are drawn by the same commands. Between two of
/// the game's frames there are ten or more of them, and recording one takes the render thread
/// longer than all else it does for it.
#[derive(Clone, Copy, PartialEq)]
struct SceneKey {
    /// The game frame, the blocks its draws have in place of their own, and how they are laid out
    /// (see [`Blend::layout`]; all ones without any).
    frame: u64,
    blocks: (usize, usize),
    layout: u32,
    /// Moves on with whatever else they are recorded from: pipelines, the render target, settings.
    epoch: u64,
    buffers: [vk::Buffer; 3],
    queries: vk::QueryPool,
    motion: bool,
    lod_bias: u32,
    /// Which of its draws are left out for the interface to be drawn over the upscaled picture.
    split: Option<Split>,
}

/// A recorded scene (see [`PerFrame::scene`]): up to which of the frame's commands it goes, and
/// what recording it left behind.
struct KeptScene {
    key: SceneKey,
    upto: usize,
    draws: u32,
    triangles: u64,
    /// The camera, and where in the words it is, to be worked out from each picture's own.
    camera: Option<Camera>,
    camera_at: Option<u32>,
    copied: FastSet<u64>,
    /// HDR: the number its marks of the game's interface were made with (see [`Cover::tag`]).
    cover_tag: u32,
    /// The scene's depth was saved in it (see [`Renderer::scene_depth`]).
    depth_saved: bool,
    /// The interface drawn over the upscaled picture, recorded apart as well (see [`KeptUi`]).
    ui: Option<KeptUi>,
}

/// The interface of a kept scene drawn over the upscaled picture (see [`Split`]), recorded apart
/// into the frame slot's secondary command buffer ([`PerFrame::ui_scene`]) for the pictures that
/// are drawn alike, as the scene is: what it was recorded for besides the scene's key.
#[derive(Clone, Copy)]
struct KeptUi {
    extent: vk::Extent2D,
    epoch: u64,
    /// HDR: the number its marks were made with, and whether it marks (see [`KeptScene::cover_tag`]).
    cover_tag: u32,
    marks: bool,
}

/// Bytes of [`PerFrame::peeked`] a pixel takes: a colour in the render target's format, or a depth.
const PEEK_BYTES: usize = 8;

/// Where a piece of kept geometry is: which buffers, and from which vertex and index.
#[derive(Clone, Copy)]
struct Placement {
    vertex_arena: usize,
    first_vertex: u32,
    vertices: u32,
    index_arena: usize,
    first_index: u32,
    indices: u32,
}

/// Kept geometry (see [`sb4_gx::frame::GeometryUpload`]) in large device-local buffers.
#[derive(Default)]
struct Heap {
    vertex: Vec<Arena>,
    index: Vec<Arena>,
    placed: FastMap<u64, Placement>,
}

/// Vertices and indices the heap's first buffer holds (17 and 2 MiB), unless a piece of
/// geometry is bigger. The title screen keeps 4 MiB of geometry and a level a few times that,
/// so each buffer after the first is twice the one before, up to [`HEAP_GROWTH`] doublings
/// (132 and 16 MiB, which the first used to be, whatever it held).
const HEAP_VERTICES: u64 = 1 << 17;
/// Vertices and indices are read by the path tracer too (see `trace`), as storage buffers.
const GEOMETRY_USE: vk::BufferUsageFlags = vk::BufferUsageFlags::STORAGE_BUFFER;
const HEAP_INDICES: u64 = 1 << 19;
const HEAP_GROWTH: usize = 3;

/// How many units the heap's next buffer holds when it has `buffers` already and the first
/// holds `first`: at least the `units` it is made for.
fn heap_buffer_units(first: u64, buffers: usize, units: u64) -> u64 {
    (first << buffers.min(HEAP_GROWTH)).max(units)
}

impl Heap {
    /// Room for `units` in one of `arenas` (making another buffer if none has), as (buffer, first unit).
    fn place(gpu: &Gpu, arenas: &mut Vec<Arena>, units: u64, make: u64, unit_size: u64, usage: vk::BufferUsageFlags) -> Result<(usize, u64)> {
        for (i, arena) in arenas.iter_mut().enumerate() {
            if let Some(first) = arena.alloc(units) {
                return Ok((i, first));
            }
        }
        let mut arena = gpu.create_arena(heap_buffer_units(make, arenas.len(), units), unit_size, usage)?;
        let first = arena.alloc(units).ok_or("no room in a new buffer")?;
        arenas.push(arena);
        Ok((arenas.len() - 1, first))
    }

    fn release(&mut self, p: Placement) {
        self.vertex[p.vertex_arena].free(p.first_vertex as u64, p.vertices as u64);
        self.index[p.index_arena].free(p.first_index as u64, p.indices as u64);
    }
}

/// What the commands recorded so far have set, so that a draw sets only what differs.
#[derive(Default)]
struct Bound {
    pipeline: Option<(PipelineKey, vk::Pipeline)>,
    textures: Option<[TextureBinding; 8]>,
    /// The image views and samplers pushed for the eight texture units (while `textures` is
    /// set: before that nothing is pushed yet, the register words' buffer neither).
    views: [vk::ImageView; 8],
    samplers: [vk::Sampler; 8],
    /// Bits of the texture units the draw bound for read as data (see [`data_units`]): their
    /// samplers differ from a picture's under a forced texture filter.
    data: u8,
    /// Bits of the texture units whose mip levels are painted.
    native_lod: u32,
    /// HDR: bits of the texture units that hold copies of the render target.
    hdr_units: u32,
    /// Bits of the texture units that hold framebuffer copies (`copies`, which changes only at
    /// a copy, after which the binding is made again).
    copy_units: u8,
    /// The state set, and whether for triangles (lines and points are never culled).
    state: Option<(RenderState, bool)>,
    blocks: Option<Blocks>,
    /// Vertex and index buffers, and whether the vertex buffer is bound a second time, a vertex
    /// on, for lines (see `Builder::build`).
    buffers: (vk::Buffer, vk::Buffer, bool),
    /// Path tracing: the pictures of the light pushed for the surfaces lit by it.
    traced: Option<trace::LightViews>,
}

/// How a draw is lit by the light traced (see [`Renderer::trace_frame`]): not at all; as the
/// game lights it, with the light traced in place of the game's lights; or, a surface the game
/// does not light (its light is in its colours), by the part of its light that reaches it; or,
/// seen through (see [`trace::SEE_THROUGH`]), either way, by the light of the nearest surface
/// seen through. Or it is not drawn: one of the game's own shadows, which the light traced
/// stands in for (see [`shadow_volume`]).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum Traced {
    No,
    Lit,
    Relit,
    /// Seen through (lit by the light traced for it, and given what it reflects), or, `reflects`,
    /// showing a copy of the screen (water, ice), given what it reflects alone.
    SeeThrough { lit: bool, reflects: bool },
    Hidden,
}

/// The game's own shadows (see [`Traced::Hidden`]): its shadow volumes, drawn into the
/// framebuffer's alpha only (blended, adding to or taking from what is there; tested against
/// depth, not written to it), and, after them, the darkening by what they left there (blended by
/// the framebuffer's alpha over all of it, with no depth test, [`shadow_darkening`]; or by a copy
/// of that alpha, [`darkens_by_copy`]). Volumes drawn the same way whose alpha is used otherwise
/// (see [`reads_framebuffer_alpha`]) are not shadows.
fn shadow_volume(state: &RenderState) -> bool {
    let (b, z) = (state.blend, state.depth);
    let added = b >> 11 & 1 != 0 || (b >> 8 & 7, b >> 5 & 7) == (1, 1);
    b & 1 != 0 && b >> 3 & 1 == 0 && b >> 4 & 1 != 0 && added && z & 1 != 0 && z >> 4 & 1 == 0
}

fn shadow_darkening(state: &RenderState) -> bool {
    let (b, z) = (state.blend, state.depth);
    b & 1 != 0 && b >> 11 & 1 == 0 && (b >> 8 & 7, b >> 5 & 7) == (6, 7) && z & 1 == 0 && z >> 4 & 1 == 0
}

/// Whether a draw darkens what is seen by a copy of the framebuffer's alpha (see [`Shading::Copy`]):
/// its colour blended by its alpha, which it takes from the copy, over all of it (tested against
/// depth not at all, or always passing), with no depth written. The other way the game lays its
/// shadows: on Starship Mario's deck, a copy of what its volumes left in alpha is taken, and drawn
/// over the picture as this. ([`cuts_by_alpha`] is drawn the same, but writes depth.)
fn darkens_by_copy(state: &RenderState) -> bool {
    let (b, z) = (state.blend, state.depth);
    b & 1 != 0 && b >> 3 & 1 != 0 && b >> 11 & 1 == 0 && (b >> 8 & 7, b >> 5 & 7) == (4, 5) && (z & 1 == 0 || z >> 1 & 7 == 7) && z >> 4 & 1 == 0
}

/// Whether a draw writes depth alone, whatever is there: how the game makes room for its
/// interface's models and pointer, over the whole picture, before it draws them.
fn fills_depth(state: &RenderState) -> bool {
    let z = state.depth;
    state.blend >> 3 & 3 == 0 && z & 1 != 0 && z >> 1 & 7 == 7 && z >> 4 & 1 != 0
}

/// Whether a draw cuts the picture so far to what some volumes left in the framebuffer's alpha: over
/// all of it, its colour blended by a copy of that alpha and its depth written whatever is there. The
/// path of Haunty Halls, and what else shows itself only near the player, is drawn first, whole, then
/// the volumes it is to be seen in, as the shadows' are ([`shadow_volume`]); then this takes away the
/// rest, and the scene is drawn after it.
fn cuts_by_alpha(state: &RenderState) -> bool {
    let (b, z) = (state.blend, state.depth);
    b & 1 != 0 && b >> 3 & 1 != 0 && b >> 11 & 1 == 0 && (b >> 8 & 7, b >> 5 & 7) == (4, 5) && z & 1 != 0 && z >> 1 & 7 == 7 && z >> 4 & 1 != 0
}

/// Whether a draw is blended by the framebuffer's alpha (as one of its factors), which is how
/// what volumes left there is used: [`shadow_darkening`], or the game's other volumes, such as
/// the line on the ground under Yoshi's aiming arrow (its colour added by that alpha).
fn reads_framebuffer_alpha(state: &RenderState) -> bool {
    let b = state.blend;
    b & 1 != 0 && b >> 11 & 1 == 0 && (b >> 8 & 7 >= 6 || b >> 5 & 7 >= 6)
}

/// Of a frame's commands, what [`game_shadows`] goes by.
#[derive(Clone, Copy, Debug)]
enum Shading<'a> {
    /// A draw: its command, its state and the textures it samples.
    Draw(usize, &'a RenderState, &'a [TextureBinding]),
    /// A copy of the framebuffer to a texture: its id, and whether it is of the framebuffer's
    /// alpha alone (and the framebuffer keeps alpha).
    Copy(u64, bool),
}

/// The [`Shading`] of a frame's commands.
fn shading(commands: &[Command]) -> impl Iterator<Item = Shading<'_>> {
    commands.iter().enumerate().filter_map(|(i, c)| match c {
        Command::Draw(draw) => Some(Shading::Draw(i, &draw.state, &draw.textures)),
        Command::CopyToTexture(copy) => Some(Shading::Copy(copy.id, copy.format == copy_format::A8 && !copy.depth && copy.alpha)),
        _ => None,
    })
}

/// Of a frame's draws and copies (see [`Shading`], in order), the game's own shadows: runs of
/// [`shadow_volume`]s that the first draw after them blended by the framebuffer's alpha into its
/// colour shows to be shadows, by being [`shadow_darkening`]; the darkenings from then on. Or that
/// a copy of the framebuffer's alpha taken after them, which a draw then [`darkens_by_copy`] with,
/// shows to be: that draw too. The
/// volumes whose alpha is used otherwise are left out: the line on the ground under Yoshi's
/// aiming arrow is drawn as runs of them, its colour added by their alpha. (What is blended by
/// that alpha into alpha alone, between a shadow's volumes, is part of the shadow's making.) A
/// darkening after such a line is a shadow's all the same: its volumes, drawn before the line,
/// change nothing that is seen without it.
///
/// And the draw that cuts what came before it to its volumes ([`cuts_by_alpha`]), if there is one,
/// and whether there are any: those volumes are no shadows.
fn game_shadows<'a>(commands: impl Iterator<Item = Shading<'a>>) -> (Vec<usize>, Option<(usize, bool)>) {
    let mut shadows = Vec::new();
    let mut volumes = Vec::new();
    let mut any = false;
    let mut cut = None;
    // The copies of the alpha that volumes left.
    let mut copied: Vec<u64> = Vec::new();
    for command in commands {
        let (i, s, textures) = match command {
            Shading::Draw(i, s, textures) => (i, s, textures),
            Shading::Copy(id, alpha) => {
                copied.retain(|&c| c != id);
                if alpha && !volumes.is_empty() {
                    copied.push(id);
                }
                continue;
            }
        };
        if shadow_volume(s) {
            volumes.push(i);
            any = true;
        } else if cuts_by_alpha(s) {
            cut = Some((i, any));
            volumes.clear();
            any = false;
        } else if darkens_by_copy(s) && textures.iter().any(|t| t.id != 0 && copied.contains(&t.id)) {
            shadows.append(&mut volumes);
            shadows.push(i);
        } else if reads_framebuffer_alpha(s) {
            if shadow_darkening(s) && any {
                shadows.append(&mut volumes);
                shadows.push(i);
            } else if s.blend >> 3 & 1 != 0 {
                volumes.clear();
            }
        }
    }
    (shadows, cut)
}

/// Which lights from afar (with no fall-off with distance or angle: see `light_from_afar` in
/// pathtrace.wgsl) light a draw's first colour channel that has lights: a number the same for the
/// same lights, by their colours and, roughly, where they stand.
fn far_lights(blocks: &Blocks, consts: &[u32], blended: Option<&dyn Blend>) -> u64 {
    let channel = [0x0E, 0x0F].into_iter().filter_map(|at| xf_word(blocks, consts, blended, at)).find(|c| c & 2 != 0 && (c >> 2 & 15 | c >> 11 & 15) != 0);
    let Some(c) = channel else { return 0 };
    let mut key = 0xCBF2_9CE4_8422_2325u64;
    for i in (0..8).filter(|i| (c >> 2 & 15 | (c >> 11 & 15) << 4) & 1 << i != 0) {
        let at = |k: u32| word_at(consts, blended, blocks.lights + i * 16 + k).unwrap_or(0);
        let f = |k: u32| f32::from_bits(at(k));
        if c >> 9 & 3 == 3 && [5, 6, 8, 9].into_iter().any(|k| f(k) != 0.0) {
            continue;
        }
        let length = (f(10) * f(10) + f(11) * f(11) + f(12) * f(12)).sqrt().max(1e-6);
        // (An eighth of the way round a direction's cube, and the colour to a sixteenth.)
        let towards = [10, 11, 12].map(|k| ((f(k) / length * 4.0).round() as i32 + 8) as u64);
        for part in [u64::from(i), u64::from(at(3) >> 8 & 0xF0_F0F0), towards[0], towards[1], towards[2]] {
            key = (key ^ part).wrapping_mul(0x100_0000_01B3);
        }
    }
    key
}

/// Whether an alpha test (its register, BP 0xF3) can drop a pixel: any but one that always
/// passes.
fn alpha_test_drops(test: u32) -> bool {
    const ALWAYS: u32 = 7;
    let (f0, f1) = (test >> 16 & 7, test >> 19 & 7);
    match test >> 22 & 3 {
        0 => !(f0 == ALWAYS && f1 == ALWAYS),
        1 => !(f0 == ALWAYS || f1 == ALWAYS),
        _ => true,
    }
}

/// What a draw's texture units show (see [`Renderer::units`]): the image views and samplers,
/// and bits of the units whose mip levels are painted (as `Blocks::native_lod` has them), that
/// hold copies of an HDR render target, and that hold framebuffer copies.
struct Units {
    views: [vk::ImageView; 8],
    samplers: [vk::Sampler; 8],
    native_lod: u32,
    hdr_units: u32,
    copy_units: u8,
}

#[derive(Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) struct PipelineKey {
    /// Blend-mode bits that matter for the pipeline.
    blend: u32,
    has_alpha: bool,
    topology: Topology,
    /// The pixel shader writes depth (Z textures).
    depth_from_texture: bool,
    /// The pixel shader picks the samples a cut-out shape covers.
    cutout: bool,
    /// The material the shaders are specialised to (see [`crate::specialize`]), or 0 for none.
    material: u32,
    /// HDR: the pass after a flat draw that adds its colour to the picture, which holds the
    /// picture to white where that draw added (see [`Renderer::draw`]).
    ceiling: bool,
    /// With an upscaler the render target has motion vectors and their mask beside its colour
    /// (see `upscale`): what the draw does to them (a `MOTION_` number; 0 without them).
    motion: u8,
    /// HDR: the pass after a draw of the game's interface, which marks how much of each pixel
    /// it covers and writes no colour (see [`Renderer::hud_kinds`]).
    cover: bool,
    /// Path tracing: a surface of the scene lit by the light traced (see `traced_light` in the
    /// shader).
    traced: bool,
}

/// Whether a pipeline keeps the depth test on instead of as dynamic state: with
/// `Gpu::static_depth_test`, those whose pixel shader writes depth. The pipeline's making and the
/// draws that set its depth state both ask this.
fn depth_test_kept(static_depth_test: bool, key: PipelineKey) -> bool {
    static_depth_test && key.depth_from_texture
}

/// [`PipelineKey::motion`]: the draw leaves the motion vectors as they are (what is drawn through or
/// added on), and the card is asked to do nothing for them;
const MOTION_LEFT: u8 = 1;
/// the pass after an interface draw, which mixes its own in alone (the draw's blending takes
/// the shader's second colour, which leaves it no other outputs);
const MOTION_PASS: u8 = 2;
/// a solid draw writes its own over what is there, without blending.
const MOTION_SOLID: u8 = 3;

/// How specialised pipelines are made: in the background while draws use the generic one (as
/// played), waited for (`SB4_PIPELINES=wait`, so that dumped frames use them), or not at all
/// (`SB4_PIPELINES=generic`).
#[derive(Clone, Copy, PartialEq, Eq)]
enum SpecMode {
    Background,
    Wait,
    Generic,
}

/// What making a pipeline takes: handles that stay valid as long as the renderer, so that it
/// can be done on any thread.
struct Builder {
    device: ash::Device,
    layout: vk::PipelineLayout,
    shader: vk::ShaderModule,
    samples: vk::SampleCountFlags,
    /// The render target's colour format, and whether it is an HDR one.
    color_format: vk::Format,
    hdr: bool,
    /// The GPU has logic operations; without them a pipeline always writes the colour as it is.
    logic_op: bool,
    /// The depth test is on in the pipelines whose pixel shader writes depth instead of dynamic
    /// (see `Gpu::static_depth_test`).
    static_depth_test: bool,
}

impl Builder {
    /// The pipeline for `key`, with the shader specialised to `words` or, without them, generic,
    /// compiled with the help of `cache` and kept in it.
    fn build(&self, key: &PipelineKey, words: Option<&Words>, cache: vk::PipelineCache) -> Result<vk::Pipeline> {
        // The shader's constants: 0 is its generic switch, which a specialised pipeline leaves off, and the
        // words follow. A generic pipeline has the defaults.
        let mut constants = [0u32; specialize::WORDS + 1];
        if let Some(words) = words {
            constants[1..].copy_from_slice(words);
        }
        let entries: Vec<vk::SpecializationMapEntry> =
            (0..constants.len() as u32).map(|id| vk::SpecializationMapEntry { constant_id: id, offset: 4 * id, size: 4 }).collect();
        let bytes: &[u8] = unsafe { std::slice::from_raw_parts(constants.as_ptr().cast(), constants.len() * 4) };
        let specialization = vk::SpecializationInfo::default().map_entries(&entries).data(bytes);
        let mut vertex = vk::PipelineShaderStageCreateInfo::default().stage(vk::ShaderStageFlags::VERTEX).module(self.shader).name(match key.topology {
            Topology::Triangles => c"vs_main",
            Topology::Lines => c"vs_line",
            Topology::Points => c"vs_point",
        });
        let b = key.blend;
        let motion_out = key.motion == MOTION_SOLID;
        let mut fragment = vk::PipelineShaderStageCreateInfo::default()
            .stage(vk::ShaderStageFlags::FRAGMENT)
            .module(self.shader)
            .name(match key {
                PipelineKey { cover: true, .. } => c"fs_cover",
                PipelineKey { motion: MOTION_PASS, .. } => c"fs_motion_pass",
                PipelineKey { depth_from_texture: true, .. } if motion_out => c"fs_ztex_motion",
                PipelineKey { depth_from_texture: true, .. } => c"fs_ztex",
                PipelineKey { cutout: true, traced: true, .. } => c"fs_traced_cutout",
                PipelineKey { cutout: true, .. } => c"fs_cutout",
                PipelineKey { traced: true, .. } if motion_out => c"fs_traced_motion",
                PipelineKey { traced: true, .. } => c"fs_traced",
                _ if motion_out => c"fs_main_motion",
                _ => c"fs_main",
            });
        if words.is_some() {
            vertex = vertex.specialization_info(&specialization);
            fragment = fragment.specialization_info(&specialization);
        }
        let stages = [vertex, fragment];
        // A line's shader also reads the vertex after its own, the segment's other end: the same
        // buffer bound again, a vertex on.
        let binding = |n: u32| vk::VertexInputBindingDescription::default().binding(n).stride(VERTEX_SIZE as u32).input_rate(vk::VertexInputRate::VERTEX);
        let bindings = [binding(0), binding(1)];
        let bindings = &bindings[..if key.topology == Topology::Lines { 2 } else { 1 }];
        let attr = |location: u32, format: vk::Format, offset: u32| {
            vk::VertexInputAttributeDescription::default().location(location).binding(0).format(format).offset(offset)
        };
        let f3 = vk::Format::R32G32B32_SFLOAT;
        let f4 = vk::Format::R32G32B32A32_SFLOAT;
        let attributes = [
            attr(0, f3, 0),
            attr(1, f3, 12),
            attr(2, f3, 24),
            attr(3, f3, 36),
            attr(4, vk::Format::R8G8B8A8_UNORM, 48),
            attr(5, vk::Format::R8G8B8A8_UNORM, 52),
            attr(6, f4, 56),
            attr(7, f4, 72),
            attr(8, f4, 88),
            attr(9, f4, 104),
            attr(10, vk::Format::R8G8B8A8_UINT, 120),
            attr(11, vk::Format::R8G8B8A8_UINT, 124),
            attr(12, vk::Format::R8G8B8A8_UINT, 128),
            // The other end's position and position matrix.
            attr(13, f3, 0).binding(1),
            attr(14, vk::Format::R8G8B8A8_UINT, 120).binding(1),
        ];
        let attributes = &attributes[..if key.topology == Topology::Lines { 15 } else { 13 }];
        let vertex_input = vk::PipelineVertexInputStateCreateInfo::default()
            .vertex_binding_descriptions(bindings)
            .vertex_attribute_descriptions(attributes);
        // Lines and points come as the triangles of their rectangles (see `vertex::primitive`).
        let assembly = vk::PipelineInputAssemblyStateCreateInfo::default().topology(vk::PrimitiveTopology::TRIANGLE_LIST);
        let viewport = vk::PipelineViewportStateCreateInfo::default().viewport_count(1).scissor_count(1);
        let raster = vk::PipelineRasterizationStateCreateInfo::default().polygon_mode(vk::PolygonMode::FILL).line_width(1.0);
        let multisample = vk::PipelineMultisampleStateCreateInfo::default().rasterization_samples(self.samples);
        let depth_test_kept = depth_test_kept(self.static_depth_test, *key);
        let depth = vk::PipelineDepthStencilStateCreateInfo::default().depth_test_enable(depth_test_kept);

        let blend_on = b & 1 != 0;
        let logic_on = b >> 1 & 1 != 0;
        let mut mask = vk::ColorComponentFlags::empty();
        if b >> 3 & 1 != 0 {
            mask |= vk::ColorComponentFlags::R | vk::ColorComponentFlags::G | vk::ColorComponentFlags::B;
        }
        if b >> 4 & 1 != 0 {
            mask |= vk::ColorComponentFlags::A;
        }
        let mut attachment = vk::PipelineColorBlendAttachmentState::default().color_write_mask(mask);
        if key.ceiling {
            // The colour written is a ceiling: the lesser of it and what is there stays.
            // Alpha is left alone.
            attachment = attachment
                .color_write_mask(mask & !vk::ColorComponentFlags::A)
                .blend_enable(true)
                .src_color_blend_factor(vk::BlendFactor::ONE)
                .dst_color_blend_factor(vk::BlendFactor::ONE)
                .color_blend_op(vk::BlendOp::MIN)
                .src_alpha_blend_factor(vk::BlendFactor::ZERO)
                .dst_alpha_blend_factor(vk::BlendFactor::ONE)
                .alpha_blend_op(vk::BlendOp::ADD);
        } else if blend_on {
            let (src, dst, op) = if b >> 11 & 1 != 0 {
                (vk::BlendFactor::ONE, vk::BlendFactor::ONE, vk::BlendOp::REVERSE_SUBTRACT)
            } else {
                (blend_factor(b >> 8 & 7, true, key.has_alpha), blend_factor(b >> 5 & 7, false, key.has_alpha), vk::BlendOp::ADD)
            };
            // On an HDR render target the colour written is divided down (see `hdr_out_scale`),
            // so where the source's colour is a factor, the shader's second output gives it as
            // it is; alpha is not divided and blends as ever.
            let dst_color = match dst {
                vk::BlendFactor::SRC_COLOR if self.hdr => vk::BlendFactor::SRC1_COLOR,
                vk::BlendFactor::ONE_MINUS_SRC_COLOR if self.hdr => vk::BlendFactor::ONE_MINUS_SRC1_COLOR,
                other => other,
            };
            let alpha = if b & CONSTANT_ALPHA != 0 { (vk::BlendFactor::ONE, vk::BlendFactor::ZERO, vk::BlendOp::ADD) } else { (src, dst, op) };
            attachment = attachment
                .blend_enable(true)
                .src_color_blend_factor(src)
                .dst_color_blend_factor(dst_color)
                .color_blend_op(op)
                .src_alpha_blend_factor(alpha.0)
                .dst_alpha_blend_factor(alpha.1)
                .alpha_blend_op(alpha.2);
        }
        // Motion vectors and their mask: a solid draw's take the place of what is there; the
        // interface's are mixed in by the weight the shader gives them in alpha.
        let solid = |mask: vk::ColorComponentFlags| vk::PipelineColorBlendAttachmentState::default().color_write_mask(mask);
        let written = |mask: vk::ColorComponentFlags| {
            vk::PipelineColorBlendAttachmentState::default()
                .color_write_mask(mask)
                .blend_enable(true)
                .src_color_blend_factor(vk::BlendFactor::SRC_ALPHA)
                .dst_color_blend_factor(vk::BlendFactor::ONE_MINUS_SRC_ALPHA)
                .color_blend_op(vk::BlendOp::ADD)
                .src_alpha_blend_factor(vk::BlendFactor::ZERO)
                .dst_alpha_blend_factor(vk::BlendFactor::ONE)
                .alpha_blend_op(vk::BlendOp::ADD)
        };
        let kept = vk::PipelineColorBlendAttachmentState::default().color_write_mask(vk::ColorComponentFlags::empty());
        let rg = vk::ColorComponentFlags::R | vk::ColorComponentFlags::G;
        let (attachments, count) = match key.motion {
            // The interface's coverage: no colour at all, beside as many attachments as there are.
            0 if key.cover => ([kept, kept, kept], 1),
            _ if key.cover => ([kept, kept, kept], 3),
            0 => ([attachment, kept, kept], 1),
            // The colour is left alone.
            MOTION_PASS => ([kept, written(rg), written(vk::ColorComponentFlags::R)], 3),
            _ if motion_out => ([attachment, solid(rg), solid(vk::ColorComponentFlags::R)], 3),
            _ => ([attachment, kept, kept], 3),
        };
        let attachments = &attachments[..count];
        let logic = b >> 12 & 0xF;
        let mut blend = vk::PipelineColorBlendStateCreateInfo::default().attachments(attachments);
        // (Not in the pass that writes motion alone: a logic operation turns off all blending.)
        if !blend_on && logic_on && logic != 3 && self.logic_op && key.motion != MOTION_PASS && !key.cover {
            blend = blend.logic_op_enable(true).logic_op(vk::LogicOp::from_raw(logic as i32));
        }
        let dynamic_states = [
            vk::DynamicState::VIEWPORT,
            vk::DynamicState::SCISSOR,
            vk::DynamicState::CULL_MODE,
            vk::DynamicState::FRONT_FACE,
            vk::DynamicState::DEPTH_WRITE_ENABLE,
            vk::DynamicState::DEPTH_COMPARE_OP,
            vk::DynamicState::DEPTH_TEST_ENABLE,
        ];
        // (The depth test last, to be left out where it stays in the pipeline.)
        let dynamic_states = &dynamic_states[..dynamic_states.len() - usize::from(depth_test_kept)];
        let dynamic = vk::PipelineDynamicStateCreateInfo::default().dynamic_states(dynamic_states);
        let color_formats = [self.color_format, upscale::MOTION_FORMAT, upscale::REACTIVE_FORMAT];
        let color_formats = &color_formats[..count];
        let mut rendering =
            vk::PipelineRenderingCreateInfo::default().color_attachment_formats(color_formats).depth_attachment_format(DEPTH_FORMAT);
        let info = vk::GraphicsPipelineCreateInfo::default()
            .stages(&stages)
            .vertex_input_state(&vertex_input)
            .input_assembly_state(&assembly)
            .viewport_state(&viewport)
            .rasterization_state(&raster)
            .multisample_state(&multisample)
            .depth_stencil_state(&depth)
            .color_blend_state(&blend)
            .dynamic_state(&dynamic)
            .layout(self.layout)
            .push_next(&mut rendering);
        let pipeline = unsafe { self.device.create_graphics_pipelines(cache, &[info], None) }
            .map_err(|(_, e)| format!("create pipeline: {e}"))?[0];
        Ok(pipeline)
    }
}

/// The register blocks of a frame drawn part of the way from the frame before (see
/// [`crate::interpolate`]): blocks that follow the frame's own register words, and each
/// command's blocks with those in their places.
pub trait Blend {
    /// How many register words the blended blocks take.
    fn words(&self) -> usize;
    /// Writes them into `out`, which is that long: in order, each word at most once and none
    /// read, as `out` is the GPU's memory. (Words nothing reads may be left as they were.)
    fn fill(&self, out: &mut [u32]);
    /// Each command's blocks (a command without draws has any; none at all: the frame's own).
    fn blocks(&self) -> &[Blocks];
    /// Between the same two frames, what [`Blend::words`], [`Blend::blocks`] and the draws' blocks in
    /// the picture before (for motion vectors) go by besides: alike, they are the same.
    fn layout(&self) -> u32;
    /// Word `at` of the blended blocks, as [`Blend::fill`] writes it (where it does), worked out
    /// alone: for the few the processor reads (the camera's), as the GPU's memory is not read back.
    fn word(&self, at: usize) -> Option<u32>;
}

/// What a frame is drawn for.
#[derive(Clone, Copy)]
enum Pass {
    /// The game: shown in the window, and in VR on the headset's screen too.
    Game,
    /// VR: the theater room for one eye, its picture copied into the headset image `image`;
    /// and the last game picture into `screen`, the headset's image of the screen, if given.
    #[cfg_attr(not(windows), allow(dead_code))]
    Eye { image: vk::Image, screen: Option<vk::Image> },
    /// Development aid: the theater room for one eye without a headset, written out as a
    /// picture beside the frame dumps.
    Preview,
}

/// A render target: colour and depth, their resolved copies when multisampled, and its pixels
/// per framebuffer pixel, across and down.
struct Target {
    color: Image,
    depth: Image,
    resolved: Option<[Image; 2]>,
    scale: [f32; 2],
}

impl Target {
    fn images(&self) -> impl Iterator<Item = &Image> {
        [&self.color, &self.depth].into_iter().chain(self.resolved.iter().flatten())
    }
}

/// The size of an eye's picture in framebuffer pixels: its shape, with the longer side 1024,
/// the most one display copy takes.
fn eye_units(width: u32, height: u32) -> (u32, u32) {
    let k = 1024.0 / f64::from(width.max(height).max(1));
    ((f64::from(width) * k).round().max(1.0) as u32, (f64::from(height) * k).round().max(1.0) as u32)
}

/// What putting the finished picture on the window through `present.wgsl` takes: used with
/// HDR, and when the picture is sharpened or dithered on its way.
struct PresentPass {
    set_layout: vk::DescriptorSetLayout,
    layout: vk::PipelineLayout,
    shader: vk::ShaderModule,
    /// One for each format drawn on.
    pipelines: Vec<(vk::Format, vk::Pipeline)>,
}

/// HDR: where a picture shown is in the interface's coverage (render-target pixels), the buffer
/// that has it (none: nothing is kept apart), whether all of it is the game's interface (the game
/// drew no world for it), whether the frame marks another picture in that buffer after it, and
/// how far around each of its pixels (across and down) it was made from (see [`cover_reach`]).
#[derive(Clone, Copy)]
struct Cover {
    rect: vk::Rect2D,
    /// The words a row of the buffer has for this picture (see [`cover_stride`]): the render
    /// target's, or the upscaled picture's where the interface was drawn over that.
    stride: u32,
    buffer: Option<vk::Buffer>,
    all: bool,
    again: bool,
    beside: [f32; 2],
    /// The number the picture's marks were made with: the renderer's own, but a kept scene's
    /// where it is handed over again (its commands mark as they were recorded).
    tag: u32,
}

/// What the interface's draws are drawn on while they go over the upscaled picture: its size in
/// pixels, and how many of them a console pixel is, across and down (what `efb_scale` is for the
/// render target).
#[derive(Clone, Copy)]
struct UiTarget {
    extent: vk::Extent2D,
    scale: [f32; 2],
}

/// `SB4_UI_SPLIT=off`: the interface is drawn into the render target with the scene as it was
/// (development aid, to compare; read once).
fn split_off() -> bool {
    static OFF: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *OFF.get_or_init(|| std::env::var("SB4_UI_SPLIT").as_deref() == Ok("off"))
}

/// `SB4_HDR_DEBUG=hud`: the game's interface is tinted (read once).
fn hud_tinted() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("SB4_HDR_DEBUG").as_deref() == Ok("hud"))
}

/// What is done with `buffer` before waits to be done before what is done with it after.
fn buffer_barrier(d: &ash::Device, cmd: vk::CommandBuffer, buffer: vk::Buffer, before: (vk::PipelineStageFlags2, vk::AccessFlags2), after: (vk::PipelineStageFlags2, vk::AccessFlags2)) {
    let barriers = [vk::BufferMemoryBarrier2::default()
        .src_stage_mask(before.0)
        .src_access_mask(before.1)
        .dst_stage_mask(after.0)
        .dst_access_mask(after.1)
        .buffer(buffer)
        .size(vk::WHOLE_SIZE)];
    unsafe { d.cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().buffer_memory_barriers(&barriers)) };
}

/// How long HDR's brightness settings stay the same before the screen is told of them.
const METADATA_SETTLE: Duration = Duration::from_millis(250);

/// Push constants of the present shader (see `shaders/present.wgsl`).
#[repr(C)]
#[derive(Clone, Copy, Default)]
struct PresentParams {
    src: [f32; 4],
    dst: [f32; 4],
    in_scale: f32,
    mode: u32,
    peak: f32,
    paper: f32,
    world: f32,
    strength: f32,
    knee: f32,
    saturation: f32,
    sharpen: f32,
    cover_stride: u32,
    cover_origin: u32,
    cover_size: u32,
    patches: [[u32; 2]; 2],
    levels: [f32; 4],
    cover_tag: u32,
    peak_code: f32,
    cover_reach: [f32; 2],
}

impl PresentPass {
    fn new(d: &ash::Device) -> Result<PresentPass> {
        let binding = |n: u32, kind: vk::DescriptorType| {
            vk::DescriptorSetLayoutBinding::default().binding(n).descriptor_type(kind).descriptor_count(1).stage_flags(vk::ShaderStageFlags::FRAGMENT)
        };
        let bindings = [
            binding(0, vk::DescriptorType::SAMPLED_IMAGE),
            binding(1, vk::DescriptorType::SAMPLED_IMAGE),
            binding(2, vk::DescriptorType::SAMPLER),
            binding(3, vk::DescriptorType::STORAGE_BUFFER),
        ];
        let set_layout = unsafe {
            d.create_descriptor_set_layout(
                &vk::DescriptorSetLayoutCreateInfo::default().flags(vk::DescriptorSetLayoutCreateFlags::PUSH_DESCRIPTOR_KHR).bindings(&bindings),
                None,
            )
        }
        .map_err(vk_err("create present descriptor set layout"))?;
        let ranges = [vk::PushConstantRange::default().stage_flags(vk::ShaderStageFlags::FRAGMENT).size(std::mem::size_of::<PresentParams>() as u32)];
        let set_layouts = [set_layout];
        let layout = unsafe {
            d.create_pipeline_layout(&vk::PipelineLayoutCreateInfo::default().set_layouts(&set_layouts).push_constant_ranges(&ranges), None)
        }
        .map_err(vk_err("create present pipeline layout"))?;
        let code = ash::util::read_spv(&mut std::io::Cursor::new(PRESENT_SHADER)).map_err(|e| format!("read present shader: {e}"))?;
        let shader = unsafe { d.create_shader_module(&vk::ShaderModuleCreateInfo::default().code(&code), None) }
            .map_err(vk_err("create present shader module"))?;
        Ok(PresentPass { set_layout, layout, shader, pipelines: Vec::new() })
    }

    /// The pipeline that draws on images of `format`, made the first time it is asked for.
    fn pipeline(&mut self, d: &ash::Device, format: vk::Format) -> Result<vk::Pipeline> {
        if let Some(&(_, pipeline)) = self.pipelines.iter().find(|(f, _)| *f == format) {
            return Ok(pipeline);
        }
        let stages = [
            vk::PipelineShaderStageCreateInfo::default().stage(vk::ShaderStageFlags::VERTEX).module(self.shader).name(c"vs_present"),
            vk::PipelineShaderStageCreateInfo::default().stage(vk::ShaderStageFlags::FRAGMENT).module(self.shader).name(c"fs_present"),
        ];
        let vertex_input = vk::PipelineVertexInputStateCreateInfo::default();
        let assembly = vk::PipelineInputAssemblyStateCreateInfo::default().topology(vk::PrimitiveTopology::TRIANGLE_LIST);
        let viewport = vk::PipelineViewportStateCreateInfo::default().viewport_count(1).scissor_count(1);
        let raster = vk::PipelineRasterizationStateCreateInfo::default().polygon_mode(vk::PolygonMode::FILL).line_width(1.0);
        let multisample = vk::PipelineMultisampleStateCreateInfo::default().rasterization_samples(vk::SampleCountFlags::TYPE_1);
        let attachments = [vk::PipelineColorBlendAttachmentState::default().color_write_mask(vk::ColorComponentFlags::RGBA)];
        let blend = vk::PipelineColorBlendStateCreateInfo::default().attachments(&attachments);
        let dynamic_states = [vk::DynamicState::VIEWPORT, vk::DynamicState::SCISSOR];
        let dynamic = vk::PipelineDynamicStateCreateInfo::default().dynamic_states(&dynamic_states);
        let color_formats = [format];
        let mut rendering = vk::PipelineRenderingCreateInfo::default().color_attachment_formats(&color_formats);
        let info = vk::GraphicsPipelineCreateInfo::default()
            .stages(&stages)
            .vertex_input_state(&vertex_input)
            .input_assembly_state(&assembly)
            .viewport_state(&viewport)
            .rasterization_state(&raster)
            .multisample_state(&multisample)
            .color_blend_state(&blend)
            .dynamic_state(&dynamic)
            .layout(self.layout)
            .push_next(&mut rendering);
        let pipeline = unsafe { d.create_graphics_pipelines(vk::PipelineCache::null(), &[info], None) }
            .map_err(|(_, e)| format!("create present pipeline: {e}"))?[0];
        self.pipelines.push((format, pipeline));
        Ok(pipeline)
    }

    fn destroy(&mut self, d: &ash::Device) {
        unsafe {
            for (_, pipeline) in self.pipelines.drain(..) {
                d.destroy_pipeline(pipeline, None);
            }
            d.destroy_shader_module(self.shader, None);
            d.destroy_pipeline_layout(self.layout, None);
            d.destroy_descriptor_set_layout(self.set_layout, None);
        }
    }
}

/// What a swapchain image is, taken out of the swapchain so that the renderer can go on using
/// itself while it draws on it.
#[derive(Clone, Copy)]
struct Shown {
    image: vk::Image,
    view: vk::ImageView,
    extent: vk::Extent2D,
    format: vk::Format,
    signal: Signal,
    mode: vk::PresentModeKHR,
    readable: bool,
    /// The layout the image is handed back to the swapchain in.
    handed_over: vk::ImageLayout,
}

/// How the pixels of a picture read back for a frame dump are stored.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Pixels {
    /// 8 bits a channel, red first or blue first.
    Rgba8,
    Bgra8,
    /// 10 bits a channel packed in 32 (red in the low bits, or blue), holding the game's
    /// signal or, with `pq`, an HDR10 picture.
    Ten { blue_first: bool, pq: bool },
    /// 16 bits a channel (the render target where colour is kept finer).
    Deep,
    /// Half floats: an scRGB picture.
    Half,
}

impl Pixels {
    fn bytes(self) -> u64 {
        match self {
            Pixels::Rgba8 | Pixels::Bgra8 | Pixels::Ten { .. } => 4,
            Pixels::Deep | Pixels::Half => 8,
        }
    }

    /// How a swapchain's images are stored, if they can be written out.
    fn of_swapchain(format: vk::Format, signal: Signal) -> Option<Pixels> {
        Some(match format {
            vk::Format::B8G8R8A8_UNORM => Pixels::Bgra8,
            vk::Format::R8G8B8A8_UNORM => Pixels::Rgba8,
            vk::Format::A2B10G10R10_UNORM_PACK32 => Pixels::Ten { blue_first: false, pq: signal == Signal::Hdr10 },
            vk::Format::A2R10G10B10_UNORM_PACK32 => Pixels::Ten { blue_first: true, pq: signal == Signal::Hdr10 },
            vk::Format::R16G16B16A16_SFLOAT if signal == Signal::ScRgb => Pixels::Half,
            _ => return None,
        })
    }
}

pub struct Renderer {
    gpu: Gpu,
    alloc: Allocator,
    swapchain: Option<Swapchain>,
    /// The window's surface is to be made again with the next swapchain.
    surface_lost: bool,
    /// Since when the window cannot be drawn to, and when it was last tried.
    no_display: Option<(Instant, Instant)>,
    /// The size of the render target last asked for: the one there is may be smaller, where the
    /// card has no room for it. And whether there is none any more (the game is about to end).
    efb_asked: vk::Extent2D,
    efb_gone: bool,
    /// How the render target keeps colour: what the settings ask for, as far as the screen and
    /// the GPU go.
    color: Color,
    /// What the window's swapchain is asked to hold.
    signal_wanted: Wanted,
    present: PresentPass,
    /// HDR: the interface's own layer (the settings menu, the FPS counter), which the present
    /// pass lays over the picture.
    ui_layer: Option<Image>,
    /// What the window shows but for the interface, for frame generation (see
    /// [`Renderer::hudless_for`]), and whether this picture's is to be there.
    hudless: Option<Image>,
    hudless_now: Option<crate::kits::ffx::Image>,
    /// Development aid, `SB4_DUMP_SCREEN`: dumped frames are what is on the window (scaled,
    /// sharpened), not the game's picture as it left the render target.
    dump_screen: bool,
    /// Reflex: the semaphore the driver signals when a frame should start, and the value it
    /// was last asked to signal it with.
    reflex_start: vk::Semaphore,
    reflex_frames: u64,
    /// Streamline, where its Reflex is used in place of the game's (with DLSS frame generation).
    streamline: Option<std::rc::Rc<crate::kits::dlss::Dlss>>,
    /// Vsync at half rate: when the next frame may be handed to the screen.
    half_rate_hold: Option<Instant>,
    /// An upscaler that works over time, if one is on (see [`upscale`]); the render target's
    /// motion vectors and mask while it is; the draws' register blocks in the picture shown
    /// before, for the next frame drawn, and whether the upscaler is to forget the pictures
    /// before then; and the camera of the frame being drawn.
    upscale: Option<Upscale>,
    /// A kit made with the device but not used (the card cannot blend motion vectors beside the
    /// picture): kept, as the swapchain's functions may be its own, and shut down with the rest.
    unused_kit: Option<upscale::Backend>,
    /// FSR 3 frame generation, if it is on: the swapchain is its own then.
    framegen: Option<crate::framegen::FrameGen>,
    motion: Option<MotionTargets>,
    /// The frame being drawn has the motion vectors beside the render target (the game's, on
    /// the window).
    motion_on: bool,
    motion_before: Option<Vec<Blocks>>,
    /// The list a frame drawn was done with, kept to be handed back for the next one.
    motion_spare: Vec<Blocks>,
    /// For the frame log: the area of the render target's colour and depth last resolved, while
    /// nothing has been drawn or cleared since.
    resolved_since: [Option<vk::Rect2D>; 2],
    motion_reset: bool,
    /// Path tracing (see [`crate::trace`]): the tracer, once made, or why it could not be (it
    /// is not tried again); the pictures of the light traced for the frame being drawn, which
    /// the draws lit by it read; and whether the frame before was of another scene (a cut,
    /// as for the upscaler).
    tracer: Option<trace::Tracer>,
    trace_broken: bool,
    traced_views: Option<trace::LightViews>,
    /// The game frame being drawn, and the one the upscaler's last picture was of.
    drawing: u64,
    upscaled_of: u64,
    /// That light is the picture's before, to be taken where each surface was then (the uber
    /// shader's `traced_light`).
    light_before: bool,
    /// Which lights were the traced scene's main ones in the picture before (see [`far_lights`]).
    main_lights: Option<u64>,
    /// This frame's light was traced for DLSS Ray Reconstruction to denoise: the upscaler is
    /// given the tracer's guides.
    traced_for_reconstruction: bool,
    /// A picture was drawn by the last light traced since it was (see `trace_scene`).
    light_drawn_again: bool,
    /// The last picture upscaled had the settings menu over it: frame generation made nothing
    /// from it (see `upscale_picture`).
    generation_paused: bool,
    /// HDR: when the screen is to be told of new brightness settings (see
    /// [`Renderer::set_tone`]).
    metadata_due: Option<Instant>,
    trace_cut: bool,
    /// The graphics card's time for a game picture lately, and the drawing thread's for one
    /// shown, in milliseconds, where they are measured (see [`Renderer::picture_cost`]).
    gpu_ms: Option<f32>,
    picture_ms: Option<f32>,
    /// The card's time for one between two of the upscaler's, likewise (see [`Upscale::plan`]).
    between_ms: Option<f32>,
    camera: Option<Camera>,
    camera_at: Option<u32>,
    /// The projection words `camera` was last worked out from in this frame.
    camera_words: Option<(u32, u32, u32)>,
    /// The upscaler's values every draw of a picture takes alike (see `refresh_upscale_now`).
    upscale_now: UpscaleNow,
    /// With an upscaler: the next picture may be made between two upscaled ones (see
    /// [`Renderer::allow_between`]); and the last one shown was upscaled, or there is no upscaler.
    between_allowed: bool,
    upscaled_last: bool,
    /// How long [`Renderer::wait_for_place`] waited for the next picture, for what measures it.
    waited_for_place: Duration,
    /// Where this picture's jitter is among the words of the frame slot's buffer (two of them,
    /// then two zeros for what is not shifted).
    jitter_at: u32,
    /// Moves on when anything a recorded scene was made from changes (see [`SceneKey`]).
    epoch: u64,
    window: (u32, u32),
    recreate: bool,
    settings: Settings,
    pool: vk::CommandPool,
    frames: Vec<PerFrame>,
    current: usize,
    /// The render target drawn into: multisampled with `samples` above 1.
    efb_color: Image,
    efb_depth: Image,
    /// With an upscaler: the scene's depth, as it was before the game wrote over all of it for its
    /// interface's models and pointer ([`fills_depth`]), and whether this picture's is there. It
    /// is what the upscaler, frame generation and the pictures between go by: given the depth left
    /// at the end, the same everywhere, they could not tell what had been hidden, and FSR left the
    /// outlines of what had moved behind it.
    scene_depth: Option<Image>,
    depth_saved: bool,
    /// When the render target is multisampled: its colour and depth resolved to one sample a
    /// pixel, which copies, the screen and dumps read.
    efb_resolved: Option<[Image; 2]>,
    samples: vk::SampleCountFlags,
    /// Render-target pixels per framebuffer pixel, across and down.
    efb_scale: [f32; 2],
    /// For one-off work outside frames (setting up new render targets).
    setup_cmd: vk::CommandBuffer,
    set_layout: vk::DescriptorSetLayout,
    layout: vk::PipelineLayout,
    shader: vk::ShaderModule,
    cache: vk::PipelineCache,
    /// The compiling threads' own cache, which they share (none without them).
    compiler_caches: Vec<vk::PipelineCache>,
    cache_path: Option<PathBuf>,
    /// What was read from it at the start (see `specialize::Saved::guarded`).
    cache_read: Option<(usize, u64)>,
    builder: Arc<Builder>,
    pipelines: FastMap<PipelineKey, vk::Pipeline>,
    /// The threads making specialised pipelines.
    compiler: Option<Pool>,
    spec: SpecMode,
    /// The words of each material, the first being material 1, and their numbers.
    materials: Vec<Arc<Words>>,
    material_ids: FastMap<Arc<Words>, u32>,
    /// The material of the draws whose own register blocks start at these places in frame
    /// `material_frame`: kept while that frame is drawn again, as the frames between game frames are.
    material_cache: FastMap<(u32, u32), u32>,
    material_frame: u64,
    /// The specialised pipelines asked for, and how many draws did without so far.
    wanted: FastMap<PipelineKey, Arc<AtomicU32>>,
    /// The specialised pipelines that could not be made.
    failed: FastSet<PipelineKey>,
    /// Framebuffer copies to textures: colour and depth.
    copy: CopyPass,
    /// By sampler word, whether for a texture with painted mip levels, and whether for one
    /// showing its HD copy.
    samplers: FastMap<(u32, bool, HdShown, bool, u32), vk::Sampler>,
    /// The textures that are framebuffer copies (until a texture of the game's takes the id).
    copies: FastSet<u64>,
    textures: FastMap<u64, Image>,
    /// Textures with mip levels painted to change with distance, and in which channels.
    painted_mips: FastMap<u64, PaintedMips>,
    /// How many levels each of those textures has: its HD copy must have a copy of each.
    painted_levels: FastMap<u64, u32>,
    /// Geometry kept on the GPU.
    heap: Heap,
    /// Reads the HD texture pack's copies, when the pack is used…
    hd: Option<HdLoader>,
    /// …the copies loaded and not yet put in place…
    hd_ready: VecDeque<Loaded>,
    /// …the textures whose copies are asked for and not yet in place…
    hd_pending: FastSet<u64>,
    /// …and the textures showing their copy, with how many levels further up the copy's largest
    /// level is than the texture's own, in eighths of a level (see [`crate::hd::lod_shift`]).
    hd_shown: FastMap<u64, i8>,
    /// The GPU memory each copy shown takes, all of them together, and how much they may take
    /// ([`hd_memory_cap`]); whether the log has said they reached it.
    hd_held: FastMap<u64, usize>,
    hd_held_total: usize,
    hd_cap: usize,
    hd_capped_said: bool,
    /// For each framebuffer copy: a second image, so that a game frame drawn again reads what
    /// it read the first time. The game frame's first copy into a texture goes into the spare,
    /// and the texture as it was becomes the spare.
    spares: FastMap<u64, Image>,
    /// The textures the game frame being drawn copies into (known from its first drawing)…
    copied_this_frame: FastSet<u64>,
    /// …and those this drawing of it has copied into so far: until it has, it reads the spare.
    copied_in_pass: FastSet<u64>,
    white: Image,
    /// HDR: how much of the render target the game's interface covers, a word for each 2 by 2
    /// pixels (see [`Renderer::hud_kinds`] and `hud_cover` in the shader), made for the render
    /// target's size as a frame needs it and let go of with the render target; never where pixel shaders
    /// cannot write memory. The picture being marked, 1 to 0xFFFFFF: marks of another count for
    /// nothing, so it is emptied only when the numbers run out (every 16 million pictures), when
    /// it is made, and each time a kept scene is drawn (its marks are by the number it was
    /// recorded with, under those of the pictures since: see `KeptScene::cover_tag`). One for
    /// each frame in flight, so that no frame's marks wait for the frame before to be done
    /// reading its own; none where there was no room (`cover_failed`).
    cover: Vec<Arena>,
    cover_failed: bool,
    /// The words each of them has.
    cover_words: u64,
    /// The number the picture being drawn marks by.
    cover_tag: u32,
    /// Whether anything was marked for this picture.
    cover_dirty: bool,
    /// What the shaders are given in its place where there is none.
    no_cover: Arena,
    /// The interface kind of the draw being drawn (see [`hud_kind`] and [`PANE`]; 0: the world).
    hud_now: u8,
    /// The kinds of the last game frame's commands ([`Renderer::hud_kinds`]), by its number:
    /// the pictures drawn between it and the one before are of the same draws.
    hud_kept: (u64, Vec<u8>),
    /// With an upscaler, where the interface is drawn while it is drawn over the upscaled picture
    /// (see [`Split`]); none while the picture itself is.
    ui_target: Option<UiTarget>,
    /// The depth attachment its pipelines ask for there, as large as the picture shown.
    ui_depth: Option<Image>,
    /// The picture the interface is drawn over where the upscaler's kit made it, a copy of its
    /// own for each frame slot: one image for all would make each picture wait for the one before
    /// to be shown (its present waits for the screen).
    ui_pictures: Vec<Option<Image>>,
    readback: HostBuffer,
    /// Development aid, `SB4_DUMP_MOTION`: with dumped frames, the upscaler's motion vectors
    /// and mask beside them, read back here (motion, then mask).
    motion_dump: Option<HostBuffer>,
    /// Copies on their way back to the game's memory (see `Command::ReadCopy`): images of the
    /// console's size they are brought down to, by size, and the buffer they are read from.
    read_targets: FastMap<(u32, u32), Image>,
    copy_back: HostBuffer,
    /// The last game frame whose new textures were made and old ones let go.
    prepared: u64,
    /// The same for the theater room's frames (VR), which are numbered on their own.
    room_prepared: u64,
    /// VR: the eyes' render targets, each but while it stands in for the game's (`render_eye`).
    eyes: [Option<Target>; 2],
    /// VR: the size of the eyes' pictures in framebuffer pixels.
    eye_units: (u32, u32),
    /// VR: the game's pictures shown are copied into `screen` as well…
    vr_screen: bool,
    /// …which the eyes' passes copy into the headset's image of the screen.
    screen: Option<Image>,
    /// VR: while the VR options are open, the kept picture with them drawn over it, on its way
    /// to the headset (the kept picture itself stays as the game left it).
    menu_screen: Option<Image>,
    /// The picture of a display copy that has a copy filter or a gamma, made when one does.
    filtered: Option<Image>,
    /// Display copies mix each line with those above and below it as their copy filter says,
    /// as the console does (the Graphics page's Console line blending, or
    /// `SB4_COPY_FILTER=console`). The game's own filter for the pictures
    /// it shows is half the line above and half the line itself, which softens the whole
    /// picture, by a console line however fine the picture is drawn; so by default the lines
    /// are left unmixed, and only how bright the filter makes the picture is kept.
    mix_shown_lines: bool,
    /// The player's pack the VR room's textures were decided with: its stream keeps the one
    /// it was made with when the game's changes.
    room_pack: Option<Arc<sb4_hd::community::Pack>>,
    /// VR: the size of picture the game's render target is made for, instead of the window's.
    picture_size: Option<(u32, u32)>,
    /// `--frame-log`: the log, and the row each frame slot's timestamps are for.
    log: Option<FrameLog>,
    query_rows: [Option<usize>; FRAMES_IN_FLIGHT],
    /// Development aid: what to add to the name of a frame dumped once more (see `SB4_DUMP_STEPS`).
    pub dump_as: Option<String>,
    /// Staging buffers made before the frames that need them are drawn.
    ahead: Arc<StagingAhead>,
    /// Development aid: time spent recording frames, and how many, since the last report.
    timing: Option<(std::time::Duration, u32)>,
    overlay: Overlay,
}

/// Bytes of staging buffer a frame's new textures and kept geometry take (see [`Renderer::upload_textures`]).
pub(crate) fn staging_bytes(frame: &Frame) -> u64 {
    let textures: usize = frame.uploads.iter().map(|u| u.rgba.len().div_ceil(16) * 16).sum();
    let geometry: usize = frame.geometry_uploads.iter().map(|u| u.vertices.len() + 4 * u.indices.len()).sum();
    (textures + geometry) as u64
}

/// What copying framebuffer regions into textures takes.
struct CopyPass {
    set_layout: vk::DescriptorSetLayout,
    layout: vk::PipelineLayout,
    #[cfg(not(target_os = "android"))]
    shader: vk::ShaderModule,
    color: vk::Pipeline,
    depth: vk::Pipeline,
    /// A display copy through the copy filter and gamma.
    show: vk::Pipeline,
    /// A copy brought down to the console's size, on its way back to the game's memory.
    read: vk::Pipeline,
    sampler: vk::Sampler,
}

impl CopyPass {
    /// For a render target in `efb_format` whose colour copies are kept in `copy_format`.
    fn new(d: &ash::Device, efb_format: vk::Format, copy_format: vk::Format) -> Result<CopyPass> {
        let binding = |n: u32, kind: vk::DescriptorType| {
            vk::DescriptorSetLayoutBinding::default()
                .binding(n)
                .descriptor_type(kind)
                .descriptor_count(1)
                .stage_flags(vk::ShaderStageFlags::FRAGMENT)
        };
        let bindings = [
            binding(0, vk::DescriptorType::SAMPLED_IMAGE),
            binding(1, vk::DescriptorType::SAMPLED_IMAGE),
            binding(2, vk::DescriptorType::SAMPLER),
        ];
        let set_layout = unsafe {
            d.create_descriptor_set_layout(
                &vk::DescriptorSetLayoutCreateInfo::default()
                    .flags(vk::DescriptorSetLayoutCreateFlags::PUSH_DESCRIPTOR_KHR)
                    .bindings(&bindings),
                None,
            )
        }
        .map_err(vk_err("create copy descriptor set layout"))?;
        let ranges = [vk::PushConstantRange::default()
            .stage_flags(vk::ShaderStageFlags::VERTEX | vk::ShaderStageFlags::FRAGMENT)
            .size(std::mem::size_of::<CopyParams>() as u32)];
        let set_layouts = [set_layout];
        let layout = unsafe {
            d.create_pipeline_layout(&vk::PipelineLayoutCreateInfo::default().set_layouts(&set_layouts).push_constant_ranges(&ranges), None)
        }
        .map_err(vk_err("create copy pipeline layout"))?;
        let load = |bytes: &[u8]| -> Result<_> {
            let code = ash::util::read_spv(&mut std::io::Cursor::new(bytes)).map_err(|e| format!("read copy shader: {e}"))?;
            unsafe { d.create_shader_module(&vk::ShaderModuleCreateInfo::default().code(&code), None) }
                .map_err(vk_err("create copy shader module"))
        };
        #[cfg(not(target_os = "android"))]
        let shader = load(COPY_SHADER)?;
        let sampler = unsafe {
            d.create_sampler(
                &vk::SamplerCreateInfo::default()
                    .mag_filter(vk::Filter::LINEAR)
                    .min_filter(vk::Filter::LINEAR)
                    .address_mode_u(vk::SamplerAddressMode::CLAMP_TO_EDGE)
                    .address_mode_v(vk::SamplerAddressMode::CLAMP_TO_EDGE)
                    .address_mode_w(vk::SamplerAddressMode::CLAMP_TO_EDGE),
                None,
            )
        }
        .map_err(vk_err("create copy sampler"))?;
        let pipeline = |entry: &std::ffi::CStr, format: vk::Format| -> Result<vk::Pipeline> {
            #[cfg(not(target_os = "android"))]
            let (vertex, fragment) = (shader, shader);
            #[cfg(target_os = "android")]
            let (vertex, fragment) = {
                // Use the same entries as desktop. The stock Adreno driver on Pocket FIT
                // rejected the combined module but accepts one entry per shader module.
                let bytes: &[u8] = match entry.to_bytes() {
                    b"fs_copy_color" => include_bytes!("../shaders/android-copy-fs_copy_color.spv"),
                    b"fs_copy_depth" => include_bytes!("../shaders/android-copy-fs_copy_depth.spv"),
                    b"fs_show" => include_bytes!("../shaders/android-copy-fs_show.spv"),
                    b"fs_read" => include_bytes!("../shaders/android-copy-fs_read.spv"),
                    _ => return Err(format!("unknown copy shader entry: {entry:?}")),
                };
                let vertex = load(include_bytes!("../shaders/android-copy-vs_copy.spv"))?;
                let fragment = load(bytes).inspect_err(|_| unsafe { d.destroy_shader_module(vertex, None) })?;
                (vertex, fragment)
            };
            let stages = [
                vk::PipelineShaderStageCreateInfo::default().stage(vk::ShaderStageFlags::VERTEX).module(vertex).name(c"vs_copy"),
                vk::PipelineShaderStageCreateInfo::default().stage(vk::ShaderStageFlags::FRAGMENT).module(fragment).name(entry),
            ];
            let vertex_input = vk::PipelineVertexInputStateCreateInfo::default();
            let assembly = vk::PipelineInputAssemblyStateCreateInfo::default().topology(vk::PrimitiveTopology::TRIANGLE_LIST);
            let viewport = vk::PipelineViewportStateCreateInfo::default().viewport_count(1).scissor_count(1);
            let raster = vk::PipelineRasterizationStateCreateInfo::default().polygon_mode(vk::PolygonMode::FILL).line_width(1.0);
            let multisample = vk::PipelineMultisampleStateCreateInfo::default().rasterization_samples(vk::SampleCountFlags::TYPE_1);
            let attachments = [vk::PipelineColorBlendAttachmentState::default().color_write_mask(vk::ColorComponentFlags::RGBA)];
            let blend = vk::PipelineColorBlendStateCreateInfo::default().attachments(&attachments);
            let dynamic_states = [vk::DynamicState::VIEWPORT, vk::DynamicState::SCISSOR];
            let dynamic = vk::PipelineDynamicStateCreateInfo::default().dynamic_states(&dynamic_states);
            let color_formats = [format];
            let mut rendering = vk::PipelineRenderingCreateInfo::default().color_attachment_formats(&color_formats);
            let info = vk::GraphicsPipelineCreateInfo::default()
                .stages(&stages)
                .vertex_input_state(&vertex_input)
                .input_assembly_state(&assembly)
                .viewport_state(&viewport)
                .rasterization_state(&raster)
                .multisample_state(&multisample)
                .color_blend_state(&blend)
                .dynamic_state(&dynamic)
                .layout(layout)
                .push_next(&mut rendering);
            let built = unsafe { d.create_graphics_pipelines(vk::PipelineCache::null(), &[info], None) };
            #[cfg(target_os = "android")]
            unsafe {
                d.destroy_shader_module(vertex, None);
                d.destroy_shader_module(fragment, None);
            }
            Ok(built.map_err(|(_, e)| format!("create copy pipeline {entry:?} ({format:?}): {e}"))?[0])
        };
        // Depth copies hold the depth's bytes, and a copy on its way back to the game's memory
        // is the console's: 8 bits a channel, whatever the render target is.
        let color = pipeline(c"fs_copy_color", copy_format)?;
        let depth = pipeline(c"fs_copy_depth", COLOR_FORMAT)?;
        let show = pipeline(c"fs_show", efb_format)?;
        let read = pipeline(c"fs_read", COLOR_FORMAT)?;
        Ok(CopyPass { set_layout, layout, #[cfg(not(target_os = "android"))] shader, color, depth, show, read, sampler })
    }

    fn destroy(&self, d: &ash::Device) {
        unsafe {
            d.destroy_pipeline(self.color, None);
            d.destroy_pipeline(self.depth, None);
            d.destroy_pipeline(self.show, None);
            d.destroy_pipeline(self.read, None);
            d.destroy_sampler(self.sampler, None);
            #[cfg(not(target_os = "android"))]
            d.destroy_shader_module(self.shader, None);
            d.destroy_pipeline_layout(self.layout, None);
            d.destroy_descriptor_set_layout(self.set_layout, None);
        }
    }
}

/// Writes the pipeline cache out, if there is a place for it.
/// Writes the pipeline cache to `path`, unless it holds just what was read from there at the
/// start (`read`: see `specialize::Saved::guarded`).
fn save_pipeline_cache(device: &ash::Device, cache: vk::PipelineCache, path: Option<&std::path::Path>, read: Option<(usize, u64)>) {
    let Some(path) = path else { return };
    let reading = sb4_perf::timing();
    let data = unsafe { device.get_pipeline_cache_data(cache) };
    sb4_perf::slow("pipeline cache read from the driver", reading);
    let writing = sb4_perf::timing();
    match data {
        Ok(data) if specialize::unchanged(read, &data) => sb4_perf::slow("pipeline cache unchanged", writing),
        Ok(data) => {
            if let Err(e) = specialize::save_cache(path, SHADER, &data) {
                eprintln!("[render] could not write {}: {e}", path.display());
            }
            sb4_perf::slow("pipeline cache written", writing);
        }
        Err(_) => {}
    }
}

fn vk_err(what: &'static str) -> impl Fn(vk::Result) -> String {
    move |e| format!("{what}: {e}")
}

/// `r` scaled to the internal resolution and clipped to the framebuffer.
fn scaled_rect(r: Rect, scale: [f32; 2], extent: vk::Extent2D) -> Option<vk::Rect2D> {
    let edge = |v: i32, s: f32, max: u32| ((v as f32 * s).round() as i32).clamp(0, max as i32);
    let x0 = edge(r.x, scale[0], extent.width);
    let y0 = edge(r.y, scale[1], extent.height);
    let x1 = edge(r.x + r.width, scale[0], extent.width);
    let y1 = edge(r.y + r.height, scale[1], extent.height);
    (x1 > x0 && y1 > y0).then(|| vk::Rect2D {
        offset: vk::Offset2D { x: x0, y: y0 },
        extent: vk::Extent2D { width: (x1 - x0) as u32, height: (y1 - y0) as u32 },
    })
}

/// A pixel read back from a render target of kind `color` as the console's processor reads it:
/// `0xAARRGGBB`, or a depth in 24 bits.
fn peeked(color: Color, peek: &Peek, bytes: &[u8]) -> u32 {
    let word = |n: usize| u16::from_le_bytes([bytes[2 * n], bytes[2 * n + 1]]);
    if peek.depth {
        let depth = f32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]);
        return (f64::from(depth).clamp(0.0, 1.0) * f64::from(sb4_gx::peek::FAR)).round() as u32;
    }
    let [r, g, b, a] = match color {
        Color::Eight => [bytes[0], bytes[1], bytes[2], bytes[3]],
        Color::Ten => [0, 1, 2, 3].map(|n| (word(n) / 257) as u8),
        // The colour channels hold the signal divided down; alpha is as it is.
        Color::Hdr => [0, 1, 2, 3].map(|n| (f32::from(word(n)) / 257.0 * if n < 3 { hdr::HEADROOM } else { 1.0 }).min(255.0) as u8),
    };
    u32::from_be_bytes([if peek.alpha { a } else { 255 }, r, g, b])
}

/// The largest rectangle of the given aspect ratio centred in a `width`×`height` surface: where
/// the picture goes. Left, top, right, bottom.
pub(crate) fn letterbox(width: u32, height: u32, aspect: f64) -> (i32, i32, i32, i32) {
    let (w, h) = (f64::from(width), f64::from(height));
    let (bw, bh) = if w / h.max(1.0) > aspect { (h * aspect, h) } else { (w, w / aspect) };
    let x = ((w - bw) / 2.0).round() as i32;
    let y = ((h - bh) / 2.0).round() as i32;
    (x, y, x + bw.round() as i32, y + bh.round() as i32)
}

/// Render-target pixels per framebuffer pixel, across and down, for a picture `width`×`height`
/// on screen, at `scale` times that size, within the device's largest image. With `whole`, the
/// picture is a whole number of pixels each way, rounded up: an upscaler takes no less than the
/// shown size over its ratio, and XeSS refuses a picture a pixel short of it.
fn efb_scale(width: u32, height: u32, scale: f32, whole: bool, max_image: u32) -> [f32; 2] {
    // (A size named in lines may be a smaller or larger multiple of a window than the slider
    // offers: the render target's own least size below and the device's largest above hold.)
    let scale = if scale.is_finite() { scale.clamp(MIN_SCALE / 4.0, MAX_SCALE * 2.0) } else { 1.0 };
    let pixels = |shown: u32| {
        let drawn = shown.max(1) as f32 * scale;
        // (Not for what is whole but for the arithmetic's last digits.)
        if whole { (drawn - 1e-2).ceil().max(1.0) } else { drawn }
    };
    let across = (pixels(width) / EFB_WIDTH as f32).min(max_image as f32 / EFB_WIDTH as f32);
    let down = (pixels(height) / PICTURE_LINES as f32).min(max_image as f32 / EFB_HEIGHT as f32);
    [across.max(MIN_SCALE), down.max(MIN_SCALE)]
}

/// The internal resolution as a multiple of the picture's size on screen, where the picture is
/// `height` pixels high there: the settings' multiple, or what gives the lines they name; with
/// an upscaler on, as many times smaller as its `ratio` (from its quality setting).
fn internal_scale(settings: &Settings, height: u32, ratio: Option<f32>) -> f32 {
    match (ratio, settings.lines) {
        (Some(ratio), _) => 1.0 / ratio.max(1.0),
        (None, Some(lines)) => lines as f32 / height.max(1) as f32,
        (None, None) => settings.scale,
    }
}

/// Whether the swapchain is made with Reflex Low Latency, and if so whether with its boost.
fn reflex_of(settings: &Settings) -> Option<bool> {
    match settings.reflex {
        sb4_settings::Reflex::Off => None,
        sb4_settings::Reflex::On => Some(false),
        sb4_settings::Reflex::Boost => Some(true),
    }
}

/// The present, by its number, that the next frame waits to see on screen before it begins, once
/// `presented` have been handed over (`None`: none yet, or it waits for none). With vsync, the
/// one before the last, so one frame waits queued behind the one on screen; at half rate, the
/// last itself. The Mac's low latency (`just_in_time`) waits for the last itself with vsync on,
/// so the frame begins as the screen takes the one before and none waits in a queue. With vsync
/// off there is no refresh to begin just before: it keeps a frame ahead of the screen and no
/// more, as vsync does, so the game's lead stays short without the card idling for it.
fn present_to_wait_for(presented: u64, refreshes: Option<u32>, half: bool, just_in_time: bool) -> Option<u64> {
    if presented < 2 {
        return None;
    }
    match (refreshes, just_in_time) {
        (None, false) => None,
        (None, true) => Some(presented - 1),
        (Some(_), true) => Some(presented),
        (Some(_), false) => Some(if half { presented } else { presented - 1 }),
    }
}

/// The present the next frame waits for after a present (see [`present_to_wait_for`]), or `None`
/// if it waits for none. `handed_over` is whether the swapchain took the present just made: one
/// it did not take would never come up, so it is not waited on. With vsync at every second
/// refresh and no low latency, nothing is waited on after a present it did not take, as ever.
fn present_to_wait_on(presented: u64, refreshes: Option<u32>, half: bool, just_in_time: bool, handed_over: bool) -> Option<u64> {
    let id = present_to_wait_for(presented, refreshes, half, just_in_time)?;
    let skipped = !handed_over && (id == presented || (refreshes == Some(2) && !just_in_time));
    (!skipped).then_some(id)
}

/// The render target's size at `scale` (from [`efb_scale`]).
fn efb_extent(scale: [f32; 2]) -> vk::Extent2D {
    vk::Extent2D { width: (EFB_WIDTH as f32 * scale[0]).ceil() as u32, height: (EFB_HEIGHT as f32 * scale[1]).ceil() as u32 }
}

/// The texture units a draw reads as data, not as pictures: every unit when its depth comes
/// from a texture, else the units its indirect stages take their offsets from (`consts` holds
/// the frame's register blocks, `blocks` the ones the draw is drawn with; none if they cannot
/// be read).
/// A transform register of a draw's with blocks `blocks`: from the frame's own words `consts`,
/// or (a picture between game frames) the blended block's, which the blend works out again (its
/// words are in the GPU's memory).
fn xf_word(blocks: &Blocks, consts: &[u32], blended: Option<&dyn Blend>, at: u32) -> Option<u32> {
    word_at(consts, blended, blocks.xf_regs + at)
}

/// Word `at` of the frame's constants, those first and then the blended ones.
fn word_at(consts: &[u32], blended: Option<&dyn Blend>, at: u32) -> Option<u32> {
    let i = at as usize;
    match i.checked_sub(consts.len()) {
        None => consts.get(i).copied(),
        Some(i) => blended.and_then(|b| b.word(i)),
    }
}

/// Whether a draw's first position matrix (its blocks') puts the model where the eye is: a sky
/// that goes with the camera.
fn centred_on_eye(blocks: &Blocks, consts: &[u32], blended: Option<&dyn Blend>) -> bool {
    let m = |r: u32, c: u32| word_at(consts, blended, blocks.matrices + r * 4 + c).map(f32::from_bits);
    let (Some(x), Some(y), Some(z)) = (m(0, 3), m(1, 3), m(2, 3)) else { return false };
    let across = (0..3).filter_map(|r| m(r, 0)).map(|v| v * v).sum::<f32>();
    x.abs() + y.abs() + z.abs() < 0.01 && across > 1e-6
}

/// Whether a draw's position matrices turn the model inside out, as a mirror does: the game's
/// stand-in reflections, a model drawn again upside down under the ice or water it stands on (on
/// Cosmic Cove's frozen pool, Mario's parts added faintly over it), which the light traced
/// reflects for real. All ten a vertex may pick, and the one it takes unless it says (its
/// blocks'): a model of its own drawn with a negative scale has its one matrix so, and what the
/// draws before left in the others (and a skinned one, the same of its bones) are not.
fn mirrored(blocks: &Blocks, consts: &[u32], blended: Option<&dyn Blend>) -> bool {
    let det = |row: u32| {
        let m = |r: u32, c: u32| word_at(consts, blended, blocks.matrices + (row + r) * 4 + c).map(f32::from_bits).unwrap_or(0.0);
        m(0, 0) * (m(1, 1) * m(2, 2) - m(1, 2) * m(2, 1)) - m(0, 1) * (m(1, 0) * m(2, 2) - m(1, 2) * m(2, 0)) + m(0, 2) * (m(1, 0) * m(2, 1) - m(1, 1) * m(2, 0))
    };
    let first = xf_word(blocks, consts, blended, 0x18).unwrap_or(0) & 63;
    det(first) < 0.0 && (0..10).all(|k| det(k * 3) < 0.0)
}

/// Development aid: a number from the environment variable `name`, or `default`.
fn env_f32(name: &str, default: f32) -> f32 {
    std::env::var(name).ok().and_then(|v| v.parse().ok()).unwrap_or(default)
}

fn data_units(draw: &Draw, blocks: &Blocks, consts: &[u32]) -> u8 {
    if draw.state.depth_from_texture {
        return 0xFF;
    }
    let at = blocks.bp as usize;
    let Some(bp) = consts.get(at..at + 256) else { return 0 };
    let indirect_stages = ((bp[0] >> 16) & 7).min(4);
    (0..indirect_stages).fold(0, |units, i| units | 1 << (bp[0x27] >> (6 * i) & 7))
}

/// How often the window is tried again while it cannot be drawn to, and for how long before the
/// game gives up.
const DISPLAY_RETRY: Duration = Duration::from_millis(250);
const DISPLAY_GONE: Duration = Duration::from_secs(30);

/// Whether what showing a picture failed with only means that the swapchain is to be made again,
/// and then whether the window's surface is too (`Some(true)`); `None` for a real failure.
fn display_changed(e: vk::Result) -> Option<bool> {
    match e {
        vk::Result::ERROR_OUT_OF_DATE_KHR | vk::Result::ERROR_FULL_SCREEN_EXCLUSIVE_MODE_LOST_EXT => Some(false),
        vk::Result::ERROR_SURFACE_LOST_KHR => Some(true),
        _ => None,
    }
}

/// The render target's colour and depth images, `extent` in size, with `samples` samples a
/// pixel, and if that is more than one, single-sample images to resolve them into. Ready them
/// with [`Renderer::record_ready_efb`] before drawing.
fn create_efb(gpu: &Gpu, alloc: &mut Allocator, format: vk::Format, extent: vk::Extent2D, samples: vk::SampleCountFlags) -> Result<Efb> {
    use vk::ImageUsageFlags as U;
    let single = vk::SampleCountFlags::TYPE_1;
    let read = if samples == single { U::TRANSFER_SRC | U::SAMPLED } else { U::empty() };
    let (color, depth) = (vk::ImageAspectFlags::COLOR, vk::ImageAspectFlags::DEPTH);
    let mut wanted = vec![
        (format, samples, U::COLOR_ATTACHMENT | U::TRANSFER_DST | read, color),
        (DEPTH_FORMAT, samples, U::DEPTH_STENCIL_ATTACHMENT | U::TRANSFER_DST | read, depth),
    ];
    if samples != single {
        wanted.push((format, single, U::COLOR_ATTACHMENT | U::TRANSFER_SRC | U::SAMPLED, color));
        wanted.push((DEPTH_FORMAT, single, U::DEPTH_STENCIL_ATTACHMENT | U::TRANSFER_SRC | U::SAMPLED, depth));
    }
    let mut made: Vec<Image> = Vec::new();
    for (format, samples, usage, aspect) in wanted {
        match gpu.create_multisampled_image(alloc, format, extent, 1, samples, usage, aspect) {
            Ok(image) => made.push(image),
            // Callers may carry on with a smaller one: what there was room for is given back.
            Err(e) => {
                made.iter().for_each(|image| gpu.destroy_image(alloc, image));
                return Err(e);
            }
        }
    }
    let mut made = made.into_iter();
    let mut next = || made.next().expect("every image was made");
    let (color, depth) = (next(), next());
    Ok((color, depth, if samples == single { None } else { Some([next(), next()]) }))
}

/// The render target's colour and depth, and what they are resolved into with more than one
/// sample a pixel.
type Efb = (Image, Image, Option<[Image; 2]>);

/// The shares of the internal resolution asked for that are tried in turn.
const SHARES: [f32; 6] = [1.0, 0.8, 0.6, 0.45, 0.3, 0.2];

/// The render target for a picture `width`×`height` on screen at `scale` times that size, with
/// its scale (see [`efb_scale`]); where the card has no room for it, the largest of some smaller
/// ones that fits, for the game to go on with.
fn create_efb_that_fits(gpu: &Gpu, alloc: &mut Allocator, format: vk::Format, (width, height): (u32, u32), (scale, whole): (f32, bool), samples: vk::SampleCountFlags) -> Result<([f32; 2], Efb)> {
    let mut why = "no room for the picture on the graphics card".to_string();
    for share in SHARES {
        let scale = efb_scale(width, height, scale * share, whole, gpu.limits.max_image_dimension2_d);
        let extent = efb_extent(scale);
        match create_efb(gpu, alloc, format, extent, samples) {
            Ok(efb) => return Ok((scale, efb)),
            Err(e) => {
                eprintln!("[render] the card has no room for an internal resolution of {}x{} with {} samples ({e}); trying a lower one", extent.width, extent.height, samples.as_raw());
                why = e.to_string();
            }
        }
    }
    Err(why.into())
}

/// The most samples a pixel, up to `wanted`, that the GPU can draw colour and depth with.
fn sample_count(wanted: u8, limits: &vk::PhysicalDeviceLimits) -> vk::SampleCountFlags {
    let offered = limits.framebuffer_color_sample_counts & limits.framebuffer_depth_sample_counts;
    [(8, vk::SampleCountFlags::TYPE_8), (4, vk::SampleCountFlags::TYPE_4), (2, vk::SampleCountFlags::TYPE_2)]
        .into_iter()
        .find(|&(n, flag)| n <= wanted && offered.contains(flag))
        .map_or(vk::SampleCountFlags::TYPE_1, |(_, flag)| flag)
}

/// The kinds of draw the game makes: the parts of a [`PipelineKey`] but the material, as [`blend_kind`]
/// leaves them. Seen in the story and 41 galaxies, the commonest first; a kind that is not here
/// works too, but holds the picture up for a moment (a third of a second) the first time.
#[rustfmt::skip]
const KINDS: &[(u32, bool, Topology, bool, bool)] = &[
    (0x000, false, Topology::Triangles, true, false),
    (0x008, false, Topology::Triangles, false, false),
    (0x008, false, Topology::Triangles, false, true),
    (0x008, false, Topology::Triangles, true, false),
    (0x010, false, Topology::Triangles, false, false),
    (0x018, false, Topology::Triangles, false, false),
    (0x018, false, Topology::Triangles, false, true),
    (0x018, false, Topology::Triangles, true, false),
    (0x129, false, Topology::Triangles, false, false),
    (0x131, false, Topology::Triangles, false, false),
    (0x429, false, Topology::Triangles, false, false),
    (0x439, false, Topology::Triangles, false, false),
    (0x4a9, false, Topology::Triangles, false, false),
    (0x4b9, false, Topology::Triangles, false, false),
    (CONSTANT_ALPHA | 0x4b9, false, Topology::Triangles, false, false),
    (CONSTANT_ALPHA | 0x139, false, Topology::Triangles, false, false),
    (CONSTANT_ALPHA | 0x439, false, Topology::Triangles, false, false),
    (CONSTANT_ALPHA | 0x6f9, true, Topology::Triangles, false, false),
    (0x611, true, Topology::Triangles, false, false),
    (0x6f1, true, Topology::Triangles, false, false),
    (0x6f9, true, Topology::Triangles, false, false),
    (0x731, true, Topology::Triangles, false, false),
    (0x7d9, true, Topology::Triangles, false, false),
    (0x809, false, Topology::Triangles, false, false),
    (0x811, false, Topology::Triangles, false, false),
    (0x139, false, Topology::Triangles, false, false),
    (0x429, false, Topology::Lines, false, false),
    (0x449, false, Topology::Triangles, false, false),
    (0x111, false, Topology::Triangles, false, false),
    (0x179, false, Topology::Triangles, false, false),
    (0x411, false, Topology::Triangles, false, false),
    (0x639, true, Topology::Triangles, false, false),
    (0x000, false, Topology::Triangles, false, false),
    (0x209, false, Topology::Triangles, false, false),
    (0x229, false, Topology::Triangles, false, false),
    (0x819, false, Topology::Triangles, false, false),
];

/// A blend-mode register with its logic operation taken out, for a GPU that has none: the draw
/// writes its colour as it is, as a copy does.
fn without_logic_op(b: u32) -> u32 {
    static TOLD: std::sync::Once = std::sync::Once::new();
    if b & 1 == 0 && b >> 1 & 1 != 0 && b >> 12 & 0xF != 3 {
        TOLD.call_once(|| eprintln!("[render] this GPU has no logic operations: draws that use one are drawn as plain copies"));
    }
    b & !(1 << 1 | 0xF << 12)
}

/// What of a blend-mode register and the framebuffer having alpha makes a difference to a pipeline
/// (see `Builder::build`): draws that differ in nothing else share theirs.
fn blend_kind(b: u32, has_alpha: bool) -> (u32, bool) {
    const BLEND: u32 = 1 << 0;
    const LOGIC: u32 = 1 << 1;
    const WRITES: u32 = 3 << 3;
    const WRITES_ALPHA: u32 = 1 << 4;
    const SUBTRACT: u32 = 1 << 11;
    const FACTORS: u32 = 0x3F << 5;
    const LOGIC_OP: u32 = 0xF << 12;
    // The logic operation that writes the source as it is.
    const COPY: u32 = 3 << 12;
    let writes = b & WRITES;
    // A constant alpha is told from a blended one where alpha is written at all.
    let constant = if b & WRITES_ALPHA != 0 { b & CONSTANT_ALPHA } else { 0 };
    if b & (BLEND | SUBTRACT) == BLEND | SUBTRACT {
        (BLEND | SUBTRACT | writes | constant, false)
    } else if b & BLEND != 0 {
        // Factors 6 and 7 are the framebuffer's alpha and its complement.
        let reads_alpha = [b >> 5 & 7, b >> 8 & 7].iter().any(|&f| f >= 6);
        (BLEND | b & FACTORS | writes | constant, has_alpha && reads_alpha)
    } else if b & LOGIC != 0 && b & LOGIC_OP != COPY {
        (LOGIC | b & LOGIC_OP | writes, false)
    } else {
        (writes, false)
    }
}

/// Whether a draw is laid over what is there by its alpha: blended with source alpha and its
/// complement.
fn draws_over(blend: u32) -> bool {
    blend & 1 != 0 && blend >> 11 & 1 == 0 && blend >> 8 & 7 == 4 && blend >> 5 & 7 == 5
}

/// The camera of the projection in the transform registers at word `at`: the frame's own, or
/// among the blended ones that follow them.
fn camera_of(consts: &[u32], blended: Option<&dyn Blend>, at: u32) -> Option<Camera> {
    let word = |register: usize| {
        let i = at as usize + register;
        let bits = match i.checked_sub(consts.len()) {
            None => consts.get(i).copied(),
            Some(i) => blended.and_then(|b| b.word(i)),
        };
        bits.map(f32::from_bits)
    };
    Camera::from_projection(word(0x22)?, word(0x24)?, word(0x25)?)
}

/// What a draw writes of motion (see `motion_out` in the shader): 1, a solid surface of the scene,
/// its own movement; 2, a solid flat picture, none; 3, the interface, drawn flat over the scene
/// with alpha, none and little trust in the pictures before, as much as it covers; 0, the rest,
/// nothing. A flat draw `of_picture` (the game's bloom, a heat haze) moves with what it shows, and
/// so does what is drawn through, added on or multiplied in.
fn motion_mode(blend: u32, perspective: bool, of_picture: bool) -> u32 {
    let blend_on = blend & 1 != 0;
    let logic_on = !blend_on && blend >> 1 & 1 != 0 && blend >> 12 & 0xF != 3;
    let writes_color = blend >> 3 & 1 != 0;
    match () {
        _ if !writes_color || logic_on => 0,
        _ if perspective && !blend_on => 1,
        _ if !perspective && !blend_on && !of_picture => 2,
        _ if !perspective && draws_over(blend) && !of_picture => 3,
        _ => 0,
    }
}

fn blend_factor(f: u32, is_src: bool, has_alpha: bool) -> vk::BlendFactor {
    match f {
        0 => vk::BlendFactor::ZERO,
        1 => vk::BlendFactor::ONE,
        2 if is_src => vk::BlendFactor::DST_COLOR,
        2 => vk::BlendFactor::SRC_COLOR,
        3 if is_src => vk::BlendFactor::ONE_MINUS_DST_COLOR,
        3 => vk::BlendFactor::ONE_MINUS_SRC_COLOR,
        4 => vk::BlendFactor::SRC1_ALPHA,
        5 => vk::BlendFactor::ONE_MINUS_SRC1_ALPHA,
        6 if has_alpha => vk::BlendFactor::DST_ALPHA,
        6 => vk::BlendFactor::ONE,
        _ if has_alpha => vk::BlendFactor::ONE_MINUS_DST_ALPHA,
        _ => vk::BlendFactor::ZERO,
    }
}

/// How a draw's colour is blended by its own alpha: 1 where it is added to what is there, 2 where
/// it is mixed with it, 0 for every other way (see `rounded_down` in `uber.wgsl`).
fn blended_by_alpha(state: &RenderState, six_bits: bool) -> u32 {
    let b = state.blend;
    let (on, subtract) = (b & 1 != 0, b >> 11 & 1 != 0);
    match (b >> 8 & 7, b >> 5 & 7) {
        _ if !on || subtract || six_bits => 0,
        (4, 1) => 1,
        (4, 5) => 2,
        _ => 0,
    }
}

/// Development aid, `SB4_DUMP_ONLY=<from>-<to>,...`: of the frames a run dumps, only these.
fn dump_only(number: u64) -> bool {
    static RANGES: std::sync::OnceLock<Option<Vec<(u64, u64)>>> = std::sync::OnceLock::new();
    let ranges = RANGES.get_or_init(|| {
        let text = std::env::var("SB4_DUMP_ONLY").ok()?;
        let range = |r: &str| r.split_once('-').and_then(|(a, b)| Some((a.trim().parse().ok()?, b.trim().parse().ok()?)));
        Some(text.split(',').filter_map(range).collect())
    });
    ranges.as_ref().is_none_or(|ranges| ranges.iter().any(|&(from, to)| (from..=to).contains(&number)))
}

impl Renderer {
    pub fn new(
        window: crate::gpu::NativeWindow,
        size: (u32, u32),
        validation: bool,
        settings: Settings,
        overlay: Overlay,
        host: Option<&dyn crate::gpu::VulkanHost>,
    ) -> Result<Renderer> {
        // Frame generation, where it goes with the upscaler (not in VR).
        use sb4_settings::FrameGeneration as Generation;
        let generation = match host {
            None if settings.frame_generation.works_with(settings.upscaler) => settings.frame_generation,
            _ => Generation::Off,
        };
        // DLSS's is Streamline's, started with the upscaler where its programs were fetched.
        let dlss_generation = generation == Generation::Dlss
            && match settings.kits.as_deref() {
                Some(kits) if sb4_hd::frame_generation_fetched(kits, "dlss") => true,
                _ => {
                    eprintln!("[render] DLSS frame generation's programs were not fetched (`sb4 build --dlss` fetches them): shown without frame generation");
                    false
                }
            };
        // An upscaler kit is loaded first: XeSS needs more of the instance and device.
        let backend = if host.is_some() { None } else { upscale::Backend::find(settings.upscaler, settings.kits.as_deref(), dlss_generation) };
        // FSR's presents from queues of its own, asked for with the device.
        let mut framegen = match backend.as_ref() {
            Some(b) if generation == Generation::Fsr && !matches!(b, upscale::Backend::Stretch) => {
                crate::framegen::wanted(generation, settings.kits.as_deref(), validation)
            }
            _ => None,
        };
        sb4_perf::milestone("upscaler kit loaded");
        let gpu = Gpu::new(window, validation, host, &settings.gpu, backend.as_ref().and_then(upscale::Backend::needs), framegen.is_some())?;
        sb4_perf::milestone("Vulkan device made");
        let backend = backend.filter(|b| b.needs().is_none() || gpu.kit_ready);
        // FSR's upscaler takes over a second to make, as long as the rest of the renderer and the
        // game's own start together: it is made meanwhile, for the sizes the first picture has.
        let warming = backend.as_ref().filter(|_| gpu.independent_blend).and_then(|backend| {
            let picture = letterbox(size.0, size.1, settings.aspect);
            let picture = ((picture.2 - picture.0) as u32, (picture.3 - picture.1) as u32);
            let internal = internal_scale(&settings, picture.1, Some(settings.upscale_quality.ratio().max(1.0)));
            let scale = efb_scale(picture.0, picture.1, internal, true, gpu.limits.max_image_dimension2_d);
            let drawn = vk::Extent2D { width: (EFB_WIDTH as f32 * scale[0]).round() as u32, height: (PICTURE_LINES as f32 * scale[1]).round() as u32 };
            let shown = vk::Extent2D { width: picture.0, height: picture.1 };
            backend.warm_up(&gpu, vk::Extent2D { width: drawn.width.min(shown.width), height: drawn.height.min(shown.height) }, shown, validation)
        });
        if framegen.is_some() && (gpu.fg_queues.is_none() || backend.is_none() || !gpu.independent_blend) {
            framegen = None;
        }
        // Streamline's Reflex, where DLSS's frame generation was readied with the device (the
        // game's own is not used then), and the frame generation.
        let streamline = match &backend {
            Some(upscale::Backend::Dlss(dlss)) if dlss.generating() => Some(dlss.clone()),
            _ => None,
        };
        if let Some(dlss) = &streamline {
            dlss.set_reflex(settings.reflex == sb4_settings::Reflex::Boost);
            if gpu.independent_blend {
                framegen = Some(crate::framegen::FrameGen::dlss(dlss.clone()));
            } else {
                // Its swapchain would be Streamline's to no end.
                eprintln!("[render] DLSS frame generation needs independent blending, which the graphics card lacks: shown without it");
                dlss.unload_generation();
            }
        }
        let d = gpu.device.clone();
        let mut alloc = Allocator::new();
        let color = Self::color_for(&gpu, &settings, host.is_some());
        // A Mac's screen says how far above white it reaches now only to a program that shows it
        // an EDR picture (see `sb4_look::hdr::set_showing_edr`).
        sb4_look::hdr::set_showing_edr(color == Color::Hdr);
        let signal_wanted = match color {
            Color::Eight => Wanted::Sdr8,
            Color::Ten => Wanted::Sdr10,
            Color::Hdr => Wanted::Hdr,
        };
        let made = gpu.create_swapchain(
            size.0,
            size.1,
            settings.vsync.on(),
            settings.covers_monitor,
            signal_wanted,
            settings.scrgb,
            reflex_of(&settings),
            None,
            framegen.as_ref().and_then(crate::framegen::FrameGen::ffx),
        );
        // Frame generation's swapchain could not be made: Vulkan's own, without frame generation.
        let swapchain = match made {
            Err(e) if framegen.is_some() => {
                eprintln!("[render] {e}: shown without frame generation");
                if let Some(dlss) = &streamline {
                    dlss.unload_generation();
                }
                framegen = None;
                gpu.create_swapchain(size.0, size.1, settings.vsync.on(), settings.covers_monitor, signal_wanted, settings.scrgb, reflex_of(&settings), None, None)?
            }
            made => made?,
        };
        if let Some(swapchain) = &swapchain {
            gpu.set_hdr_metadata(swapchain, &settings.tone);
        }
        sb4_perf::milestone("swapchain made");

        let pool_info = vk::CommandPoolCreateInfo::default()
            .queue_family_index(gpu.queue_family)
            .flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER);
        let pool = unsafe { d.create_command_pool(&pool_info, None) }.map_err(vk_err("create command pool"))?;
        let cmds = unsafe {
            d.allocate_command_buffers(
                &vk::CommandBufferAllocateInfo::default()
                    .command_pool(pool)
                    .level(vk::CommandBufferLevel::PRIMARY)
                    .command_buffer_count(2 * FRAMES_IN_FLIGHT as u32 + 1),
            )
        }
        .map_err(vk_err("allocate command buffers"))?;
        let ui_cmds = unsafe {
            d.allocate_command_buffers(
                &vk::CommandBufferAllocateInfo::default().command_pool(pool).level(vk::CommandBufferLevel::SECONDARY).command_buffer_count(FRAMES_IN_FLIGHT as u32),
            )
        }
        .map_err(vk_err("allocate command buffers"))?;
        let mut frames = Vec::new();
        for ((&cmd, &scene), &ui_scene) in cmds[..FRAMES_IN_FLIGHT].iter().zip(&cmds[FRAMES_IN_FLIGHT + 1..]).zip(&ui_cmds) {
            let fence = unsafe { d.create_fence(&vk::FenceCreateInfo::default().flags(vk::FenceCreateFlags::SIGNALED), None) }
                .map_err(vk_err("create fence"))?;
            let acquired = unsafe { d.create_semaphore(&vk::SemaphoreCreateInfo::default(), None) }.map_err(vk_err("create semaphore"))?;
            frames.push(PerFrame {
                cmd,
                scene,
                ui_scene,
                kept: None,
                fence,
                acquired,
                vertices: HostBuffer::null(),
                indices: HostBuffer::null(),
                consts: HostBuffer::null(),
                staging: HostBuffer::null(),
                staged: Instant::now(),
                garbage: Vec::new(),
                geometry_garbage: Vec::new(),
                holds: 0,
                queries: if gpu.timestamp_bits > 0 {
                    let info = vk::QueryPoolCreateInfo::default().query_type(vk::QueryType::TIMESTAMP).query_count(QUERIES);
                    unsafe { d.create_query_pool(&info, None) }.map_err(vk_err("create query pool"))?
                } else {
                    vk::QueryPool::null()
                },
                timed_at: None,
                upscale_timed: false,
                timed: false,
                between: false,
                submitted: false,
                peeked: HostBuffer::null(),
                peeks: None,
            });
        }

        // An upscaler is the anti-aliasing while it is on, and sets the internal resolution.
        let (upscale, unused_kit) = match backend {
            Some(backend) if gpu.independent_blend => {
                let mut upscale = Upscale::new(backend, settings.upscale_quality.ratio(), validation);
                upscale.warming = warming;
                (Some(upscale), None)
            }
            Some(backend) => {
                eprintln!("[render] {} cannot blend motion vectors beside the picture (no independentBlend): drawn without an upscaler", gpu.device_name);
                (None, Some(backend))
            }
            None => (None, None),
        };
        let ratio = upscale.as_ref().map(|u| u.ratio);
        let (x0, y0, x1, y1) = letterbox(size.0, size.1, settings.aspect);
        let samples = if upscale.is_some() { vk::SampleCountFlags::TYPE_1 } else { sample_count(settings.msaa, &gpu.limits) };
        let picture = ((x1 - x0) as u32, (y1 - y0) as u32);
        let internal = internal_scale(&settings, picture.1, ratio);
        let whole = upscale.is_some();
        let efb_asked = efb_extent(efb_scale(picture.0, picture.1, internal, whole, gpu.limits.max_image_dimension2_d));
        let (efb_scale, (efb_color, efb_depth, efb_resolved)) = create_efb_that_fits(&gpu, &mut alloc, color.format(), picture, (internal, whole), samples)?;
        let white = gpu.create_image(
            &mut alloc,
            COLOR_FORMAT,
            vk::Extent2D { width: 1, height: 1 },
            1,
            vk::ImageUsageFlags::SAMPLED | vk::ImageUsageFlags::TRANSFER_DST,
            vk::ImageAspectFlags::COLOR,
        )?;

        let no_cover = gpu.create_arena(1, 4, vk::BufferUsageFlags::STORAGE_BUFFER)?;

        // Descriptors: register words, eight textures, eight samplers, pushed per draw; and the
        // interface's coverage (HDR).
        let mut bindings = vec![
            vk::DescriptorSetLayoutBinding::default()
                .binding(0)
                .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                .descriptor_count(1)
                .stage_flags(vk::ShaderStageFlags::VERTEX | vk::ShaderStageFlags::FRAGMENT),
        ];
        for i in 0..8 {
            bindings.push(
                vk::DescriptorSetLayoutBinding::default()
                    .binding(1 + i)
                    .descriptor_type(vk::DescriptorType::SAMPLED_IMAGE)
                    .descriptor_count(1)
                    .stage_flags(vk::ShaderStageFlags::FRAGMENT),
            );
            bindings.push(
                vk::DescriptorSetLayoutBinding::default()
                    .binding(9 + i)
                    .descriptor_type(vk::DescriptorType::SAMPLER)
                    .descriptor_count(1)
                    .stage_flags(vk::ShaderStageFlags::FRAGMENT),
            );
        }
        bindings.push(
            vk::DescriptorSetLayoutBinding::default()
                .binding(17)
                .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                .descriptor_count(1)
                .stage_flags(vk::ShaderStageFlags::FRAGMENT),
        );
        // Path tracing: the light traced, diffuse and specular, and that of what is seen through,
        // for the surfaces lit by it.
        for n in [18, 19, 20] {
            bindings.push(
                vk::DescriptorSetLayoutBinding::default()
                    .binding(n)
                    .descriptor_type(vk::DescriptorType::SAMPLED_IMAGE)
                    .descriptor_count(1)
                    .stage_flags(vk::ShaderStageFlags::FRAGMENT),
            );
        }
        let set_layout = unsafe {
            d.create_descriptor_set_layout(
                &vk::DescriptorSetLayoutCreateInfo::default()
                    .flags(vk::DescriptorSetLayoutCreateFlags::PUSH_DESCRIPTOR_KHR)
                    .bindings(&bindings),
                None,
            )
        }
        .map_err(vk_err("create descriptor set layout"))?;
        let ranges = [vk::PushConstantRange::default()
            .stage_flags(vk::ShaderStageFlags::VERTEX | vk::ShaderStageFlags::FRAGMENT)
            .size(std::mem::size_of::<sb4_gx::frame::Blocks>() as u32)];
        let set_layouts = [set_layout];
        let layout = unsafe {
            d.create_pipeline_layout(&vk::PipelineLayoutCreateInfo::default().set_layouts(&set_layouts).push_constant_ranges(&ranges), None)
        }
        .map_err(vk_err("create pipeline layout"))?;
        let code = ash::util::read_spv(&mut std::io::Cursor::new(SHADER)).map_err(|e| format!("read shader: {e}"))?;
        let shader = unsafe { d.create_shader_module(&vk::ShaderModuleCreateInfo::default().code(&code), None) }
            .map_err(vk_err("create shader module"))?;
        let cache_path = settings.cache_dir.as_ref().map(|dir| dir.join("pipelines.bin"));
        let saved = cache_path.as_ref().map(|path| specialize::load_cache(path, &gpu.cache_id, SHADER)).unwrap_or_default();
        let cache_read = saved.guarded;
        // The driver may turn down data its checks pass (another driver version): then none.
        let new_cache = || {
            unsafe { d.create_pipeline_cache(&vk::PipelineCacheCreateInfo::default().initial_data(saved.data()), None) }
                .or_else(|_| unsafe { d.create_pipeline_cache(&vk::PipelineCacheCreateInfo::default(), None) })
                .map_err(vk_err("create pipeline cache"))
        };
        let cache = new_cache()?;
        sb4_perf::milestone("pipelines.bin read");
        let spec = match std::env::var("SB4_PIPELINES").as_deref() {
            Ok("wait") => SpecMode::Wait,
            Ok("generic") => SpecMode::Generic,
            _ => SpecMode::Background,
        };
        let builder = Arc::new(Builder { device: d.clone(), layout, shader, samples, color_format: color.format(), hdr: color == Color::Hdr, logic_op: gpu.logic_op, static_depth_test: gpu.static_depth_test });
        let compilers = match spec {
            SpecMode::Generic => 0,
            SpecMode::Background | SpecMode::Wait => Pool::threads(),
        };
        // One for the compiling threads together (see `specialize`).
        let compiler_caches = if compilers > 0 { vec![new_cache()?] } else { Vec::new() };
        let compiler = compiler_caches.first().map(|&cache| {
            let build = builder.clone();
            Pool::new(compilers, cache, move |job: &Job, cache| build.build(&job.key, job.words.as_deref(), cache))
        });
        let copy = CopyPass::new(&d, color.format(), color.copy_format())?;
        let present = PresentPass::new(&d)?;
        let reflex_start = match &gpu.low_latency {
            Some(_) => {
                let mut kind = vk::SemaphoreTypeCreateInfo::default().semaphore_type(vk::SemaphoreType::TIMELINE).initial_value(0);
                unsafe { d.create_semaphore(&vk::SemaphoreCreateInfo::default().push_next(&mut kind), None) }.map_err(vk_err("create Reflex semaphore"))?
            }
            None => vk::Semaphore::null(),
        };
        // (Where it does, the swapchain says so as Reflex comes on.)
        if settings.reflex != sb4_settings::Reflex::Off && gpu.low_latency.is_none() && streamline.is_none() && !gpu.paces_just_in_time() {
            if cfg!(target_os = "macos") {
                eprintln!("[render] low latency is on in the settings, but this Vulkan driver has no present wait");
            } else {
                eprintln!("[render] Reflex is on in the settings, but this graphics card or its driver does not have it");
            }
        }

        // One-time setup: framebuffer cleared to black and far depth, the 1×1 white texture.
        let setup_cmd = cmds[FRAMES_IN_FLIGHT];
        Self::one_off(&gpu, setup_cmd, |cmd| unsafe {
            let none = (vk::ImageLayout::UNDEFINED, vk::PipelineStageFlags2::NONE, vk::AccessFlags2::NONE);
            let dst = (vk::ImageLayout::TRANSFER_DST_OPTIMAL, vk::PipelineStageFlags2::CLEAR, vk::AccessFlags2::TRANSFER_WRITE);
            let color_range = [vk::ImageSubresourceRange::default().aspect_mask(vk::ImageAspectFlags::COLOR).level_count(1).layer_count(1)];
            barrier(&d, cmd, white.image, vk::ImageAspectFlags::COLOR, none, dst);
            d.cmd_clear_color_image(cmd, white.image, dst.0, &vk::ClearColorValue { float32: [1.0; 4] }, &color_range);
            barrier(&d, cmd, white.image, vk::ImageAspectFlags::COLOR, dst, Self::shader_read());
            Self::record_ready_efb(&d, cmd, &efb_color, &efb_depth);
        })?;

        sb4_perf::milestone("renderer set up");
        eprintln!(
            "[render] Vulkan on {}, picture {:.3}:1, internal resolution {}x{}, {}x MSAA, presenting {:?}",
            gpu.device_name,
            settings.aspect,
            (EFB_WIDTH as f32 * efb_scale[0]).round(),
            (PICTURE_LINES as f32 * efb_scale[1]).round(),
            samples.as_raw(),
            swapchain.as_ref().map(|sc| sc.mode),
        );
        if let (Some(sc), true) = (&swapchain, color != Color::Eight) {
            let Tone { paper, peak, midpoint, highlights, saturation, shadows, sustained } = settings.tone;
            let full = if sustained > 0.0 { format!(", full-frame {sustained:.0} nits") } else { String::new() };
            let how = format!("max brightness {peak:.0} nits{full}, paper white {paper:.0} nits, midpoint {midpoint:.2}, highlights {highlights:.2}, saturation {saturation:.2}, shadows {shadows:+.2}");
            match (color, sc.signal) {
                (Color::Hdr, Signal::Hdr10) => eprintln!("[render] HDR: HDR10 ({:?}), {how}", sc.format),
                (Color::Hdr, _) if cfg!(target_os = "macos") => {
                    eprintln!("[render] HDR: EDR, extended linear sRGB ({:?}), 1 is {:.0} nits, {how}", sc.format, hdr::scrgb_nits())
                }
                (Color::Hdr, _) => eprintln!("[render] HDR: scRGB ({:?}), {how}", sc.format),
                (_, _) => eprintln!("[render] colour kept with 16 bits a channel, shown as {:?}", sc.format),
            }
        }
        let decoded = if gpu.bc7 { "" } else { " (decoded: this GPU does not sample compressed textures)" };
        if let Some(pack) = &settings.hd_pack {
            eprintln!("[render] HD textures from {}{decoded}", pack.display());
        }
        if let Some(pack) = &settings.texture_pack {
            eprintln!("[render] texture pack: {} textures from {}{decoded}", pack.len(), pack.folder().display());
        }
        let hd = (settings.hd_pack.is_some() || settings.texture_pack.is_some())
            .then(|| HdLoader::new(settings.hd_pack.clone(), gpu.bc7, gpu.limits.max_image_dimension2_d));
        let heaps: Vec<(u64, bool)> = gpu.memory.memory_heaps[..gpu.memory.memory_heap_count as usize]
            .iter()
            .map(|h| (h.size, h.flags.contains(vk::MemoryHeapFlags::DEVICE_LOCAL)))
            .collect();
        let hd_cap = hd_memory_cap(&heaps, std::env::var("SB4_HD_MEMORY").ok().as_deref());
        let mix_shown_lines = settings.line_blend || std::env::var("SB4_COPY_FILTER").as_deref() == Ok("console");
        let log = settings.frame_log.clone().map(FrameLog::new);
        let ahead = Arc::new(StagingAhead::new(gpu.host_buffer_maker(), if hd.is_some() { HD_UPLOAD_BUDGET as u64 } else { 0 }));
        let mut renderer = Renderer {
            gpu,
            alloc,
            surface_lost: false,
            no_display: None,
            efb_asked,
            efb_gone: false,
            swapchain,
            color,
            signal_wanted,
            present,
            ui_layer: None,
            hudless: None,
            hudless_now: None,
            dump_screen: std::env::var_os("SB4_DUMP_SCREEN").is_some(),
            reflex_start,
            reflex_frames: 0,
            streamline,
            half_rate_hold: None,
            upscale,
            unused_kit,
            framegen,
            motion: None,
            motion_on: false,
            motion_before: None,
            motion_spare: Vec::new(),
            resolved_since: [None; 2],
            motion_reset: true,
            tracer: None,
            trace_broken: false,
            traced_views: None,
            drawing: 0,
            upscaled_of: u64::MAX,
            light_before: false,
            main_lights: None,
            traced_for_reconstruction: false,
            light_drawn_again: false,
            generation_paused: false,
            metadata_due: None,
            trace_cut: true,
            gpu_ms: None,
            picture_ms: None,
            between_ms: None,
            camera: None,
            camera_at: None,
            camera_words: None,
            upscale_now: UpscaleNow::default(),
            between_allowed: false,
            upscaled_last: true,
            waited_for_place: Duration::ZERO,
            jitter_at: 0,
            epoch: 0,
            window: size,
            recreate: false,
            settings,
            pool,
            frames,
            current: 0,
            efb_color,
            efb_depth,
            scene_depth: None,
            depth_saved: false,
            efb_resolved,
            samples,
            efb_scale,
            setup_cmd,
            set_layout,
            layout,
            shader,
            cache,
            compiler_caches,
            cache_path,
            cache_read,
            builder,
            pipelines: FastMap::default(),
            compiler,
            spec,
            materials: Vec::new(),
            material_ids: FastMap::default(),
            material_cache: FastMap::default(),
            material_frame: 0,
            wanted: FastMap::default(),
            failed: FastSet::default(),
            copy,
            samplers: FastMap::default(),
            copies: FastSet::default(),
            textures: FastMap::default(),
            painted_mips: FastMap::default(),
            painted_levels: FastMap::default(),
            heap: Heap::default(),
            hd,
            hd_ready: VecDeque::new(),
            hd_pending: FastSet::default(),
            hd_shown: FastMap::default(),
            hd_held: FastMap::default(),
            hd_held_total: 0,
            hd_cap,
            hd_capped_said: false,
            spares: FastMap::default(),
            copied_this_frame: FastSet::default(),
            copied_in_pass: FastSet::default(),
            white,
            cover: Vec::new(),
            cover_failed: false,
            cover_words: 0,
            cover_tag: 1,
            cover_dirty: false,
            no_cover,
            hud_now: 0,
            hud_kept: (0, Vec::new()),
            ui_target: None,
            ui_depth: None,
            ui_pictures: (0..FRAMES_IN_FLIGHT).map(|_| None).collect(),
            readback: HostBuffer::null(),
            motion_dump: std::env::var_os("SB4_DUMP_MOTION").map(|_| HostBuffer::null()),
            read_targets: FastMap::default(),
            copy_back: HostBuffer::null(),
            prepared: 0,
            room_prepared: 0,
            eyes: [None, None],
            eye_units: (1, 1),
            vr_screen: false,
            screen: None,
            menu_screen: None,
            filtered: None,
            mix_shown_lines,
            room_pack: None,
            picture_size: None,
            timing: std::env::var_os("SB4_GX_TIMING").map(|_| (std::time::Duration::ZERO, 0)),
            overlay,
            log,
            query_rows: [None; FRAMES_IN_FLIGHT],
            ahead,
            dump_as: None,
        };
        renderer.make_ahead();
        Ok(renderer)
    }

    /// How the render target is to keep colour: what `settings` ask for, as far as the window's
    /// screen and the GPU go. In a headset (`vr`) the picture is the 8-bit one: the headset's
    /// images are.
    fn color_for(gpu: &Gpu, settings: &Settings, vr: bool) -> Color {
        if !settings.hdr && !settings.ten_bit {
            return Color::Eight;
        }
        if vr {
            eprintln!("[render] in a headset the picture is 8-bit SDR: HDR and 10-bit colour are for the monitor");
            return Color::Eight;
        }
        use vk::FormatFeatureFlags as F;
        let needed = F::COLOR_ATTACHMENT | F::COLOR_ATTACHMENT_BLEND | F::SAMPLED_IMAGE | F::SAMPLED_IMAGE_FILTER_LINEAR | F::BLIT_SRC | F::TRANSFER_SRC;
        if !gpu.format_has(DEEP_FORMAT, needed) {
            eprintln!("[render] this GPU cannot draw on 16-bit targets: the picture is 8-bit SDR");
            return Color::Eight;
        }
        let fallback = if settings.ten_bit { Color::Ten } else { Color::Eight };
        if !settings.hdr {
            return fallback;
        }
        let formats = unsafe { gpu.surface_fn.get_physical_device_surface_formats(gpu.physical, gpu.surface) }.unwrap_or_default();
        match crate::gpu::pick_format(&formats, Wanted::Hdr, false) {
            Some((_, Signal::Hdr10 | Signal::ScRgb)) => Color::Hdr,
            _ => {
                eprintln!("[render] HDR is on in the settings, but the window's screen offers no HDR picture format: the picture is SDR");
                fallback
            }
        }
    }

    /// Whether the picture is drawn and shown in HDR.
    pub fn hdr(&self) -> bool {
        self.color == Color::Hdr
    }

    /// HDR: new brightness settings, from the next frame. Only the glow is in what is recorded
    /// for a picture (the rest is the present pass's), so only it has kept pictures recorded
    /// again. The screen is told of a new peak or average once they have stayed the same for
    /// [`METADATA_SETTLE`]: a slider dragged in the calibration does not have every step sent
    /// (which some screens answer by blanking).
    pub fn set_tone(&mut self, tone: Tone, glow: f32) {
        let (was, glowed) = (self.settings.tone, self.settings.glow);
        self.settings.tone = tone;
        self.settings.glow = glow;
        if glow != glowed {
            self.epoch += 1;
        }
        if (was.peak - tone.peak).abs() >= 0.5 || (was.average() - tone.average()).abs() >= 0.5 {
            self.metadata_due = Some(Instant::now() + METADATA_SETTLE);
        }
    }

    /// Tells the screen of the brightness settings, where they changed and have since settled.
    fn send_metadata(&mut self) {
        if self.metadata_due.is_some_and(|at| Instant::now() >= at) {
            self.metadata_due = None;
            if let Some(sc) = &self.swapchain {
                self.gpu.set_hdr_metadata(sc, &self.settings.tone);
            }
        }
    }

    /// `--frame-log`: a game frame that came at `received` is drawn from now; pairing it with
    /// the frame before took `pair`.
    pub fn log_arrival(&mut self, frame: &Frame, received: Instant, pair: Duration) {
        if let Some(log) = self.log.as_mut() {
            let draws = frame.commands.iter().filter(|c| matches!(c, Command::Draw(_))).count() as u32;
            let bytes = frame.uploads.iter().map(|u| u.rgba.len() as u64).sum();
            log.arrival(frame.number, received, frame.due, pair, frame.uploads.len() as u32, bytes, draws);
        }
    }

    /// `--frame-log`: the next frame drawn is blended `t` of the way from the frame before.
    pub fn log_blend(&mut self, t: f32) {
        if let Some(log) = self.log.as_mut() {
            log.t = Some(t);
        }
    }

    /// GPU memory and host buffers, for the log.
    fn memory(&self) -> stats::Memory {
        let (vram_usage, vram_budget) = self.gpu.vram_usage().unwrap_or_default();
        let (textures_reserved, vram_used) = self.alloc.totals();
        // Kept geometry has memory of its own, outside the blocks.
        let geometry: u64 = self.heap.vertex.iter().chain(&self.heap.index).map(|a| a.bytes).sum();
        let geometry_used: u64 = self.heap.vertex.iter().chain(&self.heap.index).map(|a| a.used_bytes()).sum();
        let vram_reserved = textures_reserved + geometry;
        let host_buffers = self
            .frames
            .iter()
            .flat_map(|f| [&f.vertices, &f.indices, &f.consts, &f.staging])
            .chain([&self.readback])
            .map(|b| b.size)
            .sum();
        stats::Memory {
            vram_usage,
            vram_budget,
            vram_reserved,
            vram_used,
            host_buffers,
            geometry_reserved: geometry,
            geometry_used,
            textures: self.textures.len() as u32,
            hd_textures: self.hd_shown.len() as u32,
        }
    }

    fn efb_attachment() -> (vk::ImageLayout, vk::PipelineStageFlags2, vk::AccessFlags2) {
        (
            vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
            vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT,
            vk::AccessFlags2::COLOR_ATTACHMENT_WRITE | vk::AccessFlags2::COLOR_ATTACHMENT_READ,
        )
    }

    fn depth_attachment() -> (vk::ImageLayout, vk::PipelineStageFlags2, vk::AccessFlags2) {
        (
            vk::ImageLayout::DEPTH_ATTACHMENT_OPTIMAL,
            vk::PipelineStageFlags2::EARLY_FRAGMENT_TESTS | vk::PipelineStageFlags2::LATE_FRAGMENT_TESTS,
            vk::AccessFlags2::DEPTH_STENCIL_ATTACHMENT_WRITE | vk::AccessFlags2::DEPTH_STENCIL_ATTACHMENT_READ,
        )
    }

    fn shader_read() -> (vk::ImageLayout, vk::PipelineStageFlags2, vk::AccessFlags2) {
        (vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL, vk::PipelineStageFlags2::FRAGMENT_SHADER, vk::AccessFlags2::SHADER_SAMPLED_READ)
    }

    /// Records `record` into `cmd`, submits it and waits for it to finish.
    pub(crate) fn one_off(gpu: &Gpu, cmd: vk::CommandBuffer, record: impl FnOnce(vk::CommandBuffer)) -> Result<()> {
        let d = &gpu.device;
        unsafe {
            d.reset_command_buffer(cmd, vk::CommandBufferResetFlags::empty()).map_err(vk_err("reset command buffer"))?;
            d.begin_command_buffer(cmd, &vk::CommandBufferBeginInfo::default().flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT))
                .map_err(vk_err("begin command buffer"))?;
            record(cmd);
            d.end_command_buffer(cmd).map_err(vk_err("end command buffer"))?;
            let cmd_infos = [vk::CommandBufferSubmitInfo::default().command_buffer(cmd)];
            d.queue_submit2(gpu.queue, &[vk::SubmitInfo2::default().command_buffer_infos(&cmd_infos)], vk::Fence::null())
                .map_err(vk_err("submit setup"))?;
            d.queue_wait_idle(gpu.queue).map_err(vk_err("wait for setup"))?;
        }
        Ok(())
    }

    /// Records clearing new render-target images to black and far depth, ready to draw into.
    fn record_ready_efb(d: &ash::Device, cmd: vk::CommandBuffer, color: &Image, depth: &Image) {
        let none = (vk::ImageLayout::UNDEFINED, vk::PipelineStageFlags2::NONE, vk::AccessFlags2::NONE);
        let dst = (vk::ImageLayout::TRANSFER_DST_OPTIMAL, vk::PipelineStageFlags2::CLEAR, vk::AccessFlags2::TRANSFER_WRITE);
        let color_range = [vk::ImageSubresourceRange::default().aspect_mask(vk::ImageAspectFlags::COLOR).level_count(1).layer_count(1)];
        let depth_range = [vk::ImageSubresourceRange::default().aspect_mask(vk::ImageAspectFlags::DEPTH).level_count(1).layer_count(1)];
        barrier(d, cmd, color.image, vk::ImageAspectFlags::COLOR, none, dst);
        barrier(d, cmd, depth.image, vk::ImageAspectFlags::DEPTH, none, dst);
        unsafe {
            d.cmd_clear_color_image(cmd, color.image, dst.0, &vk::ClearColorValue { float32: [0.0, 0.0, 0.0, 1.0] }, &color_range);
            d.cmd_clear_depth_stencil_image(cmd, depth.image, dst.0, &vk::ClearDepthStencilValue { depth: 1.0, stencil: 0 }, &depth_range);
        }
        barrier(d, cmd, color.image, vk::ImageAspectFlags::COLOR, dst, Self::efb_attachment());
        barrier(d, cmd, depth.image, vk::ImageAspectFlags::DEPTH, dst, Self::depth_attachment());
    }

    /// Resizes the render target to suit a picture `width`×`height` on screen. Call with the
    /// GPU idle. Textures copied from the old one are made again at the new size by their next
    /// copy.
    fn fit_efb(&mut self, width: u32, height: u32) -> Result<()> {
        // In VR the picture's size is set for the headset already: the internal scale is for the
        // window's.
        let internal = if self.picture_size.is_some() { 1.0 } else { internal_scale(&self.settings, height, self.upscale.as_ref().map(|u| u.ratio)) };
        let whole = self.picture_size.is_none() && self.upscale.is_some();
        let scale = efb_scale(width, height, internal, whole, self.gpu.limits.max_image_dimension2_d);
        let extent = efb_extent(scale);
        if extent == self.efb_asked {
            // The one there is was made for this, at its size or, for want of room, a smaller one.
            if extent == self.efb_extent() && self.efb_scale != scale {
                self.efb_scale = scale;
                self.epoch += 1;
            }
            return Ok(());
        }
        // The motion vectors go with the render target (made again at its size by the next frame).
        for image in self.motion.take().iter().flat_map(MotionTargets::images) {
            self.gpu.destroy_image(&mut self.alloc, image);
        }
        if let Some(upscale) = &mut self.upscale {
            upscale.reset = true;
        }
        let d = self.gpu.device.clone();
        let (scale, (color, depth, resolved)) = match create_efb(&self.gpu, &mut self.alloc, self.color.format(), extent, self.samples) {
            Ok(made) => {
                self.destroy_efb();
                (scale, made)
            }
            // There may be room for it once the old one is gone, if not for both.
            Err(_) => {
                self.destroy_efb();
                create_efb_that_fits(&self.gpu, &mut self.alloc, self.color.format(), (width, height), (internal, whole), self.samples)?
            }
        };
        (self.efb_color, self.efb_depth, self.efb_resolved) = (color, depth, resolved);
        self.efb_gone = false;
        self.epoch += 1;
        let (color, depth) = (&self.efb_color, &self.efb_depth);
        Self::one_off(&self.gpu, self.setup_cmd, |cmd| Self::record_ready_efb(&d, cmd, color, depth))?;
        (self.efb_scale, self.efb_asked) = (scale, extent);
        Ok(())
    }

    /// HDR: whether the game's interface is kept apart from its world (see [`Self::hud_kinds`]):
    /// with an HDR render target, where pixel shaders can write memory.
    fn cover_wanted(&self) -> bool {
        static OFF: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let off = *OFF.get_or_init(|| std::env::var_os("SB4_HDR_HUD").is_some_and(|v| v == "off"));
        self.color == Color::Hdr && self.gpu.fragment_atomics && !off
    }

    /// HDR: the interface's draws in `frame` (see [`Self::hud_kinds`]), or those worked out for an
    /// earlier drawing of it; none where they are not `wanted`.
    fn hud_for(&mut self, frame: &Frame, blocks: Option<&[Blocks]>, blended: Option<&dyn Blend>, wanted: bool) -> Vec<u8> {
        if !wanted {
            Vec::new()
        } else if frame.number != 0 && self.hud_kept.0 == frame.number && self.hud_kept.1.len() == frame.commands.len() {
            std::mem::take(&mut self.hud_kept.1)
        } else {
            self.hud_kinds(frame, blocks, blended)
        }
    }

    /// The last of `frame`'s draws `hud` marks as the interface's, if any.
    fn last_mark(hud: &[u8], frame: &Frame) -> Option<usize> {
        hud.iter().zip(&frame.commands).rposition(|(&kind, c)| kind != 0 && matches!(c, Command::Draw(_)))
    }

    /// With an upscaler: whether the game's interface is drawn over the upscaled picture, where
    /// it can be, instead of into the scene with the world (see [`Split`]). Where the interface
    /// is drawn with the scene, the upscaler smears it and its jitter makes it shimmer.
    fn split_wanted(&self) -> bool {
        self.motion_on && self.upscale.is_some() && self.swapchain.is_some() && !split_off()
    }

    /// The size of the picture on the window: what an upscaler makes.
    fn picture_extent(&self) -> Option<vk::Extent2D> {
        let sc = self.swapchain.as_ref()?;
        let (x0, y0, x1, y1) = letterbox(sc.extent.width, sc.extent.height, self.settings.aspect);
        let extent = vk::Extent2D { width: (x1 - x0).max(0) as u32, height: (y1 - y0).max(0) as u32 };
        (extent.width > 0 && extent.height > 0).then_some(extent)
    }

    /// Whether the first picture `frame` shows has its interface drawn over the upscaled picture
    /// ([`split_run`]), and which draws that is. `hud` has the frame's interface (see
    /// [`Self::hud_kinds`]) and `peeks` the pixels the game asked for. The upscaler's picture to
    /// draw on and the depth the interface's pipelines ask for are made here, for the size of the
    /// picture shown.
    fn plan_split(&mut self, f: usize, frame: &Frame, hud: &[u8], show: bool, peeks: &[Peek]) -> Option<Split> {
        if !show || hud.is_empty() || !self.split_wanted() {
            return None;
        }
        let shown = frame.commands.iter().position(|c| matches!(c, Command::Present { .. }))?;
        let Command::Present { source, filter, gamma } = &frame.commands[shown] else { return None };
        let mixed = self.mix_shown_lines && filter.mixes();
        let plain = !mixed && filter.keeps_brightness() && *gamma == 1.0;
        // The picture the upscaler is given starts at the render target's corner.
        if source.x != 0 || source.y != 0 || scaled_rect(*source, self.efb_scale, self.efb_extent()).is_none() {
            return None;
        }
        let extent = self.picture_extent()?;
        let at: Vec<usize> = peeks.iter().map(|peek| peek.at as usize).collect();
        let split = split_run(&interface_parts(frame, hud), &at, plain)?;
        // (The marks of the interface, in a buffer made for the sizes there were: HDR.)
        if !self.cover.is_empty() && self.cover_words < cover_words(extent) {
            return None;
        }
        self.ui_images(f, extent).then_some(split)
    }

    /// Makes what the interface is drawn on over an upscaled picture of `extent` where it is
    /// missing: the upscaler's picture to draw on (once it has made one) and a depth attachment.
    /// Whether they are there.
    fn ui_images(&mut self, f: usize, extent: vk::Extent2D) -> bool {
        if self.ui_depth.as_ref().is_none_or(|d| d.extent != extent) {
            let usage = vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT;
            match self.gpu.create_image(&mut self.alloc, DEPTH_FORMAT, extent, 1, usage, vk::ImageAspectFlags::DEPTH) {
                Ok(depth) => self.frames[f].garbage.extend(self.ui_depth.replace(depth)),
                Err(e) => {
                    eprintln!("[render] no room for the interface's own depth ({e}): it is drawn with the scene");
                    return false;
                }
            }
        }
        let Some(upscale) = &mut self.upscale else { return false };
        if upscale.output().is_some_and(|o| o.extent == extent) && !upscale.pictures_fit(extent) {
            let mut garbage = Vec::new();
            let made = upscale.fit_moved(&self.gpu, &mut self.alloc, &mut garbage);
            self.frames[f].garbage.extend(garbage);
            if let Err(e) = made {
                eprintln!("[render] upscaler: {e}");
            }
        }
        let Some(format) = upscale.output().filter(|_| upscale.pictures_fit(extent)).map(|o| o.format) else { return false };
        if self.ui_pictures[f].as_ref().is_none_or(|p| p.extent != extent || p.format != format) {
            use vk::ImageUsageFlags as U;
            let usage = U::COLOR_ATTACHMENT | U::TRANSFER_SRC | U::TRANSFER_DST | U::SAMPLED;
            match self.gpu.create_image(&mut self.alloc, format, extent, 1, usage, vk::ImageAspectFlags::COLOR) {
                Ok(picture) => self.frames[f].garbage.extend(self.ui_pictures[f].replace(picture)),
                Err(e) => {
                    eprintln!("[render] no room for a picture to draw the interface over ({e}): it is drawn with the scene");
                    return false;
                }
            }
        }
        true
    }

    /// Draws the interface's draws `split` names, `hud` having their kinds, in the pass that is open;
    /// with `replay`, with the draws of depth alone among them, for the depth they are held against
    /// (the pass is not the scene's, where they were drawn).
    #[allow(clippy::too_many_arguments)]
    fn draw_run(&mut self, cmd: vk::CommandBuffer, f: usize, frame: &Frame, split: Split, replay: bool, hud: &[u8], blocks: Option<&[Blocks]>, blended: Option<&dyn Blend>, traced: &[Traced], before: Option<&[Blocks]>) -> Result<()> {
        let mut bound = Bound::default();
        let from = if replay && split.deep { split.start } else { split.first };
        for (i, command) in frame.commands.iter().enumerate().take(split.shown).skip(from) {
            let Command::Draw(draw) = command else { continue };
            let colour = hud.get(i).is_some_and(|&kind| kind != 0);
            let s = &draw.state;
            if !colour && !(s.blend >> 3 & 3 == 0 && s.depth & 1 != 0 && s.depth >> 4 & 1 != 0) {
                continue;
            }
            let draw_blocks = blocks.and_then(|b| b.get(i)).copied().unwrap_or(draw.blocks);
            let was = self.motion_on.then(|| before.and_then(|b| b.get(i)).copied().unwrap_or(draw_blocks));
            self.hud_now = hud.get(i).copied().unwrap_or(0);
            let drawn = self.draw(cmd, f, draw, draw_blocks, was, (&frame.consts, blended), &mut bound, traced.get(i).copied().unwrap_or(Traced::No));
            self.hud_now = 0;
            drawn?;
        }
        Ok(())
    }

    /// The interface drawn into the render target after all, where there is no upscaled picture
    /// to draw it over: the picture is the render target's, ready to be copied from.
    #[allow(clippy::too_many_arguments)]
    fn draw_on_efb(&mut self, cmd: vk::CommandBuffer, f: usize, frame: &Frame, split: Split, hud: &[u8], blocks: Option<&[Blocks]>, blended: Option<&dyn Blend>, traced: &[Traced], before: Option<&[Blocks]>) -> Result<()> {
        let d = self.gpu.device.clone();
        let to_src = (vk::ImageLayout::TRANSFER_SRC_OPTIMAL, vk::PipelineStageFlags2::ALL_TRANSFER, vk::AccessFlags2::TRANSFER_READ);
        let image = self.efb_color.image;
        barrier(&d, cmd, image, vk::ImageAspectFlags::COLOR, to_src, Self::efb_attachment());
        self.begin_efb(cmd, false);
        let drawn = self.draw_run(cmd, f, frame, split, false, hud, blocks, blended, traced, before);
        unsafe { d.cmd_end_rendering(cmd) };
        barrier(&d, cmd, image, vk::ImageAspectFlags::COLOR, Self::efb_attachment(), to_src);
        drawn
    }

    /// Draws the interface over `shown`, the picture an upscaler made (ready to be copied from),
    /// at its size: where a console pixel is as many of the picture's as the picture is wide over
    /// the console's picture, with no jitter, one sample, and textures as fine as that size
    /// asks. Onto the upscaler's [`Upscale::moved`] where `shown` is that, else onto the frame
    /// slot's own image (`ui_pictures`), into which a picture the kit made is copied first (the
    /// kit's own is the one pictures between its are made of); that picture is left
    /// ready to be copied from, and returned, with the number its marks were made with (HDR).
    /// With `keep`, the scene is kept and the interface is recorded apart with it, and handed over
    /// again with it.
    #[allow(clippy::too_many_arguments)]
    fn draw_over(
        &mut self,
        cmd: vk::CommandBuffer,
        f: usize,
        shown: vk::Image,
        source: Rect,
        split: Split,
        frame: &Frame,
        hud: &[u8],
        blocks: Option<&[Blocks]>,
        blended: Option<&dyn Blend>,
        traced: &[Traced],
        keep: bool,
    ) -> Result<Option<(vk::Image, vk::Rect2D, u32)>> {
        let moved = self.upscale.as_ref().and_then(Upscale::moved).map(|m| m.image);
        // A picture between two of the kit's is drawn over where it was made; one the kit made
        // is copied into the slot's own image, as the one the pictures between are made in may
        // still be on its way to the window.
        let target = if moved == Some(shown) { self.upscale.as_ref().and_then(Upscale::moved) } else { self.ui_pictures[f].as_ref() };
        let (Some(target), Some(depth)) = (target, self.ui_depth.as_ref()) else { return Ok(None) };
        let (image, view, extent, depth_image, depth_view) = (target.image, target.view, target.extent, depth.image, depth.view);
        let d = self.gpu.device.clone();
        let color = vk::ImageAspectFlags::COLOR;
        let to_src = (vk::ImageLayout::TRANSFER_SRC_OPTIMAL, vk::PipelineStageFlags2::ALL_TRANSFER, vk::AccessFlags2::TRANSFER_READ);
        let none = (vk::ImageLayout::UNDEFINED, vk::PipelineStageFlags2::ALL_COMMANDS, vk::AccessFlags2::NONE);
        let attachment = Self::efb_attachment();
        if shown == image {
            barrier(&d, cmd, image, color, to_src, attachment);
        } else {
            let to_dst = (vk::ImageLayout::TRANSFER_DST_OPTIMAL, vk::PipelineStageFlags2::ALL_TRANSFER, vk::AccessFlags2::TRANSFER_WRITE);
            barrier(&d, cmd, image, color, none, to_dst);
            let layers = vk::ImageSubresourceLayers::default().aspect_mask(color).layer_count(1);
            let region = vk::ImageCopy::default().src_subresource(layers).dst_subresource(layers).extent(vk::Extent3D { width: extent.width, height: extent.height, depth: 1 });
            unsafe { d.cmd_copy_image(cmd, shown, to_src.0, image, to_dst.0, &[region]) };
            barrier(&d, cmd, image, color, to_dst, attachment);
        }
        barrier(&d, cmd, depth_image, vk::ImageAspectFlags::DEPTH, none, Self::depth_attachment());
        // For a scene that is kept the interface is recorded apart too, and handed over again
        // with it: recording it takes the render thread longer than all else a picture between
        // two game frames asks of it (some fifty draws, each with its own textures).
        let reuse = keep.then(|| self.frames[f].kept.as_ref().and_then(|kept| kept.ui)).flatten().filter(|ui| ui.extent == extent && ui.epoch == self.epoch);
        if let Some(cover) = self.cover.get(f).filter(|_| reuse.is_some_and(|ui| ui.marks)) {
            // (It marks by the number it was recorded with: what the picture before left would count.)
            let shaders = (vk::PipelineStageFlags2::FRAGMENT_SHADER, vk::AccessFlags2::SHADER_STORAGE_READ | vk::AccessFlags2::SHADER_STORAGE_WRITE);
            let transfer = (vk::PipelineStageFlags2::ALL_TRANSFER, vk::AccessFlags2::TRANSFER_WRITE);
            buffer_barrier(&d, cmd, cover.buffer, shaders, transfer);
            unsafe { d.cmd_fill_buffer(cmd, cover.buffer, 0, vk::WHOLE_SIZE, 0) };
            buffer_barrier(&d, cmd, cover.buffer, transfer, shaders);
        }
        let colors = [vk::RenderingAttachmentInfo::default()
            .image_view(view)
            .image_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)
            .load_op(vk::AttachmentLoadOp::LOAD)
            .store_op(vk::AttachmentStoreOp::STORE)];
        // (Held against no depth, unless the run writes it all first: see `split_run`. The
        // pipelines ask for the attachment all the same.)
        let far = vk::ClearValue { depth_stencil: vk::ClearDepthStencilValue { depth: 1.0, stencil: 0 } };
        let depths = vk::RenderingAttachmentInfo::default()
            .image_view(depth_view)
            .image_layout(vk::ImageLayout::DEPTH_ATTACHMENT_OPTIMAL)
            .load_op(if split.deep { vk::AttachmentLoadOp::CLEAR } else { vk::AttachmentLoadOp::DONT_CARE })
            .clear_value(far)
            .store_op(vk::AttachmentStoreOp::DONT_CARE);
        let flags = if keep { vk::RenderingFlags::CONTENTS_SECONDARY_COMMAND_BUFFERS } else { vk::RenderingFlags::empty() };
        let info = vk::RenderingInfo::default()
            .flags(flags)
            .render_area(vk::Rect2D { offset: vk::Offset2D::default(), extent })
            .layer_count(1)
            .color_attachments(&colors)
            .depth_attachment(&depths);
        unsafe { d.cmd_begin_rendering(cmd, &info) };
        let mut tag = self.cover_tag;
        let mut result = Ok(());
        let secondary = self.frames[f].ui_scene;
        if let Some(ui) = reuse {
            tag = ui.cover_tag;
            unsafe { d.cmd_execute_commands(cmd, &[secondary]) };
        } else {
            // Into the pass itself, or into the secondary buffer the pass runs.
            let into = if keep {
                let formats = [self.color.format()];
                let mut inherit = vk::CommandBufferInheritanceRenderingInfo::default()
                    .flags(flags)
                    .color_attachment_formats(&formats)
                    .depth_attachment_format(DEPTH_FORMAT)
                    .rasterization_samples(vk::SampleCountFlags::TYPE_1);
                let inheritance = vk::CommandBufferInheritanceInfo::default().push_next(&mut inherit);
                let began = unsafe {
                    d.reset_command_buffer(secondary, vk::CommandBufferResetFlags::empty())
                        .and_then(|()| d.begin_command_buffer(secondary, &vk::CommandBufferBeginInfo::default().flags(vk::CommandBufferUsageFlags::RENDER_PASS_CONTINUE).inheritance_info(&inheritance)))
                };
                began.map_err(vk_err("begin the interface's command buffer"))?;
                secondary
            } else {
                cmd
            };
            unsafe { d.cmd_set_front_face(into, vk::FrontFace::CLOCKWISE) };
            // As the game's own picture at the console's size is drawn but for how large a console
            // pixel is: no motion vectors and no upscaler's texture bias or jitter.
            let scale = [extent.width as f32 / source.width.max(1) as f32, extent.height as f32 / source.height.max(1) as f32];
            self.ui_target = Some(UiTarget { extent, scale });
            let motion_on = std::mem::replace(&mut self.motion_on, false);
            let upscale_now = std::mem::take(&mut self.upscale_now);
            let was_dirty = std::mem::replace(&mut self.cover_dirty, false);
            result = self.draw_run(into, f, frame, split, true, hud, blocks, blended, traced, None);
            let marks = self.cover_dirty;
            self.cover_dirty |= was_dirty;
            (self.ui_target, self.motion_on, self.upscale_now) = (None, motion_on, upscale_now);
            if keep {
                let ended = unsafe { d.end_command_buffer(secondary) }.map_err(vk_err("end the interface's command buffer"));
                match (&result, ended) {
                    (Ok(()), Ok(())) => {
                        unsafe { d.cmd_execute_commands(cmd, &[secondary]) };
                        if let Some(kept) = self.frames[f].kept.as_mut() {
                            kept.ui = Some(KeptUi { extent, epoch: self.epoch, cover_tag: tag, marks });
                        }
                    }
                    (Ok(()), Err(e)) => result = Err(e),
                    _ => {}
                }
            }
        }
        unsafe { d.cmd_end_rendering(cmd) };
        barrier(&d, cmd, image, color, attachment, to_src);
        result?;
        Ok(Some((image, vk::Rect2D { offset: vk::Offset2D::default(), extent }, tag)))
    }

    /// HDR: which of a frame's commands draw the game's interface, and how ([`hud_kind`], and
    /// [`PANE`]); and for each picture shown, 1 where the game drew no world for it (all of it is interface).
    ///
    /// The game draws each picture the same way: a backdrop, flat; its world, in perspective,
    /// with screen effects among it (bloom, blur, shadows), which are flat but read copies of the
    /// framebuffer or blend in ways the interface does not; and then its interface, flat, over
    /// all of it: the HUD, menus, text and fades. So a flat draw that comes after the last of a
    /// picture's draws in perspective, and draws as the interface does, is the interface. (A
    /// picture with no world at all, such as a title card, is all interface.)
    fn hud_kinds(&self, frame: &Frame, blocks: Option<&[Blocks]>, blended: Option<&dyn Blend>) -> Vec<u8> {
        if !self.cover_wanted() && !self.split_wanted() {
            return vec![0; frame.commands.len()];
        }
        let consts = &frame.consts;
        // The framebuffer copies the frame makes, as the draws after them read them.
        let copied: FastSet<u64> = frame.commands.iter().filter_map(|c| if let Command::CopyToTexture(copy) = c { Some(copy.id) } else { None }).collect();
        let seen = frame.commands.iter().enumerate().map(|(i, command)| match command {
            Command::Present { .. } => Seen::Shown,
            Command::Draw(draw) if draw.state.blend >> 3 & 1 != 0 => {
                let b = blocks.and_then(|b| b.get(i)).copied().unwrap_or(draw.blocks);
                let at = b.xf_regs as usize + 0x26;
                let projection = match at.checked_sub(consts.len()) {
                    None => consts.get(at).copied(),
                    Some(at) => blended.and_then(|b| b.word(at)),
                };
                match () {
                    _ if projection == Some(0) => Seen::World,
                    _ if draw.textures.iter().any(|t| t.id != 0 && (self.copies.contains(&t.id) || copied.contains(&t.id))) => Seen::Copy,
                    _ => match hud_kind(draw.state.blend) {
                        kind if kind != 0 && is_pane(frame, draw) => Seen::Flat(kind | PANE),
                        kind => Seen::Flat(kind),
                    },
                }
            }
            _ => Seen::Nothing,
        });
        mark_interface(&seen.collect::<Vec<_>>())
    }

    /// HDR: has the interface's coverage made (for the render target's size, empty) if it is
    /// wanted and not there. Outside a render pass.
    fn ensure_cover(&mut self, cmd: vk::CommandBuffer) {
        if !self.cover.is_empty() || self.cover_failed || !self.cover_wanted() || self.efb_gone {
            return;
        }
        // (Large enough for the interface drawn over the upscaled picture too: see `Split`.)
        let words = [Some(self.efb_extent()), self.picture_extent().filter(|_| self.motion_wanted())].into_iter().flatten().map(cover_words).max().unwrap_or(0);
        self.cover_words = words;
        for _ in 0..FRAMES_IN_FLIGHT {
            match self.gpu.create_arena(words, 4, vk::BufferUsageFlags::STORAGE_BUFFER) {
                Ok(arena) => self.cover.push(arena),
                Err(e) => {
                    eprintln!("[render] HDR: no room to keep the interface apart from the world ({e}): it is shown as the world is");
                    // (Nothing has used them yet.)
                    for cover in self.cover.drain(..) {
                        self.gpu.destroy_arena(&cover);
                    }
                    self.cover_failed = true;
                    return;
                }
            }
        }
        self.clear_cover(cmd, true);
    }

    /// HDR: the interface's coverage is for another picture from now on: the marks so far count
    /// for nothing. Outside a render pass where it has to be emptied.
    fn clear_cover(&mut self, cmd: vk::CommandBuffer, empty: bool) {
        self.cover_dirty = false;
        self.cover_tag += 1;
        if !empty && self.cover_tag <= 0xFF_FFFF {
            return;
        }
        self.cover_tag = 1;
        // (A scene recorded with this in it would empty the coverage each time it is handed over
        // again: none is kept.)
        self.epoch += 1;
        let d = &self.gpu.device;
        let shaders = (vk::PipelineStageFlags2::FRAGMENT_SHADER, vk::AccessFlags2::SHADER_STORAGE_READ | vk::AccessFlags2::SHADER_STORAGE_WRITE);
        let transfer = (vk::PipelineStageFlags2::ALL_TRANSFER, vk::AccessFlags2::TRANSFER_WRITE);
        for cover in &self.cover {
            buffer_barrier(d, cmd, cover.buffer, shaders, transfer);
            unsafe { d.cmd_fill_buffer(cmd, cover.buffer, 0, vk::WHOLE_SIZE, 0) };
            buffer_barrier(d, cmd, cover.buffer, transfer, shaders);
        }
    }

    /// Lets go of the interface's coverage (made again as a frame needs it). With the GPU idle.
    fn destroy_cover(&mut self) {
        for cover in self.cover.drain(..) {
            self.gpu.destroy_arena(&cover);
        }
        (self.cover_failed, self.cover_dirty) = (false, false);
    }

    /// Lets go of the render target. With the GPU idle.
    fn destroy_efb(&mut self) {
        self.destroy_cover();
        if std::mem::replace(&mut self.efb_gone, true) {
            return;
        }
        let saved = self.scene_depth.take();
        for image in [&self.efb_color, &self.efb_depth].into_iter().chain(&saved).chain(self.efb_resolved.iter().flatten()) {
            self.gpu.destroy_image(&mut self.alloc, image);
        }
    }

    /// What the game's side tells how much staging the frames it sends will need.
    pub fn staging_ahead(&self) -> Arc<StagingAhead> {
        self.ahead.clone()
    }

    pub fn device_name(&self) -> &str {
        &self.gpu.device_name
    }

    pub fn overlay_mode(&self) -> sb4_settings::PerformanceOverlay {
        self.overlay.mode()
    }

    /// The window is on a monitor with this refresh rate now (for the performance overlay, and
    /// vsync at half of it).
    pub fn set_refresh_rate(&mut self, hz: Option<u32>) {
        self.settings.refresh_rate = hz;
        self.overlay.set_refresh_rate(hz);
    }

    /// Shows or hides the performance overlay.
    pub fn set_overlay(&mut self, mode: sb4_settings::PerformanceOverlay) {
        self.overlay.set_mode(mode);
    }

    /// Takes the VR options' latest egui frame: the page to show (on the window, and on the
    /// headset's screen) or none, and the pictures egui changed.
    pub fn set_menu(&mut self, frame: crate::painter::MenuFrame) {
        self.overlay.set_menu(frame);
    }

    /// The most pixels per point the VR options were last drawn at (`None` before they are).
    pub fn menu_pixels_per_point(&self) -> Option<f32> {
        self.overlay.menu_pixels_per_point()
    }

    /// The biggest picture side the GPU takes.
    pub fn max_texture_side(&self) -> usize {
        self.gpu.limits.max_image_dimension2_d as usize
    }

    pub fn resize(&mut self, width: u32, height: u32) {
        self.window = (width, height);
        self.recreate = true;
    }

    /// HDR was turned on or off for the window's screen, or the window is on another: what the
    /// picture is sent as is picked anew (an HDR picture on a screen without HDR is shown as an
    /// SDR one, up to white, and in HDR again once the screen has it).
    pub fn screen_changed(&mut self) {
        self.recreate = true;
    }

    fn efb_extent(&self) -> vk::Extent2D {
        self.efb_color.extent
    }

    fn recreate_swapchain(&mut self) -> Result<()> {
        self.turn_to(Stage::Swapchain);
        let started = Instant::now();
        let result = self.recreate_swapchain_now();
        if let Some(log) = self.log.as_mut() {
            log.now.recreate_us += stats::us(started.elapsed());
        }
        result
    }

    fn recreate_swapchain_now(&mut self) -> Result<()> {
        self.recreate = false;
        // Frame generation's context is made again for the new swapchain's size, with the old
        // one's presents done: first, as FSR's threads present on queues of their own, which
        // the wait for the whole GPU must not overlap.
        if let Some(framegen) = &mut self.framegen {
            framegen.release(&self.gpu, self.swapchain.as_ref());
        }
        self.gpu.wait_idle().map_err(vk_err("wait for GPU"))?;
        let mut old = self.swapchain.take();
        if self.surface_lost {
            if let Some(old) = old.take() {
                self.gpu.destroy_swapchain(old);
            }
            self.gpu.remake_surface()?;
            self.surface_lost = false;
        }
        let new = if self.window.0 == 0 || self.window.1 == 0 {
            Ok(None)
        } else {
            self.gpu.create_swapchain(
                self.window.0,
                self.window.1,
                self.settings.vsync.on(),
                self.settings.covers_monitor,
                self.signal_wanted,
                self.settings.scrgb,
                reflex_of(&self.settings),
                old.as_mut(),
                self.framegen.as_ref().and_then(crate::framegen::FrameGen::ffx),
            )
        };
        if let Some(old) = old {
            self.gpu.destroy_swapchain(old);
        }
        if let Ok(Some(new)) = &new {
            self.gpu.set_hdr_metadata(new, &self.settings.tone);
        }
        let Some(new) = new? else {
            // Minimised: keep rendering, show nothing (in VR, on the headset).
            return match self.picture_size {
                Some((w, h)) => self.fit_efb(w, h),
                None => Ok(()),
            };
        };
        let (x0, y0, x1, y1) = letterbox(new.extent.width, new.extent.height, self.settings.aspect);
        self.swapchain = Some(new);
        let (w, h) = self.picture_size.unwrap_or(((x1 - x0) as u32, (y1 - y0) as u32));
        self.fit_efb(w, h)
    }

    /// The pipeline for `key` has the depth test on, not as dynamic state (see
    /// `Gpu::static_depth_test`): only those whose pixel shader writes depth, as elsewhere a test
    /// left on costs the GPU (a Radeon 660M took 17 ms a frame at the title for 10).
    fn depth_test_kept(&self, key: PipelineKey) -> bool {
        depth_test_kept(self.gpu.static_depth_test, key)
    }

    /// The pipeline for `key`: its own when its material's has been made, otherwise the generic
    /// one for the same state (made now, once), asking for the material's to be made.
    fn pipeline(&mut self, key: PipelineKey) -> Result<vk::Pipeline> {
        if let Some(&p) = self.pipelines.get(&key) {
            return Ok(p);
        }
        if key.material != 0 && self.spec != SpecMode::Generic {
            self.want(key);
            if self.spec == SpecMode::Wait
                && let Some(p) = self.wait_for(key)
            {
                return Ok(p);
            }
        }
        let generic = PipelineKey { material: 0, ..key };
        if let Some(&p) = self.pipelines.get(&generic) {
            return Ok(p);
        }
        // To be made ahead of time: waited for if a thread is at it, made here if it still waits
        // its turn behind others.
        if self.wanted.contains_key(&generic) && !self.compiler.as_ref().is_some_and(|c| c.take_back(generic)) {
            let waiting = sb4_perf::timing();
            let made = self.wait_for(generic);
            sb4_perf::slow_over("render thread waited for a generic pipeline", waiting, Duration::from_millis(1));
            if let Some(p) = made {
                return Ok(p);
            }
        }
        let started = Instant::now();
        self.turn_to(Stage::Pipeline);
        let pipeline = self.builder.build(&generic, None, self.cache)?;
        self.turn_to(Stage::Recording);
        sb4_perf::slow_over("render thread made a generic pipeline", sb4_perf::logging().then_some(started), Duration::from_millis(1));
        if let Some(log) = self.log.as_mut() {
            log.now.pipelines_made += 1;
            log.now.pipeline_us += stats::us(started.elapsed());
        }
        self.pipelines.insert(generic, pipeline);
        Ok(pipeline)
    }

    /// Waits for a pipeline the background threads are to make. `None` if they cannot.
    fn wait_for(&mut self, key: PipelineKey) -> Option<vk::Pipeline> {
        self.turn_to(Stage::PipelineWait);
        let hurry = |r: &Self, on| r.compiler.iter().for_each(|c| c.hurry(on));
        hurry(self, true);
        while !self.pipelines.contains_key(&key) && !self.failed.contains(&key) {
            let Some(done) = self.compiler.as_ref().and_then(|c| c.done.recv().ok()) else {
                hurry(self, false);
                return None;
            };
            self.finish(done);
        }
        hurry(self, false);
        self.turn_to(Stage::Recording);
        self.pipelines.get(&key).copied()
    }

    /// The drawing thread turns to `stage`: should it take long, the log says so (see [`watch`]).
    fn turn_to(&self, stage: Stage) {
        watch::at(stage, || self.wanted.keys().filter(|key| !self.pipelines.contains_key(key) && !self.failed.contains(key)).count());
    }

    /// Has the generic pipelines for the kinds of draw the game makes made in the background
    /// (those not made or asked for yet: again as path tracing is turned on).
    fn make_ahead(&mut self) {
        let Some(compiler) = &self.compiler else { return };
        // Path tracing: the pipelines of the surfaces drawn lit by the light traced, made from
        // the start, while the tracer is made (up to a minute on a cold driver cache). Made as
        // the first traced picture asked for them, four held it up 1.3 s.
        let traced = self.settings.path_tracing.on && self.gpu.ray_tracing.is_some() && self.picture_size.is_none();
        // HDR: those that hold a flat draw's light under white (see `draw`).
        let hdr = self.color == Color::Hdr;
        for &(blend, has_alpha, topology, depth_from_texture, cutout) in KINDS {
            if cutout && self.samples == vk::SampleCountFlags::TYPE_1 {
                continue;
            }
            let with_motion = self.motion_wanted();
            let motion = if with_motion { MOTION_LEFT } else { 0 };
            let key = PipelineKey { blend, has_alpha, topology, depth_from_texture, cutout, material: 0, ceiling: false, motion, cover: false, traced: false };
            // With an upscaler, drawing over with alpha (the interface) takes a second pass that
            // writes the motion vectors alone (see `draw`): made ahead too, or the first such
            // draw makes it here (a quarter of a second, measured, on a cold driver cache). And
            // what is solid writes its own, unless it is made of the picture.
            let over = with_motion && !depth_from_texture && draws_over(blend);
            let solid = with_motion && blend & 1 == 0 && (blend >> 1 & 1 == 0 || blend >> 12 & 0xF == 3) && blend >> 3 & 1 != 0;
            let more = [(over, MOTION_PASS), (solid, MOTION_SOLID)].map(|(made, motion)| made.then_some(PipelineKey { motion, ..key }));
            // HDR: the game's interface's draws take a pass that marks what they cover (`hud_kinds`).
            let flat = self.cover_wanted() && !depth_from_texture && hud_kind(blend) != 0;
            let lit = [Some(key), more[0], more[1]].map(|k| k.filter(|_| traced).map(|k| PipelineKey { traced: true, ..k }));
            let ceiling = [Some(key), more[1]].map(|k| k.filter(|_| hdr && adds_light(blend)).map(|k| PipelineKey { ceiling: true, ..k }));
            let cover = flat.then_some(PipelineKey { cover: true, ..key });
            // With an upscaler, the interface is drawn again over the upscaled picture, which has
            // no motion vectors beside it (see `Split`): as it is without one.
            let plain = PipelineKey { motion: 0, ..key };
            let ui = (with_motion && (depth_from_texture || hud_kind(blend) != 0) && !split_off()).then_some(plain);
            let over = [ui, ui.filter(|k| self.cover_wanted() && !k.depth_from_texture).map(|k| PipelineKey { cover: true, ..k }), ui.filter(|_| hdr && adds_light(blend)).map(|k| PipelineKey { ceiling: true, ..k })];
            for key in [Some(key), more[0], more[1], cover].into_iter().chain(lit).chain(ceiling).chain(over).flatten() {
                if self.pipelines.contains_key(&key) || self.wanted.contains_key(&key) {
                    continue;
                }
                // Before any specialised one.
                let need = Arc::new(AtomicU32::new(1 << 24));
                self.wanted.insert(key, need.clone());
                compiler.push(Job { key, words: None, need });
            }
        }
    }

    /// Has the pipeline for a material's draws made in the background, and counts the draw.
    fn want(&mut self, key: PipelineKey) {
        if let Some(need) = self.wanted.get(&key) {
            need.fetch_add(1, Ordering::Relaxed);
            return;
        }
        let Some(compiler) = &self.compiler else { return };
        let need = Arc::new(AtomicU32::new(1));
        self.wanted.insert(key, need.clone());
        compiler.push(Job { key, words: Some(self.materials[key.material as usize - 1].clone()), need });
    }

    /// Takes in a pipeline a background thread made.
    fn finish(&mut self, done: specialize::Done) {
        self.epoch += 1;
        match done.pipeline {
            Ok(pipeline) => {
                self.pipelines.insert(done.key, pipeline);
            }
            Err(e) => {
                eprintln!("[render] a specialised pipeline failed, its draws stay generic: {e}");
                self.failed.insert(done.key);
            }
        }
    }

    /// Whether game frame `number` is one to write out.
    fn dumps(&self, number: u64) -> bool {
        self.settings.dump.as_ref().is_some_and(|d| number >= d.from && d.to.is_none_or(|to| number <= to) && number % d.every.max(1) == 0)
            && dump_only(number)
    }

    /// Takes in the pipelines the background threads have made.
    fn collect_pipelines(&mut self) {
        while let Some(done) = self.compiler.as_ref().and_then(|c| c.done.try_recv().ok()) {
            self.finish(done);
        }
    }

    /// The material of a draw whose registers start at `blocks` (1 and up; 0 is no material:
    /// the generic pipeline).
    fn material(&mut self, blocks: &Blocks, consts: &[u32]) -> u32 {
        if self.spec == SpecMode::Generic {
            return 0;
        }
        if let Some(&m) = self.material_cache.get(&(blocks.bp, blocks.xf_regs)) {
            return m;
        }
        let part = |at: u32, len: usize| -> Option<&[u32]> { consts.get(at as usize..at as usize + len) };
        let id = match (part(blocks.bp, 256), part(blocks.xf_regs, 0x58)) {
            (Some(bp), Some(xf)) => {
                let words = Arc::new(specialize::words(bp, xf));
                match self.material_ids.get(&words) {
                    Some(&id) => id,
                    None => {
                        self.materials.push(words.clone());
                        let id = self.materials.len() as u32;
                        self.material_ids.insert(words, id);
                        id
                    }
                }
            }
            _ => 0,
        };
        self.material_cache.insert((blocks.bp, blocks.xf_regs), id);
        id
    }

    /// The player's own texture pack, when one is used.
    #[cfg_attr(not(windows), allow(dead_code))]
    pub(crate) fn texture_pack(&self) -> Option<Arc<sb4_hd::community::Pack>> {
        self.settings.texture_pack.clone()
    }

    /// The sampler for a sampler word; with `painted_mips`, for a texture whose colour mip
    /// levels are painted; `hd` says whether the texture shows a larger copy, of which kind and
    /// how much larger; with `picture`, for a
    /// texture of the game's that a draw shows as a picture, which the texture filtering setting
    /// applies to. Framebuffer copies and textures read as data keep the game's own filtering
    /// whatever the setting: the game blurs, glows and warps by the filtering it chose for
    /// them, and forced blending smears offsets and depths that are meant to be read exactly.
    /// The upscaler's texture LOD bias, in 32nds of a level as a signed byte, for the top byte of
    /// the shader's `native_lod`: a texture whose alpha's mip levels are painted (and not its
    /// colour's) names the alpha's level itself, as at the console's resolution, and takes back
    /// the bias the sampler adds to it for the colour.
    fn upscale_take_back(&self) -> u32 {
        self.upscale_now.take_back
    }

    /// Works out `upscale_now` from the upscaler as it is now.
    fn refresh_upscale_now(&mut self) {
        let bias = self.upscale.as_ref().map_or(0.0, Upscale::lod_bias);
        self.upscale_now = UpscaleNow { bias, take_back: take_back_byte(bias), jitter: self.upscale.as_ref().map_or([0.0; 2], Upscale::jitter) };
    }

    fn sampler(&mut self, word: u32, painted_mips: bool, hd: HdShown, picture: bool) -> Result<vk::Sampler> {
        let texture_filter = if picture { self.settings.texture_filter } else { TextureFilter::Game };
        let forced = texture_filter != TextureFilter::Game;
        // With an upscaler, textures as fine as for the window's own size; not where the colour's
        // mip levels are painted, as the shader picks those as at the console's resolution (and
        // where only the alpha's are, it takes the bias back for the alpha: `upscale_take_back`).
        // A part of the key: a kit that stops working leaves textures as they are without one.
        let upscale_bias = if painted_mips { 0.0 } else { self.upscale_now.bias };
        if let Some(&s) = self.samplers.get(&(word, painted_mips, hd, forced, upscale_bias.to_bits())) {
            return Ok(s);
        }
        let address = |w: u32| match w {
            0 => vk::SamplerAddressMode::CLAMP_TO_EDGE,
            2 => vk::SamplerAddressMode::MIRRORED_REPEAT,
            _ => vk::SamplerAddressMode::REPEAT,
        };
        let filter = |linear: bool| if linear { vk::Filter::LINEAR } else { vk::Filter::NEAREST };
        let mip = sampler::mip_mode(word);
        // The settings may force the filtering: linear, with smooth blending between mip levels
        // (where the texture has them).
        let (mag, min, mip_linear) = match texture_filter {
            TextureFilter::Game => (sampler::mag_linear(word), sampler::min_linear(word), mip == 2),
            TextureFilter::Linear => (true, true, true),
        };
        let max_bias = self.gpu.limits.max_sampler_lod_bias;
        let (min_lod, max_lod, bias, mip_linear) = levels_of_detail(word, mip_linear, min, painted_mips, hd);
        // Anisotropic filtering sharpens textures seen at a slant; it only means something when
        // the texture is filtered. Painted mip levels fade with the slant: it would undo that.
        let anisotropy = f32::from(self.settings.anisotropy).min(self.gpu.limits.max_sampler_anisotropy);
        let anisotropic = anisotropy > 1.0 && min && !painted_mips;
        let info = vk::SamplerCreateInfo::default()
            .address_mode_u(address(sampler::wrap_s(word)))
            .address_mode_v(address(sampler::wrap_t(word)))
            .address_mode_w(vk::SamplerAddressMode::CLAMP_TO_EDGE)
            .mag_filter(filter(mag))
            .min_filter(filter(min))
            .mipmap_mode(if mip_linear { vk::SamplerMipmapMode::LINEAR } else { vk::SamplerMipmapMode::NEAREST })
            .mip_lod_bias(if self.gpu.sampler_lod_bias { (bias + upscale_bias).clamp(-max_bias, max_bias) } else { 0.0 })
            .min_lod(min_lod)
            .max_lod(max_lod)
            .anisotropy_enable(anisotropic)
            .max_anisotropy(if anisotropic { anisotropy } else { 1.0 });
        let s = unsafe { self.gpu.device.create_sampler(&info, None) }.map_err(vk_err("create sampler"))?;
        self.samplers.insert((word, painted_mips, hd, forced, upscale_bias.to_bits()), s);
        if let Some(log) = self.log.as_mut() {
            log.now.samplers_made += 1;
        }
        Ok(s)
    }

    /// Records texture creation and upload for the frame's new textures, and puts HD copies
    /// that finished loading in place of the textures they stand for.
    /// Sizes the staging buffer for them and `geometry` bytes after them, and returns the bytes
    /// they take.
    /// `pack`: the player's pack the frame's textures were decided with.
    fn upload_textures(&mut self, frame: &Frame, f: usize, geometry: usize, pack: Option<Arc<sb4_hd::community::Pack>>) -> Result<usize> {
        let started = Instant::now();
        if let Some(hd) = &self.hd {
            self.hd_ready.extend(hd.finished());
        }
        let mut hd_now = Vec::new();
        let mut hd_bytes = 0usize;
        // What the frame puts in place besides: the HD copies share what is left of the budget.
        let own = frame.uploads.iter().map(|u| u.rgba.len().div_ceil(16) * 16).sum::<usize>() + geometry;
        while let Some(loaded) = self.hd_ready.pop_front() {
            let held = loaded.bytes();
            // A texture let go of meanwhile, or a copy that could not be read (the original stays).
            let wanted = self.hd_pending.contains(&loaded.id);
            let Some(texture) = loaded.picture.filter(|_| wanted) else {
                self.hd_pending.remove(&loaded.id);
                if let Some(hd) = &self.hd {
                    hd.taken(held);
                }
                continue;
            };
            // The copy of a texture with painted levels has a copy of each level the game uses
            // (see `sb4_hd::painted_key`); one with fewer is not that copy, and is passed over
            // here, before it counts toward what the frame puts in place. It leaves the loader's
            // hands all the same, and a picture of the player's pack gives way to the built copy.
            if self.painted_levels.get(&loaded.id).is_some_and(|levels| (texture.levels.len() as u32) < *levels) {
                self.hd_pending.remove(&loaded.id);
                if let Some(hd) = &self.hd {
                    hd.taken(held);
                }
                self.fall_back_to_built(loaded.id, loaded.original, loaded.fallback);
                continue;
            }
            let size: usize = texture.levels.iter().map(|l| l.len().div_ceil(16) * 16).sum();
            // Past what the copies may take of the card's memory, the original stays.
            let replaced = self.hd_held.get(&loaded.id).copied().unwrap_or(0);
            if self.hd_held_total.saturating_sub(replaced) + hd_bytes + size > self.hd_cap {
                if !self.hd_capped_said {
                    self.hd_capped_said = true;
                    eprintln!(
                        "[render] the HD copies have reached {} MiB of the graphics card's memory: textures past it keep their originals (SB4_HD_MEMORY sets another figure, in MiB)",
                        self.hd_cap >> 20
                    );
                }
                self.hd_pending.remove(&loaded.id);
                if let Some(hd) = &self.hd {
                    hd.taken(held);
                }
                continue;
            }
            if !hd_now.is_empty() && (hd_bytes + own + size > HD_UPLOAD_BUDGET || hd_now.len() >= HD_UPLOADS_PER_FRAME) {
                self.hd_ready.push_front(Loaded { id: loaded.id, picture: Some(texture), original: loaded.original, fallback: loaded.fallback });
                break;
            }
            // It leaves the loader's hands here: the loading threads may read that much more.
            if let Some(hd) = &self.hd {
                hd.taken(held);
            }
            self.hd_pending.remove(&loaded.id);
            hd_bytes += size;
            hd_now.push((loaded.id, texture, loaded.original, loaded.fallback));
        }
        let mut textures = frame.uploads.iter().map(|u| u.rgba.len().div_ceil(16) * 16).sum::<usize>() + hd_bytes;
        let staging_from = Instant::now();
        if textures + geometry > 0
            && let Err(e) = self.ensure_staging(f, (textures + geometry) as u64)
        {
            // A larger copy is optional, and the one copy a frame always takes can be large:
            // without room to stage it the frame goes on with the textures as they are.
            if hd_now.is_empty() {
                return Err(e);
            }
            eprintln!("[render] no room to put {} larger texture copies in place ({e}); keeping the originals", hd_now.len());
            for (id, _, original, fallback) in hd_now.drain(..) {
                self.fall_back_to_built(id, original, fallback);
            }
            textures -= hd_bytes;
            hd_bytes = 0;
            if textures + geometry > 0 {
                self.ensure_staging(f, (textures + geometry) as u64)?;
            }
        }
        if !frame.uploads.is_empty() || !hd_now.is_empty() {
            // (A frame of the theater room's may put the game's larger copies in place, between two
            // pictures of one of the game's frames.)
            self.epoch += 1;
        }
        if frame.uploads.is_empty() && hd_now.is_empty() {
            return Ok(0);
        }
        if let Some(log) = self.log.as_mut() {
            log.now.uploads += frame.uploads.len() as u32;
            log.now.upload_bytes += frame.uploads.iter().map(|u| u.rgba.len() as u64).sum::<u64>();
            log.now.hd_uploads += hd_now.len() as u32;
            log.now.hd_bytes += hd_bytes as u64;
        }
        let images_from = Instant::now();
        let d = self.gpu.device.clone();
        let cmd = self.frames[f].cmd;
        let mut offset = 0usize;
        // What goes into the staging buffer, copied all together once the commands are recorded.
        let mut copies: Vec<(usize, &[u8])> = Vec::new();
        for up in &frame.uploads {
            copies.push((offset, &up.rgba));
            let extent = vk::Extent2D { width: up.width.max(1), height: up.height.max(1) };
            let image = self.gpu.create_image(
                &mut self.alloc,
                COLOR_FORMAT,
                extent,
                up.levels.max(1),
                vk::ImageUsageFlags::SAMPLED | vk::ImageUsageFlags::TRANSFER_DST,
                vk::ImageAspectFlags::COLOR,
            )?;
            let dst = (vk::ImageLayout::TRANSFER_DST_OPTIMAL, vk::PipelineStageFlags2::COPY, vk::AccessFlags2::TRANSFER_WRITE);
            barrier(
                &d,
                cmd,
                image.image,
                vk::ImageAspectFlags::COLOR,
                (vk::ImageLayout::UNDEFINED, vk::PipelineStageFlags2::NONE, vk::AccessFlags2::NONE),
                dst,
            );
            let mut regions = Vec::new();
            let mut level_offset = offset;
            for level in 0..up.levels.max(1) {
                let (w, h) = ((extent.width >> level).max(1), (extent.height >> level).max(1));
                regions.push(
                    vk::BufferImageCopy::default()
                        .buffer_offset(level_offset as u64)
                        .image_subresource(
                            vk::ImageSubresourceLayers::default().aspect_mask(vk::ImageAspectFlags::COLOR).mip_level(level).layer_count(1),
                        )
                        .image_extent(vk::Extent3D { width: w, height: h, depth: 1 }),
                );
                level_offset += (w * h * 4) as usize;
            }
            unsafe { d.cmd_copy_buffer_to_image(cmd, self.frames[f].staging.buffer, image.image, dst.0, &regions) };
            barrier(&d, cmd, image.image, vk::ImageAspectFlags::COLOR, dst, Self::shader_read());
            if let Some(old) = self.textures.insert(up.id, image) {
                self.frames[f].garbage.push(old);
            }
            // The id now holds the original again, to be sampled as one until a copy replaces it.
            self.unshow_hd(up.id);
            self.copies.remove(&up.id);
            if up.painted_mips != PaintedMips::default() {
                self.painted_mips.insert(up.id, up.painted_mips);
                self.painted_levels.insert(up.id, up.levels.max(1));
            } else {
                self.painted_mips.remove(&up.id);
                self.painted_levels.remove(&up.id);
            }
            offset += up.rgba.len().div_ceil(16) * 16;
            // A painted level is shown where the console shows it, however large the picture:
            // its copy, four times as fine, is finer than the screen's pixels in a small picture
            // and would shimmer there, so a small picture keeps the game's own. (Settled as
            // the texture is uploaded: a picture made larger or smaller afterwards keeps what
            // its textures have until they are uploaded anew. One more thing unfinished here.)
            let too_fine = up.painted_mips.any() && self.efb_scale.iter().any(|scale| *scale < PAINTED_HD_SCALE);
            if let (Some(copy), Some(hd), false) = (up.hd, &self.hd, too_fine) {
                hd.request(up.id, copy, (up.width, up.height), pack.clone());
                self.hd_pending.insert(up.id);
            }
        }
        for (id, texture, original, fallback) in &hd_now {
            let id = *id;
            use sb4_hd::community::Format;
            let format = match texture.format {
                Format::Bc1 => vk::Format::BC1_RGBA_UNORM_BLOCK,
                Format::Bc2 => vk::Format::BC2_UNORM_BLOCK,
                Format::Bc3 => vk::Format::BC3_UNORM_BLOCK,
                Format::Bc7 => vk::Format::BC7_UNORM_BLOCK,
                Format::Rgba8 => COLOR_FORMAT,
            };
            // An HD copy is optional: one this GPU cannot hold leaves the original in place.
            let largest = self.gpu.limits.max_image_dimension2_d;
            if texture.width > largest || texture.height > largest || texture.levels.is_empty() {
                eprintln!("[render] an HD texture of {}x{} is too large for this GPU; keeping the original", texture.width, texture.height);
                self.fall_back_to_built(id, *original, *fallback);
                continue;
            }
            if self.painted_levels.contains_key(&id) && tex_log() {
                eprintln!("[hd] a copy of painted levels is shown: {}x{}, {} levels", texture.width, texture.height, texture.levels.len());
            }
            let extent = vk::Extent2D { width: texture.width, height: texture.height };
            let image = match self.gpu.create_image(
                &mut self.alloc,
                format,
                extent,
                texture.levels.len() as u32,
                vk::ImageUsageFlags::SAMPLED | vk::ImageUsageFlags::TRANSFER_DST,
                vk::ImageAspectFlags::COLOR,
            ) {
                Ok(image) => image,
                Err(e) => {
                    eprintln!("[render] an HD texture could not be created ({e}); keeping the original");
                    self.fall_back_to_built(id, *original, *fallback);
                    continue;
                }
            };
            let dst = (vk::ImageLayout::TRANSFER_DST_OPTIMAL, vk::PipelineStageFlags2::COPY, vk::AccessFlags2::TRANSFER_WRITE);
            barrier(
                &d,
                cmd,
                image.image,
                vk::ImageAspectFlags::COLOR,
                (vk::ImageLayout::UNDEFINED, vk::PipelineStageFlags2::NONE, vk::AccessFlags2::NONE),
                dst,
            );
            let mut regions = Vec::new();
            for (level, bytes) in texture.levels.iter().enumerate() {
                let (w, h) = texture.level_dims(level);
                copies.push((offset, bytes));
                regions.push(
                    vk::BufferImageCopy::default()
                        .buffer_offset(offset as u64)
                        .image_subresource(
                            vk::ImageSubresourceLayers::default()
                                .aspect_mask(vk::ImageAspectFlags::COLOR)
                                .mip_level(level as u32)
                                .layer_count(1),
                        )
                        .image_extent(vk::Extent3D { width: w, height: h, depth: 1 }),
                );
                offset += bytes.len().div_ceil(16) * 16;
            }
            unsafe { d.cmd_copy_buffer_to_image(cmd, self.frames[f].staging.buffer, image.image, dst.0, &regions) };
            barrier(&d, cmd, image.image, vk::ImageAspectFlags::COLOR, dst, Self::shader_read());
            if let Some(old) = self.textures.insert(id, image) {
                self.frames[f].garbage.push(old);
            }
            self.hd_shown.insert(id, crate::hd::lod_shift(*original, (texture.width, texture.height)));
            let size: usize = texture.levels.iter().map(|l| l.len().div_ceil(16) * 16).sum();
            self.hd_held_total = self.hd_held_total - self.hd_held.insert(id, size).unwrap_or(0) + size;
        }
        let write_from = Instant::now();
        self.frames[f].staging.write_many(&copies);
        // `SB4_TEX_LOG`: where the time of a slow frame's uploads went.
        let took = started.elapsed();
        if took > Duration::from_millis(20) && tex_log() {
            let ms = |d: Duration| d.as_secs_f64() * 1000.0;
            eprintln!(
                "[render] {} textures ({} KiB) took {:.1} ms: before {:.1}, staging room {:.1}, images {:.1}, writing {:.1}",
                frame.uploads.len() + hd_now.len(),
                textures >> 10,
                ms(took),
                ms(staging_from - started),
                ms(images_from - staging_from),
                ms(write_from - images_from),
                ms(write_from.elapsed()),
            );
        }
        Ok(textures)
    }

    /// The player's texture pack from this frame on, given while the game runs (see
    /// `Frame::texture_pack`, the game's frames only): the game's textures are decided anew
    /// with it, and copies asked for under the one before and not yet in place are read from
    /// that one and passed over when they come (their textures are let go of).
    fn use_texture_pack(&mut self, pack: Option<Arc<sb4_hd::community::Pack>>) {
        if pack.is_some() {
            self.start_hd_loader();
        }
        if let Some(pack) = &pack {
            eprintln!("[render] texture pack: {} textures from {}", pack.len(), pack.folder().display());
        }
        self.settings.texture_pack = pack;
    }

    /// Reads HD copies from now on, if nothing did (no pack at all when the game started).
    fn start_hd_loader(&mut self) {
        if self.hd.is_none() {
            self.hd = Some(HdLoader::new(self.settings.hd_pack.clone(), self.gpu.bc7, self.gpu.limits.max_image_dimension2_d));
            self.ahead.set_extra(HD_UPLOAD_BUDGET as u64);
        }
    }

    /// Texture `id` shows no copy any more (its image is let go of, or holds something else).
    fn unshow_hd(&mut self, id: u64) {
        self.hd_shown.remove(&id);
        if let Some(size) = self.hd_held.remove(&id) {
            self.hd_held_total -= size;
        }
    }

    /// A picture of the player's pack was read but cannot be shown (the GPU did not take it):
    /// the texture is to show the built pack's copy instead, as it would without the picture,
    /// when the built pack has one (`fallback`, see [`Loaded::fallback`]). Else it keeps its
    /// original.
    fn fall_back_to_built(&mut self, id: u64, original: (u32, u32), fallback: Option<u64>) {
        if let (Some(key), Some(hd)) = (fallback, &self.hd)
            && self.textures.contains_key(&id)
        {
            hd.request(id, sb4_gx::frame::HdCopy::Built(key), original, None);
            self.hd_pending.insert(id);
        }
    }

    /// Makes frame slot `f`'s staging buffer hold `bytes`, with the one made ahead if there is one.
    fn ensure_staging(&mut self, f: usize, bytes: u64) -> Result<()> {
        if bytes > STAGING_KEEP {
            self.frames[f].staged = Instant::now();
        }
        // A very large staging buffer, made for a rare large copy (a big picture of the player's
        // pack is up to `MAX_TEXELS` with its levels), is not kept for frames that need far less.
        let shrink = self.frames[f].staging.size > STAGING_KEPT && (1..=STAGING_KEPT / 4).contains(&bytes);
        if shrink {
            if tex_log() {
                eprintln!("[render] frame slot {f} lets go of {} MiB of staging", self.frames[f].staging.size >> 20);
            }
            self.gpu.destroy_host_buffer(&mut self.frames[f].staging);
        }
        if self.frames[f].staging.size >= bytes {
            return Ok(());
        }
        // A buffer being made ahead is for a large frame on its way: a shrinking slot leaves it be.
        match if shrink { None } else { self.ahead.take(bytes) } {
            Some(made) => {
                self.gpu.destroy_host_buffer(&mut self.frames[f].staging);
                self.frames[f].staging = made;
            }
            None => {
                self.gpu.ensure_host_buffer(&mut self.frames[f].staging, bytes, vk::BufferUsageFlags::TRANSFER_SRC)?;
            }
        }
        self.ahead.set_capacity(self.frames.iter().map(|p| p.staging.size).min().unwrap_or(0));
        Ok(())
    }

    /// Records making the frame's new kept geometry: copies into the heap's buffers from the
    /// staging buffer, after `offset` bytes of it (taken by the textures).
    fn upload_geometry(&mut self, frame: &Frame, f: usize, mut offset: usize) -> Result<()> {
        if frame.geometry_uploads.is_empty() {
            return Ok(());
        }
        let d = self.gpu.device.clone();
        let cmd = self.frames[f].cmd;
        let mut copies: Vec<(vk::Buffer, vk::BufferCopy)> = Vec::new();
        for up in &frame.geometry_uploads {
            let vertices = (up.vertices.len() / VERTEX_SIZE) as u64;
            let indices = up.indices.len() as u64;
            let (vertex_arena, first_vertex) =
                Heap::place(&self.gpu, &mut self.heap.vertex, vertices, HEAP_VERTICES, VERTEX_SIZE as u64, GEOMETRY_USE | vk::BufferUsageFlags::VERTEX_BUFFER)?;
            let (index_arena, first_index) =
                Heap::place(&self.gpu, &mut self.heap.index, indices, HEAP_INDICES, 4, GEOMETRY_USE | vk::BufferUsageFlags::INDEX_BUFFER)?;
            let index_bytes: &[u8] = unsafe { std::slice::from_raw_parts(up.indices.as_ptr().cast(), up.indices.len() * 4) };
            let staging = &mut self.frames[f].staging;
            staging.write(offset, &up.vertices);
            copies.push((
                self.heap.vertex[vertex_arena].buffer,
                vk::BufferCopy { src_offset: offset as u64, dst_offset: first_vertex * VERTEX_SIZE as u64, size: up.vertices.len() as u64 },
            ));
            offset += up.vertices.len();
            staging.write(offset, index_bytes);
            copies.push((
                self.heap.index[index_arena].buffer,
                vk::BufferCopy { src_offset: offset as u64, dst_offset: first_index * 4, size: index_bytes.len() as u64 },
            ));
            offset += index_bytes.len();
            let placement = Placement {
                vertex_arena,
                first_vertex: first_vertex as u32,
                vertices: vertices as u32,
                index_arena,
                first_index: first_index as u32,
                indices: indices as u32,
            };
            if let Some(old) = self.heap.placed.insert(up.id, placement) {
                self.frames[f].geometry_garbage.push(old);
            }
        }
        for (buffer, region) in copies {
            unsafe { d.cmd_copy_buffer(cmd, self.frames[f].staging.buffer, buffer, &[region]) };
        }
        let written = [vk::MemoryBarrier2::default()
            .src_stage_mask(vk::PipelineStageFlags2::COPY)
            .src_access_mask(vk::AccessFlags2::TRANSFER_WRITE)
            .dst_stage_mask(vk::PipelineStageFlags2::VERTEX_ATTRIBUTE_INPUT | vk::PipelineStageFlags2::INDEX_INPUT)
            .dst_access_mask(vk::AccessFlags2::VERTEX_ATTRIBUTE_READ | vk::AccessFlags2::INDEX_READ)];
        unsafe { d.cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().memory_barriers(&written)) };
        Ok(())
    }

    /// Begins drawing into the render target; with motion vectors this frame, into theirs too,
    /// cleared first if `first` (the frame's first drawing).
    fn begin_efb(&self, cmd: vk::CommandBuffer, first: bool) {
        let attachment = |view: vk::ImageView, load: vk::AttachmentLoadOp| {
            vk::RenderingAttachmentInfo::default()
                .image_view(view)
                .image_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)
                .load_op(load)
                .store_op(vk::AttachmentStoreOp::STORE)
        };
        let motion_load = if first { vk::AttachmentLoadOp::CLEAR } else { vk::AttachmentLoadOp::LOAD };
        let mut color = vec![attachment(self.efb_color.view, vk::AttachmentLoadOp::LOAD)];
        if let (true, Some(motion)) = (self.motion_on, &self.motion) {
            color.extend(motion.images().map(|image| attachment(image.view, motion_load)));
        }
        let depth = vk::RenderingAttachmentInfo::default()
            .image_view(self.efb_depth.view)
            .image_layout(vk::ImageLayout::DEPTH_ATTACHMENT_OPTIMAL)
            .load_op(vk::AttachmentLoadOp::LOAD)
            .store_op(vk::AttachmentStoreOp::STORE);
        let info = vk::RenderingInfo::default()
            .render_area(vk::Rect2D { offset: vk::Offset2D::default(), extent: self.efb_extent() })
            .layer_count(1)
            .color_attachments(&color)
            .depth_attachment(&depth);
        // (The clear values: no motion, full trust.)
        let d = &self.gpu.device;
        unsafe {
            d.cmd_begin_rendering(cmd, &info);
            d.cmd_set_front_face(cmd, vk::FrontFace::CLOCKWISE);
        }
    }

    /// Copies the render target's depth into [`Renderer::scene_depth`]. Outside a render pass.
    fn save_depth(&mut self, cmd: vk::CommandBuffer, f: usize) {
        let depth = vk::ImageAspectFlags::DEPTH;
        let extent = self.efb_depth.extent;
        if self.scene_depth.as_ref().is_none_or(|s| s.extent != extent) {
            use vk::ImageUsageFlags as U;
            let made = self.gpu.create_image(&mut self.alloc, DEPTH_FORMAT, extent, 1, U::DEPTH_STENCIL_ATTACHMENT | U::TRANSFER_DST | U::TRANSFER_SRC | U::SAMPLED, depth);
            let Ok(made) = made else { return };
            self.frames[f].garbage.extend(self.scene_depth.replace(made));
        }
        let Some(saved) = &self.scene_depth else { return };
        let d = &self.gpu.device;
        let from = (vk::ImageLayout::TRANSFER_SRC_OPTIMAL, vk::PipelineStageFlags2::ALL_TRANSFER, vk::AccessFlags2::TRANSFER_READ);
        let to = (vk::ImageLayout::TRANSFER_DST_OPTIMAL, vk::PipelineStageFlags2::ALL_TRANSFER, vk::AccessFlags2::TRANSFER_WRITE);
        // (What the pictures before did with it is done first; its old content is not kept.)
        let old = (vk::ImageLayout::UNDEFINED, vk::PipelineStageFlags2::ALL_COMMANDS, vk::AccessFlags2::NONE);
        barrier(d, cmd, self.efb_depth.image, depth, Self::depth_attachment(), from);
        barrier(d, cmd, saved.image, depth, old, to);
        let layers = vk::ImageSubresourceLayers::default().aspect_mask(depth).layer_count(1);
        let whole = vk::ImageCopy::default().src_subresource(layers).dst_subresource(layers).extent(vk::Extent3D { width: extent.width, height: extent.height, depth: 1 });
        unsafe { d.cmd_copy_image(cmd, self.efb_depth.image, from.0, saved.image, to.0, &[whole]) };
        barrier(d, cmd, self.efb_depth.image, depth, from, Self::depth_attachment());
        // (Left as the render target's own is, so that the one stands for the other.)
        barrier(d, cmd, saved.image, depth, to, Self::depth_attachment());
        self.depth_saved = true;
    }

    /// Renders one frame and shows its display copy, if it has one.
    pub fn render(&mut self, frame: &Frame) -> Result<()> {
        self.render_blended(frame, None, true)
    }

    /// Renders a frame, or the same frame again (with `blended`, its draws' register blocks
    /// put part of the way from the frame before: see [`Blend`]), and if `show`, shows its
    /// display copy, if it has one.
    /// A frame's new textures are made the first time it is drawn; it must be drawn once, shown
    /// or not, before the next frame, whose draws may use its copies.
    pub fn render_blended(&mut self, frame: &Frame, blended: Option<&dyn Blend>, show: bool) -> Result<()> {
        self.send_metadata();
        self.render_pass(frame, blended, show, Pass::Game)
    }

    /// Whether frames are drawn with motion vectors (an upscaler is on, on the window).
    fn motion_wanted(&self) -> bool {
        self.upscale.is_some() && self.picture_size.is_none()
    }

    /// Whether the window should give each frame its draws' register blocks in the picture
    /// shown before (see [`Renderer::set_motion`]): for the upscaler, or the path tracer's
    /// denoiser.
    pub fn wants_motion(&self) -> bool {
        self.motion_wanted() || self.tracing_wanted()
    }

    /// Whether the game's 3D scenes are path traced (on, the card traces rays, on the window).
    fn tracing_wanted(&self) -> bool {
        self.settings.path_tracing.on && self.gpu.ray_tracing.is_some() && self.picture_size.is_none() && !self.trace_broken
    }

    /// What a game picture has cost lately, in milliseconds (an average over the last ten or
    /// so): the graphics card's time for one, or the drawing thread's for one shown, waits for
    /// the card included, where that is longer (as for a picture between game frames, whose
    /// traced scene is found and laid out anew). Where the card's time is measured: while the
    /// scene is path traced, the overlay times the card or the frame log is written; `None`
    /// otherwise.
    pub fn picture_cost(&self) -> Option<f32> {
        let gpu = self.gpu_ms?;
        // (Where the pictures between are not traced, they cost a fraction of one that is: of three
        // pictures, one is.)
        if self.traces_some() {
            return Some((gpu + 2.0 * self.between_ms.unwrap_or(gpu * 0.25)) / 3.0);
        }
        // (Where every picture shown is traced, two are a game frame, and the one drawn for its
        // copies alone is not: see `traces_every`.)
        if self.traces_every() {
            return Some((2.0 * gpu + self.between_ms.unwrap_or(gpu * 0.25)) / 3.0);
        }
        Some(gpu.max(self.picture_ms.unwrap_or(0.0)))
    }

    /// Whether the scene is path traced for every picture shown, where none goes between two by
    /// the light of the last (see [`Renderer::traces_some`]: with no upscaler, say): the window
    /// shows one between each two of the game's frames, and the game's frame drawn for its copies
    /// alone, unshown, is lit by the last light (see `trace_scene`).
    /// (Shown as fast as the card made them, three of a game frame's pictures were traced, at
    /// 5.2 ms each on an RTX 5090 at the user's settings: they did not fit, and frames between
    /// were left for good.)
    pub fn traces_every(&self) -> bool {
        self.tracing_wanted() && !self.generates_frames() && !self.traces_some()
    }

    /// Whether the scene is path traced, and not for every picture: those between two the upscaler
    /// makes are lit by the light of the last (see [`Upscale::plan`]). With DLSS Ray Reconstruction
    /// too, whose pictures between are the last it made, moved on, as any upscaler's are: it is
    /// given only those traced for it. (Each traced, 7.5 ms a picture on an RTX 5090 at 5120 by
    /// 2160, it had no frames between at all.)
    pub fn traces_some(&self) -> bool {
        self.tracing_wanted() && self.motion_wanted() && !self.generates_frames() && self.upscale.as_ref().is_some_and(Upscale::can_go_between)
    }

    /// Whether DLSS Ray Reconstruction denoises the light traced.
    fn reconstructs(&self) -> bool {
        self.settings.path_tracing.ray_reconstruction && self.tracing_wanted() && self.upscale.as_ref().is_some_and(Upscale::denoises)
    }

    /// What the Vulkan setup came to, one thing a line, for the macOS GPU probe: then the
    /// swapchain made again with low latency off and on, each with vsync on and off, saying what
    /// each came to (its images, the layer's drawable count, the present the next frame waits for).
    #[cfg(target_os = "macos")]
    pub(crate) fn probe_report(mut self) -> Vec<String> {
        let yes = |on: bool| if on { "yes" } else { "no" };
        let (format, mode, extent) = match &self.swapchain {
            Some(sc) => (format!("{:?} ({:?})", sc.format, sc.signal), format!("{:?}", sc.mode), format!("{}x{}", sc.extent.width, sc.extent.height)),
            None => ("none".into(), "none".into(), "none".into()),
        };
        let mut lines = vec![
            format!("device: {}", self.gpu.device_name),
            format!("present mode: {mode}"),
            format!("format: {format}"),
            format!("swapchain: {extent}"),
            #[cfg(target_os = "macos")]
            format!("layer: {:?}", self.gpu.layer_state()),
            format!("logic operations: {}", yes(self.gpu.logic_op)),
            format!("sampler LOD bias: {}", yes(self.gpu.sampler_lod_bias)),
            format!("BC textures: {}", yes(self.gpu.bc7)),
            format!("ray tracing: {}", yes(self.has_ray_tracing())),
            format!("present wait: {}", yes(self.gpu.present_wait.is_some())),
            format!("low latency offered: {}", yes(self.has_reflex())),
        ];
        for reflex in [sb4_settings::Reflex::Off, sb4_settings::Reflex::On] {
            for vsync in [sb4_settings::Vsync::On, sb4_settings::Vsync::Off] {
                self.settings.reflex = reflex;
                self.settings.vsync = vsync;
                let made = self.recreate_swapchain().map(|()| self.swapchain.as_ref().map(|sc| (sc.images.len(), sc.mode, sc.presented, sc.just_in_time)));
                let what = match made {
                    Ok(Some((images, mode, presented, lean))) => {
                        let next = present_to_wait_for(presented + 5, vsync.refreshes(), false, lean);
                        format!(
                            "{images} images, {mode:?}, layer maximumDrawableCount {}, just in time {}, after present {} waits for {}",
                            self.gpu.layer_drawable_count(),
                            yes(lean),
                            presented + 5,
                            next.map_or("none".to_string(), |id| format!("present {id}")),
                        )
                    }
                    Ok(None) => "no swapchain".into(),
                    Err(e) => format!("failed: {e}"),
                };
                lines.push(format!("low latency {}, vsync {}: {what}", reflex.label().to_lowercase(), vsync.label().to_lowercase()));
            }
        }
        lines
    }

    /// Whether the graphics card traces rays, so the game's scenes can be path traced.
    pub fn has_ray_tracing(&self) -> bool {
        self.gpu.ray_tracing.is_some()
    }

    /// The settings menu: path tracing, from the next frame.
    pub fn set_path_tracing(&mut self, tracing: PathTracing) {
        if self.settings.path_tracing != tracing {
            eprintln!(
                "[render] path tracing {}",
                if tracing.on { format!("on, {} bounces", tracing.bounces) } else { "off".into() }
            );
            if !tracing.on {
                self.trace_cut = true;
            }
            self.settings.path_tracing = tracing;
            if tracing.on {
                self.make_ahead();
            }
        }
    }

    /// With an upscaler on: the draws' register blocks in the picture shown before, for the next
    /// frame drawn, a command each (their words follow the frame's own in the extra words given
    /// with it); `None`, or `reset`, where they are not known and the upscaler is to forget the
    /// pictures before (a cut, a first picture).
    /// The list is taken, not copied: `before` is left with an empty one, to be filled again.
    pub fn set_motion(&mut self, before: Option<&mut Vec<Blocks>>, reset: bool) {
        if !self.wants_motion() {
            return;
        }
        self.trace_cut |= reset || before.is_none();
        let mut kept = self.motion_before.take().unwrap_or_else(|| std::mem::take(&mut self.motion_spare));
        kept.clear();
        self.motion_reset |= reset || before.is_none();
        match before {
            Some(before) => {
                std::mem::swap(&mut kept, before);
                self.motion_before = Some(kept);
            }
            None => self.motion_spare = kept,
        }
    }

    /// With an upscaler on: the next picture shown may be the last upscaled one moved on, where
    /// pictures come more often than the screen shows them (see `Upscale::plan`). Its motion
    /// (see [`Renderer::set_motion`]) is then from the last upscaled picture, not from the last one
    /// shown: whether the one just shown is that, [`Renderer::upscaled_last`] says.
    pub fn allow_between(&mut self) {
        self.between_allowed = true;
    }

    /// Waits until the graphics card is done with the picture whose place the next one takes, as
    /// drawing it begins with. For whoever chooses the moment it shows: chosen after this, that
    /// is as late as it can be, and as far from the one before as the card is.
    pub fn wait_for_place(&mut self) {
        let waiting = Instant::now();
        self.turn_to(Stage::Card);
        // (What goes wrong here does again as the picture is drawn, and is told then.)
        let _ = unsafe { self.gpu.device.wait_for_fences(&[self.frames[self.current].fence], true, u64::MAX) };
        self.turn_to(Stage::Waiting);
        self.waited_for_place += waiting.elapsed();
    }

    /// An upscaler waits for the window to keep its size (see `Upscale::settled`): the picture is to
    /// be drawn again, also where nothing in it has changed.
    pub fn upscaler_waits(&self) -> bool {
        self.upscale.as_ref().is_some_and(Upscale::waits)
    }

    /// The picture is about to be drawn again for [`Renderer::upscaler_waits`], which is so again
    /// after it only if the upscaler still waits.
    pub fn upscaler_tried_again(&mut self) {
        if let Some(upscale) = &mut self.upscale {
            upscale.tried_again();
        }
    }

    /// The picture shown last is the one the next one's motion is from: it went through the
    /// upscaler, or there is none.
    pub fn upscaled_last(&self) -> bool {
        self.upscaled_last
    }

    /// Development aid (`SB4_DUMP_MOTION`): records the copy of the upscaler's last motion
    /// vectors and mask into their readback buffer, and returns their size.
    fn read_motion(&mut self, cmd: vk::CommandBuffer) -> Result<Option<vk::Extent2D>> {
        let (Some(buffer), Some(upscale)) = (&mut self.motion_dump, &self.upscale) else { return Ok(None) };
        let Some([motion, reactive]) = upscale.motion_inputs() else { return Ok(None) };
        let extent = motion.extent;
        let n = u64::from(extent.width) * u64::from(extent.height);
        self.gpu.ensure_host_buffer(buffer, n * 5, vk::BufferUsageFlags::TRANSFER_DST)?;
        for (image, offset) in [(motion, 0), (reactive, n * 4)] {
            let region = vk::BufferImageCopy::default()
                .buffer_offset(offset)
                .image_subresource(vk::ImageSubresourceLayers::default().aspect_mask(vk::ImageAspectFlags::COLOR).layer_count(1))
                .image_extent(vk::Extent3D { width: extent.width, height: extent.height, depth: 1 });
            unsafe { self.gpu.device.cmd_copy_image_to_buffer(cmd, image.image, vk::ImageLayout::TRANSFER_SRC_OPTIMAL, buffer.buffer, &[region]) };
        }
        Ok(Some(extent))
    }

    /// With an upscaler: the picture it builds at `output`'s size from the `src` region of
    /// `picture` (ready to be copied from) and the pictures before, ready to be copied from, and
    /// its region. Called outside a render pass.
    fn upscale_picture(&mut self, cmd: vk::CommandBuffer, f: usize, picture: vk::Image, src: vk::Rect2D, output: vk::Extent2D) -> Result<Option<(vk::Image, vk::Rect2D)>> {
        // (Traced for DLSS Ray Reconstruction, with neutral guides till the tracer is ready: see
        // `trace_frame`.)
        let wants_denoise = self.settings.path_tracing.ray_reconstruction && self.tracing_wanted();
        let (Some(upscale), Some(motion), true) = (&mut self.upscale, &self.motion, self.motion_on) else { return Ok(None) };
        if output.width == 0 || output.height == 0 {
            return Ok(None);
        }
        let now = Instant::now();
        // (No more than a tenth of a second: after a menu, a load or a window moved, frame
        // generation would pace its pictures by the gap.)
        let since = upscale.last.map(|t| now.duration_since(t).as_secs_f32() * 1000.0);
        let frame_time = since.map_or(1000.0 / 60.0, |ms| ms.min(100.0));
        let guides = if self.traced_for_reconstruction { self.tracer.as_ref().and_then(trace::Tracer::guides) } else { None };
        let mut job = upscale::Job { src, output, jitter: upscale.jitter(), reset: false, frame_time, camera: self.camera, guides };
        upscale.wants_denoise = wants_denoise;
        let mut garbage = Vec::new();
        let fitted = upscale.fit(&self.gpu, &mut self.alloc, self.color.format(), &job, &mut garbage);
        self.frames[f].garbage.extend(garbage);
        if let Err(e) = fitted {
            // Shown as it is drawn this time.
            eprintln!("[render] upscaler: {e}");
            return Ok(None);
        }
        // (After `fit`, which forgets the pictures before when it makes the images again.) With
        // frame generation, also after a gap or the settings menu, where it made nothing: from
        // pictures long gone, it made one that was neither.
        let menu = self.overlay.menu_ready();
        let generating = self.framegen.as_ref().is_some_and(|f| f.working(self.swapchain.as_ref()));
        let paused = std::mem::replace(&mut self.generation_paused, menu);
        let gap = since.is_some_and(|ms| ms > 250.0) || paused;
        job.reset = upscale.reset || self.motion_reset || generating && gap;
        let drawn = [Some(&self.efb_color), self.filtered.as_ref()].into_iter().flatten().find(|image| image.image == picture).unwrap_or(&self.efb_color);
        let depth = self.scene_depth.as_ref().filter(|_| self.depth_saved).unwrap_or(&self.efb_depth);
        if !job.reset && src.offset == vk::Offset2D::default() && upscale.goes_between() {
            let mut garbage = Vec::new();
            let fitted = upscale.fit_between(&self.gpu, &mut self.alloc, &mut garbage);
            self.frames[f].garbage.extend(garbage);
            match fitted {
                Ok(()) => {
                    let signal = if self.color == Color::Hdr { 1.0 / hdr::HEADROOM } else { 1.0 };
                    upscale.record_between(&self.gpu, cmd, drawn, depth, motion, src.extent, signal, self.camera.unwrap_or(upscale::SOME_CAMERA));
                    return Ok(upscale.moved().map(|o| (o.image, vk::Rect2D { offset: vk::Offset2D::default(), extent: output })));
                }
                Err(e) => eprintln!("[render] upscaler: {e}"),
            }
        }
        self.motion_reset = false;
        upscale.last = Some(now);
        self.upscaled_last = true;
        self.upscaled_of = self.drawing;
        // Frame generation takes what the upscaler was given, where the picture is on the window.
        let (gpu, framegen, swapchain) = (&self.gpu, &mut self.framegen, &self.swapchain);
        let camera = self.camera.unwrap_or(upscale::SOME_CAMERA);
        let hudless = self.hudless_now;
        // (Nor while the settings menu is drawn over the picture: each time it is drawn again it is
        // a picture of its own, with the menu over pictures between them warped by the world's
        // motion under it.)
        let mut then = |depth, motion, render| {
            if let (Some(framegen), Some(sc), false) = (framegen.as_mut(), swapchain, menu) {
                let (x0, y0, x1, y1) = letterbox(sc.extent.width, sc.extent.height, self.settings.aspect);
                framegen.prepare(gpu, sc, cmd, depth, motion, hudless, render, &job, camera, (x0, y0, x1 - x0, y1 - y0));
            }
        };
        upscale.record(&self.gpu.device, cmd, drawn, depth, motion, &job, &mut then);
        if src.offset == vk::Offset2D::default() {
            let mut garbage = Vec::new();
            upscale.keep_depth(&self.gpu, &mut self.alloc, cmd, depth, src.extent, &mut garbage);
            self.frames[f].garbage.extend(garbage);
        }
        Ok(upscale.output().map(|o| (o.image, vk::Rect2D { offset: vk::Offset2D::default(), extent: output })))
    }

    fn render_pass(&mut self, frame: &Frame, blended: Option<&dyn Blend>, show: bool, pass: Pass) -> Result<()> {
        let result = self.render_pass_now(frame, blended, show, pass);
        self.turn_to(Stage::Waiting);
        result
    }

    fn render_pass_now(&mut self, frame: &Frame, blended: Option<&dyn Blend>, show: bool, pass: Pass) -> Result<()> {
        // (For the frame log, the picture begins with the wait for its place.)
        let waited_before = std::mem::take(&mut self.waited_for_place);
        let entered = Instant::now();
        let entered = entered.checked_sub(waited_before).unwrap_or(entered);
        let game = matches!(pass, Pass::Game);
        // Not while an eye's render target stands in for the game's.
        if self.recreate && game && self.no_display.is_none_or(|(_, tried)| tried.elapsed() >= DISPLAY_RETRY) {
            match self.recreate_swapchain() {
                Ok(()) => {
                    if self.no_display.take().is_some() {
                        eprintln!("[render] the window can be drawn to again");
                    }
                }
                // The display is going through a change (a monitor switched off, a driver being
                // replaced): the game goes on unseen meanwhile, and the surface is made anew.
                // (Not where the render target is gone: there was no room for a new one.)
                Err(e) if self.efb_gone => return Err(e),
                Err(e) => {
                    let now = Instant::now();
                    let since = self.no_display.map_or(now, |(since, _)| since);
                    if self.no_display.is_none() {
                        eprintln!("[render] the window cannot be drawn to just now ({e}); trying again");
                    } else if since.elapsed() >= DISPLAY_GONE && self.picture_size.is_none() {
                        // (In a headset the game is played without the window.)
                        return Err(e);
                    }
                    self.no_display = Some((since, now));
                    (self.recreate, self.surface_lost) = (true, true);
                }
            }
        }
        let d = self.gpu.device.clone();
        let f = self.current;
        self.current = (self.current + 1) % FRAMES_IN_FLIGHT;
        self.overlay.poll(&self.gpu, &mut self.alloc, self.setup_cmd);
        self.collect_pipelines();
        // Another frame than the last one drawn (0 numbers none): its register blocks are its own.
        if frame.number != self.material_frame || frame.number == 0 {
            self.material_cache.clear();
            self.material_frame = frame.number;
        }
        // What the overlay measures: this call's time, less what it spends waiting.
        let measuring = self.overlay.measuring();
        let started = measuring.then(|| Instant::now().checked_sub(waited_before).unwrap_or(entered));
        let mut waited = waited_before;
        // `SB4_TEX_LOG`: when the frame was at each step, for a slow frame's log line.
        let mut marks: Option<Vec<(&'static str, Instant)>> = tex_log().then(|| vec![("start", entered)]);
        let mut mark = |at: &'static str, when: Option<Instant>| {
            if let Some(marks) = marks.as_mut() {
                marks.push((at, when.unwrap_or_else(Instant::now)));
            }
        };
        let waiting = Instant::now();
        self.turn_to(Stage::Card);
        unsafe {
            d.wait_for_fences(&[self.frames[f].fence], true, u64::MAX).map_err(vk_err("wait for frame"))?;
            d.reset_fences(&[self.frames[f].fence]).map_err(vk_err("reset fence"))?;
        }
        self.frames[f].submitted = false;
        self.turn_to(Stage::Recording);
        mark("fence", None);
        let fence_wait = waiting.elapsed();
        if measuring {
            waited += fence_wait;
        }
        self.read_gpu_time(f);
        self.answer_peeks(f);
        // The slot's commands have finished: nothing reads its staging buffer any more.
        if staging_is_spare(self.frames[f].staging.size, entered.saturating_duration_since(self.frames[f].staged)) {
            if tex_log() {
                eprintln!("[render] frame slot {f} lets go of {} MiB of staging, unused for {} s", self.frames[f].staging.size >> 20, STAGING_IDLE.as_secs());
            }
            self.gpu.destroy_host_buffer(&mut self.frames[f].staging);
            self.ahead.set_capacity(self.frames.iter().map(|p| p.staging.size).min().unwrap_or(0));
        }
        for image in std::mem::take(&mut self.frames[f].garbage) {
            self.gpu.destroy_image(&mut self.alloc, &image);
        }
        for placement in std::mem::take(&mut self.frames[f].geometry_garbage) {
            self.heap.release(placement);
        }
        self.overlay.slot_ready(&self.gpu, &mut self.alloc, f)?;
        mark("let go", None);
        let recording = std::time::Instant::now();
        let prepared = if game { self.prepared } else { self.room_prepared };
        let first_time = frame.number != prepared || frame.number == 0;
        if first_time {
            // The game's pack is the renderer's; the VR room's stream keeps the one it was made
            // with, which its own frames say.
            match &frame.texture_pack {
                Some(pack) if game => self.use_texture_pack(pack.clone()),
                Some(pack) => {
                    if pack.is_some() {
                        self.start_hd_loader();
                    }
                    self.room_pack = pack.clone();
                }
                None => {}
            }
            if !frame.evictions.is_empty() || !frame.geometry_evictions.is_empty() {
                self.epoch += 1;
            }
            for id in &frame.evictions {
                for image in [self.textures.remove(id), self.spares.remove(id)].into_iter().flatten() {
                    self.frames[f].garbage.push(image);
                }
                self.hd_pending.remove(id);
                self.unshow_hd(*id);
                self.copies.remove(id);
                self.painted_mips.remove(id);
                self.painted_levels.remove(id);
            }
            for id in &frame.geometry_evictions {
                if let Some(placement) = self.heap.placed.remove(id) {
                    self.frames[f].geometry_garbage.push(placement);
                }
            }
            // The room makes no framebuffer copies, and the game's are for its own frames.
            if game {
                self.copied_this_frame.clear();
            }
        }
        self.copied_in_pass.clear();

        // With an upscaler: motion vectors beside the render target, made at its size.
        self.motion_on = game && self.motion_wanted();
        let efb_extent = self.efb_extent();
        if self.motion_on && self.motion.as_ref().is_none_or(|m| m.motion.extent != efb_extent) {
            self.epoch += 1;
            match MotionTargets::new(&self.gpu, &mut self.alloc, efb_extent) {
                Ok(made) => {
                    if let Some(old) = self.motion.replace(made) {
                        self.frames[f].garbage.extend([old.motion, old.reactive]);
                    }
                }
                Err(e) => {
                    eprintln!("[render] motion vectors: {e}");
                    self.motion_on = false;
                }
            }
        }
        let motion_before = if self.motion_on || self.tracing_wanted() { self.motion_before.take() } else { None };
        // A picture shown with no word of the one before: the upscaler forgets. (A frame drawn
        // only for its copies is not shown, and moves nothing on.)
        if self.motion_on && motion_before.is_none() && show {
            self.motion_reset = true;
        }
        let one_of_many = game && show && std::mem::take(&mut self.between_allowed);
        if game && show {
            // (Frame generation makes its pictures from what the kit is given: each goes through it.)
            // (While path tracing, the pictures between are not traced: they are lit by the light of the
            // last that was, where each surface was then, and then moved on from it as ever. One is
            // traced for each of the game's frames, the first shown of it, or fewer where the card
            // has no time for that. With DLSS Ray Reconstruction too, which makes the pictures traced
            // from their light, as traced: those between are moved on from the last it made, and
            // the light they are drawn by shows only where that had nothing, see `moved.wgsl`.)
            let tracing = self.tracing_wanted();
            let allowed = one_of_many && self.motion_on && !self.motion_reset && !self.generates_frames();
            let times = if self.upscaled_of == frame.number { 3.0 } else { 1.2 };
            let least = if tracing { Duration::from_secs_f32((self.gpu_ms.unwrap_or(0.0) * times / 1000.0).min(0.05)) } else { Duration::ZERO };
            self.drawing = frame.number;
            let (dumping, refresh_rate) = (self.settings.dump.is_some(), self.settings.refresh_rate);
            self.upscaled_last = self.upscale.is_none();
            if let Some(upscale) = &mut self.upscale {
                upscale.plan(allowed && (!dumping || upscale.plans_dumps()), refresh_rate, least);
            }
        }
        self.refresh_upscale_now();

        // Frame data into this frame's buffers, unless they hold it already.
        let index_bytes: &[u8] = unsafe { std::slice::from_raw_parts(frame.indices.as_ptr().cast(), frame.indices.len() * 4) };
        let const_bytes: &[u8] = unsafe { std::slice::from_raw_parts(frame.consts.as_ptr().cast(), frame.consts.len() * 4) };
        let blocks = blended.map(|b| b.blocks());
        let extra_words = blended.map_or(0, |b| b.words());
        {
            let pf = &mut self.frames[f];
            let consts_size = (const_bytes.len() + 4 * (extra_words + JITTER_WORDS)) as u64;
            let replaced = [
                self.gpu.ensure_host_buffer(&mut pf.vertices, frame.vertices.len() as u64, GEOMETRY_USE | vk::BufferUsageFlags::VERTEX_BUFFER)?,
                self.gpu.ensure_host_buffer(&mut pf.indices, index_bytes.len() as u64, GEOMETRY_USE | vk::BufferUsageFlags::INDEX_BUFFER)?,
                self.gpu.ensure_host_buffer(&mut pf.consts, consts_size, vk::BufferUsageFlags::STORAGE_BUFFER)?,
            ];
            if replaced.contains(&true) {
                // (By their addresses: a new buffer may well have the old one's handle.)
                pf.kept = None;
            }
            if pf.holds != frame.number || frame.number == 0 || replaced.contains(&true) {
                pf.vertices.write(0, &frame.vertices);
                pf.indices.write(0, index_bytes);
                pf.consts.write(0, const_bytes);
                pf.holds = frame.number;
            }
            // The blended blocks go straight into the buffer, after the frame's own words.
            if let Some(blend) = blended {
                let blending = self.log.is_some().then(Instant::now);
                blend.fill(pf.consts.words_mut(const_bytes.len(), extra_words));
                if let (Some(log), Some(blending)) = (self.log.as_mut(), blending) {
                    log.blend_us = stats::us(blending.elapsed());
                }
            }
            let [across, down] = self.upscale_now.jitter;
            pf.consts.words_mut(const_bytes.len() + 4 * extra_words, JITTER_WORDS).copy_from_slice(&[across.to_bits(), down.to_bits(), 0, 0]);
            self.jitter_at = (frame.consts.len() + extra_words) as u32;
        }

        let whole = self.frames[f].cmd;
        unsafe {
            d.reset_command_buffer(whole, vk::CommandBufferResetFlags::empty()).map_err(vk_err("reset command buffer"))?;
            d.begin_command_buffer(whole, &vk::CommandBufferBeginInfo::default().flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT))
                .map_err(vk_err("begin command buffer"))?;
        }
        // The overlay times the game's frames; the frame log the theater room's as well.
        // (Timed while path tracing too: the window draws no frames between the game's where
        // they cannot be drawn in time, see `Renderer::picture_cost`.)
        let queries = if game && (self.overlay.timing_gpu() || self.tracing_wanted()) || self.log.is_some() { self.frames[f].queries } else { vk::QueryPool::null() };
        if game && queries == vk::QueryPool::null() {
            self.gpu_ms = None;
        }
        let dump_this = (first_time || self.dump_as.is_some())
            && match pass {
                Pass::Game => self.dumps(frame.picture),
                Pass::Preview => self.settings.dump.is_some(),
                Pass::Eye { .. } => false,
            };
        // HDR: the game's interface's draws, kept apart from its world (where the picture is
        // shown or written out: nothing else reads it). For a frame's first drawing, once its
        // textures are in (they change which are framebuffer copies, which the kinds go by);
        // that keeps no scene.
        let wants_hud = game && (show || dump_this);
        let mut hud = if first_time { Vec::new() } else { self.hud_for(frame, blocks, blended, wants_hud) };
        let mut last_mark = Self::last_mark(&hud, frame);
        // With an upscaler, the interface may be drawn over the upscaled picture instead (see
        // `Split`). A frame's first drawing plans it once its textures are in.
        let mut split = if first_time { None } else { self.plan_split(f, frame, &hud, show && game, &[]) };
        // (A scene is kept only where all the interface marks is marked before it is shown: a
        // mark made after, by a later number, would outweigh the scene's own when it is handed
        // over again.)
        let first_shown = frame.commands.iter().position(|c| matches!(c, Command::Present { .. }));
        let marks_after = last_mark.zip(first_shown).is_some_and(|(mark, shown)| mark > shown);
        // One of the pictures between two game frames: what it draws up to where it is shown is
        // recorded apart, once, and handed over again for those that are drawn alike. (The frame's
        // first drawing has its textures to bring and the game's questions to answer. Nor is one
        // kept while the scene is path traced: each picture's light is traced where its camera is.)
        let key = (one_of_many && !first_time && frame.number != 0 && !marks_after && !self.tracing_wanted() && keeps_scenes(self.settings.dump.is_some()))
            .then(|| SceneKey {
            frame: frame.number,
            blocks: blocks.map_or((0, 0), |b| (b.as_ptr() as usize, b.len())),
            layout: blended.map_or(u32::MAX, Blend::layout),
            epoch: self.epoch,
            buffers: [self.frames[f].vertices.buffer, self.frames[f].indices.buffer, self.frames[f].consts.buffer],
            queries,
            motion: self.motion_on,
            lod_bias: self.upscale_now.bias.to_bits(),
            split,
        });
        let again = key.is_some() && self.frames[f].kept.as_ref().map(|kept| kept.key) == key;
        let scene = key.map(|_| self.frames[f].scene);
        let mut cmd = whole;
        // What is recorded from here on is the scene to keep.
        let mut keeping = None;
        if let (Some(key), Some(scene), false) = (key, scene, again) {
            self.frames[f].kept = None;
            unsafe {
                d.reset_command_buffer(scene, vk::CommandBufferResetFlags::empty()).map_err(vk_err("reset the scene's command buffer"))?;
                d.begin_command_buffer(scene, &vk::CommandBufferBeginInfo::default()).map_err(vk_err("begin the scene's command buffer"))?;
            }
            (cmd, keeping) = (scene, Some(key));
        }
        if queries != vk::QueryPool::null() && !again {
            unsafe { d.cmd_reset_query_pool(cmd, queries, 0, QUERIES) };
            Self::timestamp(&d, cmd, queries, 0);
        }
        self.frames[f].timed = game && queries != vk::QueryPool::null() && !again;
        let (mut draws, mut triangles) = (0u32, 0u64);
        let mut written = false;
        if first_time {
            let geometry: usize = frame.geometry_uploads.iter().map(|u| u.vertices.len() + 4 * u.indices.len()).sum();
            self.turn_to(Stage::Textures);
            let pack = if game { self.settings.texture_pack.clone() } else { self.room_pack.clone() };
            mark("before textures", None);
            let textures = self.upload_textures(frame, f, geometry, pack)?;
            mark("textures", None);
            self.upload_geometry(frame, f, textures)?;
            mark("geometry", None);
            self.turn_to(Stage::Recording);
            hud = self.hud_for(frame, blocks, blended, wants_hud);
            last_mark = Self::last_mark(&hud, frame);
            let asked: &[Peek] = if game && frame.peek_answers.is_some() { &frame.peeks } else { &[] };
            split = self.plan_split(f, frame, &hud, show && game, asked);
            if game {
                self.prepared = frame.number;
            } else {
                self.room_prepared = frame.number;
            }
        }

        // A swapchain image to show the display copy on.
        let mut target = None;
        // The waits for the screen before it (Reflex's sleep, the image): not what the picture
        // costs (see `picture_cost`).
        let mut paced = Duration::ZERO;
        if game && show && frame.commands.iter().any(|c| matches!(c, Command::Present { .. })) {
            // Reflex: the frame starts when the driver says, just in time for the graphics
            // card to take it, so none waits in a queue.
            let sleeping = Instant::now();
            self.reflex_sleep();
            let slept = sleeping.elapsed();
            paced += slept;
            if measuring {
                waited += slept;
            }
            self.reflex_mark(vk::LatencyMarkerNV::SIMULATION_START);
            self.reflex_mark(vk::LatencyMarkerNV::SIMULATION_END);
            self.reflex_mark(vk::LatencyMarkerNV::RENDERSUBMIT_START);
            if let Some(sc) = &self.swapchain {
                let waiting = Instant::now();
                self.turn_to(Stage::Image);
                let acquired = self.gpu.acquire(sc, self.frames[f].acquired);
                self.turn_to(Stage::Recording);
                let image_wait = waiting.elapsed();
                paced += image_wait;
                if measuring {
                    waited += image_wait;
                }
                match acquired {
                    Ok((index, suboptimal)) => {
                        target = Some(index);
                        if suboptimal {
                            self.recreate = true;
                        }
                    }
                    Err(e) => match display_changed(e) {
                        Some(surface_lost) => {
                            self.recreate = true;
                            self.surface_lost |= surface_lost;
                        }
                        None => return Err(format!("acquire swapchain image: {e}")),
                    },
                }
            }
        }

        mark("image", None);
        let mut dumped: Option<(u32, u32, Pixels)> = None;
        let mut motion_dumped: Option<vk::Extent2D> = None;

        // VR: the screen the room is drawn round, with the game's last picture (and the VR
        // options over it while they are open).
        if let (Pass::Eye { screen: Some(out), .. }, Some((kept, extent))) = (pass, self.screen.as_ref().map(|s| (s.image, s.extent))) {
            let origin = vk::Offset2D::default();
            if self.overlay.menu_ready() {
                let (menu, view) = self.menu_screen_for(f, extent)?;
                self.copy_out(cmd, kept, origin, menu, extent, overlay::attachment());
                let canvas = Canvas { image: menu, view, extent, format: COLOR_FORMAT, before: None };
                self.overlay.record_menu(&self.gpu, cmd, f, &canvas)?;
                let to_src = (vk::ImageLayout::TRANSFER_SRC_OPTIMAL, vk::PipelineStageFlags2::ALL_TRANSFER, vk::AccessFlags2::TRANSFER_READ);
                barrier(&d, cmd, menu, vk::ImageAspectFlags::COLOR, overlay::attachment(), to_src);
                self.copy_out(cmd, menu, origin, out, extent, Self::headset_ready());
            } else {
                self.copy_out(cmd, kept, origin, out, extent, Self::headset_ready());
            }
        }
        // The copies the game waits to have back, and where in the buffer each goes: answered
        // by the frame's first drawing.
        let mut reads: Vec<(usize, &CopyRead)> = Vec::new();
        if first_time && game {
            let mut end = 0;
            for command in &frame.commands {
                if let Command::ReadCopy(read) = command {
                    reads.push((end, read));
                    end += read.width as usize * read.height as usize * 4;
                }
            }
            if end > 0 {
                self.gpu.ensure_host_buffer(&mut self.copy_back, end as u64, vk::BufferUsageFlags::TRANSFER_DST)?;
            }
        }
        let mut read_back: Vec<(usize, &CopyRead)> = Vec::new();
        // The pixels the game's code reads of this picture, read by its first drawing as well.
        let mut peeks: &[Peek] = if first_time && game && frame.peek_answers.is_some() { &frame.peeks } else { &[] };
        if !peeks.is_empty() {
            self.gpu.ensure_host_buffer(&mut self.frames[f].peeked, (peeks.len() * PEEK_BYTES) as u64, vk::BufferUsageFlags::TRANSFER_DST)?;
            self.frames[f].peeks = frame.peek_answers.as_ref().map(|answers| (frame.number, peeks.to_vec(), answers.clone()));
        }
        // The drawing before ended by clearing the framebuffer: its clear is done before the sky,
        // the first thing this one draws, not over it.
        if !again {
            barriers(
                &d,
                cmd,
                &[
                    (self.efb_color.image, vk::ImageAspectFlags::COLOR, Self::efb_attachment(), Self::efb_attachment()),
                    (self.efb_depth.image, vk::ImageAspectFlags::DEPTH, Self::depth_attachment(), Self::depth_attachment()),
                ],
            );
        }
        // The motion vectors are cleared as the frame's drawing begins.
        if !again && self.motion_on && let Some(motion) = &self.motion {
            // What was there is not kept: the earlier frame's copies out are done with it first.
            let from = (vk::ImageLayout::UNDEFINED, vk::PipelineStageFlags2::ALL_TRANSFER | vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT, vk::AccessFlags2::NONE);
            let color = vk::ImageAspectFlags::COLOR;
            barriers(&d, cmd, &[(motion.motion.image, color, from, Self::efb_attachment()), (motion.reactive.image, color, from, Self::efb_attachment())]);
        }
        (self.camera, self.camera_at) = (None, None);
        self.depth_saved = false;
        self.camera_words = None;
        self.resolved_since = [None; 2];
        // HDR: the interface's coverage (`hud`, worked out above).
        if !hud.is_empty() {
            self.ensure_cover(cmd);
            // (Not before a scene handed over again: nothing of this picture is marked before it,
            // and what it marks goes by the number it was recorded with, below.)
            if self.cover_dirty && !again {
                self.clear_cover(cmd, false);
            }
            // A scene kept empties its frame's coverage first, each time it is handed over: it
            // marks by the number it was recorded with, and what it marks moves from picture to
            // picture (by the words), so the marks of the picture before would count as well.
            if keeping.is_some() && let Some(cover) = self.cover.get(f) {
                let shaders = (vk::PipelineStageFlags2::FRAGMENT_SHADER, vk::AccessFlags2::SHADER_STORAGE_READ | vk::AccessFlags2::SHADER_STORAGE_WRITE);
                let transfer = (vk::PipelineStageFlags2::ALL_TRANSFER, vk::AccessFlags2::TRANSFER_WRITE);
                buffer_barrier(&d, cmd, cover.buffer, shaders, transfer);
                unsafe { d.cmd_fill_buffer(cmd, cover.buffer, 0, vk::WHOLE_SIZE, 0) };
                buffer_barrier(&d, cmd, cover.buffer, transfer, shaders);
            }
        }
        // Whether this picture goes between two the upscaler makes (see `Upscale::plan`).
        let between = game && !self.motion_reset && self.upscale.as_ref().is_some_and(Upscale::goes_between);
        self.frames[f].between = between || !show;
        // Path tracing: the scene's light, traced before its surfaces are drawn lit by it (no scene
        // is kept while it is: see the key).
        let traced = if game { self.trace_frame(cmd, f, frame, blocks, blended, motion_before.as_deref(), (show || dump_this) && !between) } else { Vec::new() };
        mark("traced", None);
        // Whether the render target is being drawn on (a render pass is open).
        let mut open = !again;
        let mut from = 0;
        // HDR: the number the interface's marks of a scene handed over again were made with, read
        // by the picture it shows (new marks go on with new numbers).
        let mut replayed_tag = None;
        if again && let Some(kept) = &self.frames[f].kept {
            (from, draws, triangles) = (kept.upto, kept.draws, kept.triangles);
            replayed_tag = Some(kept.cover_tag);
            self.depth_saved = kept.depth_saved;
            self.camera = kept.camera_at.and_then(|at| camera_of(&frame.consts, blended, at)).or(kept.camera);
            self.copied_in_pass.extend(&kept.copied);
            if let Some(log) = self.log.as_mut() {
                log.now.draws += draws;
            }
        } else {
            self.begin_efb(cmd, true);
        }
        let mut bound = Bound::default();
        let mut presented = false;
        let mut copied_out = false;
        // Whether something of the world was drawn, with depth, since the depth was last saved.
        let mut world_drawn = false;
        // `SB4_TEX_LOG`: a command that took long is a step of its own in the slow frame's line.
        let mut step: Option<(Instant, &'static str)> = None;
        let steps = tex_log();
        for (i, command) in frame.commands.iter().enumerate().skip(from) {
            if let Some((began, kind)) = step.take()
                && began.elapsed() >= SLOW_STEP
            {
                mark("commands", Some(began));
                mark(kind, None);
            }
            if steps {
                step = Some((Instant::now(), command_kind(command)));
            }
            let shows = matches!(command, Command::Present { .. });
            if shows && let Some(key) = keeping.take() {
                // The scene is whole: the rest is this picture's own.
                unsafe {
                    d.cmd_end_rendering(cmd);
                    d.end_command_buffer(cmd).map_err(vk_err("end the scene's command buffer"))?;
                }
                (cmd, open, bound) = (whole, false, Bound::default());
                // (Not if something it is made from changed as it was recorded.)
                if key.epoch == self.epoch {
                    self.frames[f].kept = Some(KeptScene {
                        key,
                        upto: i,
                        draws,
                        triangles,
                        camera: self.camera,
                        camera_at: self.camera_at,
                        copied: self.copied_in_pass.clone(),
                        cover_tag: self.cover_tag,
                        depth_saved: self.depth_saved,
                        ui: None,
                    });
                }
            }
            if !shows && !open {
                self.begin_efb(cmd, false);
                open = true;
            }
            if peeks.first().is_some_and(|peek| peek.at as usize <= i) {
                let (due, later) = peeks.split_at(peeks.partition_point(|peek| peek.at as usize <= i));
                self.peek(cmd, f, due, frame.peeks.len() - peeks.len());
                peeks = later;
                bound = Bound::default();
            }
            match command {
                Command::Draw(draw) => {
                    // The interface is drawn over the upscaled picture, where there is one.
                    if split.is_some_and(|s| (s.first..s.shown).contains(&i)) && hud.get(i).is_some_and(|&kind| kind != 0) {
                        continue;
                    }
                    draws += 1;
                    self.resolved_since = [None; 2];
                    if draw.topology == Topology::Triangles {
                        triangles += u64::from(draw.index_count / 3);
                    }
                    let draw_blocks = blocks.and_then(|b| b.get(i)).copied().unwrap_or(draw.blocks);
                    // (Where it was is not known: where it is, so it has not moved.)
                    let before = self.motion_on.then(|| motion_before.as_ref().and_then(|b| b.get(i)).copied().unwrap_or(draw_blocks));
                    self.hud_now = hud.get(i).copied().unwrap_or(0);
                    // The scene's depth, for the upscaler, before the game writes over it (see
                    // `Renderer::scene_depth`).
                    if self.motion_on && world_drawn && fills_depth(&draw.state) {
                        unsafe { d.cmd_end_rendering(cmd) };
                        self.save_depth(cmd, f);
                        self.begin_efb(cmd, false);
                        bound = Bound::default();
                        world_drawn = false;
                    }
                    let (blend, depth) = (draw.state.blend, draw.state.depth);
                    world_drawn |= blend >> 3 & 1 != 0 && depth & 1 != 0 && depth >> 4 & 1 != 0;
                    self.draw(cmd, f, draw, draw_blocks, before, (&frame.consts, blended), &mut bound, traced.get(i).copied().unwrap_or(Traced::No))?;
                    self.hud_now = 0;
                }
                Command::Clear(clear) => {
                    self.resolved_since = [None; 2];
                    let Some(rect) = scaled_rect(clear.rect, self.efb_scale, self.efb_extent()) else { continue };
                    let mut attachments = Vec::new();
                    if clear.clear_color || clear.clear_alpha {
                        let mut c = clear.color.map(|v| v as f32 / 255.0);
                        if self.color == Color::Hdr {
                            // The colour channels hold the signal divided down.
                            for v in &mut c[..3] {
                                *v /= hdr::HEADROOM;
                            }
                        }
                        attachments.push(vk::ClearAttachment {
                            aspect_mask: vk::ImageAspectFlags::COLOR,
                            color_attachment: 0,
                            clear_value: vk::ClearValue { color: vk::ClearColorValue { float32: c } },
                        });
                    }
                    if clear.clear_color && self.motion_on {
                        // A new picture: nothing has moved yet.
                        for n in 1..3 {
                            attachments.push(vk::ClearAttachment {
                                aspect_mask: vk::ImageAspectFlags::COLOR,
                                color_attachment: n,
                                clear_value: vk::ClearValue { color: vk::ClearColorValue { float32: [0.0; 4] } },
                            });
                        }
                    }
                    if let Some(depth) = clear.depth {
                        attachments.push(vk::ClearAttachment {
                            aspect_mask: vk::ImageAspectFlags::DEPTH,
                            color_attachment: 0,
                            clear_value: vk::ClearValue { depth_stencil: vk::ClearDepthStencilValue { depth, stencil: 0 } },
                        });
                    }
                    if !attachments.is_empty() {
                        let rects = [vk::ClearRect { rect, base_array_layer: 0, layer_count: 1 }];
                        unsafe { d.cmd_clear_attachments(cmd, &attachments, &rects) };
                    }
                    // What the interface covered there is gone with it.
                    if clear.clear_color && self.cover_dirty {
                        unsafe { d.cmd_end_rendering(cmd) };
                        self.clear_cover(cmd, false);
                        self.begin_efb(cmd, false);
                        bound = Bound::default();
                    }
                }
                Command::Present { source, filter, gamma } => {
                    let Some(src) = scaled_rect(*source, self.efb_scale, self.efb_extent()) else { continue };
                    // Where the picture is in the interface's coverage (the render target's pixels).
                    // (A frame's own buffer is free once its slot is: only a picture marked
                    // after this one in the same frame waits for this one to be shown.)
                    let mut cover = Cover {
                        rect: src,
                        stride: cover_stride(self.efb_extent()),
                        buffer: self.cover.get(f).map(|c| c.buffer),
                        all: hud.get(i).is_some_and(|&k| k != 0),
                        again: last_mark.is_some_and(|last| last > i),
                        beside: [0.0; 2],
                        tag: match replayed_tag {
                            Some(tag) if i == from => tag,
                            _ => self.cover_tag,
                        },
                    };
                    // In VR: an eye's picture goes to the headset, and the game's pictures shown
                    // go to the headset's screen as well as the window.
                    let out = match pass {
                        Pass::Eye { image, .. } => Some((image, src.extent, Self::headset_ready())),
                        Pass::Game if show && self.vr_screen => self.screen_for(f, src.extent)?.map(|s| (s, src.extent, Self::screen_ready())),
                        Pass::Game | Pass::Preview => None,
                    }
                    .filter(|_| !copied_out);
                    // Not shown nor dumped (drawn again only for its copies): nothing reads the
                    // display copy, and the framebuffer stays as it is.
                    let shown_here = target.is_some() && self.swapchain.is_some() && !presented;
                    if !shown_here && out.is_none() && !(dump_this && dumped.is_none()) {
                        continue;
                    }
                    if open {
                        unsafe { d.cmd_end_rendering(cmd) };
                    }
                    let to_src = (vk::ImageLayout::TRANSFER_SRC_OPTIMAL, vk::PipelineStageFlags2::ALL_TRANSFER, vk::AccessFlags2::TRANSFER_READ);
                    let mixed = self.mix_shown_lines && filter.mixes();
                    let plain = !mixed && filter.keeps_brightness() && *gamma == 1.0;
                    let read = if mixed { self.with_filter_lines(src) } else { src };
                    let picture = match self.resolve(cmd, vk::ImageAspectFlags::COLOR, read, to_src) {
                        Some(resolved) => resolved,
                        None => {
                            barrier(&d, cmd, self.efb_color.image, vk::ImageAspectFlags::COLOR, Self::efb_attachment(), to_src);
                            self.efb_color.image
                        }
                    };
                    // What is shown, kept for the headset and written out is the picture as the
                    // copy makes it; the framebuffer itself stays as it is.
                    let picture = if plain { picture } else { self.filter_picture(cmd, f, *source, src, filter, mixed, *gamma)? };
                    // With an upscaler, the picture shown on the window is the one it builds, at
                    // the window's picture's size; otherwise the game's picture.
                    let output = match (shown_here, &self.swapchain) {
                        (true, Some(sc)) if self.motion_on => {
                            let (x0, y0, x1, y1) = letterbox(sc.extent.width, sc.extent.height, self.settings.aspect);
                            Some(vk::Extent2D { width: (x1 - x0).max(0) as u32, height: (y1 - y0).max(0) as u32 })
                        }
                        _ => None,
                    };
                    let upscaled = match output {
                        Some(output) => {
                            let timed = queries != vk::QueryPool::null() && self.log.is_some() && upscale_timer();
                            if timed {
                                Self::timestamp(&d, cmd, queries, 4);
                            }
                            let started = self.log.is_some().then(Instant::now);
                            let apart = split.is_some_and(|s| s.shown == i) || self.overlay.drawing();
                            self.hudless_now = if apart && target.is_some() && !presented { self.hudless_for(f)? } else { None };
                            let upscaled = self.upscale_picture(cmd, f, picture, src, output)?;
                            if let (Some(hudless), Some((picture, rect))) = (self.hudless_now.take(), upscaled) {
                                self.draw_hudless(cmd, hudless, picture, rect)?;
                            }
                            if let (Some(started), Some(log)) = (started, self.log.as_mut()) {
                                log.now.upscale_cpu_us += stats::us(started.elapsed());
                            }
                            // The upscaler has moved on (and may have stopped): any draw after
                            // this takes the next picture's values, as it always has.
                            self.refresh_upscale_now();
                            if timed {
                                Self::timestamp(&d, cmd, queries, 5);
                                self.frames[f].upscale_timed = true;
                            }
                            upscaled
                        }
                        None => None,
                    };
                    // (Development aid: with a dumped frame, its motion vectors too.)
                    if let (Some(_), true) = (upscaled, dump_this) {
                        motion_dumped = self.read_motion(cmd)?;
                    }
                    // The interface, which was left out of the scene, goes over the upscaled
                    // picture (or, if there is none, into the render target after all).
                    let mut upscaled = upscaled;
                    let mut over = false;
                    if let Some(split) = split.filter(|s| s.shown == i) {
                        match upscaled {
                            Some((shown, _)) => {
                                // (Whether the scene is kept for this picture, or was just recorded to be.)
                                let keep = key.is_some() && self.frames[f].kept.as_ref().is_some_and(|kept| Some(kept.key) == key);
                                if let Some((image, rect, tag)) = self.draw_over(cmd, f, shown, *source, split, frame, &hud, blocks, blended, &traced, keep)? {
                                    (upscaled, over) = (Some((image, rect)), true);
                                    cover.rect = rect;
                                    cover.stride = cover_stride(rect.extent);
                                    // (Marked by the number of the picture, or of the scene kept: none by the scene itself.)
                                    cover.tag = tag;
                                }
                            }
                            None if picture == self.efb_color.image => {
                                self.draw_on_efb(cmd, f, frame, split, &hud, blocks, blended, &traced, motion_before.as_deref())?;
                                cover.tag = self.cover_tag;
                            }
                            None => {}
                        }
                    }
                    // (The interface marks pixels of the render target: the lines above and below
                    // mixed into each, and what an upscaler reads around it, are marked there.)
                    if mixed {
                        cover.beside[1] += self.efb_scale[1].max(1.0);
                    }
                    if upscaled.is_some() {
                        cover.beside = cover.beside.map(|v| v + 1.0);
                    }
                    // (Drawn over the picture, nothing but the pixel itself is read.)
                    if over {
                        cover.beside = [0.0; 2];
                    }
                    let (picture, src) = upscaled.unwrap_or((picture, src));
                    if let Some((image, extent, ready)) = out {
                        self.copy_out(cmd, picture, src.offset, image, extent, ready);
                        copied_out = true;
                    }
                    let shown = match (target, &self.swapchain, presented) {
                        (Some(index), Some(sc), false) => Some(Shown {
                            image: sc.images[index as usize],
                            view: sc.views[index as usize],
                            extent: sc.extent,
                            format: sc.format,
                            signal: sc.signal,
                            mode: sc.mode,
                            readable: sc.readable,
                            handed_over: sc.handed_over(),
                        }),
                        _ => None,
                    };
                    if let Some(sc) = shown {
                        if queries != vk::QueryPool::null() {
                            Self::timestamp(&d, cmd, queries, 1);
                        }
                        let (x0, y0, x1, y1) = letterbox(sc.extent.width, sc.extent.height, self.settings.aspect);
                        let facts = Facts {
                            picture: [x0 as f32, y0 as f32, x1 as f32, y1 as f32],
                            internal: ((EFB_WIDTH as f32 * self.efb_scale[0]).round() as u32, (PICTURE_LINES as f32 * self.efb_scale[1]).round() as u32),
                            msaa: self.samples.as_raw(),
                            present: match sc.mode {
                                vk::PresentModeKHR::MAILBOX => "Mailbox",
                                vk::PresentModeKHR::IMMEDIATE => "Immediate",
                                vk::PresentModeKHR::FIFO => "FIFO",
                                _ => "Other",
                            },
                        };
                        let on_screen = |before| Canvas { image: sc.image, view: sc.view, extent: sc.extent, format: sc.format, before };
                        // How the picture gets there: copied, or through the present pass (with
                        // HDR, when it is sharpened, and to dither 16 bits down to 8).
                        let hdr_out = sc.signal != Signal::Sdr;
                        let through_pass = self.through_pass(sc.signal, sc.format);
                        // Whether the interface was drawn (straight on the image, or in its layer).
                        let drawn;
                        let as_attachment;
                        if hdr_out {
                            // The interface first, into its own layer: the SDR picture it always
                            // was, which the present pass lays over the game at paper white.
                            let mut layer = None;
                            if self.overlay.drawing() || self.overlay.menu_ready() {
                                let (image, view) = self.ui_layer_for(f, sc.extent)?;
                                let dst = Self::swapchain_written();
                                let before = (vk::ImageLayout::UNDEFINED, vk::PipelineStageFlags2::FRAGMENT_SHADER, vk::AccessFlags2::NONE);
                                barrier(&d, cmd, image, vk::ImageAspectFlags::COLOR, before, dst);
                                let range = [vk::ImageSubresourceRange::default().aspect_mask(vk::ImageAspectFlags::COLOR).level_count(1).layer_count(1)];
                                unsafe { d.cmd_clear_color_image(cmd, image, dst.0, &vk::ClearColorValue { float32: [0.0; 4] }, &range) };
                                let canvas = Canvas { image, view, extent: sc.extent, format: COLOR_FORMAT, before: Some(dst) };
                                if self.overlay.record(&self.gpu, cmd, f, canvas, &facts)? {
                                    barrier(&d, cmd, image, vk::ImageAspectFlags::COLOR, overlay::attachment(), Self::shader_read());
                                    layer = Some(view);
                                }
                            }
                            let patches = self.overlay.patches(facts.picture);
                            self.present_pass(cmd, &sc, picture, src, layer, &patches, Some(cover), queries)?;
                            drawn = layer.is_some();
                            as_attachment = true;
                        } else if through_pass {
                            self.present_pass(cmd, &sc, picture, src, None, &[], None, queries)?;
                            drawn = self.overlay.record(&self.gpu, cmd, f, on_screen(Some(Self::swapchain_drawn())), &facts)?;
                            as_attachment = true;
                        } else {
                            self.blit_to_swapchain(cmd, sc.image, sc.extent, picture, src, queries);
                            drawn = self.overlay.record(&self.gpu, cmd, f, on_screen(Some(Self::swapchain_written())), &facts)?;
                            as_attachment = drawn;
                        }
                        written = queries != vk::QueryPool::null();
                        presented = true;
                        // What is on screen: written out instead of the game's own picture when
                        // the interface is on it, and always where the picture is not the 8-bit
                        // one (the screen's is the picture then: in HDR, what the screen is sent).
                        let pixels = Pixels::of_swapchain(sc.format, sc.signal);
                        let screen = dump_this && dumped.is_none() && (drawn || self.color != Color::Eight || self.dump_screen) && sc.readable && pixels.is_some();
                        let state = if as_attachment { Self::swapchain_drawn() } else { Self::swapchain_written() };
                        let image = sc.image;
                        let present = (sc.handed_over, vk::PipelineStageFlags2::NONE, vk::AccessFlags2::NONE);
                        if let (true, Some(pixels)) = (screen, pixels) {
                            let read = (vk::ImageLayout::TRANSFER_SRC_OPTIMAL, vk::PipelineStageFlags2::ALL_TRANSFER, vk::AccessFlags2::TRANSFER_READ);
                            barrier(&d, cmd, image, vk::ImageAspectFlags::COLOR, state, read);
                            let size = sc.extent.width as u64 * sc.extent.height as u64 * pixels.bytes();
                            self.gpu.ensure_host_buffer(&mut self.readback, size, vk::BufferUsageFlags::TRANSFER_DST)?;
                            let region = vk::BufferImageCopy::default()
                                .image_subresource(vk::ImageSubresourceLayers::default().aspect_mask(vk::ImageAspectFlags::COLOR).layer_count(1))
                                .image_extent(vk::Extent3D { width: sc.extent.width, height: sc.extent.height, depth: 1 });
                            unsafe { d.cmd_copy_image_to_buffer(cmd, image, read.0, self.readback.buffer, &[region]) };
                            dumped = Some((sc.extent.width, sc.extent.height, pixels));
                            barrier(&d, cmd, image, vk::ImageAspectFlags::COLOR, read, present);
                        } else {
                            barrier(&d, cmd, image, vk::ImageAspectFlags::COLOR, state, present);
                        }
                    }
                    if dump_this && dumped.is_none() {
                        // The render target's own pixels (in HDR: the signal divided down).
                        let pixels = if self.color == Color::Eight { Pixels::Rgba8 } else { Pixels::Deep };
                        let size = src.extent.width as u64 * src.extent.height as u64 * pixels.bytes();
                        self.gpu.ensure_host_buffer(&mut self.readback, size, vk::BufferUsageFlags::TRANSFER_DST)?;
                        let region = vk::BufferImageCopy::default()
                            .image_subresource(vk::ImageSubresourceLayers::default().aspect_mask(vk::ImageAspectFlags::COLOR).layer_count(1))
                            .image_offset(vk::Offset3D { x: src.offset.x, y: src.offset.y, z: 0 })
                            .image_extent(vk::Extent3D { width: src.extent.width, height: src.extent.height, depth: 1 });
                        unsafe {
                            d.cmd_copy_image_to_buffer(cmd, picture, to_src.0, self.readback.buffer, &[region]);
                        }
                        dumped = Some((src.extent.width, src.extent.height, pixels));
                    }
                    if self.efb_resolved.is_none() {
                        barrier(&d, cmd, self.efb_color.image, vk::ImageAspectFlags::COLOR, to_src, Self::efb_attachment());
                    }
                    // The interface's coverage is for this picture: the next one starts afresh.
                    if self.cover_dirty {
                        self.clear_cover(cmd, false);
                    }
                    // (Drawn on again by what comes after it, if anything does.)
                    open = false;
                    bound = Bound::default();
                }
                Command::CopyToTexture(copy) => {
                    unsafe { d.cmd_end_rendering(cmd) };
                    self.copy_to_texture(cmd, f, copy)?;
                    self.begin_efb(cmd, false);
                    // The copy pass has its own pipeline layout and descriptors.
                    bound = Bound::default();
                }
                Command::ReadCopy(read) => {
                    let Some(&(offset, _)) = reads.iter().find(|(_, r)| std::ptr::eq(*r, read)) else { continue };
                    unsafe { d.cmd_end_rendering(cmd) };
                    if self.read_copy(cmd, read, offset)? {
                        read_back.push((offset, read));
                    }
                    self.begin_efb(cmd, false);
                    bound = Bound::default();
                }
            }
        }
        if let Some((began, kind)) = step.take()
            && began.elapsed() >= SLOW_STEP
        {
            mark("commands", Some(began));
            mark(kind, None);
        }
        if !peeks.is_empty() {
            if !open {
                self.begin_efb(cmd, false);
                open = true;
            }
            self.peek(cmd, f, peeks, frame.peeks.len() - peeks.len());
        }
        if open {
            unsafe { d.cmd_end_rendering(cmd) };
        }
        if !hud.is_empty() {
            self.hud_kept = (frame.number, hud);
        }
        if keeping.is_some() {
            // (A picture that is not shown after all: nothing is kept.)
            unsafe { d.end_command_buffer(cmd).map_err(vk_err("end the scene's command buffer"))? };
            cmd = whole;
        }
        if let Some(mut done) = motion_before {
            done.clear();
            self.motion_spare = done;
        }
        if queries != vk::QueryPool::null() {
            // A frame that put nothing on the screen has all its work between the first and last.
            if !written {
                Self::timestamp(&d, cmd, queries, 1);
                Self::timestamp(&d, cmd, queries, 2);
            }
            Self::timestamp(&d, cmd, queries, 3);
        }
        unsafe { d.end_command_buffer(cmd).map_err(vk_err("end command buffer"))? };
        if let Some((total, count)) = &mut self.timing {
            *total += recording.elapsed();
            *count += 1;
            if *count == 600 {
                eprintln!(
                    "[render-timing] {:.3} ms to record a frame of {} commands ({} vertices, {} consts streamed)",
                    total.as_secs_f64() * 1000.0 / 600.0,
                    frame.commands.len(),
                    frame.vertices.len() / VERTEX_SIZE,
                    frame.consts.len()
                );
                (*total, *count) = (std::time::Duration::ZERO, 0);
            }
        }

        // Submit; if an image was acquired, wait for it and present it.
        let cmd_infos: Vec<_> = scene.into_iter().chain([cmd]).map(|cmd| vk::CommandBufferSubmitInfo::default().command_buffer(cmd)).collect();
        let mut waits = Vec::new();
        let mut signals = Vec::new();
        if let (Some(index), Some(sc)) = (target, &self.swapchain) {
            // The image is first used by the blit (a transfer) or by the present pass (drawn on).
            let first_use = vk::PipelineStageFlags2::ALL_TRANSFER | vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT;
            waits.push(vk::SemaphoreSubmitInfo::default().semaphore(self.frames[f].acquired).stage_mask(first_use));
            signals.push(vk::SemaphoreSubmitInfo::default().semaphore(sc.rendered[index as usize]).stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS));
        }
        let submit = vk::SubmitInfo2::default().command_buffer_infos(&cmd_infos).wait_semaphore_infos(&waits).signal_semaphore_infos(&signals);
        mark("recorded", None);
        // A picture for the window, with an upscaler that keeps the card busier than this thread
        // (DLSS and XeSS): the frame before is let finish first, as this one was recorded
        // meanwhile. With the frame before still on the card, presenting held the thread up 1.1
        // to 1.9 ms after each game frame came, the card idle a third of the time (NVIDIA's
        // windowed presenting; more swapchain images made it worse): in the level DLSS 1110 →
        // 1298 frames a second, XeSS 698 → 1250. Without them, and with FSR, the card keeps up and
        // the wait only costs (no upscaler 3612 → 2855 in the level); doing it only while presents
        // were held up went on and off with XeSS and lost up to a third. Not with vsync, where
        // presenting waits for the screen as it should.
        let draining = Instant::now();
        let before = (f + FRAMES_IN_FLIGHT - 1) % FRAMES_IN_FLIGHT;
        let unsynced = self.swapchain.as_ref().is_some_and(|sc| matches!(sc.mode, vk::PresentModeKHR::MAILBOX | vk::PresentModeKHR::IMMEDIATE));
        // (At a picture size of its own, as for the headset, the upscaler is not used. And it is
        // NVIDIA's presenting that holds the thread up: on a Radeon RX 7900 XT the wait only costs.)
        // (Nor where the light is traced: the card then takes many times as long as this thread, and
        // the wait only left it idle between pictures.)
        let card_bound = self.gpu.nvidia && self.picture_size.is_none() && !self.tracing_wanted() && self.upscale.as_ref().is_some_and(Upscale::holds_the_card);
        if target.is_some() && unsynced && card_bound && self.frames[before].submitted {
            self.turn_to(Stage::Card);
            unsafe { d.wait_for_fences(&[self.frames[before].fence], true, u64::MAX) }.map_err(vk_err("wait for the frame before"))?;
        }
        let drained = draining.elapsed();
        if measuring {
            waited += drained;
        }
        self.turn_to(Stage::Submitting);
        unsafe { d.queue_submit2(self.gpu.queue, &[submit], self.frames[f].fence) }.map_err(vk_err("submit frame"))?;
        self.frames[f].submitted = true;
        mark("submitted", None);
        if target.is_some() {
            self.reflex_mark(vk::LatencyMarkerNV::RENDERSUBMIT_END);
        }
        self.turn_to(Stage::Presenting);
        let presenting = Instant::now();
        if let (Some(index), Some(sc)) = (target, &mut self.swapchain) {
            let swapchains = [sc.handle];
            let indices = [index];
            let wait = [sc.rendered[index as usize]];
            sc.presented += 1;
            let ids = [sc.presented];
            let mut present_ids = vk::PresentIdKHR::default().present_ids(&ids);
            let mut info = vk::PresentInfoKHR::default().wait_semaphores(&wait).swapchains(&swapchains).image_indices(&indices);
            // (FSR's swapchain paces what it shows itself, and is not Vulkan's to wait on; DLSS
            // frame generation's pacer presents through Streamline, which takes no ids.)
            // (DLSS-G's swapchain is Streamline's, which paces itself from a thread of its own.)
            let paced_here = sc.fsr.is_none() && !matches!(self.framegen, Some(crate::framegen::FrameGen::Dlss(_)));
            if self.gpu.present_wait.is_some() && paced_here {
                info = info.push_next(&mut present_ids);
            }
            let waiting = measuring.then(Instant::now);
            // A frame for every second refresh: not handed over before the refresh after the
            // one the last frame came up at has passed, so it comes up at the one after that.
            if let Some(until) = self.half_rate_hold.take().filter(|_| paced_here)
                && let Some(wait) = until.checked_duration_since(Instant::now())
            {
                std::thread::sleep(wait.min(Duration::from_millis(100)));
            }
            // (After the hold: Reflex counts the time from here to the present as presenting.)
            if let Some(streamline) = &self.streamline {
                streamline.mark(crate::kits::dlss::Marker::PresentStart);
            }
            if sc.low_latency && let Some(low_latency) = &self.gpu.low_latency {
                let marker = vk::SetLatencyMarkerInfoNV::default().present_id(sc.presented).marker(vk::LatencyMarkerNV::PRESENT_START);
                unsafe { low_latency.set_latency_marker(sc.handle, &marker) };
            }
            let generated = self.framegen.as_mut().is_some_and(|framegen| framegen.presenting(sc));
            let queued = self.gpu.present(sc, &info);
            if let Some(waiting) = waiting {
                waited += waiting.elapsed();
            }
            let handed_over = match queued {
                Ok(suboptimal) => {
                    self.recreate |= suboptimal;
                    true
                }
                Err(e) => match display_changed(e) {
                    Some(surface_lost) => {
                        self.recreate = true;
                        self.surface_lost |= surface_lost;
                        false
                    }
                    None => return Err(format!("present: {e}")),
                },
            };
            // (The image is counted as presented by now: the marker is for the frame before
            // the next.)
            if let Some(streamline) = &self.streamline {
                streamline.mark(crate::kits::dlss::Marker::PresentEnd);
            }
            let pictures = self.framegen.as_mut().map_or(1, |framegen| framegen.presented(sc, generated));
            if sc.low_latency && let Some(low_latency) = &self.gpu.low_latency {
                let info = vk::SetLatencyMarkerInfoNV::default().present_id(sc.presented).marker(vk::LatencyMarkerNV::PRESENT_END);
                unsafe { low_latency.set_latency_marker(sc.handle, &info) };
            }
            // With vsync, the next frame waits until the one before this is on screen, so no
            // more are drawn than are shown; only so long, in case it never shows (a hidden
            // window). At half rate it waits for this one itself, and notes when the screen's
            // next refresh will have passed.
            let refreshes = self.settings.vsync.refreshes();
            let half = refreshes == Some(2) && self.settings.refresh_rate.is_some_and(|hz| hz > 0);
            // (Not for an image the swapchain did not take: it would never come up.)
            if let (Some(waiter), true, Some(id)) = (
                &self.gpu.present_wait,
                paced_here,
                present_to_wait_on(sc.presented, refreshes, half, sc.just_in_time, handed_over),
            ) {
                let waiting = measuring.then(Instant::now);
                let shown = unsafe { waiter.wait_for_present(sc.handle, id, 100_000_000) };
                if let (true, Ok(_), Some(hz)) = (half, shown, self.settings.refresh_rate) {
                    self.half_rate_hold = Some(Instant::now() + Duration::from_secs_f64(1.0 / f64::from(hz)));
                }
                if let Some(waiting) = waiting {
                    waited += waiting.elapsed();
                }
            }
            if let Some(started) = started {
                let total = started.elapsed();
                let generator = self.framegen.as_ref().filter(|f| f.working(self.swapchain.as_ref())).map(crate::framegen::FrameGen::maker);
                self.overlay.set_generator(generator);
                self.overlay.presented(total.saturating_sub(waited).as_secs_f32() * 1000.0, waited.as_secs_f32() * 1000.0, draws, triangles, pictures);
                self.frames[f].timed_at = (queries != vk::QueryPool::null()).then(sb4_perf::now_us);
            }
        }
        let presented_in = if target.is_some() { presenting.elapsed() } else { Duration::ZERO };
        if game && target.is_some() {
            // What the picture took the drawing thread, waits for the card included, but not the
            // waits for the screen: for its turn, Reflex's sleep, the swapchain image and
            // presenting (see `picture_cost`; where the card holds it up, Reflex's sleep stands
            // for the wait for the card, whose time is measured apart).
            let ms = entered.elapsed().saturating_sub(waited_before + paced + presented_in).as_secs_f32() * 1000.0;
            self.picture_ms = Some(self.picture_ms.map_or(ms, |was| 0.9 * was + 0.1 * ms));
        }
        mark("presented", None);
        if let Some(marks) = marks.filter(|m| m.last().is_some_and(|(_, at)| at.duration_since(entered) > tex_log_over())) {
            let steps: Vec<String> =
                marks.windows(2).map(|w| format!("{} {:.1}", w[1].0, w[1].1.duration_since(w[0].1).as_secs_f64() * 1000.0)).collect();
            eprintln!("[render] game frame {} took {:.1} ms: {}", frame.number, marks.last().unwrap().1.duration_since(entered).as_secs_f64() * 1000.0, steps.join(", "));
        }
        if self.log.is_some() {
            let memory = self.log.as_ref().is_some_and(FrameLog::sample_due).then(|| self.memory());
            let log = self.log.as_mut().unwrap();
            let row = log.drawn(entered, waited_before + fence_wait + drained, presented_in, frame.number, blocks.is_some(), target.is_some());
            if queries != vk::QueryPool::null() {
                self.query_rows[f] = Some(row);
            }
            if let Some(memory) = memory {
                log.sample(memory);
            }
        }

        if !read_back.is_empty() {
            unsafe { d.wait_for_fences(&[self.frames[f].fence], true, u64::MAX) }.map_err(vk_err("wait for copies"))?;
            for (offset, read) in read_back {
                let end = offset + read.width as usize * read.height as usize * 4;
                // The game may have given up waiting.
                let _ = read.reply.try_send(self.copy_back.read(end)[offset..].to_vec());
            }
        }
        if let (Some((w, h, pixels)), Some(dump)) = (dumped, &self.settings.dump) {
            unsafe { d.wait_for_fences(&[self.frames[f].fence], true, u64::MAX) }.map_err(vk_err("wait for dump"))?;
            let name = match pass {
                Pass::Game => format!("frame-{:06}{}.png", frame.picture, self.dump_as.as_deref().unwrap_or("")),
                _ => format!("room-{:06}.png", frame.number & !crate::room::ROOM_IDS),
            };
            let path = dump.dir.join(name);
            if let Err(e) = write_png(&path, w, h, self.readback.read((u64::from(w) * u64::from(h) * pixels.bytes()) as usize), pixels) {
                eprintln!("[render] could not write {}: {e}", path.display());
            }
            if let (Some(extent), Some(buffer)) = (motion_dumped, &self.motion_dump) {
                let n = extent.width as usize * extent.height as usize;
                let bytes = buffer.read(n * 5);
                let rgb = upscale::motion_picture(extent.width, extent.height, &bytes[..n * 4], &bytes[n * 4..]);
                let path = dump.dir.join(format!("motion-{:06}.png", frame.picture));
                let written = std::fs::File::create(&path).and_then(|file| {
                    let mut encoder = png::Encoder::new(std::io::BufWriter::new(file), extent.width, extent.height);
                    encoder.set_color(png::ColorType::Rgb);
                    encoder.set_depth(png::BitDepth::Eight);
                    encoder.write_header().and_then(|mut w| w.write_image_data(&rgb)).map_err(std::io::Error::other)
                });
                if let Err(e) = written {
                    eprintln!("[render] could not write {}: {e}", path.display());
                }
            }
        }
        Ok(())
    }

    /// VR: draws a frame of the theater room for eye `eye` (0 left, 1 right) and copies its
    /// picture into `out`, a headset image the size given to [`Self::set_eyes`].
    /// With `screen`, the headset's image of the screen, the last game picture is copied into
    /// that too (its size is [`Self::screen_size`]).
    #[cfg_attr(not(windows), allow(dead_code))]
    pub fn render_eye(&mut self, frame: &Frame, eye: usize, out: vk::Image, screen: Option<vk::Image>) -> Result<()> {
        let Some(mut target) = self.eyes.get_mut(eye).and_then(Option::take) else {
            return Err(format!("no render target for eye {eye}"));
        };
        // The game's render target is set aside while the room is drawn. (The frame log has a
        // row for the room's frame too: its number has `room::ROOM_IDS` in it.)
        self.swap_target(&mut target);
        let result = self.render_pass(frame, None, true, Pass::Eye { image: out, screen });
        self.swap_target(&mut target);
        self.eyes[eye] = Some(target);
        result
    }

    /// Development aid: draws a frame of the theater room as the left eye would see it, and
    /// writes it out beside the frame dumps (with `--dump-frames`).
    pub fn render_preview(&mut self, frame: &Frame) -> Result<()> {
        let Some(mut target) = self.eyes[0].take() else {
            return Err("no render target for the preview".into());
        };
        self.swap_target(&mut target);
        let result = self.render_pass(frame, None, true, Pass::Preview);
        self.swap_target(&mut target);
        self.eyes[0] = Some(target);
        result
    }

    fn swap_target(&mut self, t: &mut Target) {
        std::mem::swap(&mut self.efb_color, &mut t.color);
        std::mem::swap(&mut self.efb_depth, &mut t.depth);
        std::mem::swap(&mut self.efb_resolved, &mut t.resolved);
        std::mem::swap(&mut self.efb_scale, &mut t.scale);
    }

    /// VR: makes the eyes' render targets `width`×`height` pixels, or with `None` lets them go.
    /// Waits for the GPU.
    /// If the new ones cannot be made, the old ones stay.
    pub fn set_eyes(&mut self, size: Option<(u32, u32)>) -> Result<()> {
        self.wait_idle()?;
        let mut made: Vec<Target> = Vec::with_capacity(2);
        if let Some((width, height)) = size {
            let units = eye_units(width, height);
            let extent = vk::Extent2D { width, height };
            let scale = [width as f32 / units.0 as f32, height as f32 / units.1 as f32];
            for _ in 0..2 {
                match self.make_target(extent, scale) {
                    Ok(target) => made.push(target),
                    Err(e) => {
                        for target in made {
                            self.destroy_target(target);
                        }
                        return Err(e);
                    }
                }
            }
            self.eye_units = units;
        }
        let mut made = made.into_iter();
        for eye in 0..2 {
            if let Some(old) = std::mem::replace(&mut self.eyes[eye], made.next()) {
                self.destroy_target(old);
            }
        }
        Ok(())
    }

    fn make_target(&mut self, extent: vk::Extent2D, scale: [f32; 2]) -> Result<Target> {
        let (color, depth, resolved) = create_efb(&self.gpu, &mut self.alloc, self.color.format(), extent, self.samples)?;
        let d = self.gpu.device.clone();
        let target = Target { color, depth, resolved, scale };
        match Self::one_off(&self.gpu, self.setup_cmd, |cmd| Self::record_ready_efb(&d, cmd, &target.color, &target.depth)) {
            Ok(()) => Ok(target),
            Err(e) => {
                self.destroy_target(target);
                Err(e)
            }
        }
    }

    fn destroy_target(&mut self, target: Target) {
        for image in target.images() {
            self.gpu.destroy_image(&mut self.alloc, image);
        }
    }

    /// Waits until the GPU has done everything sent to it.
    pub fn wait_idle(&self) -> Result<()> {
        self.gpu.wait_idle().map_err(vk_err("wait for GPU"))
    }

    /// VR: the picture's shape and whether the window waits for the monitor, from the next
    /// frame (the headset is shown 16:9, and the window must not hold it up).
    pub fn set_shape(&mut self, aspect: f64, vsync: sb4_settings::Vsync) {
        self.settings.aspect = aspect;
        self.settings.vsync = vsync;
        self.recreate = true;
        self.epoch += 1;
    }

    /// VR: the size of the eyes' pictures in framebuffer pixels, the units the room is drawn in.
    pub fn eye_units(&self) -> (u32, u32) {
        self.eye_units
    }

    /// VR: keeps the game's pictures shown for the headset's screen too, or stops.
    #[cfg_attr(not(windows), allow(dead_code))]
    pub fn set_vr_screen(&mut self, on: bool) {
        self.vr_screen = on;
    }

    /// VR: the size of the game picture kept for the headset's screen, once there is one.
    #[cfg_attr(not(windows), allow(dead_code))]
    pub fn screen_size(&self) -> Option<(u32, u32)> {
        self.screen.as_ref().map(|s| (s.extent.width, s.extent.height))
    }

    /// The image the game's picture is kept in for the headset's screen, made `extent` in size
    /// (the old one let go when frame slot `f` is next used, when nothing reads it any more).
    fn screen_for(&mut self, f: usize, extent: vk::Extent2D) -> Result<Option<vk::Image>> {
        if self.screen.as_ref().is_none_or(|s| s.extent != extent) {
            use vk::ImageUsageFlags as U;
            let image = self.gpu.create_image(&mut self.alloc, COLOR_FORMAT, extent, 1, U::TRANSFER_DST | U::TRANSFER_SRC, vk::ImageAspectFlags::COLOR)?;
            if let Some(old) = self.screen.replace(image) {
                self.frames[f].garbage.push(old);
            }
        }
        Ok(self.screen.as_ref().map(|s| s.image))
    }

    /// The image the VR options are drawn on over the kept picture, made `extent` in size.
    fn menu_screen_for(&mut self, f: usize, extent: vk::Extent2D) -> Result<(vk::Image, vk::ImageView)> {
        if self.menu_screen.as_ref().is_none_or(|s| s.extent != extent) {
            use vk::ImageUsageFlags as U;
            let usage = U::COLOR_ATTACHMENT | U::TRANSFER_DST | U::TRANSFER_SRC;
            let image = self.gpu.create_image(&mut self.alloc, COLOR_FORMAT, extent, 1, usage, vk::ImageAspectFlags::COLOR)?;
            if let Some(old) = self.menu_screen.replace(image) {
                self.frames[f].garbage.push(old);
            }
        }
        Ok(self.menu_screen.as_ref().map(|s| (s.image, s.view)).expect("just made"))
    }

    /// How a headset image is handed back: ready to draw into, as the runtime gave it.
    fn headset_ready() -> (vk::ImageLayout, vk::PipelineStageFlags2, vk::AccessFlags2) {
        (vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL, vk::PipelineStageFlags2::ALL_COMMANDS, vk::AccessFlags2::NONE)
    }

    /// How the kept screen picture waits: to be copied from.
    fn screen_ready() -> (vk::ImageLayout, vk::PipelineStageFlags2, vk::AccessFlags2) {
        (vk::ImageLayout::TRANSFER_SRC_OPTIMAL, vk::PipelineStageFlags2::ALL_TRANSFER, vk::AccessFlags2::TRANSFER_READ)
    }

    /// VR: makes the game's render target for a picture `width`×`height` pixels instead of the
    /// window's, or with `None` for the window's again. Takes effect at the next frame.
    #[cfg_attr(not(windows), allow(dead_code))]
    pub fn set_picture_size(&mut self, size: Option<(u32, u32)>) {
        if self.picture_size != size {
            self.picture_size = size;
            self.recreate = true;
        }
    }

    /// The settings menu: the internal resolution, anisotropic filtering and texture filtering,
    /// from the next frame. New filtering waits for the GPU: every sampler is made afresh.
    pub fn set_quality(&mut self, scale: f32, lines: Option<u32>, anisotropy: u8, texture_filter: TextureFilter) -> Result<()> {
        if (self.settings.scale, self.settings.lines) != (scale, lines) {
            self.settings.scale = scale;
            self.settings.lines = lines;
            self.recreate = true;
        }
        if (self.settings.anisotropy, self.settings.texture_filter) != (anisotropy, texture_filter) {
            self.wait_idle()?;
            self.settings.anisotropy = anisotropy;
            self.settings.texture_filter = texture_filter;
            self.epoch += 1;
            for (_, sampler) in self.samplers.drain() {
                unsafe { self.gpu.device.destroy_sampler(sampler, None) };
            }
        }
        Ok(())
    }

    /// The settings menu: the upscaler's quality, how much smaller than the window the game is
    /// drawn, from the next frame: the render target is made again at its new size and the
    /// upscaler forgets the pictures before. (The upscaler itself is chosen at the start: each
    /// kit is part of how the graphics card was set up.) Nothing without an upscaler at work.
    pub fn set_upscale_quality(&mut self, quality: sb4_settings::UpscaleQuality) {
        self.settings.upscale_quality = quality;
        let ratio = quality.ratio().max(1.0);
        if let Some(upscale) = &mut self.upscale
            && upscale.ratio != ratio
        {
            eprintln!("[render] upscaler: the game drawn {ratio}x smaller than the window from now on");
            upscale.ratio = ratio;
            upscale.reset = true;
            // The samplers' level-of-detail bias goes with the ratio, and is part of their key.
            self.recreate = true;
        }
    }

    /// Reflex: waits until the driver says the next frame should start. Nothing where Reflex
    /// is off or the swapchain was made without it. Streamline's, with DLSS frame generation,
    /// begins the frame its markers are for.
    fn reflex_sleep(&mut self) {
        if let Some(streamline) = &self.streamline {
            streamline.begin_frame();
            return;
        }
        let (Some(low_latency), Some(sc)) = (&self.gpu.low_latency, &self.swapchain) else { return };
        if !sc.low_latency {
            return;
        }
        self.reflex_frames += 1;
        let info = vk::LatencySleepInfoNV::default().signal_semaphore(self.reflex_start).value(self.reflex_frames);
        if unsafe { low_latency.latency_sleep(sc.handle, &info) }.is_err() {
            return;
        }
        let (semaphores, values) = ([self.reflex_start], [self.reflex_frames]);
        let wait = vk::SemaphoreWaitInfo::default().semaphores(&semaphores).values(&values);
        // No longer than a tenth of a second, should the driver never signal it.
        let _ = unsafe { self.gpu.device.wait_semaphores(&wait, 100_000_000) };
    }

    /// Reflex: tells the driver (or Streamline) where in the frame about to be presented the
    /// program is, before its present (whose markers are set there).
    fn reflex_mark(&self, marker: vk::LatencyMarkerNV) {
        if let Some(streamline) = &self.streamline {
            let marker = match marker {
                vk::LatencyMarkerNV::SIMULATION_START => crate::kits::dlss::Marker::SimulationStart,
                vk::LatencyMarkerNV::SIMULATION_END => crate::kits::dlss::Marker::SimulationEnd,
                vk::LatencyMarkerNV::RENDERSUBMIT_START => crate::kits::dlss::Marker::RenderSubmitStart,
                vk::LatencyMarkerNV::RENDERSUBMIT_END => crate::kits::dlss::Marker::RenderSubmitEnd,
                _ => return,
            };
            streamline.mark(marker);
            return;
        }
        let (Some(low_latency), Some(sc)) = (&self.gpu.low_latency, &self.swapchain) else { return };
        if sc.low_latency {
            let info = vk::SetLatencyMarkerInfoNV::default().present_id(sc.presented + 1).marker(marker);
            unsafe { low_latency.set_latency_marker(sc.handle, &info) };
        }
    }

    /// The settings menu: Reflex Low Latency, from the next frame (the swapchain is made again).
    /// Streamline's, with DLSS frame generation, stays on (it needs it), boosted or not.
    pub fn set_reflex(&mut self, reflex: sb4_settings::Reflex) {
        if self.settings.reflex != reflex {
            self.settings.reflex = reflex;
            match &self.streamline {
                // Streamline's Reflex takes it at once; the swapchain has none of the game's.
                Some(streamline) => streamline.set_reflex(reflex == sb4_settings::Reflex::Boost),
                None => self.recreate = true,
            }
        }
    }

    /// Frame generation is at work: a picture is made between each two the game draws
    /// (FaceShip's own interpolation stays off then).
    pub fn generates_frames(&self) -> bool {
        self.framegen.as_ref().is_some_and(|f| f.working(self.swapchain.as_ref()))
    }

    /// Whether frame generation makes pictures now, where the window has a swapchain to show
    /// them on (none while it is minimised: nothing is known then).
    pub fn frames_generated_now(&self) -> Option<bool> {
        self.swapchain.as_ref().map(|_| self.generates_frames())
    }

    /// Whether the graphics card has Reflex Low Latency (its own, or Streamline's), or the Mac's
    /// low latency, which needs present wait.
    pub fn has_reflex(&self) -> bool {
        self.gpu.low_latency.is_some() || self.streamline.is_some() || self.gpu.paces_just_in_time()
    }

    /// The settings menu: sharpening (0 to 1), from the next frame.
    pub fn set_sharpening(&mut self, sharpen: f32) {
        self.settings.sharpen = sharpen;
    }

    /// The settings menu: the console's line blending, from the next picture shown.
    pub fn set_line_blend(&mut self, on: bool) {
        eprintln!("[render] console line blending {}", if on { "on" } else { "off" });
        self.settings.line_blend = on;
        self.mix_shown_lines = on || std::env::var("SB4_COPY_FILTER").as_deref() == Ok("console");
    }

    /// The graphics cards that could draw to the window, by name.
    pub fn gpu_names(&self) -> &[String] {
        &self.gpu.device_names
    }

    /// What an OpenXR session is made with: the Vulkan instance, GPU, device and queue family.
    #[cfg_attr(not(windows), allow(dead_code))]
    pub fn vulkan_handles(&self) -> (vk::Instance, vk::PhysicalDevice, vk::Device, u32) {
        (self.gpu.instance.handle(), self.gpu.physical, self.gpu.device.handle(), self.gpu.queue_family)
    }

    /// Copies an `extent` region of `picture` (ready to be copied from) at `from` to the top
    /// left of `image`, which is left as `ready` says. What `image` held is dropped, once what
    /// read it before is done. The bytes are copied as they are: the headset's images are sRGB,
    /// as the game's colours are.
    fn copy_out(
        &self,
        cmd: vk::CommandBuffer,
        picture: vk::Image,
        from: vk::Offset2D,
        image: vk::Image,
        extent: vk::Extent2D,
        ready: (vk::ImageLayout, vk::PipelineStageFlags2, vk::AccessFlags2),
    ) {
        let d = &self.gpu.device;
        let before = (vk::ImageLayout::UNDEFINED, vk::PipelineStageFlags2::ALL_TRANSFER, vk::AccessFlags2::NONE);
        let dst = (vk::ImageLayout::TRANSFER_DST_OPTIMAL, vk::PipelineStageFlags2::ALL_TRANSFER, vk::AccessFlags2::TRANSFER_WRITE);
        barrier(d, cmd, image, vk::ImageAspectFlags::COLOR, before, dst);
        let layers = vk::ImageSubresourceLayers::default().aspect_mask(vk::ImageAspectFlags::COLOR).layer_count(1);
        let region = vk::ImageCopy::default()
            .src_subresource(layers)
            .src_offset(vk::Offset3D { x: from.x, y: from.y, z: 0 })
            .dst_subresource(layers)
            .extent(vk::Extent3D { width: extent.width, height: extent.height, depth: 1 });
        unsafe { d.cmd_copy_image(cmd, picture, vk::ImageLayout::TRANSFER_SRC_OPTIMAL, image, dst.0, &[region]) };
        barrier(d, cmd, image, vk::ImageAspectFlags::COLOR, dst, ready);
    }

    /// Copies a framebuffer region into the texture `copy.id`, at the internal resolution or the
    /// console's (`copy.detail`). Called outside a render pass.
    fn copy_to_texture(&mut self, cmd: vk::CommandBuffer, f: usize, copy: &TextureCopy) -> Result<()> {
        let d = self.gpu.device.clone();
        let [across, down] = self.efb_scale;
        let extent = match copy.detail {
            CopyDetail::Internal => vk::Extent2D {
                width: ((copy.width as f32 * across).round() as u32).max(1),
                height: ((copy.height as f32 * down).round() as u32).max(1),
            },
            CopyDetail::Console { .. } => vk::Extent2D { width: copy.width.max(1), height: copy.height.max(1) },
        };
        // The game frame's first copy into this texture: the texture as it was becomes the
        // spare, for drawings of the frame again to read until they copy, and the copy goes into
        // the old spare.
        self.copies.insert(copy.id);
        if self.copied_this_frame.insert(copy.id)
            && let Some(current) = self.textures.remove(&copy.id)
            && let Some(spare) = self.spares.insert(copy.id, current)
        {
            self.textures.insert(copy.id, spare);
        }
        self.copied_in_pass.insert(copy.id);
        // What the game copied there is no longer the texture an HD copy was made of.
        self.unshow_hd(copy.id);
        self.hd_pending.remove(&copy.id);
        // A copy the game repeats draws into the texture it made last time. With HDR a colour
        // copy keeps what the picture held over white (a depth copy is the depth's bytes).
        let hdr = self.color == Color::Hdr && !copy.depth;
        let format = if copy.depth { COLOR_FORMAT } else { self.color.copy_format() };
        if self.textures.get(&copy.id).is_none_or(|image| image.extent != extent || image.format != format) {
            let image = self.gpu.create_image(
                &mut self.alloc,
                format,
                extent,
                1,
                vk::ImageUsageFlags::COLOR_ATTACHMENT | vk::ImageUsageFlags::SAMPLED,
                vk::ImageAspectFlags::COLOR,
            )?;
            if let Some(old) = self.textures.insert(copy.id, image) {
                self.frames[f].garbage.push(old);
            }
            self.epoch += 1;
        }
        let (target, target_view) = {
            let image = &self.textures[&copy.id];
            (image.image, image.view)
        };

        let (aspect, attached) = if copy.depth {
            (vk::ImageAspectFlags::DEPTH, Self::depth_attachment())
        } else {
            (vk::ImageAspectFlags::COLOR, Self::efb_attachment())
        };
        let read = Self::shader_read();
        let efb = self.efb_extent();
        let whole = vk::Rect2D { offset: vk::Offset2D::default(), extent: efb };
        let area = scaled_rect(copy.source, self.efb_scale, efb).unwrap_or(whole);
        let area = if copy.filter.is_none() { area } else { self.with_filter_lines(area) };
        let multisampled = self.resolve(cmd, aspect, area, read).is_some();
        let source = match (&self.efb_resolved, copy.depth) {
            (Some([_, depth]), true) => depth,
            (Some([color, _]), false) => color,
            (None, true) => &self.efb_depth,
            (None, false) => &self.efb_color,
        };
        if !multisampled {
            barrier(&d, cmd, source.image, aspect, attached, read);
        }
        // The old contents go, once earlier draws have finished sampling them and an earlier
        // copy into the same texture has finished writing it.
        barrier(
            &d,
            cmd,
            target,
            vk::ImageAspectFlags::COLOR,
            (
                vk::ImageLayout::UNDEFINED,
                vk::PipelineStageFlags2::FRAGMENT_SHADER | vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT,
                vk::AccessFlags2::COLOR_ATTACHMENT_WRITE,
            ),
            Self::efb_attachment(),
        );

        let color = [vk::RenderingAttachmentInfo::default()
            .image_view(target_view)
            .image_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)
            .load_op(vk::AttachmentLoadOp::DONT_CARE)
            .store_op(vk::AttachmentStoreOp::STORE)];
        let area = vk::Rect2D { offset: vk::Offset2D::default(), extent };
        let info = vk::RenderingInfo::default().render_area(area).layer_count(1).color_attachments(&color);
        let r = copy.source;
        let (u, v) = (across / efb.width as f32, down / efb.height as f32);
        let region = [r.x as f32 * u, r.y as f32 * v, (r.x + r.width) as f32 * u, (r.y + r.height) as f32 * v];
        let scales = if hdr { [hdr::HEADROOM, 1.0 / hdr::HEADROOM] } else { [0.0; 2] };
        let mut params = CopyParams::new(r, region, v, copy.format, copy.intensity as u32 | (!copy.alpha as u32) << 1, &copy.filter, scales);
        if let CopyDetail::Console { averaged } = copy.detail {
            // A half-size copy takes four console pixels into a texel.
            let pixels = if copy.half { 2 } else { 1 };
            // (The sampler averages two pixels each way on its own.)
            let places = |scale: f32| if averaged { (pixels as f32 * scale / 2.0).ceil().clamp(pixels as f32, 15.0) as u32 } else { pixels };
            params.flags |= places(across) << 8 | places(down) << 12;
            params.texel = [(region[2] - region[0]) / extent.width as f32, (region[3] - region[1]) / extent.height as f32];
        }
        let params = params.bytes();
        let image_info = [vk::DescriptorImageInfo {
            sampler: vk::Sampler::null(),
            image_view: source.view,
            image_layout: vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
        }];
        let sampler_info =
            [vk::DescriptorImageInfo { sampler: self.copy.sampler, image_view: vk::ImageView::null(), image_layout: vk::ImageLayout::UNDEFINED }];
        let writes = [
            vk::WriteDescriptorSet::default()
                .dst_binding(if copy.depth { 1 } else { 0 })
                .descriptor_type(vk::DescriptorType::SAMPLED_IMAGE)
                .image_info(&image_info),
            vk::WriteDescriptorSet::default().dst_binding(2).descriptor_type(vk::DescriptorType::SAMPLER).image_info(&sampler_info),
        ];
        unsafe {
            d.cmd_begin_rendering(cmd, &info);
            d.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::GRAPHICS, if copy.depth { self.copy.depth } else { self.copy.color });
            d.cmd_set_viewport(
                cmd,
                0,
                &[vk::Viewport { x: 0.0, y: 0.0, width: extent.width as f32, height: extent.height as f32, min_depth: 0.0, max_depth: 1.0 }],
            );
            d.cmd_set_scissor(cmd, 0, &[area]);
            self.gpu.push_fn.cmd_push_descriptor_set(cmd, vk::PipelineBindPoint::GRAPHICS, self.copy.layout, 0, &writes);
            d.cmd_push_constants(cmd, self.copy.layout, vk::ShaderStageFlags::VERTEX | vk::ShaderStageFlags::FRAGMENT, 0, params);
            d.cmd_draw(cmd, 3, 1, 0, 0);
            d.cmd_end_rendering(cmd);
        }
        barrier(&d, cmd, target, vk::ImageAspectFlags::COLOR, Self::efb_attachment(), read);
        if !multisampled {
            barrier(&d, cmd, source.image, aspect, read, attached);
        }
        Ok(())
    }

    /// Records bringing the texture a framebuffer copy made (`read.id`, as the commands so far
    /// leave it) down to the console's size and into the copy-back buffer at `offset`, as
    /// RGBA8 row by row. `false` if there is no such texture. Called outside a render pass.
    fn read_copy(&mut self, cmd: vk::CommandBuffer, read: &CopyRead, offset: usize) -> Result<bool> {
        let Some((source, hdr)) = self.textures.get(&read.id).map(|image| (image.view, self.is_hdr_copy(image))) else { return Ok(false) };
        let extent = vk::Extent2D { width: read.width.max(1), height: read.height.max(1) };
        let d = self.gpu.device.clone();
        if !self.read_targets.contains_key(&(extent.width, extent.height)) {
            use vk::ImageUsageFlags as U;
            let image = self.gpu.create_image(&mut self.alloc, COLOR_FORMAT, extent, 1, U::COLOR_ATTACHMENT | U::TRANSFER_SRC, vk::ImageAspectFlags::COLOR)?;
            self.read_targets.insert((extent.width, extent.height), image);
        }
        let (target, target_view) = self.read_targets.get(&(extent.width, extent.height)).map(|image| (image.image, image.view)).expect("just made");
        // What it held was copied out by an earlier frame.
        let before = (vk::ImageLayout::UNDEFINED, vk::PipelineStageFlags2::ALL_TRANSFER, vk::AccessFlags2::NONE);
        let to_src = (vk::ImageLayout::TRANSFER_SRC_OPTIMAL, vk::PipelineStageFlags2::ALL_TRANSFER, vk::AccessFlags2::TRANSFER_READ);
        barrier(&d, cmd, target, vk::ImageAspectFlags::COLOR, before, Self::efb_attachment());
        let color = [vk::RenderingAttachmentInfo::default()
            .image_view(target_view)
            .image_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)
            .load_op(vk::AttachmentLoadOp::DONT_CARE)
            .store_op(vk::AttachmentStoreOp::STORE)];
        let area = vk::Rect2D { offset: vk::Offset2D::default(), extent };
        let info = vk::RenderingInfo::default().render_area(area).layer_count(1).color_attachments(&color);
        let scales = if hdr { [hdr::HEADROOM, 0.0] } else { [0.0; 2] };
        let params = CopyParams::new(Rect::default(), [0.0, 0.0, extent.width as f32, extent.height as f32], 0.0, 0, 0, &CopyFilter::NONE, scales);
        // A copy is left ready to be sampled.
        let image_info = [vk::DescriptorImageInfo { sampler: vk::Sampler::null(), image_view: source, image_layout: vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL }];
        let writes = [vk::WriteDescriptorSet::default().dst_binding(0).descriptor_type(vk::DescriptorType::SAMPLED_IMAGE).image_info(&image_info)];
        let region = vk::BufferImageCopy::default()
            .buffer_offset(offset as u64)
            .image_subresource(vk::ImageSubresourceLayers::default().aspect_mask(vk::ImageAspectFlags::COLOR).layer_count(1))
            .image_extent(vk::Extent3D { width: extent.width, height: extent.height, depth: 1 });
        unsafe {
            d.cmd_begin_rendering(cmd, &info);
            d.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::GRAPHICS, self.copy.read);
            d.cmd_set_viewport(
                cmd,
                0,
                &[vk::Viewport { x: 0.0, y: 0.0, width: extent.width as f32, height: extent.height as f32, min_depth: 0.0, max_depth: 1.0 }],
            );
            d.cmd_set_scissor(cmd, 0, &[area]);
            self.gpu.push_fn.cmd_push_descriptor_set(cmd, vk::PipelineBindPoint::GRAPHICS, self.copy.layout, 0, &writes);
            d.cmd_push_constants(cmd, self.copy.layout, vk::ShaderStageFlags::VERTEX | vk::ShaderStageFlags::FRAGMENT, 0, params.bytes());
            d.cmd_draw(cmd, 3, 1, 0, 0);
            d.cmd_end_rendering(cmd);
        }
        barrier(&d, cmd, target, vk::ImageAspectFlags::COLOR, Self::efb_attachment(), to_src);
        unsafe { d.cmd_copy_image_to_buffer(cmd, target, to_src.0, self.copy_back.buffer, &[region]) };
        Ok(true)
    }

    /// Records reading `peeks`, pixels of the picture as it is after the commands so far, into frame
    /// slot `f`'s read-back buffer, from its `first`th pixel on. Called inside a render pass, which
    /// it ends and begins again.
    fn peek(&mut self, cmd: vk::CommandBuffer, f: usize, peeks: &[Peek], first: usize) {
        let d = self.gpu.device.clone();
        unsafe { d.cmd_end_rendering(cmd) };
        let extent = self.efb_extent();
        // The middle of the console's pixel.
        let place = |v: u16, scale: f32, max: u32| (((f32::from(v) + 0.5) * scale) as i32).clamp(0, max as i32 - 1);
        let to_src = (vk::ImageLayout::TRANSFER_SRC_OPTIMAL, vk::PipelineStageFlags2::ALL_TRANSFER, vk::AccessFlags2::TRANSFER_READ);
        for depth in [false, true] {
            let (aspect, image, attached) = match depth {
                true => (vk::ImageAspectFlags::DEPTH, self.efb_depth.image, Self::depth_attachment()),
                false => (vk::ImageAspectFlags::COLOR, self.efb_color.image, Self::efb_attachment()),
            };
            let layers = vk::ImageSubresourceLayers::default().aspect_mask(aspect).layer_count(1);
            let regions: Vec<vk::BufferImageCopy> = peeks
                .iter()
                .enumerate()
                .filter(|(_, peek)| peek.depth == depth)
                .map(|(n, peek)| {
                    vk::BufferImageCopy::default()
                        .buffer_offset(((first + n) * PEEK_BYTES) as u64)
                        .image_subresource(layers)
                        .image_offset(vk::Offset3D { x: place(peek.x, self.efb_scale[0], extent.width), y: place(peek.y, self.efb_scale[1], extent.height), z: 0 })
                        .image_extent(vk::Extent3D { width: 1, height: 1, depth: 1 })
                })
                .collect();
            let Some(x0) = regions.iter().map(|r| r.image_offset.x).min() else { continue };
            let y0 = regions.iter().map(|r| r.image_offset.y).min().unwrap_or(0);
            let x1 = regions.iter().map(|r| r.image_offset.x).max().unwrap_or(x0);
            let y1 = regions.iter().map(|r| r.image_offset.y).max().unwrap_or(y0);
            let area = vk::Rect2D { offset: vk::Offset2D { x: x0, y: y0 }, extent: vk::Extent2D { width: (x1 - x0 + 1) as u32, height: (y1 - y0 + 1) as u32 } };
            let resolved = self.resolve(cmd, aspect, area, to_src);
            if resolved.is_none() {
                barrier(&d, cmd, image, aspect, attached, to_src);
            }
            unsafe { d.cmd_copy_image_to_buffer(cmd, resolved.unwrap_or(image), to_src.0, self.frames[f].peeked.buffer, &regions) };
            if resolved.is_none() {
                barrier(&d, cmd, image, aspect, to_src, attached);
            }
        }
        let written = [vk::MemoryBarrier2::default()
            .src_stage_mask(vk::PipelineStageFlags2::COPY)
            .src_access_mask(vk::AccessFlags2::TRANSFER_WRITE)
            .dst_stage_mask(vk::PipelineStageFlags2::HOST)
            .dst_access_mask(vk::AccessFlags2::HOST_READ)];
        unsafe { d.cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().memory_barriers(&written)) };
        self.begin_efb(cmd, false);
    }

    /// Hands the game the pixels it asked for that the graphics card has read by now. Slot `f`'s
    /// commands have finished.
    fn answer_peeks(&mut self, f: usize) {
        for slot in 0..self.frames.len() {
            let frame = &self.frames[slot];
            let done = frame.peeks.is_some() && (slot == f || frame.submitted && unsafe { self.gpu.device.get_fence_status(frame.fence) } == Ok(true));
            if !done {
                continue;
            }
            let Some((number, peeks, answers)) = self.frames[slot].peeks.take() else { continue };
            let bytes = self.frames[slot].peeked.read(peeks.len() * PEEK_BYTES);
            let found: Vec<(Peek, u32)> = peeks.iter().zip(bytes.chunks_exact(PEEK_BYTES)).map(|(peek, bytes)| (*peek, peeked(self.color, peek, bytes))).collect();
            answers.give(number, &found);
        }
    }

    /// Whether `image` is a framebuffer copy made of an HDR render target: its colour channels
    /// hold the signal divided down, as the render target's do.
    fn is_hdr_copy(&self, image: &Image) -> bool {
        self.color == Color::Hdr && image.format == DEEP_FORMAT
    }

    /// `area` of the render target with the framebuffer line above it and the one below, which
    /// a copy filter reads, as far as the render target goes.
    fn with_filter_lines(&self, area: vk::Rect2D) -> vk::Rect2D {
        let extent = self.efb_extent();
        let line = self.efb_scale[1].ceil() as i32 + 1;
        let top = (area.offset.y - line).max(0);
        let bottom = (area.offset.y + area.extent.height as i32 + line).min(extent.height as i32);
        vk::Rect2D { offset: vk::Offset2D { x: area.offset.x, y: top }, extent: vk::Extent2D { width: area.extent.width, height: (bottom - top).max(1) as u32 } }
    }

    /// The picture a display copy of the framebuffer region `source` (`src` in the render
    /// target) shows when it has a copy filter or a gamma: the region through both, in an image
    /// of its own that is left ready to be copied from, at the place it has in the render
    /// target. The render target's colour (resolved, if multisampled) is ready to be copied
    /// from, and is left so. Without `mixed`, the filter's weights all go to the line itself
    /// (see `mix_shown_lines`). Called outside a render pass.
    #[allow(clippy::too_many_arguments)]
    fn filter_picture(&mut self, cmd: vk::CommandBuffer, f: usize, source: Rect, src: vk::Rect2D, filter: &CopyFilter, mixed: bool, gamma: f32) -> Result<vk::Image> {
        let d = self.gpu.device.clone();
        let extent = self.efb_extent();
        if self.filtered.as_ref().is_none_or(|image| image.extent != extent) {
            use vk::ImageUsageFlags as U;
            let usage = U::COLOR_ATTACHMENT | U::TRANSFER_SRC | U::SAMPLED;
            let image = self.gpu.create_image(&mut self.alloc, self.color.format(), extent, 1, usage, vk::ImageAspectFlags::COLOR)?;
            if let Some(old) = self.filtered.replace(image) {
                self.frames[f].garbage.push(old);
            }
        }
        let (target, target_view) = self.filtered.as_ref().map(|image| (image.image, image.view)).expect("just made");
        let picture = match &self.efb_resolved {
            Some([color, _]) => color,
            None => &self.efb_color,
        };
        let to_src = (vk::ImageLayout::TRANSFER_SRC_OPTIMAL, vk::PipelineStageFlags2::ALL_TRANSFER, vk::AccessFlags2::TRANSFER_READ);
        let read = Self::shader_read();
        barrier(&d, cmd, picture.image, vk::ImageAspectFlags::COLOR, to_src, read);
        // What it held was copied from by an earlier frame.
        let before = (vk::ImageLayout::UNDEFINED, vk::PipelineStageFlags2::ALL_TRANSFER, vk::AccessFlags2::NONE);
        barrier(&d, cmd, target, vk::ImageAspectFlags::COLOR, before, Self::efb_attachment());

        let color = [vk::RenderingAttachmentInfo::default()
            .image_view(target_view)
            .image_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)
            .load_op(vk::AttachmentLoadOp::DONT_CARE)
            .store_op(vk::AttachmentStoreOp::STORE)];
        let info = vk::RenderingInfo::default().render_area(src).layer_count(1).color_attachments(&color);
        // The image is the render target's size, so a place in one is the same place in the other.
        let v = self.efb_scale[1] / extent.height as f32;
        let index = if gamma == 1.0 { 0 } else if gamma < 2.0 { 1 } else { 2 };
        let scales = if self.color == Color::Hdr { [hdr::HEADROOM, 1.0 / hdr::HEADROOM] } else { [0.0; 2] };
        let params = CopyParams::new(source, [0.0, 0.0, 1.0, 1.0], v, 0, index << 4 | u32::from(!mixed) << 6, filter, scales);
        let image_info = [vk::DescriptorImageInfo { sampler: vk::Sampler::null(), image_view: picture.view, image_layout: read.0 }];
        let sampler_info =
            [vk::DescriptorImageInfo { sampler: self.copy.sampler, image_view: vk::ImageView::null(), image_layout: vk::ImageLayout::UNDEFINED }];
        let writes = [
            vk::WriteDescriptorSet::default().dst_binding(0).descriptor_type(vk::DescriptorType::SAMPLED_IMAGE).image_info(&image_info),
            vk::WriteDescriptorSet::default().dst_binding(2).descriptor_type(vk::DescriptorType::SAMPLER).image_info(&sampler_info),
        ];
        unsafe {
            d.cmd_begin_rendering(cmd, &info);
            d.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::GRAPHICS, self.copy.show);
            d.cmd_set_viewport(
                cmd,
                0,
                &[vk::Viewport { x: 0.0, y: 0.0, width: extent.width as f32, height: extent.height as f32, min_depth: 0.0, max_depth: 1.0 }],
            );
            d.cmd_set_scissor(cmd, 0, &[src]);
            self.gpu.push_fn.cmd_push_descriptor_set(cmd, vk::PipelineBindPoint::GRAPHICS, self.copy.layout, 0, &writes);
            d.cmd_push_constants(cmd, self.copy.layout, vk::ShaderStageFlags::VERTEX | vk::ShaderStageFlags::FRAGMENT, 0, params.bytes());
            d.cmd_draw(cmd, 3, 1, 0, 0);
            d.cmd_end_rendering(cmd);
        }
        barrier(&d, cmd, target, vk::ImageAspectFlags::COLOR, Self::efb_attachment(), to_src);
        barrier(&d, cmd, picture.image, vk::ImageAspectFlags::COLOR, read, to_src);
        Ok(target)
    }

    /// If the render target is multisampled, resolves its colour or depth (`aspect`) within
    /// `area`, and a pixel around it for filtering, into the single-sample image, leaves that
    /// as `to` and returns it. The rest of that image is left undefined. Called outside a
    /// render pass.
    fn resolve(
        &mut self,
        cmd: vk::CommandBuffer,
        aspect: vk::ImageAspectFlags,
        area: vk::Rect2D,
        to: (vk::ImageLayout, vk::PipelineStageFlags2, vk::AccessFlags2),
    ) -> Option<vk::Image> {
        self.efb_resolved.as_ref()?;
        let is_depth = aspect == vk::ImageAspectFlags::DEPTH;
        if let Some(log) = self.log.as_mut() {
            let inside = |r: vk::Rect2D| {
                r.offset.x <= area.offset.x
                    && r.offset.y <= area.offset.y
                    && r.offset.x + r.extent.width as i32 >= area.offset.x + area.extent.width as i32
                    && r.offset.y + r.extent.height as i32 >= area.offset.y + area.extent.height as i32
            };
            log.now.resolves += 1;
            log.now.resolves_again += u32::from(self.resolved_since[usize::from(is_depth)].is_some_and(inside));
            self.resolved_since[usize::from(is_depth)] = Some(area);
        }
        let [color, depth] = self.efb_resolved.as_ref()?;
        let d = &self.gpu.device;
        let (source, target, attached) =
            if is_depth { (&self.efb_depth, depth, Self::depth_attachment()) } else { (&self.efb_color, color, Self::efb_attachment()) };
        // Resolving reads (and, storing, writes) the multisampled image at the colour output
        // stage, depth included, and writes the resolved one there.
        let resolving = (
            attached.0,
            attached.1 | vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT,
            attached.2 | vk::AccessFlags2::COLOR_ATTACHMENT_READ,
        );
        let written = (attached.0, vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT, vk::AccessFlags2::COLOR_ATTACHMENT_WRITE);
        let earlier_reads = (
            vk::ImageLayout::UNDEFINED,
            vk::PipelineStageFlags2::FRAGMENT_SHADER | vk::PipelineStageFlags2::ALL_TRANSFER,
            vk::AccessFlags2::NONE,
        );
        barriers(d, cmd, &[(source.image, aspect, attached, resolving), (target.image, aspect, earlier_reads, written)]);

        let extent = self.efb_extent();
        let (x0, y0) = ((area.offset.x - 1).max(0), (area.offset.y - 1).max(0));
        let x1 = (area.offset.x + area.extent.width as i32 + 1).min(extent.width as i32);
        let y1 = (area.offset.y + area.extent.height as i32 + 1).min(extent.height as i32);
        let render_area = vk::Rect2D {
            offset: vk::Offset2D { x: x0, y: y0 },
            extent: vk::Extent2D { width: (x1 - x0).max(1) as u32, height: (y1 - y0).max(1) as u32 },
        };
        let attachment = vk::RenderingAttachmentInfo::default()
            .image_view(source.view)
            .image_layout(attached.0)
            .resolve_mode(if is_depth { vk::ResolveModeFlags::SAMPLE_ZERO } else { vk::ResolveModeFlags::AVERAGE })
            .resolve_image_view(target.view)
            .resolve_image_layout(attached.0)
            .load_op(vk::AttachmentLoadOp::LOAD)
            .store_op(vk::AttachmentStoreOp::STORE);
        let colors = [attachment];
        let info = vk::RenderingInfo::default().render_area(render_area).layer_count(1);
        let info = if is_depth { info.depth_attachment(&attachment) } else { info.color_attachments(&colors) };
        unsafe {
            d.cmd_begin_rendering(cmd, &info);
            d.cmd_end_rendering(cmd);
        }

        barriers(d, cmd, &[(target.image, aspect, written, to), (source.image, aspect, resolving, attached)]);
        Some(target.image)
    }

    /// Shows the `src` region of `picture` (the render target, or its resolved copy, ready to
    /// be copied from) on the swapchain image `index`.
    fn blit_to_swapchain(&self, cmd: vk::CommandBuffer, image: vk::Image, extent: vk::Extent2D, picture: vk::Image, src: vk::Rect2D, queries: vk::QueryPool) {
        let d = &self.gpu.device;
        let dst = (vk::ImageLayout::TRANSFER_DST_OPTIMAL, vk::PipelineStageFlags2::ALL_TRANSFER, vk::AccessFlags2::TRANSFER_WRITE);
        barrier(
            d,
            cmd,
            image,
            vk::ImageAspectFlags::COLOR,
            (vk::ImageLayout::UNDEFINED, vk::PipelineStageFlags2::ALL_TRANSFER, vk::AccessFlags2::NONE),
            dst,
        );
        // Bars where the picture does not reach the image's edges; where it covers the whole
        // image, the blit writes every pixel and there is nothing to clear.
        let (x0, y0, x1, y1) = letterbox(extent.width, extent.height, self.settings.aspect);
        if (x0, y0, x1, y1) != (0, 0, extent.width as i32, extent.height as i32) {
            let range = [vk::ImageSubresourceRange::default().aspect_mask(vk::ImageAspectFlags::COLOR).level_count(1).layer_count(1)];
            unsafe { d.cmd_clear_color_image(cmd, image, dst.0, &vk::ClearColorValue { float32: [0.0, 0.0, 0.0, 1.0] }, &range) };
            barrier(d, cmd, image, vk::ImageAspectFlags::COLOR, dst, dst);
        }
        if queries != vk::QueryPool::null() {
            // Past the wait for the image: the clear or the blit is the first work that needs it.
            Self::timestamp(d, cmd, queries, 2);
        }
        let layers = vk::ImageSubresourceLayers::default().aspect_mask(vk::ImageAspectFlags::COLOR).layer_count(1);
        let blit = vk::ImageBlit::default()
            .src_subresource(layers)
            .src_offsets([
                vk::Offset3D { x: src.offset.x, y: src.offset.y, z: 0 },
                vk::Offset3D { x: src.offset.x + src.extent.width as i32, y: src.offset.y + src.extent.height as i32, z: 1 },
            ])
            .dst_subresource(layers)
            .dst_offsets([vk::Offset3D { x: x0, y: y0, z: 0 }, vk::Offset3D { x: x1, y: y1, z: 1 }]);
        unsafe {
            d.cmd_blit_image(
                cmd,
                picture,
                vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                image,
                dst.0,
                &[blit],
                vk::Filter::LINEAR,
            )
        };
    }

    /// Shows the `src` region of `picture` (the render target, its resolved copy or the filtered
    /// picture, ready to be copied from, and left so) on the swapchain image `sc` through the
    /// present shader: scaled into its place, sharpened if the settings say, and for an HDR
    /// swapchain turned into light, with the interface's `layer` (ready to be sampled) laid
    /// over it and the calibration's `patches` shown. The image is left a colour attachment.
    #[allow(clippy::too_many_arguments)]
    fn present_pass(
        &mut self,
        cmd: vk::CommandBuffer,
        sc: &Shown,
        picture: vk::Image,
        src: vk::Rect2D,
        layer: Option<vk::ImageView>,
        patches: &[Patch],
        cover: Option<Cover>,
        queries: vk::QueryPool,
    ) -> Result<()> {
        let d = self.gpu.device.clone();
        let pipeline = self.present.pipeline(&d, sc.format)?;
        let Some((view, size)) = self.picture_image(picture).map(|image| (image.view, image.extent)) else {
            return Err("the picture to show is none of the render target's".into());
        };
        let to_src = (vk::ImageLayout::TRANSFER_SRC_OPTIMAL, vk::PipelineStageFlags2::ALL_TRANSFER, vk::AccessFlags2::TRANSFER_READ);
        let read = Self::shader_read();
        barrier(&d, cmd, picture, vk::ImageAspectFlags::COLOR, to_src, read);
        barrier(
            &d,
            cmd,
            sc.image,
            vk::ImageAspectFlags::COLOR,
            (vk::ImageLayout::UNDEFINED, vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT, vk::AccessFlags2::NONE),
            Self::swapchain_drawn(),
        );
        if queries != vk::QueryPool::null() {
            // Past the wait for the image: this is the first work that needs it.
            Self::timestamp(&d, cmd, queries, 2);
        }
        let (x0, y0, x1, y1) = letterbox(sc.extent.width, sc.extent.height, self.settings.aspect);
        // `src` in the picture's own size.
        let (w, h) = (size.width as f32, size.height as f32);
        let kind = match sc.signal {
            Signal::Sdr => 0,
            Signal::Hdr10 => 1,
            Signal::ScRgb => 2,
        };
        // Dithered where the picture is finer than what it is written to.
        let dither = match (sc.signal, sc.format, self.color) {
            (Signal::Hdr10, _, _) => 10,
            (Signal::ScRgb, _, _) | (Signal::Sdr, _, Color::Eight) => 0,
            (Signal::Sdr, vk::Format::B8G8R8A8_UNORM | vk::Format::R8G8B8A8_UNORM, _) => 8,
            (Signal::Sdr, _, _) => 10,
        };
        let tone = &self.settings.tone;
        let shadows = ((tone.shadows * 100.0).round() as i32 + 64).clamp(0, 255) as u32;
        let mut mode = kind | u32::from(layer.is_some()) << 2 | dither << 4 | shadows << 16;
        // The shader writes scRGB as nits over 80: a Mac's is over what its white is (see
        // `hdr::scrgb_nits`), so the nits it works with are scaled for it.
        let nits = if sc.signal == Signal::ScRgb { hdr::scrgb_scale() } else { 1.0 };
        let mut params = PresentParams {
            src: [src.offset.x as f32 / w, src.offset.y as f32 / h, (src.offset.x + src.extent.width as i32) as f32 / w, (src.offset.y + src.extent.height as i32) as f32 / h],
            dst: [x0 as f32, y0 as f32, x1 as f32, y1 as f32],
            in_scale: if self.color == Color::Hdr { hdr::HEADROOM } else { 1.0 },
            peak: tone.peak * nits,
            paper: tone.paper * nits,
            world: tone.world_white() * nits,
            strength: tone.strength(),
            knee: tone.knee() * nits,
            saturation: tone.saturation,
            peak_code: hdr::pq(tone.peak),
            sharpen: self.settings.sharpen.clamp(0.0, 1.0),
            ..Default::default()
        };
        // The game's interface: where it covers the picture, or all of it (development aid,
        // `SB4_HDR_DEBUG=hud`: tinted).
        if hud_tinted() {
            mode |= 0x2000;
        }
        let shader_write = (vk::PipelineStageFlags2::FRAGMENT_SHADER, vk::AccessFlags2::SHADER_STORAGE_WRITE);
        let shader_read = (vk::PipelineStageFlags2::FRAGMENT_SHADER, vk::AccessFlags2::SHADER_STORAGE_READ);
        let mut cover_buffer = self.no_cover.buffer;
        if let Some(c) = cover.filter(|_| kind != 0) {
            if c.all {
                mode |= 0x1000;
            } else if let Some(buffer) = c.buffer {
                let pack = |a: i64, b: i64| (a.clamp(0, 0xFFFF) as u32) | (b.clamp(0, 0xFFFF) as u32) << 16;
                params.cover_stride = c.stride;
                params.cover_tag = c.tag;
                params.cover_origin = pack(c.rect.offset.x.into(), c.rect.offset.y.into());
                params.cover_size = pack(c.rect.extent.width.into(), c.rect.extent.height.into());
                let scale = [c.rect.extent.width as f32 / (x1 - x0).max(1) as f32, c.rect.extent.height as f32 / (y1 - y0).max(1) as f32];
                params.cover_reach = cover_reach(scale, params.sharpen > 0.0, c.beside);
                cover_buffer = buffer;
                mode |= 8;
                // What the interface's draws wrote, read here.
                buffer_barrier(&d, cmd, buffer, shader_write, shader_read);
            }
        }
        // The patches are read from the interface's layer.
        for (i, patch) in patches.iter().take(if layer.is_some() { 2 } else { 0 }).enumerate() {
            let [x0, y0, x1, y1] = patch.rect.map(|v| v.round().clamp(0.0, 65535.0) as u32);
            // (The picture as without HDR, to compare, is in the second's rectangle.)
            let i = if patch.compare { 1 } else { i };
            params.patches[i] = [x0 | y0 << 16, x1 | y1 << 16];
            // (Levels that are signals are shown as the world is, in the shader's own units.)
            let unit = if patch.signal { 1.0 } else { nits };
            params.levels[2 * i] = patch.levels[0] * unit;
            params.levels[2 * i + 1] = patch.levels[1] * unit;
            mode |= match patch.compare {
                true => 0x4000,
                false => 0x100 << i | u32::from(patch.signal) << (10 + i),
            };
        }
        params.mode = mode;
        let bytes = unsafe { std::slice::from_raw_parts((&params as *const PresentParams).cast::<u8>(), std::mem::size_of::<PresentParams>()) };
        let color = [vk::RenderingAttachmentInfo::default()
            .image_view(sc.view)
            .image_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)
            .load_op(vk::AttachmentLoadOp::DONT_CARE)
            .store_op(vk::AttachmentStoreOp::STORE)];
        let area = vk::Rect2D { offset: vk::Offset2D::default(), extent: sc.extent };
        let info = vk::RenderingInfo::default().render_area(area).layer_count(1).color_attachments(&color);
        let image_info = |view: vk::ImageView| [vk::DescriptorImageInfo { sampler: vk::Sampler::null(), image_view: view, image_layout: read.0 }];
        let (picture_info, layer_info) = (image_info(view), image_info(layer.unwrap_or(self.white.view)));
        let sampler_info =
            [vk::DescriptorImageInfo { sampler: self.copy.sampler, image_view: vk::ImageView::null(), image_layout: vk::ImageLayout::UNDEFINED }];
        let cover_info = [vk::DescriptorBufferInfo { buffer: cover_buffer, offset: 0, range: vk::WHOLE_SIZE }];
        let writes = [
            vk::WriteDescriptorSet::default().dst_binding(0).descriptor_type(vk::DescriptorType::SAMPLED_IMAGE).image_info(&picture_info),
            vk::WriteDescriptorSet::default().dst_binding(1).descriptor_type(vk::DescriptorType::SAMPLED_IMAGE).image_info(&layer_info),
            vk::WriteDescriptorSet::default().dst_binding(2).descriptor_type(vk::DescriptorType::SAMPLER).image_info(&sampler_info),
            vk::WriteDescriptorSet::default().dst_binding(3).descriptor_type(vk::DescriptorType::STORAGE_BUFFER).buffer_info(&cover_info),
        ];
        unsafe {
            d.cmd_begin_rendering(cmd, &info);
            d.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::GRAPHICS, pipeline);
            d.cmd_set_viewport(
                cmd,
                0,
                &[vk::Viewport { x: 0.0, y: 0.0, width: sc.extent.width as f32, height: sc.extent.height as f32, min_depth: 0.0, max_depth: 1.0 }],
            );
            d.cmd_set_scissor(cmd, 0, &[area]);
            self.gpu.push_fn.cmd_push_descriptor_set(cmd, vk::PipelineBindPoint::GRAPHICS, self.present.layout, 0, &writes);
            d.cmd_push_constants(cmd, self.present.layout, vk::ShaderStageFlags::FRAGMENT, 0, bytes);
            d.cmd_draw(cmd, 3, 1, 0, 0);
            d.cmd_end_rendering(cmd);
        }
        if mode & 8 != 0 && cover.is_some_and(|c| c.again) {
            // Another picture of this frame marks the same buffer: once this one is read.
            let read_write = (vk::PipelineStageFlags2::FRAGMENT_SHADER, vk::AccessFlags2::SHADER_STORAGE_READ | vk::AccessFlags2::SHADER_STORAGE_WRITE);
            buffer_barrier(&d, cmd, cover_buffer, shader_read, read_write);
        }
        barrier(&d, cmd, picture, vk::ImageAspectFlags::COLOR, read, to_src);
        Ok(())
    }

    /// The image of the render target's, or made from it, that `picture` is: the render
    /// target, its resolved copy, the filtered picture (all the render target's size), or an
    /// upscaler's picture (the window's picture's size).
    fn picture_image(&self, picture: vk::Image) -> Option<&Image> {
        let images = [&self.efb_color]
            .into_iter()
            .chain(self.efb_resolved.iter().map(|[color, _]| color))
            .chain(self.filtered.as_ref())
            .chain(self.upscale.iter().flat_map(|u| [u.output(), u.moved()]).flatten())
            .chain(self.ui_pictures.iter().flatten());
        images.into_iter().find(|image| image.image == picture)
    }

    /// HDR: the image the interface is drawn on, `extent` in size (the old one let go when
    /// frame slot `f` is next used).
    fn ui_layer_for(&mut self, f: usize, extent: vk::Extent2D) -> Result<(vk::Image, vk::ImageView)> {
        if self.ui_layer.as_ref().is_none_or(|layer| layer.extent != extent) {
            use vk::ImageUsageFlags as U;
            let usage = U::COLOR_ATTACHMENT | U::TRANSFER_DST | U::SAMPLED;
            let image = self.gpu.create_image(&mut self.alloc, COLOR_FORMAT, extent, 1, usage, vk::ImageAspectFlags::COLOR)?;
            if let Some(old) = self.ui_layer.replace(image) {
                self.frames[f].garbage.push(old);
            }
        }
        Ok(self.ui_layer.as_ref().map(|layer| (layer.image, layer.view)).expect("just made"))
    }

    /// The image for what the window shows but for the interface, where FSR generates frames: what
    /// the interface covers is told from the two, and shown as it is in a generated picture (it
    /// was moved as the world under it moves: the counters tore as the camera turned).
    fn hudless_for(&mut self, f: usize) -> Result<Option<crate::kits::ffx::Image>> {
        // (`SB4_FG_HUDLESS=off`: development aid, without it.)
        static OFF: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        if *OFF.get_or_init(|| std::env::var_os("SB4_FG_HUDLESS").is_some_and(|v| v == "off")) {
            return Ok(None);
        }
        let Some(sc) = self.swapchain.as_ref().filter(|sc| self.framegen.as_ref().is_some_and(|g| g.ffx().is_some() && g.working(Some(sc)))) else {
            return Ok(None);
        };
        let (extent, format) = (sc.extent, sc.format);
        if self.hudless.as_ref().is_none_or(|image| (image.extent, image.format) != (extent, format)) {
            use vk::ImageUsageFlags as U;
            let usage = U::COLOR_ATTACHMENT | U::TRANSFER_DST | U::SAMPLED;
            let image = self.gpu.create_image(&mut self.alloc, format, extent, 1, usage, vk::ImageAspectFlags::COLOR)?;
            self.frames[f].garbage.extend(self.hudless.replace(image));
        }
        Ok(self.hudless.as_ref().map(|image| crate::kits::ffx::Image { image: image.image, format, extent }))
    }

    /// Draws `picture` there, as it goes to the window (see there), ready to be read by FSR.
    fn draw_hudless(&mut self, cmd: vk::CommandBuffer, hudless: crate::kits::ffx::Image, picture: vk::Image, src: vk::Rect2D) -> Result<()> {
        let (Some(image), Some(sc)) = (self.hudless.as_ref(), self.swapchain.as_ref()) else { return Ok(()) };
        let there = Shown {
            image: hudless.image,
            view: image.view,
            extent: hudless.extent,
            format: hudless.format,
            signal: sc.signal,
            mode: sc.mode,
            readable: false,
            handed_over: vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
        };
        let d = self.gpu.device.clone();
        // (FSR's reading of the one before, on the same queue, is done first.)
        let readers = vk::PipelineStageFlags2::COMPUTE_SHADER | vk::PipelineStageFlags2::FRAGMENT_SHADER;
        let writers = vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT | vk::PipelineStageFlags2::ALL_TRANSFER;
        let wait = [vk::MemoryBarrier2::default().src_stage_mask(readers).dst_stage_mask(writers)];
        unsafe { d.cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().memory_barriers(&wait)) };
        let drawn = if self.through_pass(there.signal, there.format) {
            self.present_pass(cmd, &there, picture, src, None, &[], None, vk::QueryPool::null())?;
            Self::swapchain_drawn()
        } else {
            self.blit_to_swapchain(cmd, there.image, there.extent, picture, src, vk::QueryPool::null());
            Self::swapchain_written()
        };
        let read = (there.handed_over, readers, vk::AccessFlags2::SHADER_SAMPLED_READ);
        barrier(&d, cmd, there.image, vk::ImageAspectFlags::COLOR, drawn, read);
        Ok(())
    }

    /// Whether the picture goes to a window's image of that signal and format through the present
    /// pass, and is not copied as it is. (An HDR render target always does: should the screen stop
    /// offering HDR while the game runs, the pass shows its signal up to white.)
    fn through_pass(&self, signal: Signal, format: vk::Format) -> bool {
        let eight_bit = matches!(format, vk::Format::B8G8R8A8_UNORM | vk::Format::R8G8B8A8_UNORM);
        signal != Signal::Sdr || self.settings.sharpen > 0.0 || self.color == Color::Hdr || (self.color != Color::Eight && eight_bit)
    }

    /// The swapchain image's state after the picture is blitted onto it…
    fn swapchain_written() -> (vk::ImageLayout, vk::PipelineStageFlags2, vk::AccessFlags2) {
        (vk::ImageLayout::TRANSFER_DST_OPTIMAL, vk::PipelineStageFlags2::ALL_TRANSFER, vk::AccessFlags2::TRANSFER_WRITE)
    }

    /// …and after the overlay is drawn over it.
    fn swapchain_drawn() -> (vk::ImageLayout, vk::PipelineStageFlags2, vk::AccessFlags2) {
        (
            vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
            vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT,
            vk::AccessFlags2::COLOR_ATTACHMENT_WRITE | vk::AccessFlags2::COLOR_ATTACHMENT_READ,
        )
    }

    fn timestamp(d: &ash::Device, cmd: vk::CommandBuffer, pool: vk::QueryPool, query: u32) {
        unsafe { d.cmd_write_timestamp2(cmd, vk::PipelineStageFlags2::ALL_COMMANDS, pool, query) };
    }

    /// Takes the graphics card's time on the frame last recorded in slot `f`, now that it has
    /// finished, to the overlay and the frame log: the time from the start of its work to just
    /// before the picture is put on the swapchain image, plus the time from after the wait for
    /// that image to the end.
    fn read_gpu_time(&mut self, f: usize) {
        let at = self.frames[f].timed_at.take();
        let row = self.query_rows[f].take();
        let upscale_timed = std::mem::take(&mut self.frames[f].upscale_timed);
        let timed = std::mem::take(&mut self.frames[f].timed);
        if at.is_none() && row.is_none() && !timed {
            return;
        }
        let mut data = [0u64; 4];
        let read = unsafe { self.gpu.device.get_query_pool_results(self.frames[f].queries, 0, &mut data, vk::QueryResultFlags::TYPE_64) };
        if read.is_err() {
            return;
        }
        let bits = self.gpu.timestamp_bits;
        let mask = if bits >= 64 { u64::MAX } else { (1u64 << bits) - 1 };
        let span = |a: u64, b: u64| (b & mask).wrapping_sub(a & mask) & mask;
        let ticks = span(data[0], data[1]) + span(data[2], data[3]);
        let ms = ticks as f64 * f64::from(self.gpu.limits.timestamp_period) / 1e6;
        if timed {
            let average = if self.frames[f].between { &mut self.between_ms } else { &mut self.gpu_ms };
            *average = Some(average.map_or(ms as f32, |was| 0.9 * was + 0.1 * ms as f32));
            // (While none is made between, what one cost goes back to what it usually is, a fifth of a
            // traced one: measured as a level loads, it was far more, and none was made again.)
            if !self.frames[f].between && let (Some(traced), Some(between)) = (self.gpu_ms, self.between_ms.as_mut()) {
                *between += 0.02 * (0.2 * traced - *between);
            }
        }
        if let Some(at) = at {
            self.overlay.gpu_time(at, ms as f32);
        }
        if let (Some(row), Some(log)) = (row, self.log.as_mut()) {
            let wait_us = span(data[1], data[2]) as f64 * f64::from(self.gpu.limits.timestamp_period) / 1e3;
            log.gpu_time(row, (ms * 1000.0) as u32, wait_us as u32);
            // The upscaler's share, read apart: a frame that did not reach it left them unwritten.
            let mut up = [0u64; 2];
            if upscale_timed
                && unsafe { self.gpu.device.get_query_pool_results(self.frames[f].queries, 4, &mut up, vk::QueryResultFlags::TYPE_64) }.is_ok()
            {
                let us = span(up[0], up[1]) as f64 * f64::from(self.gpu.limits.timestamp_period) / 1e3;
                log.upscale_time(row, us as u32);
            }
        }
    }

    /// Path tracing (see [`crate::trace`]): the frame's 3D scene found among its draws, and the
    /// light falling on it traced, for the draws of its surfaces lit by the game's lights to
    /// be drawn lit by it instead: which commands those are (none where tracing is off, the
    /// frame has no 3D scene, or the tracing failed, which leaves it off). `blocks` are the
    /// draws' blocks of a picture between game frames, `before` those of the picture before.
    fn trace_frame(
        &mut self,
        cmd: vk::CommandBuffer,
        f: usize,
        frame: &Frame,
        blocks: Option<&[Blocks]>,
        blended: Option<&dyn Blend>,
        before: Option<&[Blocks]>,
        seen: bool,
    ) -> Vec<Traced> {
        self.traced_views = None;
        self.light_before = false;
        self.traced_for_reconstruction = false;
        if !self.tracing_wanted() {
            if let Some(tracer) = &mut self.tracer {
                tracer.forget();
            }
            return Vec::new();
        }
        // Denoised by DLSS Ray Reconstruction as it upscales, where it is on and can, else by the
        // game's own denoiser.
        let reconstruct = self.reconstructs();
        let traced = self.trace_scene(cmd, f, frame, blocks, blended, before, seen, reconstruct);
        // (Not for a game frame drawn for its copies alone, which is not upscaled, nor for one
        // between two of the upscaler's, which is the last moved on: the next picture it is given
        // is traced for it.)
        if reconstruct && !self.traced_for_reconstruction && !self.trace_broken && seen {
            // Not traced: it goes on with guides that change nothing.
            let extent = self.efb_extent();
            if let Some(tracer) = self.tracer.as_mut() {
                match tracer.neutral_guides(&self.gpu, &mut self.alloc, cmd, extent) {
                    Ok(()) => self.traced_for_reconstruction = true,
                    Err(e) => {
                        eprintln!("[render] path tracing is off: {e}");
                        self.trace_broken = true;
                    }
                }
            }
        }
        // Development aid (`SB4_PT_LOG`): where pictures stop being traced, and are again.
        static TRACED: AtomicBool = AtomicBool::new(false);
        if std::env::var_os("SB4_PT_LOG").is_some() && TRACED.swap(self.traced_views.is_some(), Ordering::Relaxed) != self.traced_views.is_some() {
            eprintln!("[trace] frame {}: {}", frame.number, if self.traced_views.is_some() { "traced from here on" } else { "not traced from here on" });
        }
        traced
    }

    /// The frame's scene traced, for [`Renderer::trace_frame`] (see there), with the guides of
    /// DLSS Ray Reconstruction and not the game's own denoiser where `reconstruct`.
    #[allow(clippy::too_many_arguments)]
    fn trace_scene(
        &mut self,
        cmd: vk::CommandBuffer,
        f: usize,
        frame: &Frame,
        blocks: Option<&[Blocks]>,
        blended: Option<&dyn Blend>,
        before: Option<&[Blocks]>,
        seen: bool,
        reconstruct: bool,
    ) -> Vec<Traced> {
        if self.tracer.is_none() {
            match trace::Tracer::new(&self.gpu) {
                Ok(tracer) => self.tracer = Some(tracer),
                Err(e) => {
                    eprintln!("[render] path tracing is off: {e}");
                    self.trace_broken = true;
                    return Vec::new();
                }
            }
        }
        // (Drawn as ever till the tracer's pipelines are compiled.)
        match self.tracer.as_mut().map(trace::Tracer::ready) {
            Some(Ok(true)) => {}
            Some(Ok(false)) | None => return Vec::new(),
            Some(Err(e)) => {
                eprintln!("[render] path tracing is off: {e}");
                self.trace_broken = true;
                return Vec::new();
            }
        }
        match self.find_scene(f, frame, blocks, blended, before) {
            Ok(Some((scene, traced))) => {
                // Development aids, read once: `SB4_PT_DEBUG` (what to show instead of the light),
                // `SB4_PT_FLIP=0`, `SB4_PT_LIGHT` and `SB4_PT_SKY` (gains), `SB4_PT_DENOISE=0`,
                // `SB4_PT_PATHS` (paths a pixel, 1 to 4), `SB4_PT_RATE=1` (the light from around
                // traced for every pixel, not one in four).
                static AIDS: std::sync::OnceLock<(u32, bool, f32, f32, bool, u32, u32)> = std::sync::OnceLock::new();
                let &(debug, flip, light_gain, sky_gain, denoise, paths, rate) = AIDS.get_or_init(|| {
                    let var = |name: &str| std::env::var(name).ok();
                    (
                        var("SB4_PT_DEBUG").and_then(|v| v.parse().ok()).unwrap_or(0),
                        // (Found with `SB4_PT_DEBUG=2` on an RTX 5090: see `trace::Options::flip`.)
                        var("SB4_PT_FLIP").is_none_or(|v| v != "0"),
                        env_f32("SB4_PT_LIGHT", 1.0),
                        env_f32("SB4_PT_SKY", 0.0),
                        var("SB4_PT_DENOISE").is_none_or(|v| v != "0"),
                        var("SB4_PT_PATHS").and_then(|v| v.parse().ok()).unwrap_or(1),
                        var("SB4_PT_RATE").and_then(|v| v.parse().ok()).unwrap_or(2).clamp(1, 2),
                    )
                });
                let denoise = denoise && !reconstruct;
                let options = trace::Options {
                    bounces: u32::from(self.settings.path_tracing.bounces.clamp(1, 4)),
                    paths,
                    // (The game's denoiser fills in the light from around between the pixels traced.)
                    rate: if denoise { rate } else { 1 },
                    debug,
                    flip,
                    light_gain,
                    sky_gain,
                    denoise,
                    guides: reconstruct,
                    // (While pictures are drawn by it that are not traced: frames between come.)
                    between: std::mem::take(&mut self.light_drawn_again) && reconstruct,
                };
                let extent = self.efb_extent();
                let Some(tracer) = self.tracer.as_mut() else { return Vec::new() };
                // A picture drawn for its copies alone, which the next one shown may read (the
                // game's frame, where the pictures between two are shown), is lit by the last light
                // traced: another of its own cost as much as one shown, and the light gathered over
                // the pictures shown started over after each (it is not one of them). So is one
                // between two of the upscaler's, which knows where its surfaces were in the last.
                // (With Ray Reconstruction too, which is given only the pictures traced, each with
                // the light traced for it.)
                if !seen && tracer.extent() == Some(extent) && let Some(views) = tracer.between_views().or_else(|| tracer.light_views()) {
                    self.light_drawn_again = true;
                    self.traced_views = Some(views);
                    self.light_before = before.is_some();
                    return traced;
                }
                match tracer.record(&self.gpu, &mut self.alloc, cmd, f, &scene, extent, options) {
                    Ok(()) => {
                        self.trace_cut = false;
                        self.traced_views = tracer.light_views();
                        self.traced_for_reconstruction = reconstruct;
                        traced
                    }
                    Err(e) => {
                        eprintln!("[render] path tracing is off: {e}");
                        self.trace_broken = true;
                        Vec::new()
                    }
                }
            }
            Ok(None) => {
                // No 3D scene: the next one is another.
                if let Some(tracer) = &mut self.tracer {
                    tracer.forget();
                }
                Vec::new()
            }
            Err(e) => {
                eprintln!("[render] path tracing is off: {e}");
                self.trace_broken = true;
                Vec::new()
            }
        }
    }

    /// The frame's 3D scene, for [`Renderer::trace_frame`]: its solid surfaces (unblended,
    /// drawn with a perspective and tested and written depth) seen by the main camera (the
    /// projection and viewport with the most of them), and its sky (as solid, but not written
    /// to depth); and which commands are its surfaces lit by the game's lights. `None` where
    /// there is none.
    fn find_scene(
        &mut self,
        f: usize,
        frame: &Frame,
        blocks: Option<&[Blocks]>,
        blended: Option<&dyn Blend>,
        before: Option<&[Blocks]>,
    ) -> Result<Option<(trace::Scene, Vec<Traced>)>> {
        let consts = &frame.consts[..];
        // Each draw that may be of the scene: its command, part of the scene, camera (viewport
        // and projection, as words), whether the game's lights light it, and whether its alpha
        // test may drop pixels.
        let mut found: Vec<(usize, usize, [u32; 8], bool, bool)> = Vec::new();
        let mut cameras: Vec<([u32; 8], u64)> = Vec::new();
        // Development aid (`SB4_PT_LOG`): draws left out, by why.
        let mut left = [0u32; 8];
        // The game's stand-in reflections (see [`mirrored`]), not drawn where the light is traced.
        let mut mirrors: Vec<usize> = Vec::new();
        let mut left_blends: Vec<((u32, u32), u32)> = Vec::new();
        let mut left_copies: Vec<usize> = Vec::new();
        let mut reflect_only: Vec<usize> = Vec::new();
        // The game's own shadows, not drawn where the light is traced. (Other volumes are drawn
        // as they are, with the colour added by their alpha: taking them for shadows, the line
        // under Yoshi's aiming arrow was added over the whole of its box.)
        let (shadows, cut) = game_shadows(shading(&frame.commands));
        // (The cut is by a copy of the framebuffer.)
        let shows_copy = |draw: &Draw| draw.textures.iter().any(|t| t.id != 0 && (t.id & COPY_ID != 0 || self.copies.contains(&t.id)));
        let cut = cut.filter(|&(i, _)| matches!(&frame.commands[i], Command::Draw(draw) if shows_copy(draw)));
        for (i, command) in frame.commands.iter().enumerate() {
            let Command::Draw(draw) = command else { continue };
            let s = &draw.state;
            // (All of it is cut off with no volume to be seen in: Sweet Mystery's hidden floor, which
            // laid the shadows of its panels on the tables it lies over.)
            if cut.is_some_and(|(cut, any)| i < cut && !any) {
                left[6] += 1;
                continue;
            }
            // (The volumes, shadows or not, draw into alpha only: no colour of the scene.)
            if shadow_volume(s) || shadows.binary_search(&i).is_ok() {
                left[5] += 1;
                continue;
            }
            if draw.topology != Topology::Triangles || draw.index_count < 3 || s.depth_from_texture || draw.six_bits || s.cull == 3 {
                left[0] += 1;
                continue;
            }
            // (The game's stand-in reflections, blended or not, drawn with a mirrored camera:
            // the light traced reflects the scene for real. Of the 3D scene alone: the
            // interface's may be drawn flat with any matrix.)
            let b = blocks.and_then(|b| b.get(i)).copied().unwrap_or(draw.blocks);
            if xf_word(&b, consts, blended, 0x26) == Some(0) && mirrored(&b, consts, blended) {
                left[7] += 1;
                mirrors.push(i);
                continue;
            }
            // Drawn over what is behind (unblended, or blended by its alpha, as the levels are)
            // and written to depth: a solid surface.
            let blend_on = s.blend & 1 != 0;
            let logic_on = !blend_on && s.blend >> 1 & 1 != 0 && s.blend >> 12 & 0xF != 3;
            let over = blend_on && s.blend >> 11 & 1 == 0 && matches!((s.blend >> 8 & 7, s.blend >> 5 & 7), (4, 5) | (1, 0));
            // Or seen through: blended by its alpha, tested against depth and not written to it.
            // Or a glow: added (by its alpha, or as it is), tested and not written.
            let tested_unwritten = s.depth & 1 != 0 && s.depth >> 4 & 1 == 0;
            let see_through = over && s.blend >> 8 & 7 == 4 && tested_unwritten;
            let glow = blend_on && s.blend >> 11 & 1 == 0 && matches!((s.blend >> 8 & 7, s.blend >> 5 & 7), (4, 1) | (1, 1)) && tested_unwritten;
            if ((blend_on && !(over && s.depth >> 4 & 1 != 0)) || logic_on) && !see_through && !glow {
                left[1] += 1;
                match left_blends.iter_mut().find(|b| b.0 == (s.blend, s.depth)) {
                    Some(b) => b.1 += 1,
                    None => left_blends.push(((s.blend, s.depth), 1)),
                }
                continue;
            }
            // (A sky may be drawn with no depth test; a solid surface is tested and written.)
            if s.blend >> 3 & 1 == 0 || (s.depth & 1 == 0 && s.depth >> 4 & 1 != 0) {
                left[2] += 1;
                continue;
            }
            let [_, _, vw, vh] = s.viewport.map(f32::from_bits);
            if !(vw > 0.0) || vh == 0.0 || !vh.is_finite() || !vw.is_finite() {
                left[0] += 1;
                continue;
            }
            // What shows a framebuffer copy (a reflection, a picture of the screen) is drawn as
            // it is: given what it reflects, unless it glows (water, ice: what is under them is
            // the copy, drawn as it is).
            let copy = shows_copy(draw);
            if copy && !glow {
                reflect_only.push(i);
            } else if copy {
                left[3] += 1;
                left_copies.push(i);
                continue;
            }
            let xf = |at: u32| xf_word(&b, consts, blended, at);
            if xf(0x26) != Some(0) {
                left[4] += 1;
                continue;
            }
            let (Some(p0), Some(p1), Some(p2), Some(p3)) = (xf(0x20), xf(0x21), xf(0x22), xf(0x23)) else { continue };
            let camera = [s.viewport[0], s.viewport[1], s.viewport[2], s.viewport[3], p0, p1, p2, p3];
            let solid = s.depth & 1 != 0 && s.depth >> 4 & 1 != 0;
            let centred = centred_on_eye(&b, consts, blended);
            // (What is seen through or glows round the camera, a sky's clouds or sun, is drawn as
            // it is.)
            // (Nor at all with `SB4_PT_DEBUG` 128, to time them: see `trace::Options::debug`.)
            static PLAIN: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
            let plain = *PLAIN.get_or_init(|| std::env::var("SB4_PT_DEBUG").ok().and_then(|v| v.parse::<u32>().ok()).is_some_and(|d| d & 128 != 0));
            if (see_through || glow) && (centred || plain) {
                left[1] += 1;
                continue;
            }
            let part = match () {
                _ if see_through || copy => trace::SEE_THROUGH,
                _ if glow => trace::GLOWS,
                _ if !solid || centred => trace::SKY,
                _ if cut.is_some_and(|(cut, _)| i < cut) => trace::CUT_OFF,
                _ if s.cull == 0 => trace::TWO_SIDED,
                _ => trace::ONE_SIDED,
            };
            // (A channel lit by no light gives its ambient colour only: see uber.wgsl's
            // `chan_has_lights`.)
            let has_lights = |c: u32| c & 2 != 0 && (c >> 2 & 15 | c >> 11 & 15) != 0;
            let lit = xf(0x0E).is_some_and(has_lights) || xf(0x0F).is_some_and(has_lights);
            if matches!(part, trace::ONE_SIDED | trace::TWO_SIDED | trace::CUT_OFF) {
                let triangles = u64::from(draw.index_count / 3);
                match cameras.iter_mut().find(|c| c.0 == camera) {
                    Some(c) => c.1 += triangles,
                    None => cameras.push((camera, triangles)),
                }
            }
            let tested = word_at(consts, blended, b.bp + 0xF3).is_some_and(alpha_test_drops);
            found.push((i, part, camera, lit, tested));
        }
        let Some(&(main, _)) = cameras.iter().max_by_key(|c| c.1) else { return Ok(None) };
        let [across, down] = self.efb_scale;
        let aspect = self.settings.aspect as f32;
        let native_x = across * aspect.min(16.0 / 9.0) / aspect;
        let mut parts: [Vec<trace::Record>; trace::PARTS] = Default::default();
        let mut views: Vec<vk::ImageView> = vec![self.white.view];
        let mut samplers: Vec<vk::Sampler> = Vec::new();
        let mut view_slots: FastMap<vk::ImageView, u32> = FastMap::default();
        let mut sampler_slots: FastMap<vk::Sampler, u32> = FastMap::default();
        view_slots.insert(self.white.view, 0);
        let mut traced = vec![Traced::No; frame.commands.len()];
        for &(i, part, _, lit, tested) in found.iter().filter(|x| x.2 == main) {
            let Command::Draw(draw) = &frame.commands[i] else { continue };
            let (vertex_buffer, index_buffer, first_vertex, first_index) = if draw.geometry == 0 {
                (trace::FRAME_BUFFER, trace::FRAME_BUFFER, 0, draw.first_index)
            } else {
                let Some(p) = self.heap.placed.get(&draw.geometry) else { continue };
                if p.vertex_arena >= trace::GEOMETRY_BUFFERS || p.index_arena >= trace::GEOMETRY_BUFFERS {
                    continue;
                }
                (p.vertex_arena as u32, p.index_arena as u32, p.first_vertex, p.first_index + draw.first_index)
            };
            let b = blocks.and_then(|b| b.get(i)).copied().unwrap_or(draw.blocks);
            let data = if self.settings.texture_filter == TextureFilter::Game { 0 } else { data_units(draw, &b, consts) };
            let units = self.units(draw, data)?;
            let mut slots = [0u32; 8];
            for (u, slot) in slots.iter_mut().enumerate() {
                let next = views.len() as u32;
                let tex = *view_slots.entry(units.views[u]).or_insert_with(|| {
                    if next < TRACED_TEXTURES {
                        views.push(units.views[u]);
                        next
                    } else {
                        0
                    }
                });
                let next = samplers.len() as u32;
                let smp = *sampler_slots.entry(units.samplers[u]).or_insert_with(|| {
                    if next < TRACED_SAMPLERS {
                        samplers.push(units.samplers[u]);
                        next
                    } else {
                        0
                    }
                });
                *slot = tex | smp << 16;
            }
            let mut record_blocks = Blocks {
                x_scale: across.to_bits(),
                native_lod: units.native_lod | blended_by_alpha(&draw.state, draw.six_bits) << 17 | self.upscale_take_back() << 24,
                native_x: native_x.max(1.0).to_bits(),
                native_y: down.max(1.0).to_bits(),
                samples: 1,
                pixel_x: (native_x / across).to_bits(),
                ..b
            };
            let mut flags = 0;
            if tested {
                flags |= trace::ALPHA_TESTED;
            }
            if lit {
                flags |= trace::LIT;
            }
            if part == trace::SEE_THROUGH {
                flags |= trace::SEEN_THROUGH;
            }
            // (Not what the game's lights light: a character's hair or dress, mixed at its edge.)
            if matches!(part, trace::ONE_SIDED | trace::TWO_SIDED | trace::CUT_OFF) && !tested && !lit && blended_by_alpha(&draw.state, draw.six_bits) == 2 {
                flags |= trace::MIXED;
            }
            let reflects = reflect_only.contains(&i);
            if reflects {
                flags |= trace::REFLECTS_ONLY;
            }
            if part == trace::GLOWS && draw.state.blend >> 8 & 7 == 4 {
                flags |= trace::GLOW_BY_ALPHA;
            }
            if draw.state.cull == 2 {
                flags |= trace::TURNED;
            }
            if draw.geometry == 0 && tested && !lit {
                flags |= trace::NOT_BY_ITSELF;
            }
            if let Some(was) = before.and_then(|b| b.get(i)) {
                record_blocks.prev_matrices = was.matrices;
                record_blocks.prev_xf_regs = was.xf_regs;
                flags |= trace::KNOWN_BEFORE;
            }
            // (Its corners' vertex work, made once a frame for the tracer: its colours, normal, and
            // the texture coordinates it makes, transform register 0x3F.)
            let made = xf_word(&record_blocks, consts, blended, 0x3F).map_or(8, |n| n.min(8));
            parts[part].push(trace::Record {
                blocks: record_blocks,
                vertex_buffer,
                index_buffer,
                first_vertex,
                first_index,
                first_corner: 0,
                corners: draw.index_count / 3 * 3,
                first_made: 0,
                made_words: 11 + 3 * made,
                units: slots,
                flags,
            });
            traced[i] = match () {
                _ if part == trace::SKY || part == trace::GLOWS => Traced::No,
                _ if part == trace::SEE_THROUGH => Traced::SeeThrough { lit, reflects },
                _ if lit => Traced::Lit,
                _ => Traced::Relit,
            };
        }
        let counts = parts.each_ref().map(|p| p.len() as u32);
        let mut records: Vec<trace::Record> = parts.into_iter().flatten().collect();
        let mut corner = 0;
        let mut made = 0;
        for r in &mut records {
            r.first_corner = corner;
            corner += r.corners;
            r.first_made = made;
            made += r.corners * r.made_words;
        }
        // The scene's main lights: those that light the most of it, of the surfaces the game
        // lights; the same as in the picture before as long as they light a fair part of it. (The
        // largest surface's were taken, whichever that was: as one thing went out of sight and
        // another came in, every shadow on the level turned at once, and back.)
        let mut lights: Vec<(u64, u64, u32, u32)> = Vec::new();
        let total = records.len() as u32;
        let solids = (0..counts[trace::ONE_SIDED] + counts[trace::TWO_SIDED]).chain(total - counts[trace::CUT_OFF]..total);
        for r in solids.filter(|&r| records[r as usize].flags & trace::LIT != 0) {
            let (key, corners) = (far_lights(&records[r as usize].blocks, consts, blended), records[r as usize].corners);
            match lights.iter_mut().find(|l| l.0 == key) {
                Some(l) => {
                    l.1 += u64::from(corners);
                    if corners > l.3 {
                        (l.2, l.3) = (r, corners);
                    }
                }
                None => lights.push((key, u64::from(corners), r, corners)),
            }
        }
        let most = lights.iter().max_by_key(|l| l.1).copied();
        let same = lights.iter().find(|l| Some(l.0) == self.main_lights && most.is_some_and(|m| l.1 * 4 >= m.1)).copied();
        let main_light = same.or(most);
        self.main_lights = main_light.map(|l| l.0);
        let light_record = main_light.map_or(trace::NO_RECORD, |l| l.2);
        // With no lights to relight them by, the surfaces the game does not light are drawn as
        // they are (they still cast shadows and pass light on).
        if light_record == trace::NO_RECORD {
            for t in traced.iter_mut().filter(|t| matches!(t, Traced::Relit | Traced::SeeThrough { lit: false, .. })) {
                *t = Traced::No;
            }
        }
        if counts[trace::ONE_SIDED] + counts[trace::TWO_SIDED] + counts[trace::CUT_OFF] == 0 {
            return Ok(None);
        }
        for &i in shadows.iter().chain(&mirrors) {
            traced[i] = Traced::Hidden;
        }
        // Development aid (`SB4_PT_LOG`): the volumes that are not taken for shadows, as their
        // number changes, and how what uses their alpha is drawn.
        static VOLUMES: AtomicU32 = AtomicU32::new(0);
        if std::env::var_os("SB4_PT_LOG").is_some() {
            let drawn = |i: &usize| matches!(&frame.commands[*i], Command::Draw(d) if shadow_volume(&d.state));
            let others: Vec<usize> = (0..frame.commands.len()).filter(drawn).filter(|i| shadows.binary_search(i).is_err()).collect();
            if VOLUMES.swap(others.len() as u32, Ordering::Relaxed) != others.len() as u32 {
                let users: Vec<String> = frame
                    .commands
                    .iter()
                    .enumerate()
                    .filter_map(|(i, c)| match c {
                        Command::Draw(d) if reads_framebuffer_alpha(&d.state) => Some(format!("{i}: {:#x} {:#x}{}", d.state.blend, d.state.depth, if shadows.binary_search(&i).is_ok() { " hidden" } else { "" })),
                        _ => None,
                    })
                    .collect();
                eprintln!("[trace] frame {}: {} shadow draws hidden; volumes drawn: {others:?}; alpha used by [{}]", frame.number, shadows.len(), users.join(", "));
            }
        }
        // Development aid: what was found, now and then.
        static FOUND: AtomicU32 = AtomicU32::new(0);
        if std::env::var_os("SB4_PT_LOG").is_some() && FOUND.fetch_add(1, Ordering::Relaxed) % 300 == 0 {
            let draws = frame.commands.iter().filter(|c| matches!(c, Command::Draw(_))).count();
            let lit = traced.iter().filter(|t| **t == Traced::Lit).count();
            let others = found.iter().filter(|x| x.2 != main).count();
            eprintln!(
                "[trace] {draws} draws: {} one-sided, {} two-sided, {} sky, {} seen through, {} glows ({lit} lit by the game's lights); {} cameras, {others} draws of others; {corner} corners, {} textures, {} samplers; left out: {left:?} (shape, blended, no colour or depth test, copies, flat, the game's shadows, cut off, mirror images)",
                counts[0],
                counts[1],
                counts[2],
                counts[3],
                counts[4],
                cameras.len(),
                views.len(),
                samplers.len()
            );
            // The main lights: the channels' setup and each light of their mask.
            if let Some(r) = records.get(light_record as usize) {
                let b = &r.blocks;
                let chan = [0x0E, 0x0F].map(|at| xf_word(b, consts, blended, at).unwrap_or(0));
                let f = |at: u32| word_at(consts, blended, b.lights + at).map_or(f32::NAN, f32::from_bits);
                eprintln!("[trace] main lights: record {light_record}, channels {chan:x?}");
                for i in 0..8 {
                    if chan.iter().all(|c| ((c >> 2 & 15) | (c >> 11 & 15) << 4) & (1 << i) == 0) {
                        continue;
                    }
                    let at = i * 16;
                    let color = word_at(consts, blended, b.lights + at + 3).unwrap_or(0);
                    let v = |k: u32| [f(at + k), f(at + k + 1), f(at + k + 2)];
                    eprintln!(
                        "[trace]   light {i}: colour {color:08x}, cos {:?}, dist {:?}, at {:?}, towards {:?}",
                        v(4),
                        v(7),
                        v(10),
                        v(13)
                    );
                }
            }
            // The large draws, one a line, once.
            static LISTED: AtomicU32 = AtomicU32::new(0);
            let list_from = std::env::var("SB4_PT_LIST").ok().and_then(|v| v.parse().ok()).unwrap_or(1500);
            if counts[0] + counts[1] >= list_from && LISTED.fetch_add(1, Ordering::Relaxed) == 0 {
                for (i, command) in frame.commands.iter().enumerate() {
                    let Command::Draw(draw) = command else { continue };
                    if draw.index_count < 300 {
                        continue;
                    }
                    let b = blocks.and_then(|b| b.get(i)).copied().unwrap_or(draw.blocks);
                    let xf = |at: u32| xf_word(&b, consts, blended, at);
                    let s = &draw.state;
                    let m = |r: u32, c: u32| word_at(consts, blended, b.matrices + r * 4 + c).map_or(f32::NAN, f32::from_bits);
                    let scale = (m(0, 0) * m(0, 0) + m(1, 0) * m(1, 0) + m(2, 0) * m(2, 0)).sqrt();
                    eprintln!(
                        "[trace] draw {i}: {} triangles, blend {:#x}, depth {:#x}, cull {}, projection {:?}, chan {:x?} {:x?}, matrix 0 scale {scale:.2} at [{:.0} {:.0} {:.0}], textures {:x?}, viewport {:?}, kept {}, taken {}",
                        draw.index_count / 3,
                        s.blend,
                        s.depth,
                        s.cull,
                        xf(0x26),
                        xf(0x0E),
                        xf(0x0F),
                        m(0, 3),
                        m(1, 3),
                        m(2, 3),
                        draw.textures.iter().map(|t| t.id).filter(|&t| t != 0).collect::<Vec<_>>(),
                        s.viewport.map(f32::from_bits),
                        draw.geometry != 0,
                        found.iter().any(|x| x.0 == i)
                    );
                }
            }
            left_blends.sort_by_key(|b| std::cmp::Reverse(b.1));
            let blends: Vec<String> = left_blends.iter().take(6).map(|((b, d), n)| format!("{n} of blend {b:#x} depth {d:#x}")).collect();
            eprintln!("[trace] blended, left out: {}", blends.join(", "));
            // The draws of framebuffer copies: how they are drawn, and the copies (format, size).
            for &i in left_copies.iter().take(8) {
                let Command::Draw(draw) = &frame.commands[i] else { continue };
                let copies: Vec<String> = draw
                    .textures
                    .iter()
                    .filter(|t| t.id != 0)
                    .filter_map(|t| {
                        frame.commands[..i].iter().rev().find_map(|c| match c {
                            Command::CopyToTexture(c) if c.id == t.id => Some(format!("format {} {}x{}", c.format, c.width, c.height)),
                            _ => None,
                        })
                    })
                    .collect();
                let s = &draw.state;
                eprintln!("[trace] copy shown by draw {i}: blend {:#x} depth {:#x} cull {}, {} indices; {}", s.blend, s.depth, s.cull, draw.index_count, copies.join(", "));
            }
        }
        let viewport = [main[0], main[1], main[2], main[3]].map(f32::from_bits);
        let view = [viewport[0] * across, viewport[1] * down, viewport[2] * across, viewport[3] * down];
        let jitter = if self.motion_on { self.upscale_now.jitter } else { [0.0; 2] };
        let jitter = [jitter[0] / (view[2] * 0.5), jitter[1] / (view[3] * 0.5)];
        let scene = trace::Scene {
            records,
            parts: counts,
            views,
            samplers,
            view,
            projection: [main[4], main[5], main[6], main[7]].map(f32::from_bits),
            jitter,
            continued: before.is_some() && !self.trace_cut,
            light_record,
            consts: self.frames[f].consts.buffer,
            geometry: std::array::from_fn(|k| {
                (self.heap.vertex.get(k).map_or(vk::Buffer::null(), |a| a.buffer), self.heap.index.get(k).map_or(vk::Buffer::null(), |a| a.buffer))
            }),
            frame_geometry: (self.frames[f].vertices.buffer, self.frames[f].indices.buffer),
        };
        Ok(Some((scene, traced)))
    }

    /// What `draw`'s texture units show, with `data` the units it reads as data (see
    /// [`data_units`]).
    fn units(&mut self, draw: &Draw, data: u8) -> Result<Units> {
        let mut u = Units { views: [self.white.view; 8], samplers: [vk::Sampler::null(); 8], native_lod: 0, hdr_units: 0, copy_units: 0 };
        for (i, t) in draw.textures.iter().enumerate() {
            // A unit with nothing bound (no texture or copy has id 0) shows the white
            // texture, as a picture of the game's without painted levels or an HD copy.
            if t.id == 0 {
                u.samplers[i] = self.sampler(t.sampler, false, HdShown::No, data & (1 << i) == 0)?;
                continue;
            }
            let copy = self.copies.contains(&t.id);
            u.copy_units |= u8::from(copy) << i;
            let before_copy = self.copied_this_frame.contains(&t.id) && !self.copied_in_pass.contains(&t.id);
            if let Some(image) = if before_copy { self.spares.get(&t.id) } else { self.textures.get(&t.id) } {
                u.views[i] = image.view;
                u.hdr_units |= u32::from(self.is_hdr_copy(image)) << i;
            }
            let painted = self.painted_mips.get(&t.id);
            match painted {
                Some(p) if p.color => u.native_lod |= 1 << i,
                Some(_) => u.native_lod |= 1 << (8 + i),
                None => {}
            }
            u.samplers[i] = self.sampler(
                t.sampler,
                painted.is_some_and(|p| p.color),
                match (self.hd_shown.get(&t.id).copied(), painted) {
                    (None, _) => HdShown::No,
                    (Some(shift), None) => HdShown::Plain(shift),
                    (Some(shift), Some(_)) => HdShown::Painted(shift),
                },
                data & (1 << i) == 0 && !copy,
            )?;
        }
        Ok(u)
    }

    /// Records one draw with its register `blocks`, which start in `words` (the frame's own, then
    /// those that follow them). With motion vectors, `before` are its blocks in the picture shown
    /// before. `traced` says whether it is lit by the light traced this frame (see `trace`).
    #[allow(clippy::too_many_arguments)]
    fn draw(
        &mut self,
        cmd: vk::CommandBuffer,
        f: usize,
        draw: &Draw,
        blocks: Blocks,
        before: Option<Blocks>,
        words: (&[u32], Option<&dyn Blend>),
        bound: &mut Bound,
        traced: Traced,
    ) -> Result<()> {
        let (consts, blended) = words;
        let s = &draw.state;
        if traced == Traced::Hidden && self.traced_views.is_some() {
            return Ok(());
        }
        if let Some(log) = self.log.as_mut() {
            log.now.draws += 1;
        }
        let (scale, extent) = self.ui_target.map_or((self.efb_scale, self.efb_extent()), |t| (t.scale, t.extent));
        let [across, down] = scale;
        let [vx, vy, vw, vh] = s.viewport.map(f32::from_bits);
        if !(vw > 0.0) || vh == 0.0 || !vx.is_finite() || !vy.is_finite() || !vh.is_finite() {
            return Ok(());
        }
        let Some(scissor) = scaled_rect(s.scissor, scale, extent) else {
            return Ok(());
        };
        // Where the draw's vertices and indices are: this frame's own, or kept ones.
        let (vertex_buffer, index_buffer, first_index, vertex_offset) = if draw.geometry == 0 {
            (self.frames[f].vertices.buffer, self.frames[f].indices.buffer, draw.first_index, 0)
        } else {
            let Some(p) = self.heap.placed.get(&draw.geometry) else {
                return Ok(());
            };
            (self.heap.vertex[p.vertex_arena].buffer, self.heap.index[p.index_arena].buffer, p.first_index + draw.first_index, p.first_vertex as i32)
        };
        // A transform register of the draw's: from the frame's own words, or (a picture between
        // game frames) the blended block's, which the blend works out again (its words are in
        // the GPU's memory). The camera's are blended; the projection's type is not.
        let xf = |at: u32| {
            let i = blocks.xf_regs as usize + at as usize;
            match i.checked_sub(consts.len()) {
                None => consts.get(i).copied(),
                Some(i) => blended.and_then(|b| b.word(i)),
            }
        };
        // Projection type 0 is perspective.
        let perspective = xf(0x26) == Some(0);
        // What it writes of motion, with an upscaler.
        let of_picture = draw.textures.iter().any(|t| t.id & COPY_ID != 0);
        let word = if self.gpu.logic_op { s.blend } else { without_logic_op(s.blend) };
        let motion_mode = if self.motion_on { motion_mode(word, perspective, of_picture) } else { 0 };
        let (blend, has_alpha) = blend_kind(word, s.has_alpha);
        let key = PipelineKey {
            blend,
            has_alpha,
            topology: draw.topology,
            depth_from_texture: s.depth_from_texture,
            cutout: s.cutout && self.samples != vk::SampleCountFlags::TYPE_1,
            material: self.material(&draw.blocks, consts),
            ceiling: false,
            motion: match motion_mode {
                _ if !self.motion_on => 0,
                1 | 2 => MOTION_SOLID,
                _ => MOTION_LEFT,
            },
            cover: false,
            traced: matches!(traced, Traced::Lit | Traced::Relit | Traced::SeeThrough { .. }) && self.traced_views.is_some(),
        };
        let rebind = bound.pipeline.map(|(k, _)| k) != Some(key);
        let pipeline = if rebind { self.pipeline(key)? } else { vk::Pipeline::null() };
        // Textures and samplers, when the draw's differ from the last one's.
        let mut views = [self.white.view; 8];
        let mut samplers = [vk::Sampler::null(); 8];
        // The same textures read another way (as offsets now, as pictures before) take other
        // samplers while the settings force a filter.
        let data = if self.settings.texture_filter == TextureFilter::Game { 0 } else { data_units(draw, &blocks, consts) };
        let new_textures = bound.textures != Some(draw.textures) || bound.data != data;
        if new_textures {
            let units = self.units(draw, data)?;
            (views, samplers) = (units.views, units.samplers);
            bound.hdr_units = units.hdr_units;
            bound.native_lod = units.native_lod;
            bound.copy_units = units.copy_units;
        }
        let d = &self.gpu.device;
        unsafe {
            if rebind {
                // Between a pipeline that keeps the depth test and one that takes it as dynamic
                // state, the dynamic depth state is all set again.
                if bound.pipeline.is_some_and(|(k, _)| self.depth_test_kept(k) != self.depth_test_kept(key)) {
                    bound.state = None;
                }
                d.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::GRAPHICS, pipeline);
                bound.pipeline = Some((key, pipeline));
            }
            let triangles = draw.topology == Topology::Triangles;
            if bound.state != Some((*s, triangles)) {
                // Only what differs from the draw before is set again (the state's other parts,
                // its blend mode among them, are the pipeline's). A second pass of a draw's
                // sets depth its own way and leaves `bound.state` empty: all is set again.
                let before = bound.state;
                if before.is_none_or(|(b, _)| b.viewport != s.viewport) {
                    d.cmd_set_viewport(
                        cmd,
                        0,
                        &[vk::Viewport { x: vx * across, y: vy * down, width: vw * across, height: vh * down, min_depth: 0.0, max_depth: 1.0 }],
                    );
                }
                if before.is_none_or(|(b, _)| b.scissor != s.scissor) {
                    d.cmd_set_scissor(cmd, 0, &[scissor]);
                }
                if before.is_none_or(|(b, were_triangles)| (b.cull, were_triangles) != (s.cull, triangles)) {
                    // The hardware culls triangles only: a line or a point has no facing, and is
                    // drawn even when both faces are culled.
                    d.cmd_set_cull_mode(
                        cmd,
                        match s.cull {
                            _ if !triangles => vk::CullModeFlags::NONE,
                            0 => vk::CullModeFlags::NONE,
                            1 => vk::CullModeFlags::BACK,
                            2 => vk::CullModeFlags::FRONT,
                            _ => vk::CullModeFlags::FRONT_AND_BACK,
                        },
                    );
                }
                if before.is_none_or(|(b, _)| b.depth != s.depth) {
                    let test = s.depth & 1 != 0;
                    let compare = vk::CompareOp::from_raw((s.depth >> 1 & 7) as i32);
                    d.cmd_set_depth_write_enable(cmd, test && s.depth >> 4 & 1 != 0);
                    if self.depth_test_kept(key) {
                        // The test stays on: a draw without one passes every fragment.
                        d.cmd_set_depth_compare_op(cmd, if test { compare } else { vk::CompareOp::ALWAYS });
                    } else {
                        d.cmd_set_depth_test_enable(cmd, test);
                        d.cmd_set_depth_compare_op(cmd, compare);
                    }
                }
                bound.state = Some((*s, triangles));
            }
            let lines = draw.topology == Topology::Lines;
            if bound.buffers != (vertex_buffer, index_buffer, lines) {
                let buffers = [vertex_buffer, vertex_buffer];
                d.cmd_bind_vertex_buffers(cmd, 0, &buffers[..1 + usize::from(lines)], &[0, VERTEX_SIZE as u64][..1 + usize::from(lines)]);
                d.cmd_bind_index_buffer(cmd, index_buffer, 0, vk::IndexType::UINT32);
                bound.buffers = (vertex_buffer, index_buffer, lines);
            }
        }

        if new_textures {
            let buffer_info = [vk::DescriptorBufferInfo { buffer: self.frames[f].consts.buffer, offset: 0, range: vk::WHOLE_SIZE }];
            let image_infos: [[vk::DescriptorImageInfo; 1]; 8] = std::array::from_fn(|i| {
                [vk::DescriptorImageInfo { sampler: vk::Sampler::null(), image_view: views[i], image_layout: vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL }]
            });
            let sampler_infos: [[vk::DescriptorImageInfo; 1]; 8] = std::array::from_fn(|i| {
                [vk::DescriptorImageInfo { sampler: samplers[i], image_view: vk::ImageView::null(), image_layout: vk::ImageLayout::UNDEFINED }]
            });
            // What is pushed stays until it is pushed again (or another layout's pipeline is
            // bound, after which `bound` starts afresh): only what differs from what the draws
            // so far left there is pushed, the first time all of it.
            let all = bound.textures.is_none();
            let cover_info = [vk::DescriptorBufferInfo { buffer: self.cover.get(f).unwrap_or(&self.no_cover).buffer, offset: 0, range: vk::WHOLE_SIZE }];
            // The light traced is there to be read by every draw's shader (only those lit by it
            // do): the white texture where there is none.
            let white = self.white.view;
            let traced_views = self.traced_views.unwrap_or(trace::LightViews { diffuse: white, specular: white, see_through: white });
            let traced_layout = if self.traced_views.is_some() { vk::ImageLayout::GENERAL } else { vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL };
            let traced_infos = [traced_views.diffuse, traced_views.specular, traced_views.see_through]
                .map(|v| [vk::DescriptorImageInfo { sampler: vk::Sampler::null(), image_view: v, image_layout: traced_layout }]);
            let mut writes = [vk::WriteDescriptorSet::default(); 21];
            let mut count = 0;
            if all {
                writes[0] = vk::WriteDescriptorSet::default().dst_binding(0).descriptor_type(vk::DescriptorType::STORAGE_BUFFER).buffer_info(&buffer_info);
                writes[1] = vk::WriteDescriptorSet::default().dst_binding(17).descriptor_type(vk::DescriptorType::STORAGE_BUFFER).buffer_info(&cover_info);
                for (n, info) in traced_infos.iter().enumerate() {
                    writes[2 + n] = vk::WriteDescriptorSet::default().dst_binding(18 + n as u32).descriptor_type(vk::DescriptorType::SAMPLED_IMAGE).image_info(info);
                }
                count = 5;
                bound.traced = Some(traced_views);
            }
            for i in 0..8 {
                if all || bound.views[i] != views[i] {
                    writes[count] = vk::WriteDescriptorSet::default()
                        .dst_binding(1 + i as u32)
                        .descriptor_type(vk::DescriptorType::SAMPLED_IMAGE)
                        .image_info(&image_infos[i]);
                    count += 1;
                }
                if all || bound.samplers[i] != samplers[i] {
                    writes[count] = vk::WriteDescriptorSet::default()
                        .dst_binding(9 + i as u32)
                        .descriptor_type(vk::DescriptorType::SAMPLER)
                        .image_info(&sampler_infos[i]);
                    count += 1;
                }
            }
            if count > 0 {
                unsafe { self.gpu.push_fn.cmd_push_descriptor_set(cmd, vk::PipelineBindPoint::GRAPHICS, self.layout, 0, &writes[..count]) };
            }
            bound.textures = Some(draw.textures);
            bound.views = views;
            bound.samplers = samplers;
            bound.data = data;
        }
        // The light traced, for the surfaces lit by it: pushed once the draws' first binding is
        // (which pushes all), when it differs from what is there.
        if key.traced
            && let Some(views) = self.traced_views
            && bound.traced != Some(views)
        {
            let infos = [views.diffuse, views.specular, views.see_through]
                .map(|v| [vk::DescriptorImageInfo { sampler: vk::Sampler::null(), image_view: v, image_layout: vk::ImageLayout::GENERAL }]);
            let writes: [vk::WriteDescriptorSet; 3] = std::array::from_fn(|n| {
                vk::WriteDescriptorSet::default().dst_binding(18 + n as u32).descriptor_type(vk::DescriptorType::SAMPLED_IMAGE).image_info(&infos[n])
            });
            unsafe { self.gpu.push_fn.cmd_push_descriptor_set(cmd, vk::PipelineBindPoint::GRAPHICS, self.layout, 0, &writes) };
            bound.traced = Some(views);
        }

        // A console pixel is 1/640 of the picture's width from 4:3 to 16:9, the shapes the
        // console has, and of a 16:9 picture's width where the picture is wider (a picture is
        // never narrower than 4:3: `sb4_settings::NARROWEST_ASPECT`).
        let aspect = self.settings.aspect as f32;
        let native_x = across * aspect.min(16.0 / 9.0) / aspect;
        // HDR: the colour written is divided down to leave room above white. What a draw adds
        // to the picture may pass white if it is light in the 3D scene (as much brighter as
        // the glow setting says) or made of the picture itself (the game's bloom, drawn flat
        // from a copy of the framebuffer). Anything else added flat is the HUD's or a screen
        // effect's, such as the title's fade to white: it stops at white, as on the console,
        // by a second pass that holds the picture under a ceiling where the draw added.
        let mut flat_add = false;
        let (out_scale, copy_scale) = if self.color == Color::Hdr {
            let adds = adds_light(s.blend);
            let perspective = adds && perspective;
            flat_add = adds && !perspective && s.blend >> 3 & 1 != 0 && bound.copy_units == 0;
            let light = if perspective { self.settings.glow } else { 1.0 };
            (hdr_out_scale(s.blend, light).to_bits(), hdr::HEADROOM.to_bits())
        } else {
            (0, 0)
        };
        let ceiling = match flat_add {
            true => {
                let key = PipelineKey { ceiling: true, ..key };
                Some((key, self.pipeline(key)?))
            }
            false => None,
        };
        // HDR: a draw of the game's interface marks what it covers, in a pass of its own (see
        // `hud_kinds`; not for a draw that gives its own depth, which the pass would not match).
        // (Its pipeline writes no motion vectors, whatever the draw's own does.)
        let cover = match (self.hud_now, self.cover.get(f)) {
            (kind, Some(_)) if kind != 0 && !s.depth_from_texture && s.blend >> 3 & 1 != 0 => {
                // (Whether the draw before was lit by the light traced changes nothing here.)
                let key = PipelineKey { cover: true, ceiling: false, traced: false, motion: key.motion.min(MOTION_LEFT), ..key };
                Some((key, self.pipeline(key)?, kind))
            }
            _ => None,
        };
        // Motion vectors: see `motion_mode`.
        let (motion, motion_pass) = if let Some(before) = before.filter(|_| self.motion_on) {
            let mode = motion_mode;
            if mode == 1 && s.depth & 1 != 0 && s.depth >> 4 & 1 != 0 {
                // The camera the kits are told of: the scene's last solid surface's (worked out
                // again only when its projection is not the one last worked out).
                if let (Some(p2), Some(p4), Some(p5)) = (xf(0x22), xf(0x24), xf(0x25))
                    && self.camera_words != Some((p2, p4, p5))
                {
                    self.camera_words = Some((p2, p4, p5));
                    if let Some(camera) = Camera::from_projection(f32::from_bits(p2), f32::from_bits(p4), f32::from_bits(p5)) {
                        (self.camera, self.camera_at) = (Some(camera), Some(blocks.xf_regs));
                    }
                }
            }
            // A flat draw of a copy of the picture (a glow, a blur) is not shifted again: the copy
            // was taken from the shifted picture, and what it shows stays where it was.
            let jitter = self.jitter_at + if of_picture && !perspective { 2 } else { 0 };
            let motion_words = |mode: u32| Blocks {
                motion: 1 | mode << 1 | (before.motion & 1) << 4 | u32::from(self.light_before) << 5,
                prev_matrices: before.matrices,
                prev_xf_regs: before.xf_regs,
                jitter,
                view_x: (vw * across * 0.5).to_bits(),
                view_y: (vh * down * 0.5).to_bits(),
                ..Blocks::default()
            };
            // The interface's draws blend with the shader's second colour: a pass of their own.
            let pass = (mode == 3 && !s.depth_from_texture).then(|| motion_words(3));
            (motion_words(mode), pass)
        } else {
            (Blocks::default(), None)
        };
        let motion_pass = match motion_pass {
            Some(words) => {
                let key = PipelineKey { motion: MOTION_PASS, ..key };
                Some((key, self.pipeline(key)?, words))
            }
            None => None,
        };
        let blocks = Blocks {
            x_scale: across.to_bits(),
            native_lod: bound.native_lod
                | u32::from(draw.six_bits) << 16
                | blended_by_alpha(&draw.state, draw.six_bits) << 17
                | u32::from(matches!(traced, Traced::SeeThrough { .. })) << 20
                | u32::from(matches!(traced, Traced::SeeThrough { reflects: true, .. })) << 22
                // (A sky with painted mip levels: they are picked as if its dome were round.)
                | u32::from(bound.native_lod & 0xFFFF != 0 && centred_on_eye(&blocks, consts, blended)) << 21
                | self.upscale_take_back() << 24,
            native_x: native_x.max(1.0).to_bits(),
            native_y: down.max(1.0).to_bits(),
            samples: self.samples.as_raw(),
            pixel_x: (native_x / across).to_bits(),
            out_scale,
            hdr_units: bound.hdr_units,
            copy_scale,
            motion: motion.motion,
            prev_matrices: motion.prev_matrices,
            prev_xf_regs: motion.prev_xf_regs,
            jitter: motion.jitter,
            view_x: motion.view_x,
            view_y: motion.view_y,
            ..blocks
        };
        let d = &self.gpu.device;
        unsafe {
            if bound.blocks != Some(blocks) {
                let words: &[u8] = std::slice::from_raw_parts((&blocks as *const Blocks).cast(), std::mem::size_of::<Blocks>());
                d.cmd_push_constants(cmd, self.layout, vk::ShaderStageFlags::VERTEX | vk::ShaderStageFlags::FRAGMENT, 0, words);
                bound.blocks = Some(blocks);
            }
            d.cmd_draw_indexed(cmd, draw.index_count, 1, first_index, vertex_offset, 0);
            if let Some((key, pipeline)) = ceiling {
                // The same shape again. It writes no depth, and where the draw wrote depth it
                // passes where it is that depth (the draw's own test would fail on itself): the
                // two pipelines give a vertex the same depth to the bit, specialised or not
                // (see `specialize`: nothing is contracted or folded differently).
                let source_alpha = u32::from(s.blend >> 8 & 7 == 4);
                let blocks = Blocks { hdr_units: blocks.hdr_units | 0x100 | source_alpha << 9, ..blocks };
                let words: &[u8] = std::slice::from_raw_parts((&blocks as *const Blocks).cast(), std::mem::size_of::<Blocks>());
                d.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::GRAPHICS, pipeline);
                d.cmd_push_constants(cmd, self.layout, vk::ShaderStageFlags::VERTEX | vk::ShaderStageFlags::FRAGMENT, 0, words);
                if s.depth & 1 != 0 && s.depth >> 4 & 1 != 0 {
                    d.cmd_set_depth_write_enable(cmd, false);
                    d.cmd_set_depth_compare_op(cmd, vk::CompareOp::EQUAL);
                }
                d.cmd_draw_indexed(cmd, draw.index_count, 1, first_index, vertex_offset, 0);
                bound.pipeline = Some((key, pipeline));
                bound.blocks = Some(blocks);
                bound.state = None;
            }
            if let Some((key, pipeline, words)) = motion_pass {
                // The same shape again, for its motion alone, depth as for the ceiling above.
                let blocks = Blocks { motion: words.motion, ..blocks };
                let bytes: &[u8] = std::slice::from_raw_parts((&blocks as *const Blocks).cast(), std::mem::size_of::<Blocks>());
                d.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::GRAPHICS, pipeline);
                d.cmd_push_constants(cmd, self.layout, vk::ShaderStageFlags::VERTEX | vk::ShaderStageFlags::FRAGMENT, 0, bytes);
                if s.depth & 1 != 0 && s.depth >> 4 & 1 != 0 {
                    d.cmd_set_depth_write_enable(cmd, false);
                    d.cmd_set_depth_compare_op(cmd, vk::CompareOp::EQUAL);
                }
                d.cmd_draw_indexed(cmd, draw.index_count, 1, first_index, vertex_offset, 0);
                bound.pipeline = Some((key, pipeline));
                bound.blocks = Some(blocks);
                bound.state = None;
            }
            if let Some((key, pipeline, kind)) = cover {
                // The same shape again, for what it covers alone, depth as for the ceiling above.
                // (The texture units' HDR bits stay: the shader works out the draw's colour.)
                // A pane over the whole picture is drawn half as large, a pixel for each word: the
                // HUD lays some there, all but clear, and it is a quarter of the work. Not where
                // it is held against the depth of the world (which is as large as ever), nor
                // anything smaller: a line a pixel wide, or a letter's edge, would fall between
                // such pixels.
                let halved = s.depth & 1 == 0 && kind & PANE != 0;
                let units = blocks.hdr_units & 0xFF | u32::from(kind & 3) << 10 | u32::from(kind & 4 != 0) << 12 | u32::from(halved) << 13 | cover_stride(extent) << 16;
                // (No motion vectors: the shader takes the picture's number in their place. Nor
                // an upscaler's shift of a part of a pixel, which its picture no longer has.)
                let blocks = Blocks { hdr_units: units, motion: 0, prev_matrices: self.cover_tag, ..blocks };
                let bytes: &[u8] = std::slice::from_raw_parts((&blocks as *const Blocks).cast(), std::mem::size_of::<Blocks>());
                d.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::GRAPHICS, pipeline);
                d.cmd_push_constants(cmd, self.layout, vk::ShaderStageFlags::VERTEX | vk::ShaderStageFlags::FRAGMENT, 0, bytes);
                if halved {
                    let v = halved_viewport([vx * across, vy * down, vw * across, vh * down]);
                    d.cmd_set_viewport(cmd, 0, &[v]);
                    d.cmd_set_scissor(cmd, 0, &[halved_rect(scissor)]);
                } else if s.depth >> 4 & 1 != 0 {
                    d.cmd_set_depth_write_enable(cmd, false);
                    d.cmd_set_depth_compare_op(cmd, vk::CompareOp::EQUAL);
                }
                d.cmd_draw_indexed(cmd, draw.index_count, 1, first_index, vertex_offset, 0);
                bound.pipeline = Some((key, pipeline));
                bound.blocks = Some(blocks);
                bound.state = None;
                self.cover_dirty = true;
            }
        }
        Ok(())
    }
}

impl Renderer {
    /// What must be done before the program ends, whether or not the renderer's objects are given
    /// back one by one: the compiling threads stopped, the pipeline cache written (it takes the
    /// next start less time), frame generation's presents done, the graphics card idle, and the
    /// frame log written. `leaving`: the program ends right after, without the renderer's objects
    /// given back, and does not wait for pipelines half made.
    pub fn settle_for_exit(&mut self, leaving: bool) {
        let d = self.gpu.device.clone();
        if let Some(upscale) = &mut self.upscale {
            upscale.let_go_of_warming();
        }
        if let Some(mut compiler) = self.compiler.take() {
            if leaving {
                // (The caches can be read while a thread still adds to its own.)
                compiler.leave(Duration::from_millis(100));
            } else {
                compiler.stop();
                while let Ok(done) = compiler.done.try_recv() {
                    self.finish(done);
                }
            }
        }
        if !self.compiler_caches.is_empty()
            && let Err(e) = unsafe { d.merge_pipeline_caches(self.cache, &self.compiler_caches) }
        {
            eprintln!("[render] could not put the pipeline caches together: {e}");
        }
        sb4_perf::closing("compiling threads stopped");
        save_pipeline_cache(&d, self.cache, self.cache_path.as_deref(), self.cache_read);
        sb4_perf::closing("pipelines.bin written");
        // Frame generation's presents done first (FSR's threads present on queues of their own).
        if let Some(framegen) = &mut self.framegen {
            framegen.release(&self.gpu, self.swapchain.as_ref());
        }
        let _ = self.gpu.wait_idle();
        sb4_perf::closing("the graphics card is idle");
        for f in 0..FRAMES_IN_FLIGHT {
            self.read_gpu_time(f);
        }
        if let Some(log) = &self.log {
            match log.write() {
                Ok(()) => eprintln!("[render] frame log written to {}", self.settings.frame_log.as_ref().map(|p| p.display().to_string()).unwrap_or_default()),
                Err(e) => eprintln!("[render] could not write the frame log: {e}"),
            }
        }
    }

    /// The program ends right after [`Renderer::settle_for_exit`], and may leave the rest to the
    /// system: not where a kit has to be shut down in order (Streamline's frame generation and
    /// upscaler) or the renderer lives on in a headset.
    pub fn can_leave_to_exit(&self) -> bool {
        self.streamline.is_none() && self.unused_kit.is_none() && !matches!(self.upscale.as_ref().map(|u| &u.backend), Some(upscale::Backend::Dlss(_)))
    }
}

impl Drop for Renderer {
    fn drop(&mut self) {
        sb4_look::hdr::set_showing_edr(false);
        self.settle_for_exit(false);
        let d = self.gpu.device.clone();
        unsafe {
            for (_, p) in self.pipelines.drain() {
                d.destroy_pipeline(p, None);
            }
            for (_, s) in self.samplers.drain() {
                d.destroy_sampler(s, None);
            }
        }
        self.copy.destroy(&d);
        self.present.destroy(&d);
        self.destroy_cover();
        self.gpu.destroy_arena(&self.no_cover);
        if let Some(mut tracer) = self.tracer.take() {
            tracer.destroy(&self.gpu, &mut self.alloc);
        }
        if let Some(upscale) = &mut self.upscale {
            upscale.destroy(&self.gpu, &mut self.alloc);
        }
        for image in self.motion.take().iter().flat_map(MotionTargets::images) {
            self.gpu.destroy_image(&mut self.alloc, image);
        }
        self.overlay.destroy(&self.gpu, &mut self.alloc);
        let textures: Vec<Image> = self.textures.drain().chain(self.spares.drain()).map(|(_, i)| i).collect();
        for image in textures {
            self.gpu.destroy_image(&mut self.alloc, &image);
        }
        for arena in self.heap.vertex.iter().chain(&self.heap.index) {
            self.gpu.destroy_arena(arena);
        }
        for pf in &mut self.frames {
            for image in std::mem::take(&mut pf.garbage) {
                self.gpu.destroy_image(&mut self.alloc, &image);
            }
            for b in [&mut pf.vertices, &mut pf.indices, &mut pf.consts, &mut pf.staging, &mut pf.peeked] {
                self.gpu.destroy_host_buffer(b);
            }
            unsafe {
                d.destroy_fence(pf.fence, None);
                d.destroy_semaphore(pf.acquired, None);
                d.destroy_query_pool(pf.queries, None);
            }
        }
        self.destroy_efb();
        self.gpu.destroy_image(&mut self.alloc, &self.white);
        for target in self.eyes.iter_mut().filter_map(Option::take) {
            for image in target.images() {
                self.gpu.destroy_image(&mut self.alloc, image);
            }
        }
        let pictures: Vec<Image> = self.ui_pictures.iter_mut().filter_map(Option::take).collect();
        for image in [self.screen.take(), self.menu_screen.take(), self.filtered.take(), self.ui_layer.take(), self.hudless.take(), self.ui_depth.take()].into_iter().flatten().chain(pictures) {
            self.gpu.destroy_image(&mut self.alloc, &image);
        }
        self.gpu.destroy_host_buffer(&mut self.readback);
        if let Some(buffer) = &mut self.motion_dump {
            self.gpu.destroy_host_buffer(buffer);
        }
        self.ahead.close();
        self.gpu.destroy_host_buffer(&mut self.copy_back);
        for (_, image) in self.read_targets.drain() {
            self.gpu.destroy_image(&mut self.alloc, &image);
        }
        // Frame generation's context before its swapchain (AMD's order).
        if let Some(framegen) = &mut self.framegen {
            framegen.release(&self.gpu, self.swapchain.as_ref());
        }
        if let Some(sc) = self.swapchain.take() {
            self.gpu.destroy_swapchain(sc);
        }
        // With the swapchain gone, and before the device goes (Streamline's order).
        if let Some(upscale) = &self.upscale {
            upscale.shut_down();
            self.gpu.kit_shut_down();
        }
        if let Some(kit) = &self.unused_kit {
            kit.shut_down();
            self.gpu.kit_shut_down();
        }
        unsafe {
            for &cache in self.compiler_caches.iter().chain([&self.cache]) {
                d.destroy_pipeline_cache(cache, None);
            }
            d.destroy_semaphore(self.reflex_start, None);
            d.destroy_shader_module(self.shader, None);
            d.destroy_pipeline_layout(self.layout, None);
            d.destroy_descriptor_set_layout(self.set_layout, None);
            d.destroy_command_pool(self.pool, None);
        }
        self.alloc.destroy(&d);
        sb4_perf::closing("the renderer's objects are destroyed");
    }
}

/// Writes a picture as a PNG: 8 bits a channel as it is; anything finer with 16. An HDR picture
/// is written as PQ in BT.2020 primaries, and says so in a `cICP` chunk, so a viewer that knows
/// HDR shows it as the screen was sent it.
fn write_png(path: &std::path::Path, width: u32, height: u32, bytes: &[u8], pixels: Pixels) -> std::io::Result<()> {
    if let Some(dir) = path.parent() {
        std::fs::create_dir_all(dir)?;
    }
    let (data, sixteen, hdr) = png_data(bytes, pixels);
    let file = std::io::BufWriter::new(std::fs::File::create(path)?);
    let mut encoder = png::Encoder::new(file, width, height);
    encoder.set_color(if sixteen { png::ColorType::Rgb } else { png::ColorType::Rgba });
    encoder.set_depth(if sixteen { png::BitDepth::Sixteen } else { png::BitDepth::Eight });
    let mut writer = encoder.write_header().map_err(std::io::Error::other)?;
    if hdr {
        // Colour primaries 9 (BT.2020), transfer 16 (PQ), matrix 0 (RGB), full range.
        writer.write_chunk(png::chunk::ChunkType(*b"cICP"), &[9, 16, 0, 1]).map_err(std::io::Error::other)?;
    }
    writer.write_image_data(&data).map_err(std::io::Error::other)?;
    Ok(())
}

/// A read-back picture as PNG image data: the bytes, whether they are 16 bits a channel (red,
/// green, blue, the high byte first) rather than 8 (with an alpha of 255: the display ignores
/// the framebuffer's), and whether they are an HDR picture (PQ, BT.2020).
fn png_data(bytes: &[u8], pixels: Pixels) -> (Vec<u8>, bool, bool) {
    let wide = |values: [u16; 3]| values.into_iter().flat_map(u16::to_be_bytes);
    match pixels {
        Pixels::Rgba8 => (bytes.chunks_exact(4).flat_map(|p| [p[0], p[1], p[2], 255]).collect(), false, false),
        Pixels::Bgra8 => (bytes.chunks_exact(4).flat_map(|p| [p[2], p[1], p[0], 255]).collect(), false, false),
        Pixels::Ten { blue_first, pq } => {
            let data = bytes
                .chunks_exact(4)
                .flat_map(|p| {
                    let word = u32::from_le_bytes([p[0], p[1], p[2], p[3]]);
                    // Ten bits to sixteen, the top bits again at the bottom.
                    let ten = |shift: u32| ((word >> shift & 1023) << 6 | (word >> shift & 1023) >> 4) as u16;
                    wide(if blue_first { [ten(20), ten(10), ten(0)] } else { [ten(0), ten(10), ten(20)] })
                })
                .collect();
            (data, true, pq)
        }
        Pixels::Deep => (bytes.chunks_exact(8).flat_map(|p| wide([0, 2, 4].map(|at| u16::from_le_bytes([p[at], p[at + 1]])))).collect(), true, false),
        Pixels::Half => {
            let data = bytes
                .chunks_exact(8)
                .flat_map(|p| {
                    // scRGB: linear light in BT.709 primaries, 1 for each 80 nits (a Mac's: for each
                    // `hdr::scrgb_nits`).
                    let nits = [0, 2, 4].map(|at| hdr::half(u16::from_le_bytes([p[at], p[at + 1]])) * hdr::scrgb_nits());
                    wide(hdr::bt2020(nits).map(|n| (hdr::pq(n.max(0.0)) * 65535.0).round() as u16))
                })
                .collect();
            (data, true, true)
        }
    }
}

#[cfg(test)]
mod tests {
    /// On a Mac with MoltenVK and a GPU (`cargo test -p sb4-render --lib a_mac_ -- --ignored
    /// --nocapture`): a layer of no window gets the HDR picture as extended linear sRGB in half
    /// floats with EDR on, the SDR picture without, and a swapchain made again (the screen
    /// changed) keeps it so.
    #[cfg(target_os = "macos")]
    #[test]
    #[ignore = "makes a Vulkan device"]
    fn a_mac_shows_hdr_as_extended_linear_srgb_with_edr_on_its_layer() {
        use objc2_foundation::{CGPoint, CGRect, CGSize};
        use objc2_quartz_core::CAMetalLayer;
        let layer = unsafe { CAMetalLayer::new() };
        unsafe {
            layer.setBounds(CGRect { origin: CGPoint { x: 0.0, y: 0.0 }, size: CGSize { width: 640.0, height: 360.0 } });
            layer.setDrawableSize(CGSize { width: 640.0, height: 360.0 });
            layer.setContentsScale(1.0);
        }
        let pointer = objc2::rc::Retained::as_ptr(&layer).cast_mut().cast();
        let make = |hdr: bool| {
            let settings = Settings { hdr, ..crate::example_settings() };
            let overlay = crate::overlay::Overlay::new(std::path::PathBuf::new(), sb4_settings::PerformanceOverlay::Off, None);
            Renderer::new(crate::gpu::NativeWindow::Metal { layer: pointer }, (640, 360), false, settings, overlay, None).expect("a renderer")
        };
        let state = |renderer: &Renderer| renderer.gpu.layer_state();
        let mut renderer = make(true);
        eprintln!("HDR: {:?}, {:?}", renderer.swapchain.as_ref().map(|sc| (sc.format, sc.signal)), state(&renderer));
        assert!(renderer.hdr());
        assert_eq!(renderer.swapchain.as_ref().map(|sc| (sc.format, sc.signal)), Some((vk::Format::R16G16B16A16_SFLOAT, Signal::ScRgb)));
        let hdr = crate::gpu::layer::State { pixel_format: 115, color_space: "kCGColorSpaceExtendedLinearSRGB".into(), edr: true };
        assert_eq!(state(&renderer), hdr);
        renderer.screen_changed();
        renderer.recreate_swapchain().expect("a swapchain made again");
        assert_eq!(state(&renderer), hdr);
        drop(renderer);
        let renderer = make(false);
        eprintln!("SDR: {:?}", state(&renderer));
        assert!(!renderer.hdr());
        assert!(!state(&renderer).edr);
        assert_eq!(state(&renderer).color_space, "kCGColorSpaceSRGB");
    }

    #[test]
    fn hd_copies_may_take_half_the_cards_own_memory_or_the_figure_set() {
        use super::hd_memory_cap;
        const GIB: u64 = 1 << 30;
        // A card with 8 GiB of its own and a 256 MiB window onto it, beside the system's memory.
        let card = [(8 * GIB, true), (256 << 20, true), (32 * GIB, false)];
        assert_eq!(hd_memory_cap(&card, None), (4 * GIB) as usize);
        assert_eq!(hd_memory_cap(&card, Some(" 1024 ")), (GIB) as usize);
        assert_eq!(hd_memory_cap(&card, Some("lots")), (4 * GIB) as usize);
        // A card that says nothing of its memory still has room for the built pack.
        assert_eq!(hd_memory_cap(&[], None), 256 << 20);
    }

    use super::*;

    #[test]
    fn the_next_frame_waits_for_the_present_the_setting_asks() {
        // Nothing before there are two presents (the first is not waited on), and nothing
        // with vsync off unless low latency is on.
        for lean in [false, true] {
            assert_eq!(present_to_wait_for(0, Some(1), false, lean), None);
            assert_eq!(present_to_wait_for(1, Some(1), false, lean), None);
        }
        assert_eq!(present_to_wait_for(9, None, false, false), None);
        // Vsync: the one before the last; at half rate, the last.
        assert_eq!(present_to_wait_for(9, Some(1), false, false), Some(8));
        assert_eq!(present_to_wait_for(9, Some(2), true, false), Some(9));
        assert_eq!(present_to_wait_for(9, Some(2), false, false), Some(8));
        // Low latency with vsync: the last, so no frame waits behind the one on screen.
        assert_eq!(present_to_wait_for(9, Some(1), false, true), Some(9));
        assert_eq!(present_to_wait_for(9, Some(2), true, true), Some(9));
        // Low latency with vsync off: the one before the last, a frame ahead and no more.
        assert_eq!(present_to_wait_for(9, None, false, true), Some(8));
    }

    #[test]
    fn a_present_the_swapchain_did_not_take_is_not_waited_for() {
        // Taken: as `present_to_wait_for` says.
        assert_eq!(present_to_wait_on(9, Some(1), false, true, true), Some(9));
        assert_eq!(present_to_wait_on(9, Some(1), false, false, true), Some(8));
        // Not taken, with low latency on and vsync on: the last would never come up.
        assert_eq!(present_to_wait_on(9, Some(1), false, true, false), None);
        assert_eq!(present_to_wait_on(9, Some(2), true, true, false), None);
        // Not taken at half rate: not waited for, as before.
        assert_eq!(present_to_wait_on(9, Some(2), true, false, false), None);
        assert_eq!(present_to_wait_on(9, Some(2), false, false, false), None);
        // Not taken, but the one before it was: still waited for where it always was.
        assert_eq!(present_to_wait_on(9, Some(1), false, false, false), Some(8));
        assert_eq!(present_to_wait_on(9, None, false, true, false), Some(8));
        assert_eq!(present_to_wait_on(9, None, false, false, false), None);
    }

    #[test]
    fn a_big_staging_buffer_goes_once_it_has_been_idle_and_a_small_one_stays() {
        let (short, long) = (Duration::from_secs(9), Duration::from_secs(10));
        assert!(staging_is_spare(32 << 20, long));
        assert!(!staging_is_spare(32 << 20, short));
        assert!(!staging_is_spare(4 << 20, Duration::from_secs(3600)));
        assert!(!staging_is_spare(0, long));
    }

    #[test]
    fn the_geometry_heaps_buffers_start_small_and_double_up_to_the_old_size() {
        let sizes: Vec<u64> = (0..6).map(|n| heap_buffer_units(HEAP_VERTICES, n, 1)).collect();
        assert_eq!(sizes, [1 << 17, 1 << 18, 1 << 19, 1 << 20, 1 << 20, 1 << 20]);
        // A piece bigger than the buffer would be gets one of its own size.
        assert_eq!(heap_buffer_units(HEAP_INDICES, 0, 5 << 19), 5 << 19);
        assert_eq!(heap_buffer_units(HEAP_INDICES, 9, 1), 1 << 22);
    }

    #[test]
    fn an_upscaler_is_drawn_for_in_whole_pixels_and_never_short_of_its_ratio() {
        let drawn = |w: u32, h: u32, ratio: f32| {
            let scale = efb_scale(w, h, 1.0 / ratio, true, 16384);
            let picture = scaled_rect(Rect { x: 0, y: 0, width: EFB_WIDTH as i32, height: PICTURE_LINES as i32 }, scale, efb_extent(scale)).unwrap();
            (picture.extent.width, picture.extent.height)
        };
        // XeSS refused 1141x449 for a window of 1712x673: a pixel short.
        assert_eq!(drawn(1712, 673, 1.5), (1142, 449));
        assert_eq!(drawn(1920, 1080, 1.5), (1280, 720));
        for ratio in [1.0f32, 1.5, 1.7, 2.0, 3.0] {
            for (w, h) in [(3424, 1346), (1440, 2560), (1366, 768), (2560, 1440), (3440, 1440), (1001, 701), (5120, 2160)] {
                let least = |v: u32| (f64::from(v) / f64::from(ratio) - 1e-3).ceil() as u32;
                let (x, y) = drawn(w, h, ratio);
                assert!((least(w)..=w).contains(&x) && (least(h)..=h).contains(&y) && x <= least(w) + 1 && y <= least(h) + 1, "{w}x{h} at {ratio}: {x}x{y}");
            }
        }
    }

    #[test]
    fn only_what_is_solid_or_the_interface_writes_motion() {
        const WRITES: u32 = 1 << 3;
        const OVER: u32 = 1 | 4 << 8 | 5 << 5 | WRITES;
        const ADDED: u32 = 1 | 4 << 8 | 1 << 5 | WRITES;
        // The scene: what is solid moves by itself; leaves of glass and light leave what is behind.
        assert_eq!([WRITES, OVER, ADDED].map(|b| motion_mode(b, true, false)), [1, 0, 0]);
        // A copy as a logic operation is a plain write; any other works on what is there.
        assert_eq!([WRITES | 2 | 3 << 12, WRITES | 2 | 6 << 12].map(|b| motion_mode(b, true, false)), [1, 0]);
        // Flat: a picture, the interface, a glow; and the picture itself drawn again, which moves as it did.
        assert_eq!([WRITES, OVER, ADDED].map(|b| motion_mode(b, false, false)), [2, 3, 0]);
        assert_eq!([WRITES, OVER, ADDED].map(|b| motion_mode(b, false, true)), [0, 0, 0]);
        // What writes depth alone writes no motion.
        assert_eq!(motion_mode(0, true, false), 0);
    }

    #[test]
    fn a_pixel_read_back_is_what_the_console_reads() {
        let colour = Peek { at: 0, x: 0, y: 0, depth: false, alpha: true };
        let bytes = |words: [u16; 4]| words.iter().flat_map(|w| w.to_le_bytes()).collect::<Vec<u8>>();
        assert_eq!(peeked(Color::Eight, &colour, &[1, 2, 3, 0xF0, 0, 0, 0, 0]), 0xF001_0203);
        assert_eq!(peeked(Color::Ten, &colour, &bytes([257, 514, 771, 65535])), 0xFF01_0203);
        assert_eq!(peeked(Color::Hdr, &colour, &bytes([0, 0, 65535, 0x8080])), 0x8000_00FF);
        // Without alpha in the framebuffer, opaque.
        assert_eq!(peeked(Color::Eight, &Peek { alpha: false, ..colour }, &[1, 2, 3, 0, 0, 0, 0, 0]), 0xFF01_0203);
        let depth = |v: f32| peeked(Color::Eight, &Peek { depth: true, ..colour }, &[v.to_le_bytes(), [0; 4]].concat());
        assert_eq!((depth(0.0), depth(1.0), depth(0.5)), (0, sb4_gx::peek::FAR, 0x80_0000));
    }

    #[test]
    fn the_upscalers_bias_reaches_the_shader_to_the_32nd_of_a_level() {
        // Read back as the shader does: the top byte of `native_lod`, signed, in 32nds.
        let read = |byte: u32| ((byte << 24) as i32 >> 24) as f32 / 32.0;
        // Quality, Balanced, Performance and Ultra performance, with FSR's level more; none.
        for bias in [-1.5f32.log2(), -1.7f32.log2(), -2.0f32.log2(), -3.0f32.log2() - 1.0, 0.0] {
            let byte = take_back_byte(bias);
            assert!(byte < 256 && (read(byte) - bias).abs() <= 1.0 / 64.0, "{bias}: {}", read(byte));
        }
        // Beyond what a byte holds it holds the most.
        assert_eq!(read(take_back_byte(-9.0)), -4.0);
    }

    #[test]
    fn layers_blended_by_their_own_alpha_are_told_by_how_they_meet_what_is_there() {
        let of = |blend: u32, six_bits: bool| blended_by_alpha(&RenderState { blend, ..Default::default() }, six_bits);
        // A glow added by its alpha, and glass mixed in by it.
        assert_eq!((of(0x42D, false), of(0x4AD, false)), (1, 2));
        // Nothing blended, subtracted, by another factor, or cut to six bits already.
        assert_eq!((of(0x42C, false), of(0xC2D, false), of(0x12D, false), of(0x42D, true)), (0, 0, 0, 0));
    }

    #[test]
    fn the_same_far_lights_are_told_wherever_their_words_are() {
        // Two lights of the first channel, at `lights` words on: a far one and, where `falls` is not
        // 0, one that falls off with distance.
        let consts = |lights: usize, color: u32, at: [f32; 3], falls: f32| {
            let mut c = vec![0u32; lights + 48];
            c[0x0E] = 2 | 0b11 << 2 | 3 << 9;
            for (i, (color, at, falls)) in [(color, at, 0.0), (0xFFFF_00FF, [10.0, 20.0, -30.0], falls)].into_iter().enumerate() {
                let w = lights + i * 16;
                c[w + 3] = color;
                (c[w + 4], c[w + 7], c[w + 8]) = (1f32.to_bits(), 1f32.to_bits(), falls.to_bits());
                for k in 0..3 {
                    c[w + 10 + k] = at[k].to_bits();
                }
            }
            c
        };
        let key = |lights: usize, color, at, falls| far_lights(&Blocks { lights: lights as u32, ..Blocks::default() }, &consts(lights, color, at, falls), None);
        let sun = [65088.0, 100000.0, 76400.0];
        let one = key(32, 0xFFE0_C0FF, sun, 0.5);
        assert_eq!(one, key(64, 0xFFE0_C0FF, sun, 0.5), "elsewhere in the words");
        assert_eq!(one, key(32, 0xFFE0_C000, sun.map(|v| v * 1.01), 0.5), "much the same");
        assert_ne!(one, key(32, 0x40E0_C0FF, sun, 0.5), "another colour");
        assert_ne!(one, key(32, 0xFFE0_C0FF, [-65088.0, 100000.0, 76400.0], 0.5), "from elsewhere");
        assert_ne!(one, key(32, 0xFFE0_C0FF, sun, 0.0), "the second lights from afar too");
    }

    #[test]
    fn shadow_volumes_are_shadows_only_when_the_darkening_uses_what_they_leave() {
        // Blend and depth words of Yoshi Star Galaxy's draws, with Yoshi aiming a Spiny: a
        // shadow (volumes added and taken from alpha, a word written to alpha, then the
        // darkenings by it), then the line under the arrow (alpha set, its box's faces setting it
        // and taking it off where they meet the ground, then colour added by what is left).
        let frame = [
            (216, 0x5131, 0x7),
            (217, 0x5931, 0x7),
            (218, 0x15010, 0x7),
            (219, 0x56f1, 0xe),
            (220, 0x156f9, 0xe),
            (227, 0x13111, 0xe),
            (228, 0x3411, 0xd),
            (229, 0x3811, 0xd),
            (230, 0x13639, 0xe),
            (231, 0x3411, 0xd),
            (232, 0x3811, 0xd),
            (233, 0x13639, 0xe),
        ];
        let states = |frame: &[(usize, u32, u32)]| -> Vec<(usize, RenderState)> {
            frame.iter().map(|&(i, blend, depth)| (i, RenderState { blend, depth, ..Default::default() })).collect()
        };
        let found = |draws: &[(usize, RenderState)]| game_shadows(draws.iter().map(|(i, s)| Shading::Draw(*i, s, &[]))).0;
        let yoshi = states(&frame);
        assert_eq!(found(&yoshi), [216, 217, 219, 220]);
        // The arrow's line alone: none, and no darkening with no shadow before it.
        assert_eq!(found(&yoshi[5..]), [] as [usize; 0]);
        assert_eq!(found(&yoshi[3..5]), [] as [usize; 0]);
        // The line drawn between a shadow's volumes and the darkenings: they are not drawn.
        let between = [&yoshi[..3], &yoshi[5..], &yoshi[3..5]].concat();
        assert_eq!(found(&between), [219, 220]);
        // Island Fleet's: the volumes of a Luma's round shadow (tested the other way), words
        // written to alpha, its alpha multiplied by itself, then another shadow and the
        // darkenings: one shadow-making, all of it hidden but the words written.
        let fleet = states(&[
            (142, 0x3135, 0xd),
            (143, 0x3815, 0xd),
            (165, 0x100b0, 0xe),
            (179, 0x5611, 0xe),
            (181, 0x13010, 0xe),
            (182, 0x5131, 0x7),
            (183, 0x5931, 0x7),
            (184, 0x15010, 0x7),
            (185, 0x56f1, 0xe),
            (186, 0x156f9, 0xe),
        ]);
        assert_eq!(found(&fleet), [142, 143, 182, 183, 185, 186]);
        // Haunty Halls: its path, the volumes it is to be seen in, what they left blurred through
        // smaller copies, the cut by it, the scene, then Mario's shadow.
        let halls = states(&[
            (1, 0x3118, 0x17),
            (30, 0x3135, 0xd),
            (31, 0x3815, 0xd),
            (92, 0x10010, 0xe),
            (94, 0x10131, 0xe),
            (98, 0x104b9, 0xe),
            (99, 0x154a9, 0x1f),
            (100, 0x311c, 0x17),
            (160, 0x154b9, 0xf),
            (165, 0x5611, 0xe),
            (167, 0x5131, 0x7),
            (168, 0x5931, 0x7),
            (171, 0x56f1, 0xe),
            (172, 0x156f9, 0xe),
        ]);
        assert_eq!(game_shadows(halls.iter().map(|(i, s)| Shading::Draw(*i, s, &[]))), (vec![167, 168, 171, 172], Some((99, true))));
        // (Sweet Mystery's, with nothing glowing: no volume before the cut.)
        let mystery = [&halls[..1], &halls[3..]].concat();
        assert_eq!(game_shadows(mystery.iter().map(|(i, s)| Shading::Draw(*i, s, &[]))), (vec![167, 168, 171, 172], Some((99, false))));
        assert_eq!(game_shadows(fleet.iter().map(|(i, s)| Shading::Draw(*i, s, &[]))).1, None);
    }

    #[test]
    fn a_darkening_by_a_copy_of_the_alpha_volumes_left_is_their_shadow() {
        // Starship Mario's deck with Yoshi ridden: the volumes of the deck's shadows (Lubba's among
        // them), words written to alpha, a copy of the alpha, the darkening by it, its alpha
        // multiplied by itself, a copy of a corner, then Yoshi's shadow (the volumes, then the
        // darkenings by the framebuffer's alpha, but only every so often).
        let (alpha, corner, colour) = (COPY_ID | 10, COPY_ID | 11, COPY_ID | 8);
        let textures = |id: u64| {
            let mut t = [TextureBinding::default(); 8];
            t[0].id = id;
            t
        };
        let (none, by_alpha, by_corner, by_colour) = (textures(0), textures(alpha), textures(corner), textures(colour));
        let state = |blend: u32, depth: u32| RenderState { blend, depth, ..Default::default() };
        let draws = [
            (107, state(0x3135, 0xd), &none),
            (108, state(0x3815, 0xd), &none),
            (186, state(0x100b0, 0xd), &none),
            (193, state(0x10110, 0xd), &none),
            (200, state(0x154b9, 0xf), &by_alpha),
            (215, state(0x5611, 0xe), &none),
            (217, state(0x13010, 0xe), &none),
            (218, state(0x5131, 0x7), &none),
            (219, state(0x5931, 0x7), &none),
            (220, state(0x15010, 0x7), &by_corner),
            (221, state(0x56f1, 0xe), &by_corner),
            (222, state(0x156f9, 0xe), &by_corner),
            (229, state(0x3108, 0x17), &none),
        ];
        let frame = |draws: &[(usize, RenderState, &[TextureBinding; 8])], copies: &[(usize, u64, bool)]| {
            let mut all: Vec<(usize, Shading)> = draws.iter().map(|(i, s, t)| (*i, Shading::Draw(*i, s, &t[..]))).collect();
            all.extend(copies.iter().map(|&(i, id, alpha)| (i, Shading::Copy(id, alpha))));
            all.sort_by_key(|(i, _)| *i);
            game_shadows(all.into_iter().map(|(_, s)| s)).0
        };
        let copies = [(199, alpha, true), (216, corner, true), (577, colour, false)];
        assert_eq!(frame(&draws, &copies), [107, 108, 200, 218, 219, 221, 222]);
        // Without Yoshi's darkenings: the deck's shadows all the same (drawn, they came back over
        // the traced picture whenever Yoshi was ridden).
        let deck = [&draws[..9], &draws[12..]].concat();
        assert_eq!(frame(&deck, &copies), [107, 108, 200]);
        // A copy of the alpha taken before the volumes, or of the colour, is no shadow's.
        assert_eq!(frame(&deck, &[(100, alpha, true), (216, corner, true)]), [] as [usize; 0]);
        assert_eq!(frame(&deck, &[(199, alpha, false), (216, corner, true)]), [] as [usize; 0]);
        // Nor is a darkening by another texture.
        let other = deck.iter().map(|&(i, s, t)| (i, s, if i == 200 { &by_colour } else { t })).collect::<Vec<_>>();
        assert_eq!(frame(&other, &copies), [] as [usize; 0]);
    }

    #[test]
    fn a_painted_copy_keeps_the_games_levels_and_a_plain_one_adds_two() {
        // Blending between levels (bits 5-7 of mode 0 = 6), up to level 5 (max LOD 5 * 16).
        let word = sampler::pack(6 << 5, 5 * 16 << 8);
        assert_eq!(levels_of_detail(word, true, true, false, HdShown::No), (0.0, 5.0, 0.0, true));
        assert_eq!(levels_of_detail(word, true, true, false, HdShown::Plain(16)), (0.0, 7.0, 0.0, true));
        // A copy of another size adds as many levels as it is larger: twice, eight times, three
        // times the size; one no larger adds none, and a smaller one takes some away.
        assert_eq!(levels_of_detail(word, true, true, false, HdShown::Plain(8)), (0.0, 6.0, 0.0, true));
        assert_eq!(levels_of_detail(word, true, true, false, HdShown::Plain(24)), (0.0, 8.0, 0.0, true));
        assert_eq!(levels_of_detail(word, true, true, false, HdShown::Plain(13)), (0.0, 6.625, 0.0, true));
        assert_eq!(levels_of_detail(word, true, true, false, HdShown::Plain(0)), (0.0, 5.0, 0.0, true));
        assert_eq!(levels_of_detail(word, true, true, false, HdShown::Plain(-8)), (0.0, 4.0, 0.0, true));
        // A least level above the largest moves with the copy too, and never below the top.
        let from_one = sampler::pack(6 << 5, 16 | 5 * 16 << 8);
        assert_eq!(levels_of_detail(from_one, true, true, false, HdShown::Plain(8)), (2.0, 6.0, 0.0, true));
        assert_eq!(levels_of_detail(from_one, true, true, false, HdShown::Plain(-24)), (0.0, 2.0, 0.0, true));
        // Painted colour: the same levels, each asked for two further up than a texture of
        // four times the size would give.
        assert_eq!(levels_of_detail(word, true, true, true, HdShown::Painted(16)), (0.0, 5.0, -2.0, true));
        // Painted alpha only: the same levels, nothing shifted.
        assert_eq!(levels_of_detail(word, true, true, false, HdShown::Painted(16)), (0.0, 5.0, 0.0, true));
        // One level only: its plain HD copy blends from its two new levels down to that one.
        let one = sampler::pack(4 << 5, 0);
        assert_eq!(levels_of_detail(one, false, true, false, HdShown::No), (0.0, 0.0, 0.0, false));
        assert_eq!(levels_of_detail(one, false, true, false, HdShown::Plain(16)), (0.0, 2.0, 0.0, true));
        assert_eq!(levels_of_detail(one, false, true, false, HdShown::Plain(8)), (0.0, 1.0, 0.0, true));
        assert_eq!(levels_of_detail(one, false, true, false, HdShown::Plain(-8)), (0.0, 0.0, 0.0, true));
    }

    #[test]
    fn the_units_a_draw_reads_as_data_are_its_indirect_maps_or_all_for_a_depth_texture() {
        use sb4_gx::frame::{Blocks, RenderState, TextureBinding, Topology};
        let mut consts = vec![0u32; 300];
        let at = 40usize;
        let mut draw = Draw {
            source: 0,
            topology: Topology::Triangles,
            first_index: 0,
            index_count: 3,
            blocks: Blocks { bp: at as u32, ..Default::default() },
            state: RenderState::default(),
            textures: [TextureBinding::default(); 8],
            geometry: 0,
            six_bits: false,
        };
        // No indirect stages: every unit shows a picture.
        assert_eq!(data_units(&draw, &draw.blocks, &consts), 0);
        // Two indirect stages, reading units 3 and 5; a third order field is not in use.
        consts[at] = 2 << 16;
        consts[at + 0x27] = 3 | 5 << 6 | 7 << 12;
        assert_eq!(data_units(&draw, &draw.blocks, &consts), 1 << 3 | 1 << 5);
        // Depth from a texture: the last texel sampled is a depth, whichever unit it is.
        draw.state.depth_from_texture = true;
        assert_eq!(data_units(&draw, &draw.blocks, &consts), 0xFF);
        // Registers that cannot be read: nothing is taken for data.
        draw.state.depth_from_texture = false;
        draw.blocks.bp = 100;
        assert_eq!(data_units(&draw, &draw.blocks, &consts), 0);
    }

    #[test]
    fn the_present_parameters_are_where_the_shader_reads_them() {
        // The shader's struct, read from its source: each field starts on a multiple of its size.
        let source = include_str!("../shaders/present.wgsl");
        let body = source.split_once("struct Present {").and_then(|(_, rest)| rest.split_once("\n}")).unwrap().0;
        let mut at = 0;
        let mut theirs = Vec::new();
        for (name, kind) in body.lines().map(str::trim).filter(|l| !l.starts_with("//")).filter_map(|l| l.trim_end_matches(',').split_once(": ")) {
            let size = match kind {
                "f32" | "u32" => 4,
                "vec2<f32>" | "vec2<u32>" => 8,
                "vec4<f32>" => 16,
                other => panic!("{name} is a {other}: how long is that?"),
            };
            at = usize::next_multiple_of(at, size);
            theirs.push((name, at));
            at += size;
        }
        macro_rules! ours {
            ($($field:ident)*) => { [$((stringify!($field), std::mem::offset_of!(PresentParams, $field))),*] };
        }
        let mut ours = ours!(src dst in_scale mode peak paper world strength knee saturation sharpen cover_stride cover_origin cover_size patches levels cover_tag peak_code cover_reach).to_vec();
        // (Two patches, which the shader has a name for each.)
        let patches = ours.iter().position(|(name, _)| *name == "patches").unwrap();
        let first = ours[patches].1;
        ours.splice(patches..=patches, [("patch0", first), ("patch1", first + 8)]);
        assert_eq!(theirs, ours);
        assert_eq!(at.next_multiple_of(16), std::mem::size_of::<PresentParams>());
    }

    #[test]
    fn half_a_rectangle_holds_every_pixel_it_touches() {
        let rect = |x, y, width, height| vk::Rect2D { offset: vk::Offset2D { x, y }, extent: vk::Extent2D { width, height } };
        assert_eq!(halved_rect(rect(0, 0, 3424, 1346)), rect(0, 0, 1712, 673));
        assert_eq!(halved_rect(rect(3, 5, 4, 1)), rect(1, 2, 3, 1));
        assert_eq!(halved_rect(rect(0, 0, 1, 1)), rect(0, 0, 1, 1));
        assert_eq!(halved_rect(rect(-4, 0, 6, 2)), rect(0, 0, 1, 1));
        assert_eq!(halved_rect(rect(10, 10, 0, 0)), rect(5, 5, 0, 0));
    }

    #[test]
    fn half_a_viewport_is_taken_out_to_whole_pixels() {
        let half = |v| {
            let v = halved_viewport(v);
            [v.x, v.y, v.width, v.height]
        };
        assert_eq!(half([0.0, 0.0, 3424.0, 1346.0]), [0.0, 0.0, 1712.0, 673.0]);
        assert_eq!(half([0.0, 0.0, 1919.0, 1077.0]), [0.0, 0.0, 960.0, 539.0]);
        // (A hair over, as a product of fractions may be.)
        assert_eq!(half([0.0, 0.0, 3424.0002, 1346.0001]), [0.0, 0.0, 1712.0, 673.0]);
        assert_eq!(half([3.0, 5.0, 4.0, 4.0]), [1.0, 2.0, 3.0, 3.0]);
        // Upside down: from its bottom edge up.
        assert_eq!(half([0.0, 1077.0, 1919.0, -1077.0]), [0.0, 539.0, 960.0, -539.0]);
    }

    #[test]
    fn marks_are_read_wherever_the_picture_was_made_from() {
        assert_eq!(cover_reach([1.0, 1.0], false, [0.0; 2]), [0.0; 2]);
        // Scaled one way only (a window a pixel lower, say).
        assert_eq!(cover_reach([1.0, 1.001], false, [0.0; 2]), [0.0, 0.5]);
        assert_eq!(cover_reach([1.0, 1.0], true, [0.0; 2]), [1.0; 2]);
        assert_eq!(cover_reach([2.0, 0.5], true, [0.0; 2]), [2.5, 1.5]);
        // Lines mixed, three pixels to each; and an upscaler's picture as large as it was.
        assert_eq!(cover_reach([1.0, 1.0], false, [0.0, 3.0]), [0.0, 3.0]);
        assert_eq!(cover_reach([1.0, 1.0], false, [1.0; 2]), [1.0; 2]);
    }

    #[test]
    fn a_pane_is_measured_where_it_is_on_the_screen() {
        // A matrix that moves by 8 across, at row 4; and a flat projection of 640 by 448 units
        // around the middle.
        let mut frame = Frame::default();
        frame.consts = vec![0; 64 * 4 + 0x58];
        let blocks = Blocks { matrices: 0, xf_regs: 64 * 4, ..Blocks::default() };
        for (at, value) in [(16, 1.0), (19, 8.0), (21, 1.0), (256 + 0x20, 2.0 / 640.0), (256 + 0x22, 2.0 / 448.0)] {
            frame.consts[at] = f32::to_bits(value);
        }
        let mut quad = |left: f32, top: f32, right: f32, bottom: f32, slant: f32| {
            let first = (frame.vertices.len() / VERTEX_SIZE) as u32;
            let first_index = frame.indices.len() as u32;
            for (x, y) in [(left, top), (right, top + slant), (right, bottom + slant), (left, bottom)] {
                let mut v = Vertex { position: [x - 8.0, y, 0.0], ..Vertex::default() };
                v.matrix[0] = 4;
                frame.vertices.extend_from_slice(v.as_bytes());
            }
            frame.indices.extend([0, 1, 2, 0, 2, 3].map(|i| first + i));
            Draw {
                source: 0,
                topology: Topology::Triangles,
                first_index,
                index_count: 6,
                blocks,
                state: RenderState::default(),
                textures: Default::default(),
                geometry: 0,
                six_bits: false,
            }
        };
        let whole = quad(-320.0, -224.0, 320.0, 224.0, 0.0);
        let past = quad(-900.0, -900.0, 900.0, 900.0, 0.0);
        let half = quad(-320.0, -224.0, 0.0, 224.0, 0.0);
        let letter = quad(10.0, 10.0, 42.0, 58.0, 0.0);
        let (line, slanted) = (quad(-320.0, 0.0, 320.0, 1.0, 0.0), quad(-320.0, -224.0, 320.0, -223.0, 447.0));
        let gone = quad(400.0, -224.0, 900.0, 224.0, 0.0);
        let nowhere = quad(f32::NAN, f32::NAN, f32::NAN, f32::NAN, 0.0);
        let share = |draw: &Draw| (pane_share(&frame, draw) * 1000.0).round();
        assert_eq!([&whole, &past, &half, &letter, &line, &slanted, &gone, &nowhere].map(share), [1000.0, 1000.0, 500.0, 5.0, 2.0, 2.0, 0.0, 0.0]);
        // A pane is over all of a viewport that is at least half of the picture, as the scissor
        // leaves it: not a smaller one's, nor a piece of one, nor one with an edge in the picture.
        let pane = |draw: &Draw, viewport: [f32; 4], [x, y, width, height]: [i32; 4]| {
            let state = RenderState { viewport: viewport.map(f32::to_bits), scissor: Rect { x, y, width, height }, ..draw.state.clone() };
            is_pane(&frame, &Draw { state, ..draw.clone() })
        };
        let (picture, all) = ([0.0, 0.0, 640.0, 456.0], [0, 0, 640, 456]);
        assert!(pane(&whole, picture, all) && pane(&past, picture, all) && pane(&whole, [0.0, 456.0, 640.0, -456.0], all));
        assert!(pane(&whole, [0.0, 0.0, 640.0, 228.0], all) && !pane(&whole, [0.0, 0.0, 640.0, 227.0], all));
        assert!(!pane(&whole, [40.0, 40.0, 64.0, 64.0], all) && !pane(&whole, picture, [100, 100, 80, 80]) && !pane(&whole, [600.0, 0.0, 640.0, 456.0], all));
        assert!(![&half, &letter, &line, &slanted, &gone, &nowhere].into_iter().any(|draw| pane(draw, picture, all)));
        assert!(!pane(&whole, [f32::NAN; 4], all));
        // Not known of kept geometry, of more than a quad, of a line or of what is not there.
        for draw in [
            Draw { geometry: 1, ..whole.clone() },
            Draw { index_count: 12, ..whole.clone() },
            Draw { topology: Topology::Lines, ..whole.clone() },
            Draw { first_index: 4000, ..whole.clone() },
            Draw { blocks: Blocks { matrices: 4000, ..blocks }, ..whole.clone() },
        ] {
            assert_eq!(share(&draw), 0.0);
        }
    }

    #[test]
    fn the_games_interface_is_what_it_draws_flat_after_its_world() {
        use Seen::{Copy, Flat, Nothing, Shown, World};
        // Blend registers: colour written (bit 3); blending on with factors source alpha and its
        // complement; added by alpha, and whole; multiplied by the framebuffer; subtracted; a
        // logic operation; alpha only.
        let over = 1 | 1 << 3 | 4 << 8 | 5 << 5;
        let (add_alpha, add) = (1 | 1 << 3 | 4 << 8 | 1 << 5, 1 | 1 << 3 | 1 << 8 | 1 << 5);
        assert_eq!([1 << 3, over, add, add_alpha].map(hud_kind), [1, 2, 3, 7]);
        assert_eq!([1 | 1 << 3 | 2 << 8 | 5 << 5, over | 1 << 11, 1 << 3 | 1 << 1 | 7 << 12, 1 << 4].map(hud_kind), [0; 4]);
        // As every scene looked at draws: a backdrop, the world with a screen effect in the
        // middle of it, then the HUD and the picture shown.
        let frame = [Flat(1), World, Copy, Nothing, World, Flat(2 | PANE), Flat(7), Nothing, Shown];
        assert_eq!(mark_interface(&frame), [0, 0, 0, 0, 0, 2 | PANE, 7, 0, 0]);
        // A title card, with no world at all: all of it is interface.
        assert_eq!(mark_interface(&[Flat(1), Flat(2), Shown]), [1, 2, 1]);
        // A picture frozen behind a menu is the world's: drawn from a copy, it is not.
        assert_eq!(mark_interface(&[Copy, Flat(2), Shown]), [0, 2, 0]);
        // Each picture of a frame is taken by itself.
        assert_eq!(mark_interface(&[World, Flat(2), Shown, Flat(1), Shown]), [0, 2, 0, 1, 1]);
        assert!(mark_interface(&[]).is_empty());
    }

    #[test]
    fn the_interface_goes_over_the_upscaled_picture_where_it_ends_the_frame() {
        use Part::{Deep as E, Depth as Z, Fills as F, Interface as I, Marked as M, Nothing as N, Picture as P, Shown as S, Takes as T};
        let at = |parts: &[Part]| split_run(parts, &[], true);
        let run = |start, first, shown| Some(Split { start, first, shown, deep: false });
        // The usual frame: the world, then the interface up to where the picture is shown.
        assert_eq!(at(&[P, P, I, I, I, S]), run(2, 2, 5));
        // A clear of depth among them, or after them, leaves the run whole.
        assert_eq!(at(&[P, I, N, I, N, S]), run(1, 1, 5));
        // Nothing of the interface to draw later.
        assert_eq!(at(&[P, P, S]), None);
        assert_eq!(at(&[P, F, S]), None);
        assert_eq!(at(&[S]), None);
        assert_eq!(at(&[]), None);
        // Where a draw marked as interface is left before the picture's own (or another run of it), it
        // would be drawn with the scene, and marked at the scene's size, whether it could be
        // drawn later or not.
        assert_eq!(at(&[P, I, P, I, S]), None);
        assert_eq!(at(&[I, P, I, S]), None);
        assert_eq!(at(&[M, P, I, S]), None);
        assert_eq!(at(&[I, M, I, S]), None);
        // A draw that cannot be drawn later (it gives its own depth) stops the run.
        assert_eq!(at(&[P, I, M, S]), None);
        // The picture's display copy changes it (a filter, a gamma): the interface goes through it too.
        assert_eq!(split_run(&[P, I, S], &[], false), None);
        // A copy of the framebuffer after the first draw would be of the picture without it, before
        // it is not, and a later picture of the frame is not this one.
        assert_eq!(at(&[T, P, I, S]), run(2, 2, 3));
        assert_eq!(at(&[P, I, S, T]), None);
        assert_eq!(at(&[P, I, S, P, I, S]), run(1, 1, 2));
        // The game reading a pixel of the picture after it asks for it with the interface in.
        assert_eq!(split_run(&[P, I, I, S], &[1], true), run(1, 1, 3));
        assert_eq!(split_run(&[P, I, I, S], &[2], true), None);
        // Draws held against depth go over the picture when the run first writes depth over all of it
        // (the game's flat draw of a z texture), which is drawn again with them.
        let deep = |start, first, shown| Some(Split { start, first, shown, deep: true });
        assert_eq!(at(&[P, F, I, E, I, S]), deep(1, 2, 5));
        assert_eq!(at(&[P, F, Z, N, I, E, S]), deep(1, 4, 6));
        // Not held to depth it did not write, or wrote in part, or wrote after.
        assert_eq!(at(&[P, I, E, S]), None);
        assert_eq!(at(&[P, Z, I, E, S]), None);
        assert_eq!(at(&[P, E, F, I, S]), None);
        // Depth written and not used goes on being the picture's.
        assert_eq!(at(&[P, F, Z, I, S]), Some(Split { start: 1, first: 3, shown: 4, deep: false }));
    }

    #[test]
    fn a_draw_is_the_interfaces_only_where_nothing_holds_it_to_the_picture() {
        use sb4_gx::frame::Clear;
        let over = 1 | 1 << 3 | 4 << 8 | 5 << 5;
        let draw = |blend, depth, ztex| {
            let state = RenderState { blend, depth, depth_from_texture: ztex, ..Default::default() };
            Command::Draw(Draw {
                source: 0,
                topology: Topology::Triangles,
                first_index: 0,
                index_count: 3,
                blocks: Blocks::default(),
                state,
                textures: Default::default(),
                geometry: 0,
                six_bits: false,
            })
        };
        let clear = |color, depth| Command::Clear(Clear { rect: Rect::default(), color: [0; 4], clear_color: color, clear_alpha: false, depth });
        let present = Command::Present { source: Rect::default(), filter: CopyFilter::default(), gamma: 1.0 };
        let copy = TextureCopy {
            id: 1,
            source: Rect::default(),
            format: 0,
            half: false,
            intensity: false,
            depth: false,
            alpha: false,
            width: 1,
            height: 1,
            filter: CopyFilter::default(),
            detail: CopyDetail::Internal,
        };
        let mut frame = Frame::default();
        frame.commands = vec![
            draw(over, 0, false),                   // the interface, no depth test
            draw(over, 1 | 7 << 1, false),          // the test always passes, nothing is written
            draw(over, 1 | 3 << 1, false),          // held against depth
            draw(over, 1 | 7 << 1 | 1 << 4, false), // writes depth
            draw(over, 0, true),                    // gives its own depth
            draw(1 << 4 | 1, 0, false),             // alpha only: the picture's
            draw(0, 1 | 1 << 4, false),             // writes depth and no colour
            draw(0, 1, false),                      // writes nothing
            clear(false, Some(1.0)),
            clear(true, None),
            Command::CopyToTexture(copy),
            present,
        ];
        use Part::*;
        let hud = [2, 2, 2, 2, 2, 0, 0, 0, 0, 0, 0, 1];
        assert_eq!(interface_parts(&frame, &hud), [Interface, Interface, Deep, Deep, Marked, Picture, Depth, Nothing, Nothing, Picture, Takes, Shown]);
        // Not marked as the interface (a draw in the world), it is the picture's.
        assert_eq!(interface_parts(&frame, &[0; 12])[..2], [Picture, Picture]);
    }

    #[test]
    fn what_a_draw_writes_on_an_hdr_target_is_divided_down_but_where_the_target_multiplies_it() {
        let k = hdr::HEADROOM;
        // Not blending, alpha blending, subtracting: divided.
        for blend in [0x018, 0x4B9, 0x809, 0x179, 0x449, 0x639] {
            assert_eq!(hdr_out_scale(blend, 3.0), 1.0 / k, "{blend:#x}");
            assert!(!adds_light(blend), "{blend:#x}");
        }
        // Multiplied by the framebuffer's colour (source factor 2), which is divided already.
        assert_eq!(hdr_out_scale(0x209, 3.0), 1.0);
        assert_eq!(hdr_out_scale(0x229, 3.0), 1.0);
        // With blending off the factors say nothing.
        assert_eq!(hdr_out_scale(0x208, 3.0), 1.0 / k);
        // Added to the framebuffer's (all of it, or by its alpha): light, as bright as the glow setting.
        for blend in [0x129, 0x139, 0x429, 0x439] {
            assert!(adds_light(blend), "{blend:#x}");
            assert_eq!(hdr_out_scale(blend, 1.0), 1.0 / k);
            assert_eq!(hdr_out_scale(blend, 2.5), 2.5 / k);
        }
    }

    #[test]
    fn read_back_pictures_become_png_data() {
        // 8 bits: the order put right, alpha opaque.
        assert_eq!(png_data(&[1, 2, 3, 9], Pixels::Rgba8), (vec![1, 2, 3, 255], false, false));
        assert_eq!(png_data(&[1, 2, 3, 9], Pixels::Bgra8), (vec![3, 2, 1, 255], false, false));
        // 10 bits packed, red lowest: 1023, 512, 0.
        let word = (1023u32 | 512 << 10).to_le_bytes();
        let (data, sixteen, hdr) = png_data(&word, Pixels::Ten { blue_first: false, pq: true });
        assert_eq!((data, sixteen, hdr), (vec![0xFF, 0xFF, 0x80, 0x20, 0, 0], true, true));
        let (data, _, hdr) = png_data(&word, Pixels::Ten { blue_first: true, pq: false });
        assert_eq!((data, hdr), (vec![0, 0, 0x80, 0x20, 0xFF, 0xFF], false));
        // 16 bits: the high byte first.
        assert_eq!(png_data(&[0x34, 0x12, 0, 0, 0xFF, 0xFF, 7, 7], Pixels::Deep).0, vec![0x12, 0x34, 0, 0, 0xFF, 0xFF]);
        // scRGB's 1 is PQ's code for 80 nits in all three channels (203 on a Mac, where it is the
        // white of its own windows).
        let one = 0x3C00u16.to_le_bytes();
        let (data, sixteen, hdr) = png_data(&[one[0], one[1], one[0], one[1], one[0], one[1], 0, 0], Pixels::Half);
        let code = u16::from_be_bytes([data[0], data[1]]);
        assert!(sixteen && hdr && (i32::from(code) - (hdr::pq(hdr::scrgb_nits()) * 65535.0) as i32).abs() <= 8, "{code}");
        assert!(data.chunks(2).all(|c| (i32::from(u16::from_be_bytes([c[0], c[1]])) - i32::from(code)).abs() <= 8));
    }

    #[test]
    fn only_what_matters_to_a_pipeline_is_in_its_key() {
        // Neither blending nor a logic operation: the factors, the dithering bit and the operation do not matter.
        assert_eq!(blend_kind(0x311C, true), (0x018, false));
        assert_eq!(blend_kind(0x3118, false), (0x018, false));
        assert_eq!(blend_kind(0x501A, false), (0x5000 | 0x1A, false));
        // Blending: the factors do, the operation does not; the framebuffer's alpha only if a factor is made of it.
        assert_eq!(blend_kind(0x34BD, true), (0x4B9, false));
        assert_eq!(blend_kind(0x5611, true), (0x611, true));
        assert_eq!(blend_kind(0x5611, false), (0x611, false));
        // A constant alpha does, where alpha is written and something is blended.
        assert_eq!(blend_kind(CONSTANT_ALPHA | 0x34BD, true), (CONSTANT_ALPHA | 0x4B9, false));
        assert_eq!(blend_kind(CONSTANT_ALPHA | 0x34AD, true), (0x4A9, false));
        assert_eq!(blend_kind(CONSTANT_ALPHA | 0x311C, true), (0x018, false));
        // Subtracting has no factors.
        assert_eq!(blend_kind(0x392D, true), (0x809, false));
        for (n, &(blend, has_alpha, topology, ztex, cutout)) in KINDS.iter().enumerate() {
            assert_eq!(blend_kind(blend, has_alpha), (blend, has_alpha));
            assert!(KINDS[..n].iter().all(|&k| k != (blend, has_alpha, topology, ztex, cutout)), "twice: {blend:#x}");
        }
    }
}
