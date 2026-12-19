//! Vulkan setup: instance, device, swapchain, memory, images and buffers.

use ash::vk;
use std::ffi::{CStr, c_char, c_void};
use std::sync::OnceLock;

pub type Result<T> = std::result::Result<T, String>;

pub(crate) fn vk_err(what: &str) -> impl Fn(vk::Result) -> String + '_ {
    move |e| format!("{what}: {e}")
}

/// Device-local memory, sub-allocated from large blocks so thousands of textures do not need
/// thousands of driver allocations. A block left empty goes back to the driver, but one, kept
/// for the next allocations.
pub struct Allocator {
    /// Blocks by number (an allocation names its block); `None` where one was given back.
    blocks: Vec<Option<Block>>,
    /// Bytes handed out and not yet freed.
    used: u64,
}

struct Block {
    memory: vk::DeviceMemory,
    type_index: u32,
    size: u64,
    /// Free ranges as (offset, size), sorted by offset.
    free: Vec<(u64, u64)>,
}

#[derive(Clone, Copy, Debug)]
pub struct Allocation {
    pub memory: vk::DeviceMemory,
    pub offset: u64,
    block: usize,
    size: u64,
}

const BLOCK_SIZE: u64 = 64 << 20;

/// [`HostBuffer::write_many`]: a thread for each this many bytes, up to this many threads.
const PER_THREAD: usize = 8 << 20;
const MAX_THREADS: usize = 4;

/// `copies` cut into `threads` lists of pieces of about the same size, in order.
fn shares<'a>(copies: &[(usize, &'a [u8])], threads: usize) -> Vec<Vec<(usize, &'a [u8])>> {
    let total: usize = copies.iter().map(|c| c.1.len()).sum();
    let share = total.div_ceil(threads).max(1);
    let mut shares: Vec<Vec<(usize, &[u8])>> = vec![Vec::new(); threads];
    let (mut t, mut filled) = (0, 0);
    for &(offset, data) in copies {
        let mut done = 0;
        while done < data.len() {
            if filled == share && t + 1 < threads {
                (t, filled) = (t + 1, 0);
            }
            // The last share takes whatever is left.
            let room = if t + 1 == threads { usize::MAX } else { share - filled };
            let n = room.min(data.len() - done);
            shares[t].push((offset + done, &data[done..done + n]));
            (done, filled) = (done + n, filled + n);
        }
    }
    shares
}

impl Allocator {
    pub fn new() -> Self {
        Allocator { blocks: Vec::new(), used: 0 }
    }

    /// Bytes reserved from the driver in blocks, and bytes of them in use.
    pub fn totals(&self) -> (u64, u64) {
        (self.blocks.iter().flatten().map(|b| b.size).sum(), self.used)
    }

    pub fn alloc(&mut self, gpu: &Gpu, req: vk::MemoryRequirements) -> Result<Allocation> {
        let type_index = gpu
            .memory_type(req.memory_type_bits, vk::MemoryPropertyFlags::DEVICE_LOCAL)
            .ok_or("no device-local memory type for an image")?;
        let align = req.alignment.max(1);
        for (b, block) in self.blocks.iter_mut().enumerate() {
            let Some(block) = block.as_mut().filter(|block| block.type_index == type_index) else { continue };
            for i in 0..block.free.len() {
                let (off, size) = block.free[i];
                let start = off.div_ceil(align) * align;
                if start + req.size <= off + size {
                    // Carve [start, start + req.size) out of this range.
                    let mut replacement = Vec::with_capacity(2);
                    if start > off {
                        replacement.push((off, start - off));
                    }
                    if start + req.size < off + size {
                        replacement.push((start + req.size, off + size - start - req.size));
                    }
                    block.free.splice(i..=i, replacement);
                    self.used += req.size;
                    return Ok(Allocation { memory: block.memory, offset: start, block: b, size: req.size });
                }
            }
        }
        // Large images (render targets at high resolutions) get a block of their own size, given
        // back when they go: in shared blocks they would leave holes too small for the next.
        let size = if req.size > BLOCK_SIZE / 2 { req.size } else { BLOCK_SIZE };
        let info = vk::MemoryAllocateInfo::default().allocation_size(size).memory_type_index(type_index);
        let memory = unsafe { gpu.device.allocate_memory(&info, None) }.map_err(vk_err("allocate image memory"))?;
        let mut free = Vec::new();
        if req.size < size {
            free.push((req.size, size - req.size));
        }
        let block = Some(Block { memory, type_index, free, size });
        let b = match self.blocks.iter().position(Option::is_none) {
            Some(b) => {
                self.blocks[b] = block;
                b
            }
            None => {
                self.blocks.push(block);
                self.blocks.len() - 1
            }
        };
        self.used += req.size;
        Ok(Allocation { memory, offset: 0, block: b, size: req.size })
    }

    /// Gives back an allocation the GPU no longer uses.
    pub fn free(&mut self, device: &ash::Device, a: Allocation) {
        self.used -= a.size;
        let Some(block) = self.blocks[a.block].as_mut() else { return };
        let free = &mut block.free;
        let at = free.partition_point(|&(off, _)| off < a.offset);
        free.insert(at, (a.offset, a.size));
        // Merge with the following and preceding ranges.
        if at + 1 < free.len() && free[at].0 + free[at].1 == free[at + 1].0 {
            free[at].1 += free[at + 1].1;
            free.remove(at + 1);
        }
        if at > 0 && free[at - 1].0 + free[at - 1].1 == free[at].0 {
            free[at - 1].1 += free[at].1;
            free.remove(at);
        }
        // Emptied: kept only as the one spare block of the usual size.
        let empty = |b: &Block| b.free.len() == 1 && b.free[0] == (0, b.size);
        if !empty(block) {
            return;
        }
        let (size, type_index) = (block.size, block.type_index);
        let spare_already = self
            .blocks
            .iter()
            .enumerate()
            .any(|(i, b)| i != a.block && b.as_ref().is_some_and(|b| b.type_index == type_index && b.size == BLOCK_SIZE && empty(b)));
        if size != BLOCK_SIZE || spare_already {
            if let Some(block) = self.blocks[a.block].take() {
                unsafe { device.free_memory(block.memory, None) };
            }
        }
    }

    pub fn destroy(&mut self, device: &ash::Device) {
        for b in self.blocks.drain(..).flatten() {
            unsafe { device.free_memory(b.memory, None) };
        }
    }
}

pub struct Image {
    pub image: vk::Image,
    pub view: vk::ImageView,
    pub memory: Allocation,
    pub extent: vk::Extent2D,
    pub format: vk::Format,
}

/// A host-visible, persistently mapped buffer.
pub struct HostBuffer {
    pub buffer: vk::Buffer,
    memory: vk::DeviceMemory,
    pub size: u64,
    ptr: *mut u8,
}

// SAFETY: the mapping belongs to the buffer alone, which is moved, not shared.
unsafe impl Send for HostBuffer {}

/// The device and its memory, for making host buffers from a thread other than the renderer's.
#[derive(Clone)]
pub struct HostBufferMaker {
    device: ash::Device,
    memory: vk::PhysicalDeviceMemoryProperties,
}

impl HostBufferMaker {
    fn create(&self, size: u64, usage: vk::BufferUsageFlags) -> Result<HostBuffer> {
        create_host_buffer(&self.device, &self.memory, size, usage)
    }

    fn destroy(&self, b: &mut HostBuffer) {
        destroy_host_buffer(&self.device, b);
    }
}

fn memory_type_in(memory: &vk::PhysicalDeviceMemoryProperties, bits: u32, flags: vk::MemoryPropertyFlags) -> Option<u32> {
    (0..memory.memory_type_count).find(|&i| bits & (1 << i) != 0 && memory.memory_types[i as usize].property_flags.contains(flags))
}

/// The memory type a host buffer for `usage` would rather have, beside plain host memory.
/// Buffers only the graphics card reads (vertices, indices, the frame's words) go in its own
/// memory when the processor can write all of it (resizable BAR, a heap of a gigabyte or more
/// both can reach), so each draw reads them there rather than across the bus; the processor
/// writes them once, in order. Buffers read back go in cached memory, which the processor reads
/// quickly. `SB4_HOST_MEMORY=system` keeps them all in plain host memory, as before.
fn preferred_host_memory(memory: &vk::PhysicalDeviceMemoryProperties, bits: u32, usage: vk::BufferUsageFlags) -> Option<u32> {
    use vk::MemoryPropertyFlags as M;
    static SYSTEM: OnceLock<bool> = OnceLock::new();
    if *SYSTEM.get_or_init(|| std::env::var("SB4_HOST_MEMORY").is_ok_and(|v| v.eq_ignore_ascii_case("system"))) {
        return None;
    }
    let plain = M::HOST_VISIBLE | M::HOST_COHERENT;
    let read_back = usage.contains(vk::BufferUsageFlags::TRANSFER_DST);
    let drawn_from = vk::BufferUsageFlags::VERTEX_BUFFER | vk::BufferUsageFlags::INDEX_BUFFER | vk::BufferUsageFlags::STORAGE_BUFFER;
    if read_back {
        memory_type_in(memory, bits, plain | M::HOST_CACHED)
    } else if usage.intersects(drawn_from) {
        (0..memory.memory_type_count).find(|&i| {
            let t = memory.memory_types[i as usize];
            bits & (1 << i) != 0 && t.property_flags.contains(plain | M::DEVICE_LOCAL) && memory.memory_heaps[t.heap_index as usize].size >= 1 << 30
        })
    } else {
        None
    }
}

fn create_host_buffer(device: &ash::Device, memory: &vk::PhysicalDeviceMemoryProperties, size: u64, usage: vk::BufferUsageFlags) -> Result<HostBuffer> {
    let info = vk::BufferCreateInfo::default().size(size).usage(usage).sharing_mode(vk::SharingMode::EXCLUSIVE);
    let buffer = unsafe { device.create_buffer(&info, None) }.map_err(vk_err("create buffer"))?;
    let req = unsafe { device.get_buffer_memory_requirements(buffer) };
    let plain = memory_type_in(memory, req.memory_type_bits, vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT);
    let Some(plain) = plain else {
        unsafe { device.destroy_buffer(buffer, None) };
        return Err("no host-visible memory type".into());
    };
    let allocate = |type_index: u32| {
        let alloc = vk::MemoryAllocateInfo::default().allocation_size(req.size).memory_type_index(type_index);
        unsafe { device.allocate_memory(&alloc, None) }
    };
    // The preferred memory when there is room in it, plain host memory otherwise.
    let preferred = preferred_host_memory(memory, req.memory_type_bits, usage).filter(|&i| i != plain);
    let memory = match preferred.map(allocate) {
        Some(Ok(memory)) => memory,
        _ => match allocate(plain) {
            Ok(memory) => memory,
            Err(e) => {
                unsafe { device.destroy_buffer(buffer, None) };
                return Err(vk_err("allocate buffer memory")(e));
            }
        },
    };
    unsafe { device.bind_buffer_memory(buffer, memory, 0) }.map_err(vk_err("bind buffer memory"))?;
    let ptr = unsafe { device.map_memory(memory, 0, vk::WHOLE_SIZE, vk::MemoryMapFlags::empty()) }.map_err(vk_err("map buffer memory"))? as *mut u8;
    Ok(HostBuffer { buffer, memory, size, ptr })
}

fn destroy_host_buffer(device: &ash::Device, b: &mut HostBuffer) {
    if b.buffer != vk::Buffer::null() {
        unsafe {
            device.destroy_buffer(b.buffer, None);
            device.free_memory(b.memory, None);
        }
    }
    *b = HostBuffer::null();
}

/// Staging buffers made on a thread of their own before a frame needs one bigger than it has:
/// the driver takes milliseconds to make a big one (a level's worth of textures and models is
/// tens of megabytes), time the frame would otherwise spend waiting. The game's side asks when a
/// frame it sends will need one ([`StagingAhead::want`]), the renderer takes it when it does.
pub struct StagingAhead {
    maker: HostBufferMaker,
    /// Room to leave beside what the game's side asks for, in bytes: HD copies go in with it.
    extra: std::sync::atomic::AtomicU64,
    /// What the smallest staging buffer in use holds, in bytes.
    capacity: std::sync::atomic::AtomicU64,
    made: std::sync::Mutex<Made>,
}

/// The buffer being made ahead, and its size in bytes; or, once closed, none ever again.
#[derive(Default)]
struct Made {
    making: Option<(u64, std::thread::JoinHandle<Result<HostBuffer>>)>,
    closed: bool,
}

impl StagingAhead {
    pub fn new(maker: HostBufferMaker, extra: u64) -> StagingAhead {
        StagingAhead { maker, extra: extra.into(), capacity: Default::default(), made: Default::default() }
    }

    /// Leaves `bytes` beside what the game's side asks for from now on (HD copies are read now).
    pub fn set_extra(&self, bytes: u64) {
        self.extra.store(bytes, std::sync::atomic::Ordering::Relaxed);
    }

    /// The smallest staging buffer in use holds `bytes`.
    pub fn set_capacity(&self, bytes: u64) {
        self.capacity.store(bytes, std::sync::atomic::Ordering::Relaxed);
    }

    /// A frame is on its way that needs `bytes` of staging: makes one for it if there is not room
    /// (a megabyte is what a frame's buffer starts as, and small ones are quickly made).
    pub fn want(&self, bytes: u64) {
        if bytes <= self.capacity.load(std::sync::atomic::Ordering::Relaxed).max(1 << 20) {
            return;
        }
        let mut made = self.made.lock().unwrap();
        if made.closed || made.making.as_ref().is_some_and(|(size, _)| *size >= bytes) {
            return;
        }
        // One being made that is too small gives way to this one, which does for both frames.
        let smaller = made.making.take();
        let maker = self.maker.clone();
        let size = (bytes + self.extra.load(std::sync::atomic::Ordering::Relaxed)).next_power_of_two();
        let make = move || {
            if let Some((_, handle)) = smaller
                && let Ok(Ok(mut buffer)) = handle.join()
            {
                maker.destroy(&mut buffer);
            }
            maker.create(size, vk::BufferUsageFlags::TRANSFER_SRC)
        };
        made.making = std::thread::Builder::new().name("staging".into()).spawn(make).ok().map(|handle| (size, handle));
    }

    /// The buffer made ahead, once it is made, if it holds `bytes`.
    pub fn take(&self, bytes: u64) -> Option<HostBuffer> {
        let (_, handle) = self.made.lock().unwrap().making.take()?;
        let mut buffer = handle.join().ok()?.ok()?;
        if buffer.size >= bytes {
            return Some(buffer);
        }
        self.maker.destroy(&mut buffer);
        None
    }

    /// Gives back what was made and not taken, and makes no more.
    pub fn close(&self) {
        let mut made = self.made.lock().unwrap();
        made.closed = true;
        if let Some((_, handle)) = made.making.take()
            && let Ok(Ok(mut buffer)) = handle.join()
        {
            self.maker.destroy(&mut buffer);
        }
    }
}

impl HostBuffer {
    pub fn null() -> Self {
        HostBuffer { buffer: vk::Buffer::null(), memory: vk::DeviceMemory::null(), size: 0, ptr: std::ptr::null_mut() }
    }

    /// Copies `data` to the start of the buffer, which must be large enough.
    pub fn write(&mut self, offset: usize, data: &[u8]) {
        assert!(offset + data.len() <= self.size as usize);
        unsafe { std::ptr::copy_nonoverlapping(data.as_ptr(), self.ptr.add(offset), data.len()) };
    }

    /// Copies each `(offset, data)` into the buffer, which must be large enough for all; much
    /// data is copied by several threads at once, as one thread cannot fill the memory's
    /// bandwidth.
    pub fn write_many(&mut self, copies: &[(usize, &[u8])]) {
        for &(offset, data) in copies {
            assert!(offset + data.len() <= self.size as usize);
        }
        let total: usize = copies.iter().map(|c| c.1.len()).sum();
        let threads = (total / PER_THREAD).clamp(1, MAX_THREADS);
        if threads == 1 {
            for &(offset, data) in copies {
                self.write(offset, data);
            }
            return;
        }
        let shares = shares(copies, threads);
        struct Target(*mut u8);
        // SAFETY: each thread writes its own ranges of the mapping, all inside it (checked above).
        unsafe impl Sync for Target {}
        impl Target {
            fn write(&self, offset: usize, data: &[u8]) {
                unsafe { std::ptr::copy_nonoverlapping(data.as_ptr(), self.0.add(offset), data.len()) };
            }
        }
        let target = Target(self.ptr);
        let copy = |pieces: Vec<(usize, &[u8])>| {
            for (offset, data) in pieces {
                target.write(offset, data);
            }
        };
        std::thread::scope(|s| {
            let mut shares = shares.into_iter();
            let here = shares.next().unwrap_or_default();
            for pieces in shares {
                s.spawn(|| copy(pieces));
            }
            copy(here);
        });
    }

    pub fn read(&self, len: usize) -> &[u8] {
        unsafe { std::slice::from_raw_parts(self.ptr, len.min(self.size as usize)) }
    }

    /// `words` 32-bit words of the buffer from byte `offset` (a multiple of four) on, to be
    /// written: the buffer must be large enough. This is the GPU's memory, which may be slow to
    /// read back and to write out of order: write each word once, in order, and read none.
    pub fn words_mut(&mut self, offset: usize, words: usize) -> &mut [u32] {
        assert!(offset % 4 == 0 && offset + 4 * words <= self.size as usize);
        if words == 0 {
            return &mut [];
        }
        // SAFETY: inside the mapping (checked above), which is aligned for far more than a
        // word and lives as long as the buffer; the borrow of `self` keeps other access out.
        unsafe { std::slice::from_raw_parts_mut(self.ptr.add(offset).cast::<u32>(), words) }
    }
}

/// A device-local buffer of `units` equal-sized elements that pieces of geometry are placed in.
pub struct Arena {
    pub buffer: vk::Buffer,
    memory: vk::DeviceMemory,
    /// The device memory it takes, in bytes.
    pub bytes: u64,
    /// How many elements it holds.
    units: u64,
    /// Free ranges as (first unit, units), sorted.
    free: Vec<(u64, u64)>,
}

impl Arena {
    /// The bytes of it that hold geometry.
    pub fn used_bytes(&self) -> u64 {
        let free: u64 = self.free.iter().map(|&(_, n)| n).sum();
        self.bytes / self.units.max(1) * (self.units - free.min(self.units))
    }

    /// The first unit of `units` free ones, if there are that many together.
    pub fn alloc(&mut self, units: u64) -> Option<u64> {
        let i = self.free.iter().position(|&(_, n)| n >= units)?;
        let (start, n) = self.free[i];
        if n == units {
            self.free.remove(i);
        } else {
            self.free[i] = (start + units, n - units);
        }
        Some(start)
    }

    pub fn free(&mut self, start: u64, units: u64) {
        let at = self.free.partition_point(|&(s, _)| s < start);
        self.free.insert(at, (start, units));
        if at + 1 < self.free.len() && self.free[at].0 + self.free[at].1 == self.free[at + 1].0 {
            self.free[at].1 += self.free[at + 1].1;
            self.free.remove(at + 1);
        }
        if at > 0 && self.free[at - 1].0 + self.free[at - 1].1 == self.free[at].0 {
            self.free[at - 1].1 += self.free[at].1;
            self.free.remove(at);
        }
    }
}

/// What the settings ask the window's picture to be sent as.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Wanted {
    /// 8 bits a channel, as always.
    Sdr8,
    /// 10 bits a channel where the screen takes them.
    Sdr10,
    /// HDR: HDR10 or scRGB, whichever the screen offers; 10 bits, then 8, where it offers neither.
    Hdr,
}

/// What a swapchain's images hold.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Signal {
    /// The game's own signal: gamma-encoded, white at 1.
    Sdr,
    /// HDR10: PQ (SMPTE ST 2084) in BT.2020 primaries, 10 bits a channel.
    Hdr10,
    /// scRGB: linear light in BT.709 primaries, 1 for each 80 nits, half floats. On a Mac, where
    /// it is EDR (`EXTENDED_SRGB_LINEAR`), 1 is the white of the Mac's own windows (see
    /// [`crate::hdr::scrgb_nits`]).
    ScRgb,
}

/// The surface format to use for `wanted` among those the surface `offered`, and what it holds.
/// `scrgb_first` prefers scRGB to HDR10 where both are offered (development aid).
pub fn pick_format(offered: &[vk::SurfaceFormatKHR], wanted: Wanted, scrgb_first: bool) -> Option<(vk::SurfaceFormatKHR, Signal)> {
    use vk::ColorSpaceKHR as C;
    use vk::Format as F;
    let find = |formats: &[F], space: C| offered.iter().find(|f| formats.contains(&f.format) && f.color_space == space).copied();
    let ten = [F::A2B10G10R10_UNORM_PACK32, F::A2R10G10B10_UNORM_PACK32];
    let hdr10 = || find(&ten, C::HDR10_ST2084_EXT).map(|f| (f, Signal::Hdr10));
    let scrgb = || find(&[F::R16G16B16A16_SFLOAT], C::EXTENDED_SRGB_LINEAR_EXT).map(|f| (f, Signal::ScRgb));
    let sdr10 = || find(&ten, C::SRGB_NONLINEAR).map(|f| (f, Signal::Sdr));
    let sdr8 = || find(&[F::B8G8R8A8_UNORM, F::R8G8B8A8_UNORM], C::SRGB_NONLINEAR).or(offered.first().copied()).map(|f| (f, Signal::Sdr));
    match wanted {
        Wanted::Hdr if scrgb_first => scrgb().or_else(hdr10).or_else(sdr10).or_else(sdr8),
        Wanted::Hdr => hdr10().or_else(scrgb).or_else(sdr10).or_else(sdr8),
        Wanted::Sdr10 => sdr10().or_else(sdr8),
        Wanted::Sdr8 => sdr8(),
    }
}

// Keep desktop opaque when offered; Android surfaces can be inherit-only.
fn swapchain_composite_alpha(supported: vk::CompositeAlphaFlagsKHR) -> Option<vk::CompositeAlphaFlagsKHR> {
    [
        vk::CompositeAlphaFlagsKHR::OPAQUE,
        vk::CompositeAlphaFlagsKHR::INHERIT,
        vk::CompositeAlphaFlagsKHR::PRE_MULTIPLIED,
        vk::CompositeAlphaFlagsKHR::POST_MULTIPLIED,
    ].into_iter().find(|mode| supported.contains(*mode))
}

/// How many images a swapchain asks for, from the least and most the surface allows (`max` 0:
/// no most). One more than the least, so that the game need not wait for the screen to let an
/// image go; with `fewest` (the Mac's low latency), two where the surface allows, so that no
/// frame waits in a queue behind the one on screen.
pub(crate) fn swapchain_image_count(min: u32, max: u32, fewest: bool) -> u32 {
    let count = if fewest { min.max(2) } else { min + 1 };
    if max != 0 { count.min(max) } else { count }
}

pub struct Swapchain {
    pub handle: vk::SwapchainKHR,
    pub images: Vec<vk::Image>,
    /// A view of each image, for drawing on it (the performance overlay).
    pub views: Vec<vk::ImageView>,
    pub format: vk::Format,
    /// What the images hold: the game's signal, or one of the HDR encodings.
    pub signal: Signal,
    /// The images can be read back (for dumping what is on screen).
    pub readable: bool,
    pub extent: vk::Extent2D,
    pub mode: vk::PresentModeKHR,
    /// Signalled when rendering to image i is done; waited on by presentation.
    pub rendered: Vec<vk::Semaphore>,
    /// How many images have been presented, each given its number as its present id.
    pub presented: u64,
    /// Made with Reflex Low Latency on.
    pub low_latency: bool,
    /// Made for the Mac's low latency: the fewest images the surface allows, and each frame
    /// started once the one before is on screen (see `present_to_wait_for` in the renderer).
    pub just_in_time: bool,
    /// FSR frame generation's swapchain, if it is that: `handle` is then its stand-in, used only
    /// through the functions it gave (see [`crate::kits::ffx`]), never Vulkan's own.
    pub fsr: Option<FsrChain>,
}

impl Swapchain {
    /// The layout an image is left in for the swapchain to show it: FSR frame generation reads
    /// the game's pictures in shaders to make the ones between.
    pub fn handed_over(&self) -> vk::ImageLayout {
        if self.fsr.is_some() { vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL } else { vk::ImageLayout::PRESENT_SRC_KHR }
    }
}

/// FSR frame generation's swapchain: the loader, the swapchain's context, and the functions its
/// stand-in handle is called through.
pub struct FsrChain {
    ffx: std::sync::Arc<crate::kits::ffx::Ffx>,
    context: Option<crate::kits::ffx::Context>,
    functions: crate::kits::ffx::Replacements,
}

impl FsrChain {
    /// How many pictures the swapchain has handed to the screen so far, those it made with the
    /// game's (the count the log at the end gives); `swapchain` is its stand-in handle.
    pub(crate) fn shown(&self, swapchain: vk::SwapchainKHR) -> Option<u64> {
        // SAFETY: the function is the swapchain's own, given by FidelityFX for this handle.
        self.functions.shown.map(|shown| unsafe { shown(swapchain) })
    }

    /// Waits until the swapchain has shown all it was given (before the frame generation made
    /// for it is let go).
    pub(crate) fn wait_for_presents(&self) {
        if let Some(context) = &self.context {
            self.ffx.wait_for_presents(context);
        }
    }

    /// The images to draw on, FSR's own stand-ins for the window's.
    fn images(&self, device: vk::Device, swapchain: vk::SwapchainKHR) -> std::result::Result<Vec<vk::Image>, vk::Result> {
        let get = self.functions.get_swapchain_images;
        let mut count = 0;
        let r = unsafe { get(device, swapchain, &mut count, std::ptr::null_mut()) };
        if r != vk::Result::SUCCESS {
            return Err(r);
        }
        let mut images = vec![vk::Image::null(); count as usize];
        match unsafe { get(device, swapchain, &mut count, images.as_mut_ptr()) } {
            vk::Result::SUCCESS | vk::Result::INCOMPLETE => {
                images.truncate(count as usize);
                Ok(images)
            }
            e => Err(e),
        }
    }
}

/// What a `CAMetalLayer` is set to, for seeing what MoltenVK made of it for a swapchain.
#[cfg(target_os = "macos")]
pub(crate) mod layer {
    use objc2::encode::{Encoding, RefEncode};
    use objc2::msg_send;
    use objc2_quartz_core::CAMetalLayer;
    use std::ffi::{CStr, c_char, c_void};

    /// A `CGColorSpaceRef`'s target, which only has to be told from other pointers.
    #[repr(C)]
    struct ColorSpace {
        _private: [u8; 0],
    }

    // SAFETY: the encoding of `CGColorSpace`, which the layer's `colorspace` returns a pointer to.
    unsafe impl RefEncode for ColorSpace {
        const ENCODING_REF: Encoding = Encoding::Pointer(&Encoding::Struct("CGColorSpace", &[]));
    }

    #[link(name = "CoreGraphics", kind = "framework")]
    unsafe extern "C" {
        fn CGColorSpaceCopyName(space: *const ColorSpace) -> *const c_void;
    }

    #[link(name = "CoreFoundation", kind = "framework")]
    unsafe extern "C" {
        fn CFStringGetCString(text: *const c_void, buffer: *mut c_char, size: isize, encoding: u32) -> u8;
        fn CFRelease(object: *const c_void);
    }

    /// What the layer draws with.
    #[derive(Clone, Debug, PartialEq, Eq)]
    pub struct State {
        /// The `MTLPixelFormat`'s number.
        pub pixel_format: usize,
        /// The colour space's name (`kCGColorSpaceExtendedLinearSRGB`), or `none`.
        pub color_space: String,
        /// The layer shows extended dynamic range content: values over 1 are brighter than white.
        pub edr: bool,
    }

    /// The state of `layer`, a `CAMetalLayer` that is alive.
    pub fn state(layer: *mut c_void) -> State {
        // SAFETY: the caller's layer is alive; these are property reads, and the colour space's
        // name is a copy that is let go as CoreFoundation says.
        unsafe {
            let layer = &*layer.cast::<CAMetalLayer>();
            let space: *const ColorSpace = msg_send![layer, colorspace];
            let mut color_space = "none".to_string();
            if !space.is_null() {
                let name = CGColorSpaceCopyName(space);
                color_space = "unnamed".to_string();
                if !name.is_null() {
                    let mut buffer = [0 as c_char; 128];
                    // (UTF-8: 0x08000100.)
                    if CFStringGetCString(name, buffer.as_mut_ptr(), buffer.len() as isize, 0x0800_0100) != 0 {
                        color_space = CStr::from_ptr(buffer.as_ptr()).to_string_lossy().into_owned();
                    }
                    CFRelease(name);
                }
            }
            State { pixel_format: layer.pixelFormat().0, color_space, edr: layer.wantsExtendedDynamicRangeContent() }
        }
    }
}

/// What the Vulkan surface is made from: the window as the system knows it. Handles are kept as
/// numbers (and the Mac's layer as a pointer the window keeps alive), so that the renderer can
/// move between threads.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum NativeWindow {
    /// A Win32 window (`HWND`) and its program's module (`HINSTANCE`).
    #[cfg(windows)]
    Win32 { hwnd: isize, hinstance: isize },
    /// The layer of the window's view (a `CAMetalLayer`).
    #[cfg(target_os = "macos")]
    Metal { layer: *mut c_void },
    /// SDL window, queried for its current ANativeWindow whenever Vulkan recreates the surface.
    #[cfg(target_os = "android")]
    Android { sdl_window: usize },
    /// An X11 window on an Xlib connection (`Display*`).
    #[cfg(not(any(windows, target_os = "macos", target_os = "android")))]
    Xlib { display: usize, window: u64 },
    /// A Wayland surface (`wl_surface*`) on its connection (`wl_display*`).
    #[cfg(not(any(windows, target_os = "macos", target_os = "android")))]
    Wayland { display: usize, surface: usize },
}

// The layer is only handed to Vulkan, which may make a surface from it on any thread. The window
// keeps the CAMetalLayer alive for as long as the renderer lives.
unsafe impl Send for NativeWindow {}
unsafe impl Sync for NativeWindow {}

impl NativeWindow {
    /// The instance extension a surface for this kind of window is made with.
    fn extension(self) -> &'static CStr {
        match self {
            #[cfg(windows)]
            NativeWindow::Win32 { .. } => ash::khr::win32_surface::NAME,
            #[cfg(target_os = "macos")]
            NativeWindow::Metal { .. } => ash::ext::metal_surface::NAME,
            #[cfg(target_os = "android")]
            NativeWindow::Android { .. } => ash::khr::android_surface::NAME,
            #[cfg(not(any(windows, target_os = "macos", target_os = "android")))]
            NativeWindow::Xlib { .. } => ash::khr::xlib_surface::NAME,
            #[cfg(not(any(windows, target_os = "macos", target_os = "android")))]
            NativeWindow::Wayland { .. } => ash::khr::wayland_surface::NAME,
        }
    }

    /// Makes the window's surface with the functions `entry` gives for `instance`.
    fn make_surface(self, entry: &ash::Entry, instance: &ash::Instance) -> Result<vk::SurfaceKHR> {
        let made = match self {
            #[cfg(windows)]
            NativeWindow::Win32 { hwnd, hinstance } => {
                let info = vk::Win32SurfaceCreateInfoKHR::default().hwnd(hwnd).hinstance(hinstance);
                unsafe { ash::khr::win32_surface::Instance::new(entry, instance).create_win32_surface(&info, None) }
            }
            #[cfg(target_os = "macos")]
            NativeWindow::Metal { layer } => {
                let info = vk::MetalSurfaceCreateInfoEXT::default().layer(layer.cast_const());
                unsafe { ash::ext::metal_surface::Instance::new(entry, instance).create_metal_surface(&info, None) }
            }
            #[cfg(target_os = "android")]
            NativeWindow::Android { sdl_window } => {
                let window = crate::window::android_window(sdl_window)?;
                let info = vk::AndroidSurfaceCreateInfoKHR::default().window(window.cast());
                unsafe { ash::khr::android_surface::Instance::new(entry, instance).create_android_surface(&info, None) }
            }
            #[cfg(not(any(windows, target_os = "macos", target_os = "android")))]
            NativeWindow::Xlib { display, window } => {
                let info = vk::XlibSurfaceCreateInfoKHR::default().dpy(display as *mut vk::Display).window(window as vk::Window);
                unsafe { ash::khr::xlib_surface::Instance::new(entry, instance).create_xlib_surface(&info, None) }
            }
            #[cfg(not(any(windows, target_os = "macos", target_os = "android")))]
            NativeWindow::Wayland { display, surface } => {
                let info = vk::WaylandSurfaceCreateInfoKHR::default().display(display as *mut vk::wl_display).surface(surface as *mut vk::wl_surface);
                unsafe { ash::khr::wayland_surface::Instance::new(entry, instance).create_wayland_surface(&info, None) }
            }
        };
        made.map_err(vk_err("create window surface"))
    }
}

/// Where the Vulkan loader is looked for on macOS, in order: what the player names, beside the
/// game, in the app's frameworks, in the Vulkan SDK, and where Homebrew puts it.
#[cfg(target_os = "macos")]
fn loader_places() -> Vec<std::path::PathBuf> {
    use std::path::PathBuf;
    let mut places = Vec::new();
    if let Some(named) = std::env::var_os("SB4_VULKAN_LIB").filter(|v| !v.is_empty()) {
        places.push(PathBuf::from(named));
    }
    if let Some(dir) = std::env::current_exe().ok().and_then(|exe| exe.parent().map(PathBuf::from)) {
        places.push(dir.join("libvulkan.1.dylib"));
        places.push(dir.join("libvulkan.dylib"));
    }
    if let Some(frameworks) = frameworks_dir() {
        places.push(frameworks.join("libvulkan.1.dylib"));
    }
    if let Some(sdk) = std::env::var_os("VULKAN_SDK").filter(|v| !v.is_empty()) {
        places.push(PathBuf::from(sdk).join("lib/libvulkan.1.dylib"));
    }
    places.push(PathBuf::from("/opt/homebrew/lib/libvulkan.1.dylib"));
    places.push(PathBuf::from("/usr/local/lib/libvulkan.1.dylib"));
    places
}

/// Where MoltenVK is looked for on macOS when there is no loader, in order: what the player
/// names, beside the game, in the app's frameworks, and where Homebrew puts it.
#[cfg(target_os = "macos")]
fn moltenvk_places() -> Vec<std::path::PathBuf> {
    use std::path::PathBuf;
    let mut places = Vec::new();
    if let Some(named) = std::env::var_os("SB4_MOLTENVK_LIB").filter(|v| !v.is_empty()) {
        places.push(PathBuf::from(named));
    }
    if let Some(dir) = std::env::current_exe().ok().and_then(|exe| exe.parent().map(PathBuf::from)) {
        places.push(dir.join("libMoltenVK.dylib"));
    }
    if let Some(frameworks) = frameworks_dir() {
        places.push(frameworks.join("libMoltenVK.dylib"));
    }
    places.push(PathBuf::from("/opt/homebrew/lib/libMoltenVK.dylib"));
    places.push(PathBuf::from("/usr/local/lib/libMoltenVK.dylib"));
    places
}

/// The app's `Frameworks` folder (`FaceShip.app/Contents/Frameworks`, beside the program's own
/// `MacOS` folder), where the bundle keeps its Vulkan loader, MoltenVK and SDL.
#[cfg(target_os = "macos")]
fn frameworks_dir() -> Option<std::path::PathBuf> {
    Some(std::env::current_exe().ok()?.parent()?.join("../Frameworks"))
}

/// The signature of a driver's `vk_icdGetInstanceProcAddr`.
#[cfg(target_os = "macos")]
type DriverProcAddr = unsafe extern "system" fn(vk::Instance, *const c_char) -> vk::PFN_vkVoidFunction;

/// MoltenVK's `vk_icdGetInstanceProcAddr`, which [`bundled_proc_addr`] passes the loader's calls to.
#[cfg(target_os = "macos")]
static BUNDLED_PROC_ADDR: OnceLock<DriverProcAddr> = OnceLock::new();

/// What a driver given to the loader directly answers when the loader asks which version of the
/// driver interface it speaks. MoltenVK 1.4.2 says 5 and the loader 1.4.363 refuses a driver
/// given directly below 7. Rendering was checked to work with 7 claimed; what versions 6 and 7
/// ask of a driver beyond that was not. Check again when MoltenVK or the loader changes.
#[cfg(target_os = "macos")]
unsafe extern "system" fn negotiated(version: *mut u32) -> vk::Result {
    const DIRECT_LOADING: u32 = 7;
    // SAFETY: the loader passes a pointer to its own version number.
    unsafe {
        *version = (*version).min(DIRECT_LOADING);
    }
    vk::Result::SUCCESS
}

/// The entry point the loader is given in place of MoltenVK's own: the same, but for the answer
/// to the version question ([`negotiated`]).
#[cfg(target_os = "macos")]
unsafe extern "system" fn bundled_proc_addr(instance: vk::Instance, name: *const c_char) -> vk::PFN_vkVoidFunction {
    // SAFETY: a name is a C string.
    if unsafe { CStr::from_ptr(name) } == c"vk_icdNegotiateLoaderICDInterfaceVersion" {
        let answer: unsafe extern "system" fn(*mut u32) -> vk::Result = negotiated;
        // SAFETY: a Vulkan function pointer is cast to the generic one, as the loader expects.
        return Some(unsafe { std::mem::transmute::<unsafe extern "system" fn(*mut u32) -> vk::Result, unsafe extern "system" fn()>(answer) });
    }
    BUNDLED_PROC_ADDR.get().and_then(|driver| unsafe { driver(instance, name) })
}

/// MoltenVK from the app's own `Frameworks` folder, given to the Vulkan loader found beside it
/// (VK_LUNARG_direct_driver_loading), so that the loader needs no driver list from the player's
/// system: no environment variable and no Homebrew. The loader is given this driver alone, and
/// so does not open the one Homebrew may have (two MoltenVKs in one program do not agree).
#[cfg(target_os = "macos")]
struct BundledDriver {
    get_instance_proc_addr: DriverProcAddr,
}

#[cfg(target_os = "macos")]
impl BundledDriver {
    /// Opens `libMoltenVK.dylib` in `frameworks` and finds its entry point. The library stays
    /// open for the rest of the run: the loader calls into it for as long as the instance lives.
    fn open(frameworks: &std::path::Path) -> std::result::Result<BundledDriver, String> {
        use std::os::unix::ffi::OsStrExt;
        let path = frameworks.join("libMoltenVK.dylib");
        let name = std::ffi::CString::new(path.as_os_str().as_bytes()).map_err(|e| e.to_string())?;
        // SAFETY: a library's own initializers run here, as for any dlopen; the name is a C string.
        let library = unsafe { libc::dlopen(name.as_ptr(), libc::RTLD_NOW | libc::RTLD_LOCAL) };
        if library.is_null() {
            let why = unsafe { CStr::from_ptr(libc::dlerror()) }.to_string_lossy().into_owned();
            return Err(format!("{}: {why}", path.display()));
        }
        let symbol = unsafe { libc::dlsym(library, c"vk_icdGetInstanceProcAddr".as_ptr()) };
        if symbol.is_null() {
            return Err(format!("{} has no vk_icdGetInstanceProcAddr", path.display()));
        }
        // SAFETY: the symbol is the driver's entry point, which has this signature.
        let get_instance_proc_addr = unsafe { std::mem::transmute::<*mut c_void, DriverProcAddr>(symbol) };
        BUNDLED_PROC_ADDR.get_or_init(|| get_instance_proc_addr);
        Ok(BundledDriver { get_instance_proc_addr })
    }

    /// One of the driver's own functions that need no instance, as the type `F` it has.
    ///
    /// # Safety
    /// `F` must be the function pointer type of the function `name`.
    unsafe fn global<F: Copy>(&self, name: &CStr) -> Option<F> {
        // SAFETY: a null instance asks for a function that needs none.
        let function = unsafe { (self.get_instance_proc_addr)(vk::Instance::null(), name.as_ptr()) }?;
        // SAFETY: the caller says `F` is the function's type; both are function pointers.
        Some(unsafe { std::mem::transmute_copy::<unsafe extern "system" fn(), F>(&function) })
    }

    /// The highest Vulkan version the driver has: asked of it, since the loader would open every
    /// driver on the system to tell.
    fn instance_version(&self) -> u32 {
        // SAFETY: the type is that of vkEnumerateInstanceVersion.
        let ask = unsafe { self.global::<vk::PFN_vkEnumerateInstanceVersion>(c"vkEnumerateInstanceVersion") };
        let mut version = 0u32;
        match ask {
            Some(ask) if unsafe { ask(&mut version) } == vk::Result::SUCCESS => version,
            _ => vk::API_VERSION_1_0,
        }
    }

    /// The instance extensions to choose from: the driver's own, and the two the loader has
    /// itself that are used with it. The loader is not asked, since it would open every driver
    /// on the system to list theirs.
    fn instance_extensions(&self) -> Vec<vk::ExtensionProperties> {
        let mut found = Vec::new();
        // SAFETY: the type is that of vkEnumerateInstanceExtensionProperties.
        let list = unsafe { self.global::<vk::PFN_vkEnumerateInstanceExtensionProperties>(c"vkEnumerateInstanceExtensionProperties") };
        if let Some(list) = list {
            let mut count = 0u32;
            // SAFETY: the usual two calls: the count, then that many records.
            unsafe {
                if list(std::ptr::null(), &mut count, std::ptr::null_mut()) == vk::Result::SUCCESS {
                    found = vec![vk::ExtensionProperties::default(); count as usize];
                    if list(std::ptr::null(), &mut count, found.as_mut_ptr()) < vk::Result::SUCCESS {
                        count = 0;
                    }
                    found.truncate(count as usize);
                }
            }
        }
        for name in [ash::khr::portability_enumeration::NAME, vk::LUNARG_DIRECT_DRIVER_LOADING_NAME] {
            let mut extension = vk::ExtensionProperties::default();
            for (to, from) in extension.extension_name.iter_mut().zip(name.to_bytes()) {
                *to = *from as c_char;
            }
            found.push(extension);
        }
        found
    }
}

/// The Vulkan loader, and on macOS the driver that goes with it when the loader is the app's own.
struct Loader {
    entry: ash::Entry,
    #[cfg(target_os = "macos")]
    driver: Option<BundledDriver>,
}

/// Loads the Vulkan loader. macOS does not look in Homebrew's folder by itself, so the places
/// a loader is usually found are tried first.
fn load_vulkan() -> Result<Loader> {
    #[cfg(target_os = "macos")]
    {
        let frameworks_loader = frameworks_dir().map(|dir| dir.join("libvulkan.1.dylib"));
        for place in loader_places() {
            if let Ok(entry) = unsafe { ash::Entry::load_from(&place) } {
                // A loader the app brought is given the MoltenVK it brought too.
                let frameworks = frameworks_loader.as_ref().filter(|own| **own == place).and_then(|own| own.parent());
                let driver = frameworks.filter(|dir| dir.join("libMoltenVK.dylib").is_file()).and_then(|dir| {
                    BundledDriver::open(dir).inspect_err(|e| eprintln!("[render] the app's MoltenVK could not be opened ({e}): the loader looks for a driver itself")).ok()
                });
                return Ok(Loader { entry, driver });
            }
        }
        let loader_error = match unsafe { ash::Entry::load() } {
            Ok(entry) => return Ok(Loader { entry, driver: None }),
            Err(e) => e,
        };
        // No Vulkan loader on the Mac (it has no Homebrew): MoltenVK, which exports the whole of
        // Vulkan itself, is used directly. It is the only driver there is on a Mac, so nothing is
        // lost by the loader's absence.
        for place in moltenvk_places() {
            if let Ok(entry) = unsafe { ash::Entry::load_from(&place) } {
                eprintln!("[render] no Vulkan loader: MoltenVK is used directly ({})", place.display());
                return Ok(Loader { entry, driver: None });
            }
        }
        Err(format!(
            "neither the Vulkan loader (libvulkan.1.dylib: {loader_error}) nor MoltenVK (libMoltenVK.dylib) was found: run FaceShip's setup again, which downloads MoltenVK, or `brew install molten-vk`"
        ))
    }
    #[cfg(not(target_os = "macos"))]
    {
        let loader = if cfg!(windows) { "vulkan-1.dll" } else if cfg!(target_os = "android") { "libvulkan.so" } else { "libvulkan.so.1" };
        unsafe { ash::Entry::load() }.map(|entry| Loader { entry }).map_err(|e| format!("the Vulkan loader ({loader}) is not available: {e}"))
    }
}

pub struct Gpu {
    _entry: ash::Entry,
    pub instance: ash::Instance,
    pub surface_fn: ash::khr::surface::Instance,
    pub surface: vk::SurfaceKHR,
    /// The surface functions through the kit's `vkGetInstanceProcAddr`, where the window's
    /// surface is made through it (Streamline's, which finds the window by it): made and
    /// destroyed there while the kit runs.
    kit_surface: Option<(ash::Entry, ash::khr::surface::Instance)>,
    /// What the surface is made for (see [`Gpu::remake_surface`]).
    window: NativeWindow,
    pub physical: vk::PhysicalDevice,
    pub device: ash::Device,
    pub queue: vk::Queue,
    pub queue_family: u32,
    pub swapchain_fn: ash::khr::swapchain::Device,
    /// `vkDeviceWaitIdle` through the kit's `vkGetDeviceProcAddr` (Streamline's, whose frame
    /// generation presents from a thread of its own and waits for it there), while the kit runs.
    kit_wait_idle: Option<vk::PFN_vkDeviceWaitIdle>,
    kit_running: std::sync::atomic::AtomicBool,
    /// FSR frame generation's swapchain while there is one: its kit and its context's id, to
    /// wait for its presents before the device is waited on.
    fsr_presenting: std::sync::Mutex<Option<(std::sync::Arc<crate::kits::ffx::Ffx>, usize)>>,
    /// The kit presents pictures of its own between the game's, paced itself (Streamline's
    /// frame generation): without vsync, they are handed to the screen at once.
    kit_presents: bool,
    pub push_fn: ash::khr::push_descriptor::Device,
    /// Waiting until a presented image is on screen, if the GPU offers it.
    pub present_wait: Option<ash::khr::present_wait::Device>,
    pub memory: vk::PhysicalDeviceMemoryProperties,
    pub limits: vk::PhysicalDeviceLimits,
    /// Bits of a timestamp the graphics queue writes (0: it cannot).
    pub timestamp_bits: u32,
    /// The device reports memory use and budget (VK_EXT_memory_budget).
    pub memory_budget: bool,
    /// The GPU samples BC7-compressed textures (the HD texture pack's format).
    pub bc7: bool,
    /// Pixel shaders can write to storage buffers (`fragmentStoresAndAtomics`): how HDR keeps
    /// the interface's coverage of each pixel.
    pub fragment_atomics: bool,
    /// Swapchains can say whether the driver may take the screen for itself
    /// (`VK_EXT_full_screen_exclusive`).
    pub exclusive_control: bool,
    /// Tells the screen what an HDR picture was made for (`VK_EXT_hdr_metadata`), if the GPU has it.
    pub hdr_metadata: Option<ash::ext::hdr_metadata::Device>,
    /// NVIDIA Reflex Low Latency (`VK_NV_low_latency2`), if the GPU and its driver have it.
    pub low_latency: Option<ash::nv::low_latency2::Device>,
    /// Attachments may be blended each their own way (`independentBlend`), which an
    /// upscaler's motion vectors need.
    pub independent_blend: bool,
    /// Blending can be a logic operation (`logicOp`). Without it, the draws that ask for one are
    /// drawn as plain copies.
    pub logic_op: bool,
    /// The depth test is on in the pipelines whose pixel shader writes depth, not dynamic state,
    /// and a draw there without one passes every fragment (`ALWAYS`) and writes none, which comes
    /// to the same: for RADV in Mesa 26.3.0 and 26.3.1, whose dynamic depth test crashes there.
    pub static_depth_test: bool,
    /// Samplers can bias the level of detail (`mipLodBias`), which every full Vulkan device can
    /// and a subset one (MoltenVK) says. Without it the bias is left out.
    pub sampler_lod_bias: bool,
    /// The instance and device have what the kit given to [`Gpu::new`] needs.
    pub kit_ready: bool,
    /// The queues FSR frame generation's swapchain presents with (asked for, and the card has
    /// enough): the game's own and two more.
    pub fg_queues: Option<crate::kits::ffx::Queues>,
    pub device_name: String,
    /// The graphics cards that could draw to the window, by name, the one in use among them.
    pub device_names: Vec<String>,
    /// NVIDIA's card, by its maker's number.
    pub nvidia: bool,
    /// What a pipeline cache saved by this device starts with: its vendor, device and cache identifiers.
    pub cache_id: [u8; 24],
    /// Hardware ray tracing (ray queries in compute shaders), for path tracing, if the GPU has it.
    pub ray_tracing: Option<RayTracing>,
}

/// What path tracing takes of the device: acceleration structures, built on the GPU, and ray
/// queries, with buffer device addresses and arrays of textures indexed freely by shaders.
pub struct RayTracing {
    pub accel: ash::khr::acceleration_structure::Device,
    /// What an acceleration structure build's scratch memory must be aligned to.
    pub scratch_align: u64,
}

/// Textures and samplers the path tracer can have bound at once (see pathtrace.wgsl).
pub const TRACED_TEXTURES: u32 = 4096;
pub const TRACED_SAMPLERS: u32 = 512;

/// How much a graphics card of `kind` named `name` is preferred: the one the settings name
/// (`wanted`) before any other, then a discrete card, then one built into the processor.
fn pick_score(kind: vk::PhysicalDeviceType, name: &str, wanted: &str) -> i32 {
    let by_kind = match kind {
        vk::PhysicalDeviceType::DISCRETE_GPU => 3,
        vk::PhysicalDeviceType::INTEGRATED_GPU => 2,
        _ => 1,
    };
    if !wanted.trim().is_empty() && name.trim().eq_ignore_ascii_case(wanted.trim()) { by_kind + 10 } else { by_kind }
}

/// What makes the Vulkan instance and device in VR: the headset's runtime, which adds the
/// extensions it needs to both and says which GPU the headset is on.
pub trait VulkanHost {
    fn create_instance(&self, entry: &ash::Entry, info: &vk::InstanceCreateInfo) -> Result<ash::Instance>;
    fn physical_device(&self, instance: &ash::Instance) -> Result<vk::PhysicalDevice>;
    fn create_device(&self, entry: &ash::Entry, instance: &ash::Instance, physical: vk::PhysicalDevice, info: &vk::DeviceCreateInfo) -> Result<ash::Device>;
}

impl VulkanHost for sb4_xr::Xr {
    fn create_instance(&self, entry: &ash::Entry, info: &vk::InstanceCreateInfo) -> Result<ash::Instance> {
        self.create_vulkan_instance(entry, info)
    }

    fn physical_device(&self, instance: &ash::Instance) -> Result<vk::PhysicalDevice> {
        self.vulkan_physical_device(instance)
    }

    fn create_device(&self, entry: &ash::Entry, instance: &ash::Instance, physical: vk::PhysicalDevice, info: &vk::DeviceCreateInfo) -> Result<ash::Device> {
        self.create_vulkan_device(entry, instance, physical, info)
    }
}

/// What an upscaler kit needs of the Vulkan instance and device beyond the game's own (XeSS's,
/// DLSS's), asked of it as they are made.
pub trait KitNeeds {
    /// Instance extensions, and the least Vulkan version.
    fn instance(&self) -> Result<(Vec<*const c_char>, u32)>;
    /// Device extensions; and `features`, a chain of feature structures from a
    /// `VkPhysicalDeviceFeatures2` holding the game's (Vulkan 1.2's and 1.3's among them), has
    /// what the kit needs set, and becomes the chain the device is made with.
    fn device(&self, instance: &ash::Instance, physical: vk::PhysicalDevice, features: &mut *mut c_void) -> Result<Vec<*const c_char>>;
    /// The kit's shaders use the card's optional compute features where it has them (16-bit
    /// numbers, derivatives in compute shaders), whatever the device enables: those it has are
    /// enabled.
    fn optional_compute(&self) -> bool {
        false
    }
    /// Queues of its own it asks for beside the game's, asked before the device is made (of
    /// `families`, the card's).
    fn queues(&self, _instance: &ash::Instance, _physical: vk::PhysicalDevice, _families: &[vk::QueueFamilyProperties]) -> KitQueues {
        KitQueues::default()
    }
    /// It does the frame's Reflex work itself (Streamline's, for DLSS frame generation): the
    /// game's own (`VK_NV_low_latency2`) is not used once the kit has the device (the device has
    /// it all the same, for a kit that ends up without). Asked after [`KitNeeds::queues`].
    fn takes_latency(&self) -> bool {
        false
    }
    /// Told of the device once it is made with what the kit needs: the game's one queue is of
    /// `family`, and the kit's own are at `places` (None where the card had too few). An error
    /// and the kit is not used.
    fn device_made(&self, _instance: vk::Instance, _physical: vk::PhysicalDevice, _device: vk::Device, _family: u32, _places: Option<&KitQueuePlaces>) -> Result<()> {
        Ok(())
    }
    /// A `vkGetDeviceProcAddr` the swapchain's functions are to be taken through (Streamline's,
    /// which sees each picture presented).
    fn device_proc_addr(&self) -> Option<vk::PFN_vkGetDeviceProcAddr> {
        None
    }
    /// A `vkGetInstanceProcAddr` the window's surface is to be made through, once the device is
    /// (Streamline's, with DLSS frame generation, which finds the window by it).
    #[cfg_attr(not(windows), allow(dead_code))]
    fn instance_proc_addr(&self) -> Option<vk::PFN_vkGetInstanceProcAddr> {
        None
    }
}

impl KitNeeds for crate::kits::xess::Xess {
    fn instance(&self) -> Result<(Vec<*const c_char>, u32)> {
        self.instance_needs()
    }

    fn device(&self, instance: &ash::Instance, physical: vk::PhysicalDevice, features: &mut *mut c_void) -> Result<Vec<*const c_char>> {
        self.device_needs(instance.handle(), physical, features)
    }
}

impl KitNeeds for crate::kits::ffx::Ffx {
    fn instance(&self) -> Result<(Vec<*const c_char>, u32)> {
        Ok((Vec::new(), vk::API_VERSION_1_3))
    }

    fn device(&self, _: &ash::Instance, _: vk::PhysicalDevice, _: &mut *mut c_void) -> Result<Vec<*const c_char>> {
        Ok(Vec::new())
    }

    fn optional_compute(&self) -> bool {
        true
    }
}

impl KitNeeds for crate::kits::dlss::Dlss {
    fn instance(&self) -> Result<(Vec<*const c_char>, u32)> {
        self.instance_needs()
    }

    fn device(&self, instance: &ash::Instance, physical: vk::PhysicalDevice, features: &mut *mut c_void) -> Result<Vec<*const c_char>> {
        self.device_needs(instance, physical, features)
    }

    fn queues(&self, instance: &ash::Instance, physical: vk::PhysicalDevice, families: &[vk::QueueFamilyProperties]) -> KitQueues {
        self.queues_wanted(instance, physical, families)
    }

    fn takes_latency(&self) -> bool {
        self.does_latency()
    }

    fn device_made(&self, instance: vk::Instance, physical: vk::PhysicalDevice, device: vk::Device, family: u32, places: Option<&KitQueuePlaces>) -> Result<()> {
        self.device_made(instance, physical, device, family, places)
    }

    fn device_proc_addr(&self) -> Option<vk::PFN_vkGetDeviceProcAddr> {
        Some(self.device_proc_addr())
    }

    fn instance_proc_addr(&self) -> Option<vk::PFN_vkGetInstanceProcAddr> {
        self.surface_proc_addr()
    }
}

/// Queues a kit asks for beside the game's, of the kinds Streamline makes its own of.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct KitQueues {
    pub graphics: u32,
    pub compute: u32,
    /// Of an optical-flow family (family, count), from its first queue, with no other queues in
    /// it: DLSS frame generation's, where the card has one.
    pub optical_flow: Option<(u32, u32)>,
}

/// Where a kit's queues are on the device made: each kind's family and its first queue there.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct KitQueuePlaces {
    pub graphics: (u32, u32),
    pub compute: (u32, u32),
    /// The optical-flow family, its queues from the first; None where there are none.
    pub optical_flow: Option<u32>,
}

/// The queues the device is made with, as (family, count): the game's (queue 0 of `game`),
/// `extra` beside it (as (family, index)), and `kit`'s: its graphics queues after the game's in
/// the game's family, its compute ones in a compute family of their own where the card has one
/// (else after those), its optical-flow ones alone in their family (none where the game uses
/// it). Also where the kit's are: None, and none of them made, where a family has too few.
pub(crate) fn plan_queues(families: &[vk::QueueFamilyProperties], game: u32, extra: &[(u32, u32)], kit: KitQueues) -> (Vec<(u32, u32)>, Option<KitQueuePlaces>) {
    let mut wanted: Vec<(u32, u32)> = vec![(game, 1)];
    let at_least = |wanted: &mut Vec<(u32, u32)>, f: u32, n: u32| match wanted.iter_mut().find(|(family, _)| *family == f) {
        Some((_, count)) => *count = (*count).max(n),
        None => wanted.push((f, n)),
    };
    for &(f, q) in extra {
        at_least(&mut wanted, f, q + 1);
    }
    let count = |wanted: &[(u32, u32)], f: u32| wanted.iter().find(|(family, _)| *family == f).map_or(0, |&(_, n)| n);
    let mut with_kit = wanted.clone();
    let graphics = (game, count(&with_kit, game));
    at_least(&mut with_kit, game, graphics.1 + kit.graphics);
    let flags = |f: usize| families[f].queue_flags;
    let compute_family = (0..families.len())
        .find(|&f| flags(f).contains(vk::QueueFlags::COMPUTE) && !flags(f).contains(vk::QueueFlags::GRAPHICS))
        .filter(|_| kit.compute > 0)
        .map_or(game, |f| f as u32);
    let compute = (compute_family, count(&with_kit, compute_family));
    at_least(&mut with_kit, compute_family, compute.1 + kit.compute);
    let optical_flow = kit.optical_flow.filter(|&(f, n)| n > 0 && count(&with_kit, f) == 0).map(|(f, n)| {
        at_least(&mut with_kit, f, n);
        f
    });
    let fits = with_kit.iter().all(|&(f, n)| families.get(f as usize).is_some_and(|p| n <= p.queue_count));
    match fits {
        true => (with_kit, Some(KitQueuePlaces { graphics, compute, optical_flow })),
        false => (wanted, None),
    }
}

/// The two queues beside the game's (family `game`, queue 0) that FSR frame generation's
/// swapchain asks for, as (family, queue index): one to present from (of a family that can
/// present and copy or draw, the game's own family first, as it can draw and compute both), and
/// one to take the window's images with (any other). None where the card has too few queues.
pub(crate) fn frame_generation_queues(families: &[vk::QueueFamilyProperties], game: u32, presents: impl Fn(u32) -> bool) -> Option<[(u32, u32); 2]> {
    let order = std::iter::once(game).chain((0..families.len() as u32).filter(|&f| f != game));
    let candidates: Vec<(u32, u32)> =
        order.flat_map(|f| (0..families[f as usize].queue_count).map(move |q| (f, q))).filter(|&(f, q)| (f, q) != (game, 0)).collect();
    let flags = |f: u32| families[f as usize].queue_flags;
    let can_present = |f: u32| presents(f) && flags(f).intersects(vk::QueueFlags::GRAPHICS | vk::QueueFlags::COMPUTE | vk::QueueFlags::TRANSFER);
    let present = *candidates.iter().find(|&&(f, _)| can_present(f))?;
    let acquire = *candidates.iter().find(|&&c| c != present)?;
    Some([present, acquire])
}

/// Those of `names` that `available` lacks, by name.
fn lacking(names: &[*const c_char], available: &[vk::ExtensionProperties]) -> Vec<String> {
    names
        .iter()
        .map(|&n| unsafe { CStr::from_ptr(n) })
        .filter(|n| !available.iter().any(|e| unsafe { CStr::from_ptr(e.extension_name.as_ptr()) } == *n))
        .map(|n| n.to_string_lossy().into_owned())
        .collect()
}

/// `VK_KHR_compute_shader_derivatives` (newer than this `ash`). Its features structure is the NV
/// extension's it was promoted from, structure type number (1000201000) and all: newer `ash`
/// names that number `PHYSICAL_DEVICE_COMPUTE_SHADER_DERIVATIVES_FEATURES_KHR`.
const COMPUTE_DERIVATIVES: &CStr = c"VK_KHR_compute_shader_derivatives";

/// `names` with those of `more` it lacks.
fn add_names(names: &mut Vec<*const c_char>, more: &[*const c_char]) {
    for &name in more {
        let new = unsafe { CStr::from_ptr(name) };
        if !names.iter().any(|&n| unsafe { CStr::from_ptr(n) } == new) {
            names.push(name);
        }
    }
}

impl Gpu {
    /// Creates a Vulkan 1.3 device able to draw to `window`, through `host` in VR. Vulkan is the
    /// only API: if it is missing or too old this fails with a message saying so.
    /// `wanted` names the graphics card to use, as it names itself; with none of that name (or
    /// an empty one) the fastest kind there is is taken. `kit` is an upscaler kit that needs
    /// more of the instance and device ([`Gpu::kit_ready`] says whether it got it). With
    /// `fg_queues`, the device has the queues FSR frame generation presents with, where the card
    /// has enough ([`Gpu::fg_queues`]).
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        window: NativeWindow,
        validation: bool,
        host: Option<&dyn VulkanHost>,
        wanted: &str,
        kit: Option<&dyn KitNeeds>,
        fg_queues: bool,
    ) -> Result<Gpu> {
        let Loader { entry, #[cfg(target_os = "macos")] driver } = load_vulkan()?;
        #[cfg(target_os = "macos")]
        let own_version = driver.as_ref().map(BundledDriver::instance_version);
        #[cfg(not(target_os = "macos"))]
        let own_version = None;
        let version = own_version.unwrap_or_else(|| unsafe { entry.try_enumerate_instance_version() }.ok().flatten().unwrap_or(vk::API_VERSION_1_0));
        if version < vk::API_VERSION_1_3 {
            return Err(format!(
                "Vulkan 1.3 is required; this system's Vulkan loader reports {}.{}",
                vk::api_version_major(version),
                vk::api_version_minor(version)
            ));
        }

        let app = vk::ApplicationInfo::default()
            .application_name(c"sb4-recomp")
            .engine_name(c"sb4-render")
            .api_version(vk::API_VERSION_1_3);
        // Surface capabilities 2 is what full-screen exclusive control needs of the instance.
        #[cfg(target_os = "macos")]
        let own_exts = driver.as_ref().map(BundledDriver::instance_extensions);
        #[cfg(not(target_os = "macos"))]
        let own_exts = None;
        let instance_exts = own_exts.unwrap_or_else(|| unsafe { entry.enumerate_instance_extension_properties(None) }.unwrap_or_default());
        let offered = |name: &CStr| instance_exts.iter().any(|e| unsafe { CStr::from_ptr(e.extension_name.as_ptr()) } == name);
        let caps2 = offered(ash::khr::get_surface_capabilities2::NAME);
        let mut extensions = vec![ash::khr::surface::NAME.as_ptr(), window.extension().as_ptr()];
        // A driver that is not a full Vulkan one (MoltenVK) is listed only by asking for it. Only
        // macOS asks: elsewhere such a driver is not one to play on.
        let instance_flags = if cfg!(target_os = "macos") && offered(ash::khr::portability_enumeration::NAME) {
            extensions.push(ash::khr::portability_enumeration::NAME.as_ptr());
            vk::InstanceCreateFlags::ENUMERATE_PORTABILITY_KHR
        } else {
            vk::InstanceCreateFlags::empty()
        };
        if caps2 {
            extensions.push(ash::khr::get_surface_capabilities2::NAME.as_ptr());
        }
        // With it the surface lists its HDR formats too (HDR10, scRGB).
        if instance_exts.iter().any(|e| unsafe { CStr::from_ptr(e.extension_name.as_ptr()) } == ash::ext::swapchain_colorspace::NAME) {
            extensions.push(ash::ext::swapchain_colorspace::NAME.as_ptr());
        }
        // What the kit needs of the instance; without it, the kit is not used.
        let mut kit = kit.filter(|_| host.is_none());
        if let Some(needs) = kit {
            match needs.instance() {
                Ok((names, api)) if api <= vk::API_VERSION_1_3 => match lacking(&names, &instance_exts)[..] {
                    [] => add_names(&mut extensions, &names),
                    ref lacks => {
                        eprintln!("[render] the upscaler needs Vulkan's {}, which this system lacks: drawn without it", lacks.join(", "));
                        kit = None;
                    }
                },
                Ok((_, api)) => {
                    eprintln!("[render] the upscaler needs Vulkan {}.{}: drawn without it", vk::api_version_major(api), vk::api_version_minor(api));
                    kit = None;
                }
                Err(e) => {
                    eprintln!("[render] {e}: drawn without it");
                    kit = None;
                }
            }
        }
        let validation_layer = c"VK_LAYER_KHRONOS_validation";
        // On macOS the layer comes with the Vulkan SDK, which Homebrew's loader does without: a
        // run asked to validate goes on without it.
        let mut validation = validation;
        if cfg!(target_os = "macos")
            && validation
            && !unsafe { entry.enumerate_instance_layer_properties() }
            .unwrap_or_default()
            .iter()
            .any(|l| unsafe { CStr::from_ptr(l.layer_name.as_ptr()) } == validation_layer)
        {
            eprintln!("[render] the Khronos validation layer is not installed: going on without it");
            validation = false;
        }
        let layers: Vec<_> = if validation { vec![validation_layer.as_ptr()] } else { vec![] };
        // MoltenVK compiles its shaders for Metal with fast math, which the shaders' exact
        // rounding (NoContraction) cannot have: it is turned off, unless the player has set it.
        let fast_math_off: vk::Bool32 = vk::FALSE;
        let fast_math = [vk::LayerSettingEXT {
            value_count: 1,
            p_values: (&raw const fast_math_off).cast(),
            ..vk::LayerSettingEXT::default()
                .layer_name(c"MoltenVK")
                .setting_name(c"MVK_CONFIG_FAST_MATH_ENABLED")
                .ty(vk::LayerSettingTypeEXT::BOOL32)
        }];
        let mut layer_settings = vk::LayerSettingsCreateInfoEXT::default().settings(&fast_math);
        let set_fast_math = cfg!(target_os = "macos") && offered(ash::ext::layer_settings::NAME) && std::env::var_os("MVK_CONFIG_FAST_MATH_ENABLED").is_none();
        if set_fast_math {
            extensions.push(ash::ext::layer_settings::NAME.as_ptr());
        }
        // The app's own MoltenVK, as the only driver: the loader has no other to offer where the
        // Mac has no Homebrew, and with one it is still the app's that plays.
        #[cfg(target_os = "macos")]
        let drivers = driver.as_ref().map(|_| [vk::DirectDriverLoadingInfoLUNARG::default().pfn_get_instance_proc_addr(Some(bundled_proc_addr))]);
        #[cfg(target_os = "macos")]
        let mut driver_list = drivers.as_ref().map(|d| vk::DirectDriverLoadingListLUNARG::default().mode(vk::DirectDriverLoadingModeLUNARG::EXCLUSIVE).drivers(d));
        #[cfg(target_os = "macos")]
        if driver_list.is_some() {
            extensions.push(vk::LUNARG_DIRECT_DRIVER_LOADING_NAME.as_ptr());
        }
        let mut info = vk::InstanceCreateInfo::default()
            .application_info(&app)
            .enabled_extension_names(&extensions)
            .enabled_layer_names(&layers)
            .flags(instance_flags);
        if set_fast_math {
            info = info.push_next(&mut layer_settings);
        }
        #[cfg(target_os = "macos")]
        if let Some(list) = driver_list.as_mut() {
            info = info.push_next(list);
        }
        let instance = match host {
            Some(host) => host.create_instance(&entry, &info)?,
            None => unsafe { entry.create_instance(&info, None) }.map_err(vk_err("create Vulkan instance"))?,
        };

        sb4_perf::milestone("Vulkan instance made");
        let surface_fn = ash::khr::surface::Instance::new(&entry, &instance);
        // (Moved by the kit's own surface where there is one: see below.)
        let mut surface = window.make_surface(&entry, &instance)?;

        // Pick a Vulkan 1.3 device that can present to the window, preferring a discrete GPU;
        // in VR, the one the headset is on.
        let devices = match host {
            Some(host) => vec![host.physical_device(&instance)?],
            None => unsafe { instance.enumerate_physical_devices() }.map_err(vk_err("list GPUs"))?,
        };
        sb4_perf::milestone("window surface made, graphics cards listed");
        let mut best: Option<(vk::PhysicalDevice, u32, i32)> = None;
        let mut device_names = Vec::new();
        for &pd in &devices {
            let props = unsafe { instance.get_physical_device_properties(pd) };
            if props.api_version < vk::API_VERSION_1_3 {
                continue;
            }
            let name = unsafe { CStr::from_ptr(props.device_name.as_ptr()) }.to_string_lossy().into_owned();
            let families = unsafe { instance.get_physical_device_queue_family_properties(pd) };
            for (i, f) in families.iter().enumerate() {
                let present = unsafe { surface_fn.get_physical_device_surface_support(pd, i as u32, surface) }.unwrap_or(false);
                if f.queue_flags.contains(vk::QueueFlags::GRAPHICS) && present {
                    let score = pick_score(props.device_type, &name, wanted);
                    if best.is_none_or(|b| score > b.2) {
                        best = Some((pd, i as u32, score));
                    }
                    if !device_names.contains(&name) {
                        device_names.push(name.clone());
                    }
                    break;
                }
            }
        }
        let (physical, queue_family, _) = best.ok_or(if host.is_some() {
            "the GPU the headset is on has no Vulkan 1.3 or cannot draw to this window"
        } else {
            "no GPU with Vulkan 1.3 can draw to this window"
        })?;
        let timestamp_bits = unsafe { instance.get_physical_device_queue_family_properties(physical) }
            .get(queue_family as usize)
            .map_or(0, |f| f.timestamp_valid_bits);
        let props = unsafe { instance.get_physical_device_properties(physical) };
        let device_name = unsafe { CStr::from_ptr(props.device_name.as_ptr()) }.to_string_lossy().into_owned();
        let mut cache_id = [0u8; 24];
        cache_id[..4].copy_from_slice(&props.vendor_id.to_le_bytes());
        let nvidia = props.vendor_id == 0x10DE;
        cache_id[4..8].copy_from_slice(&props.device_id.to_le_bytes());
        cache_id[8..].copy_from_slice(&props.pipeline_cache_uuid);

        let supported = unsafe { instance.get_physical_device_features(physical) };
        let missing: Vec<&str> = [
            ("dual-source blending", supported.dual_src_blend),
            ("anisotropic filtering", supported.sampler_anisotropy),
        ]
        .iter()
        .filter(|(_, s)| *s == vk::FALSE)
        .map(|(n, _)| *n)
        .collect();
        if !missing.is_empty() {
            return Err(format!("{device_name} lacks required Vulkan features: {}", missing.join(", ")));
        }
        let exts = unsafe { instance.enumerate_device_extension_properties(physical) }.map_err(vk_err("list device extensions"))?;
        let has = |name: &CStr| exts.iter().any(|e| unsafe { CStr::from_ptr(e.extension_name.as_ptr()) } == name);
        for name in [ash::khr::swapchain::NAME, ash::khr::push_descriptor::NAME] {
            if !has(name) {
                return Err(format!("{device_name} lacks the Vulkan extension {}", name.to_string_lossy()));
            }
        }

        // Present ids and waiting for them, to tie the frame rate to the screen with vsync on
        // where FIFO presentation alone does not (some drivers' windowed presentation).
        let mut id_features = vk::PhysicalDevicePresentIdFeaturesKHR::default();
        let mut wait_features = vk::PhysicalDevicePresentWaitFeaturesKHR::default();
        if has(ash::khr::present_id::NAME) && has(ash::khr::present_wait::NAME) {
            let mut query = vk::PhysicalDeviceFeatures2::default().push_next(&mut id_features).push_next(&mut wait_features);
            unsafe { instance.get_physical_device_features2(physical, &mut query) };
        }
        let present_wait = id_features.present_id == vk::TRUE && wait_features.present_wait == vk::TRUE;
        let memory_budget = has(ash::ext::memory_budget::NAME);
        let exclusive_control = caps2 && has(ash::ext::full_screen_exclusive::NAME);
        let hdr_metadata = has(ash::ext::hdr_metadata::NAME);
        // Reflex signals the frame's start through a timeline semaphore (core in Vulkan 1.2).
        let mut timeline = vk::PhysicalDeviceVulkan12Features::default();
        unsafe { instance.get_physical_device_features2(physical, &mut vk::PhysicalDeviceFeatures2::default().push_next(&mut timeline)) };
        let low_latency = has(ash::nv::low_latency2::NAME) && present_wait && timeline.timeline_semaphore == vk::TRUE;
        // A kit's own queues (Streamline's, for DLSS frame generation); a kit that does the
        // frame's Reflex work itself (also Streamline, then) has it in place of the game's.
        let families = unsafe { instance.get_physical_device_queue_family_properties(physical) };
        let kit_queues = match (kit, host) {
            (Some(needs), None) => needs.queues(&instance, physical, &families),
            _ => KitQueues::default(),
        };

        // Ray tracing, unless `SB4_RAY_TRACING=off`: the extensions, the features, and room for
        // the path tracer's arrays of textures and samplers.
        let mut rt_accel = vk::PhysicalDeviceAccelerationStructureFeaturesKHR::default();
        let mut rt_query = vk::PhysicalDeviceRayQueryFeaturesKHR::default();
        let mut rt12 = vk::PhysicalDeviceVulkan12Features::default();
        let rt_extensions = [ash::khr::acceleration_structure::NAME, ash::khr::ray_query::NAME, ash::khr::deferred_host_operations::NAME];
        let rt_wanted = !std::env::var("SB4_RAY_TRACING").is_ok_and(|v| v.eq_ignore_ascii_case("off"));
        if rt_wanted && rt_extensions.iter().all(|&n| has(n)) {
            let mut query = vk::PhysicalDeviceFeatures2::default().push_next(&mut rt_accel).push_next(&mut rt_query).push_next(&mut rt12);
            unsafe { instance.get_physical_device_features2(physical, &mut query) };
        }
        let ray_tracing = rt_accel.acceleration_structure == vk::TRUE
            && rt_query.ray_query == vk::TRUE
            && rt12.buffer_device_address == vk::TRUE
            && rt12.shader_sampled_image_array_non_uniform_indexing == vk::TRUE
            && rt12.shader_storage_buffer_array_non_uniform_indexing == vk::TRUE
            && rt12.descriptor_binding_partially_bound == vk::TRUE
            && supported.shader_sampled_image_array_dynamic_indexing == vk::TRUE
            && supported.shader_storage_buffer_array_dynamic_indexing == vk::TRUE
            && props.limits.max_per_stage_descriptor_sampled_images >= TRACED_TEXTURES + 16
            && props.limits.max_per_stage_descriptor_samplers >= TRACED_SAMPLERS + 16
            && props.limits.max_per_stage_descriptor_storage_buffers >= 40
            && props.limits.max_per_stage_descriptor_storage_images >= 9
            // A geometry buffer is read whole (the largest, some 140 MB: see the renderer's heap).
            && props.limits.max_storage_buffer_range >= 1 << 28;

        let bc7 = supported.texture_compression_bc == vk::TRUE;
        // Pixel shaders that write to memory: how HDR keeps the interface's coverage.
        let fragment_atomics = supported.fragment_stores_and_atomics == vk::TRUE;
        // Attachments blended each their own way: an upscaler's motion vectors beside the colour.
        let independent_blend = supported.independent_blend == vk::TRUE;
        // Blending that is a logic operation: not on every GPU (not Apple's).
        let logic_op = supported.logic_op == vk::TRUE;
        let (driver, static_depth_test) = static_depth_test(&instance, physical, props.driver_version);
        // The card and its driver, at every start: a crash report has the log's last lines, and
        // a crash in a driver (as RADV's of Mesa 26.3.0 and 26.3.1) is known by this one.
        eprintln!("{}", driver_line(&device_name, &driver.0, &driver.1));
        let features = vk::PhysicalDeviceFeatures::default()
            .texture_compression_bc(bc7)
            .independent_blend(independent_blend)
            .logic_op(logic_op)
            .dual_src_blend(true)
            .sampler_anisotropy(true)
            .fragment_stores_and_atomics(fragment_atomics)
            .shader_sampled_image_array_dynamic_indexing(ray_tracing)
            .shader_storage_buffer_array_dynamic_indexing(ray_tracing);
        let mut features13 = vk::PhysicalDeviceVulkan13Features::default().dynamic_rendering(true).synchronization2(true);
        // The game's queue, FSR frame generation's two where asked for and the card has them, and
        // the kit's.
        let fg_picked = if fg_queues && host.is_none() {
            let presents = |f: u32| unsafe { surface_fn.get_physical_device_surface_support(physical, f, surface) }.unwrap_or(false);
            let picked = frame_generation_queues(&families, queue_family, presents);
            if picked.is_none() {
                eprintln!("[render] {device_name} has too few queues for FSR frame generation (it presents from two of its own): shown without it");
            }
            picked
        } else {
            None
        };
        let (wanted_queues, kit_places) = plan_queues(&families, queue_family, fg_picked.as_ref().map_or(&[][..], |p| &p[..]), kit_queues);
        if kit_places.is_none() {
            eprintln!("[render] {device_name} has too few queues for the {:?} the upscaler's kit asks for", kit_queues);
        }
        let priorities = vec![1.0f32; wanted_queues.iter().map(|&(_, n)| n as usize).max().unwrap_or(1)];
        let queues: Vec<vk::DeviceQueueCreateInfo> = wanted_queues
            .iter()
            .map(|&(f, n)| vk::DeviceQueueCreateInfo::default().queue_family_index(f).queue_priorities(&priorities[..n as usize]))
            .collect();
        let mut device_exts = vec![ash::khr::swapchain::NAME.as_ptr(), ash::khr::push_descriptor::NAME.as_ptr()];
        // A device that is not a full Vulkan one (MoltenVK) must be told it is used as a subset,
        // and given the parts of the subset it has (a sampler's LOD bias among them).
        let portability = has(ash::khr::portability_subset::NAME);
        let mut subset = vk::PhysicalDevicePortabilitySubsetFeaturesKHR::default();
        if portability {
            device_exts.push(ash::khr::portability_subset::NAME.as_ptr());
            unsafe { instance.get_physical_device_features2(physical, &mut vk::PhysicalDeviceFeatures2::default().push_next(&mut subset)) };
        }
        let sampler_lod_bias = !portability || subset.sampler_mip_lod_bias == vk::TRUE;
        if memory_budget {
            device_exts.push(ash::ext::memory_budget::NAME.as_ptr());
        }
        let mut id_on = vk::PhysicalDevicePresentIdFeaturesKHR::default().present_id(true);
        let mut wait_on = vk::PhysicalDevicePresentWaitFeaturesKHR::default().present_wait(true);
        let mut info = vk::DeviceCreateInfo::default()
            .queue_create_infos(&queues)
            .enabled_features(&features)
            .push_next(&mut features13);
        if present_wait {
            device_exts.extend([ash::khr::present_id::NAME.as_ptr(), ash::khr::present_wait::NAME.as_ptr()]);
            info = info.push_next(&mut id_on).push_next(&mut wait_on);
        }
        if portability {
            info = info.push_next(&mut subset);
        }
        if exclusive_control {
            device_exts.push(ash::ext::full_screen_exclusive::NAME.as_ptr());
        }
        if hdr_metadata {
            device_exts.push(ash::ext::hdr_metadata::NAME.as_ptr());
        }
        let ray_tracing_12 = |f: vk::PhysicalDeviceVulkan12Features<'static>| {
            f.buffer_device_address(ray_tracing)
                .shader_sampled_image_array_non_uniform_indexing(ray_tracing)
                .shader_storage_buffer_array_non_uniform_indexing(ray_tracing)
                .descriptor_binding_partially_bound(ray_tracing)
        };
        let mut features12 = ray_tracing_12(vk::PhysicalDeviceVulkan12Features::default().timeline_semaphore(low_latency));
        if low_latency {
            device_exts.push(ash::nv::low_latency2::NAME.as_ptr());
        }
        if low_latency || ray_tracing {
            info = info.push_next(&mut features12);
        }
        let mut accel_on = vk::PhysicalDeviceAccelerationStructureFeaturesKHR::default().acceleration_structure(true);
        let mut query_on = vk::PhysicalDeviceRayQueryFeaturesKHR::default().ray_query(true);
        if ray_tracing {
            device_exts.extend(rt_extensions.map(CStr::as_ptr));
            info = info.push_next(&mut accel_on).push_next(&mut query_on);
        }
        let mut info = info.enabled_extension_names(&device_exts);
        // With a kit that needs more of the device, the same features as a chain it can add to
        // (`pEnabledFeatures` cannot be added to), and its extensions besides.
        let mut kit_exts = device_exts.clone();
        let mut kit_features = vk::PhysicalDeviceFeatures2::default().features(features);
        let mut kit_features13 = vk::PhysicalDeviceVulkan13Features::default().dynamic_rendering(true).synchronization2(true);
        let mut kit_features12 = ray_tracing_12(vk::PhysicalDeviceVulkan12Features::default().timeline_semaphore(low_latency));
        let mut kit_accel = vk::PhysicalDeviceAccelerationStructureFeaturesKHR::default().acceleration_structure(true);
        let mut kit_query = vk::PhysicalDeviceRayQueryFeaturesKHR::default().ray_query(true);
        let mut kit_id = vk::PhysicalDevicePresentIdFeaturesKHR::default().present_id(true);
        let mut kit_wait = vk::PhysicalDevicePresentWaitFeaturesKHR::default().present_wait(true);
        let mut kit_features11 = vk::PhysicalDeviceVulkan11Features::default();
        let mut kit_derivatives = vk::PhysicalDeviceComputeShaderDerivativesFeaturesNV::default();
        let mut kit_ready = false;
        if let Some(needs) = kit {
            // Linked from the end, each before a pointer to it is taken.
            if present_wait {
                kit_id.p_next = &mut kit_wait as *mut _ as *mut c_void;
                kit_features12.p_next = &mut kit_id as *mut _ as *mut c_void;
            }
            // (FSR frame generation's shaders are FidelityFX's too, with XeSS's upscaler as well.)
            if needs.optional_compute() || fg_picked.is_some() {
                // What the card has of what such shaders use.
                let derivatives = has(COMPUTE_DERIVATIVES);
                let mut has11 = vk::PhysicalDeviceVulkan11Features::default();
                let mut has12 = vk::PhysicalDeviceVulkan12Features::default();
                let mut has13 = vk::PhysicalDeviceVulkan13Features::default();
                let mut has_derivatives = vk::PhysicalDeviceComputeShaderDerivativesFeaturesNV::default();
                let mut query = vk::PhysicalDeviceFeatures2::default().push_next(&mut has11).push_next(&mut has12).push_next(&mut has13);
                if derivatives {
                    query = query.push_next(&mut has_derivatives);
                }
                unsafe { instance.get_physical_device_features2(physical, &mut query) };
                kit_features.features.shader_int16 = supported.shader_int16;
                kit_features11.storage_buffer16_bit_access = has11.storage_buffer16_bit_access;
                kit_features11.uniform_and_storage_buffer16_bit_access = has11.uniform_and_storage_buffer16_bit_access;
                kit_features12.shader_float16 = has12.shader_float16;
                kit_features12.shader_int8 = has12.shader_int8;
                kit_features12.storage_buffer8_bit_access = has12.storage_buffer8_bit_access;
                // Shaders made for a subgroup size of their own (wave64 on AMD's cards).
                kit_features13.subgroup_size_control = has13.subgroup_size_control;
                kit_features13.compute_full_subgroups = has13.compute_full_subgroups;
                if derivatives {
                    kit_derivatives.compute_derivative_group_linear = has_derivatives.compute_derivative_group_linear;
                    kit_derivatives.compute_derivative_group_quads = has_derivatives.compute_derivative_group_quads;
                    kit_derivatives.p_next = kit_features12.p_next;
                    kit_features11.p_next = &mut kit_derivatives as *mut _ as *mut c_void;
                    kit_exts.push(COMPUTE_DERIVATIVES.as_ptr());
                } else {
                    kit_features11.p_next = kit_features12.p_next;
                }
                kit_features12.p_next = &mut kit_features11 as *mut _ as *mut c_void;
            }
            kit_features13.p_next = &mut kit_features12 as *mut _ as *mut c_void;
            kit_features.p_next = &mut kit_features13 as *mut _ as *mut c_void;
            if ray_tracing {
                kit_query.p_next = kit_features.p_next;
                kit_accel.p_next = &mut kit_query as *mut _ as *mut c_void;
                kit_features.p_next = &mut kit_accel as *mut _ as *mut c_void;
            }
            let mut chain = &mut kit_features as *mut _ as *mut c_void;
            match needs.device(&instance, physical, &mut chain) {
                Ok(names) if !lacking(&names, &exts).is_empty() => {
                    eprintln!("[render] the upscaler needs {}'s {}: drawn without it", device_name, lacking(&names, &exts).join(", "));
                }
                Ok(names) => {
                    add_names(&mut kit_exts, &names);
                    info = vk::DeviceCreateInfo { p_next: chain, p_enabled_features: std::ptr::null(), ..info }
                        .enabled_extension_names(&kit_exts);
                    kit_ready = true;
                }
                Err(e) => eprintln!("[render] {e}: drawn without it"),
            }
        }
        let device = match host {
            Some(host) => host.create_device(&entry, &instance, physical, &info)?,
            None => unsafe { instance.create_device(physical, &info, None) }.map_err(vk_err("create Vulkan device"))?,
        };
        let queue = unsafe { device.get_device_queue(queue_family, 0) };
        let fg_queues = fg_picked.map(|[present, acquire]| {
            let get = |(f, q): (u32, u32)| (f, unsafe { device.get_device_queue(f, q) });
            crate::kits::ffx::Queues { game: (queue_family, queue), present: get(present), acquire: get(acquire), compute: None }
        });
        let mut swapchain_through = None;
        if let Some(needs) = kit.filter(|_| kit_ready) {
            match needs.device_made(instance.handle(), physical, device.handle(), queue_family, kit_places.as_ref()) {
                Ok(()) => swapchain_through = needs.device_proc_addr(),
                Err(e) => {
                    eprintln!("[render] {e}: drawn without it");
                    kit_ready = false;
                }
            }
        }
        let kit_presents = kit_ready && kit.is_some_and(|needs| needs.takes_latency());
        let kit_wait_idle = swapchain_through.and_then(|gdpa| unsafe { gdpa(device.handle(), c"vkDeviceWaitIdle".as_ptr()) }).map(|f| unsafe {
            std::mem::transmute::<unsafe extern "system" fn(), vk::PFN_vkDeviceWaitIdle>(f)
        });
        // The swapchain's functions, through the kit's `vkGetDeviceProcAddr` where it has one.
        // The window's surface is made again through the kit's `vkGetInstanceProcAddr`, where it
        // has one, now that it has the instance: Streamline's frame generation finds the window
        // by the surface it saw made. (Not before: its surface function is the instance's,
        // which it has only once told of the device.)
        let mut kit_surface = None;
        if let Some(gipa) = kit.filter(|_| kit_ready).and_then(|needs| needs.instance_proc_addr()) {
            let through = unsafe { ash::Entry::from_static_fn(ash::StaticFn { get_instance_proc_addr: gipa }) };
            let fns = (through.clone(), ash::khr::surface::Instance::new(&through, &instance));
            match window.make_surface(&through, &instance) {
                Ok(made) => match unsafe { surface_fn.get_physical_device_surface_support(physical, queue_family, made) } {
                    Ok(true) => {
                        unsafe { surface_fn.destroy_surface(surface, None) };
                        surface = made;
                        kit_surface = Some(fns);
                    }
                    _ => {
                        eprintln!("[render] the window's surface made through the upscaler's kit cannot be drawn to");
                        unsafe { fns.1.destroy_surface(made, None) };
                    }
                },
                Err(e) => eprintln!("[render] the window's surface could not be made through the upscaler's kit: {e}"),
            }
        }
        let swapchain_fn = match swapchain_through {
            Some(gdpa) => {
                let gipa = entry.static_fn().get_instance_proc_addr;
                let through = unsafe {
                    ash::Instance::load_with(
                        |name| match name == c"vkGetDeviceProcAddr" {
                            true => gdpa as *const c_void,
                            false => gipa(instance.handle(), name.as_ptr()).map_or(std::ptr::null(), |f| f as *const c_void),
                        },
                        instance.handle(),
                    )
                };
                ash::khr::swapchain::Device::new(&through, &device)
            }
            None => ash::khr::swapchain::Device::new(&instance, &device),
        };
        let push_fn = ash::khr::push_descriptor::Device::new(&instance, &device);
        let present_wait = present_wait.then(|| ash::khr::present_wait::Device::new(&instance, &device));
        let hdr_metadata = hdr_metadata.then(|| ash::ext::hdr_metadata::Device::new(&instance, &device));
        // The game's own Reflex, unless the kit does the frame's Reflex work (Streamline, with its
        // frame generation ready): the device has it either way, for a kit that ends up not.
        let low_latency = (low_latency && !kit_presents).then(|| ash::nv::low_latency2::Device::new(&instance, &device));
        let memory = unsafe { instance.get_physical_device_memory_properties(physical) };
        let ray_tracing = ray_tracing.then(|| {
            let mut accel_props = vk::PhysicalDeviceAccelerationStructurePropertiesKHR::default();
            unsafe { instance.get_physical_device_properties2(physical, &mut vk::PhysicalDeviceProperties2::default().push_next(&mut accel_props)) };
            RayTracing {
                accel: ash::khr::acceleration_structure::Device::new(&instance, &device),
                scratch_align: u64::from(accel_props.min_acceleration_structure_scratch_offset_alignment.max(1)),
            }
        });

        Ok(Gpu {
            _entry: entry,
            instance,
            surface_fn,
            surface,
            kit_surface,
            window,
            physical,
            device,
            queue,
            queue_family,
            swapchain_fn,
            kit_wait_idle,
            kit_running: std::sync::atomic::AtomicBool::new(true),
            fsr_presenting: std::sync::Mutex::new(None),
            kit_presents,
            push_fn,
            present_wait,
            memory,
            limits: props.limits,
            timestamp_bits,
            memory_budget,
            bc7,
            fragment_atomics,
            exclusive_control,
            hdr_metadata,
            low_latency,
            independent_blend,
            logic_op,
            static_depth_test,
            sampler_lod_bias,
            kit_ready,
            fg_queues,
            device_name,
            device_names,
            nvidia,
            cache_id,
            ray_tracing,
        })
    }

    /// Makes the window's surface again after it was lost (the monitor went away, a driver came
    /// anew). Call with the GPU idle and the swapchain on it destroyed.
    pub fn remake_surface(&mut self) -> Result<()> {
        self.destroy_surface(self.surface);
        self.surface = vk::SurfaceKHR::null();
        let entry = self.kit_surface.as_ref().filter(|_| self.kit_runs()).map_or(&self._entry, |(entry, _)| entry);
        self.surface = self.window.make_surface(entry, &self.instance)?;
        match unsafe { self.surface_fn.get_physical_device_surface_support(self.physical, self.queue_family, self.surface) } {
            Ok(true) => Ok(()),
            Ok(false) => Err("the GPU can no longer draw to this window".into()),
            Err(e) => Err(vk_err("read surface support")(e).into()),
        }
    }

    /// The device-local memory this process uses and its budget, as the driver counts them.
    pub fn vram_usage(&self) -> Option<(u64, u64)> {
        if !self.memory_budget {
            return None;
        }
        let mut budget = vk::PhysicalDeviceMemoryBudgetPropertiesEXT::default();
        let mut props = vk::PhysicalDeviceMemoryProperties2::default().push_next(&mut budget);
        unsafe { self.instance.get_physical_device_memory_properties2(self.physical, &mut props) };
        let memory = props.memory_properties;
        let heaps = memory.memory_heap_count as usize;
        let local = |i: &usize| memory.memory_heaps[*i].flags.contains(vk::MemoryHeapFlags::DEVICE_LOCAL);
        let used = (0..heaps).filter(local).map(|i| budget.heap_usage[i]).sum();
        let total = (0..heaps).filter(local).map(|i| budget.heap_budget[i]).sum();
        Some((used, total))
    }

    pub fn memory_type(&self, bits: u32, flags: vk::MemoryPropertyFlags) -> Option<u32> {
        memory_type_in(&self.memory, bits, flags)
    }

    /// What makes host buffers on another thread.
    pub fn host_buffer_maker(&self) -> HostBufferMaker {
        HostBufferMaker { device: self.device.clone(), memory: self.memory }
    }

    /// Whether images of `format` can be all of `features` (drawn on, blended, sampled...).
    pub fn format_has(&self, format: vk::Format, features: vk::FormatFeatureFlags) -> bool {
        let props = unsafe { self.instance.get_physical_device_format_properties(self.physical, format) };
        props.optimal_tiling_features.contains(features)
    }

    /// What the window's `CAMetalLayer` is set to now (after MoltenVK made a swapchain for it).
    #[cfg(target_os = "macos")]
    pub fn layer_state(&self) -> layer::State {
        let NativeWindow::Metal { layer } = self.window;
        layer::state(layer)
    }

    /// Tells the screen what the HDR picture on `swapchain` is made for: BT.2020 primaries and
    /// brightness up to `peak` nits, `paper` on average. Screens that map tones themselves go
    /// by it; where the GPU cannot say, nothing is done.
    pub fn set_hdr_metadata(&self, swapchain: &Swapchain, tone: &crate::hdr::Tone) {
        let Some(metadata) = &self.hdr_metadata else { return };
        // Not on a Mac: the picture's nits there are in units of the Mac's white, not light the
        // screen shows (see `crate::hdr::scrgb_nits`), so metadata in nits would say what is not
        // so, and EDR already keeps the picture to what the screen reaches.
        if swapchain.signal == Signal::Sdr || cfg!(target_os = "macos") {
            return;
        }
        let xy = |x: f32, y: f32| vk::XYColorEXT { x, y };
        // The primaries the picture's colours are in: BT.2020's for HDR10, BT.709's (sRGB's) for
        // scRGB, whose colours never leave them here.
        let [red, green, blue] = match swapchain.signal {
            Signal::ScRgb => [xy(0.640, 0.330), xy(0.300, 0.600), xy(0.150, 0.060)],
            _ => [xy(0.708, 0.292), xy(0.170, 0.797), xy(0.131, 0.046)],
        };
        // Nothing is brighter than the peak (the present pass sees to it), so it is both the
        // brightest the picture was made for and the brightest it holds.
        let data = vk::HdrMetadataEXT::default()
            .display_primary_red(red)
            .display_primary_green(green)
            .display_primary_blue(blue)
            .white_point(xy(0.3127, 0.3290))
            .max_luminance(tone.peak)
            .min_luminance(0.0)
            .max_content_light_level(tone.peak)
            .max_frame_average_light_level(tone.average());
        match &swapchain.fsr {
            // (FSR passes it on, and makes its own pictures for the screen's brightness.)
            Some(chain) => unsafe { (chain.functions.set_hdr_metadata)(self.device.handle(), 1, &swapchain.handle, &data) },
            None => unsafe { metadata.set_hdr_metadata(&[swapchain.handle], &[data]) },
        }
    }

    /// Whether this GPU's driver lets low latency be done by pacing alone, with no Reflex: on a
    /// Mac, wherever present wait works.
    pub fn paces_just_in_time(&self) -> bool {
        cfg!(target_os = "macos") && self.present_wait.is_some()
    }

    /// How many drawables the window's layer lets be out at once (`maximumDrawableCount`, which
    /// MoltenVK sets to the swapchain's image count).
    #[cfg(target_os = "macos")]
    pub fn layer_drawable_count(&self) -> usize {
        let NativeWindow::Metal { layer } = self.window;
        unsafe { (*layer.cast::<objc2_quartz_core::CAMetalLayer>()).maximumDrawableCount() }
    }

    /// `covers_monitor`: the window covers its whole monitor, where a driver may take the screen
    /// for itself. `wanted`: what the picture is to be sent as, as far as the surface offers it;
    /// `scrgb`: HDR as scRGB rather than HDR10, where it offers both.
    /// `reflex`: with Reflex Low Latency, and if so whether with its boost (where the GPU has it).
    /// `fsr`: made as FSR frame generation's swapchain (with the queues [`Gpu::fg_queues`]), which
    /// a swapchain of FSR's in `old` always is again (made again in place: `old` keeps nothing
    /// to destroy but its views and semaphores). An old swapchain of Vulkan's given to FSR is
    /// destroyed by it (likewise). `None` while the window has no size to draw to (it is
    /// minimised).
    #[allow(clippy::too_many_arguments)]
    pub fn create_swapchain(
        &self,
        width: u32,
        height: u32,
        vsync: bool,
        covers_monitor: bool,
        wanted: Wanted,
        scrgb: bool,
        reflex: Option<bool>,
        old: Option<&mut Swapchain>,
        fsr: Option<&std::sync::Arc<crate::kits::ffx::Ffx>>,
    ) -> Result<Option<Swapchain>> {
        let fsr_queues = fsr.zip(self.fg_queues);
        let fsr_again = old.as_ref().is_some_and(|o| o.fsr.is_some());
        let through_fsr = fsr_again || fsr_queues.is_some();
        // (Not through FSR or a kit's pacer, which hand pictures to the screen on their own.)
        let just_in_time = reflex.is_some() && self.paces_just_in_time() && !through_fsr && !self.kit_presents;
        let old_handle = old.as_ref().map_or(vk::SwapchainKHR::null(), |s| s.handle);
        // (FSR's, made again in place, goes on counting what it has shown.)
        let presented = old.as_ref().filter(|s| s.fsr.is_some()).map_or(0, |s| s.presented);
        let caps = unsafe { self.surface_fn.get_physical_device_surface_capabilities(self.physical, self.surface) }
            .map_err(vk_err("read surface capabilities"))?;
        let formats = unsafe { self.surface_fn.get_physical_device_surface_formats(self.physical, self.surface) }
            .map_err(vk_err("read surface formats"))?;
        let modes = unsafe { self.surface_fn.get_physical_device_surface_present_modes(self.physical, self.surface) }
            .map_err(vk_err("read present modes"))?;
        sb4_perf::milestone("surface asked what it offers");
        // A Mac's HDR is EDR, which is made for the extended linear colour space: its 1 is the
        // white of the Mac's own windows, which follows the brightness setting, as PQ's nits do not.
        let scrgb_first = cfg!(target_os = "macos") || scrgb || std::env::var("SB4_HDR_SIGNAL").as_deref() == Ok("scrgb");
        let (format, signal) = pick_format(&formats, wanted, scrgb_first).ok_or("the window's surface offers no picture format")?;
        // (DLSS frame generation's pacer takes a mailbox for vsync, which it does not have on
        // Vulkan: at once, as its guide has it. So does FSR's, which presents from a thread of its
        // own at its own times: a mailbox put either picture of a pair over the other where both
        // came within one refresh, and the screen showed them unevenly.)
        let mode = if vsync {
            vk::PresentModeKHR::FIFO
        } else if (self.kit_presents || through_fsr) && modes.contains(&vk::PresentModeKHR::IMMEDIATE) {
            vk::PresentModeKHR::IMMEDIATE
        } else if modes.contains(&vk::PresentModeKHR::MAILBOX) {
            vk::PresentModeKHR::MAILBOX
        } else if modes.contains(&vk::PresentModeKHR::IMMEDIATE) {
            vk::PresentModeKHR::IMMEDIATE
        } else {
            vk::PresentModeKHR::FIFO
        };
        let extent = if caps.current_extent.width != u32::MAX {
            caps.current_extent
        } else if width == 0 || height == 0 {
            // A surface that takes its size from the swapchain (Wayland's): no size asked for is a
            // window that does not show, as a minimised one's size of none is on Windows.
            return Ok(None);
        } else {
            vk::Extent2D {
                width: width.clamp(caps.min_image_extent.width, caps.max_image_extent.width),
                height: height.clamp(caps.min_image_extent.height, caps.max_image_extent.height),
            }
        };
        if extent.width == 0 || extent.height == 0 {
            return Ok(None);
        }
        let readable = caps.supported_usage_flags.contains(vk::ImageUsageFlags::TRANSFER_SRC);
        let read = if readable { vk::ImageUsageFlags::TRANSFER_SRC } else { vk::ImageUsageFlags::empty() };
        let count = swapchain_image_count(caps.min_image_count, caps.max_image_count, just_in_time);
        // Covering the whole monitor, the window stays one the desktop composes: a driver taking
        // the screen for itself (exclusive fullscreen) blacks it out for a moment and stalls each
        // time the game goes to the background and back. A framed window is left to the driver:
        // asking there only makes presenting slower.
        let mut composed = vk::SurfaceFullScreenExclusiveInfoEXT::default().full_screen_exclusive(vk::FullScreenExclusiveEXT::DISALLOWED);
        let alpha = swapchain_composite_alpha(caps.supported_composite_alpha)
            .ok_or("surface reports no supported swapchain alpha mode")?;
        let mut info = vk::SwapchainCreateInfoKHR::default()
            .surface(self.surface)
            .min_image_count(count)
            .image_format(format.format)
            .image_color_space(format.color_space)
            .image_extent(extent)
            .image_array_layers(1)
            .image_usage(vk::ImageUsageFlags::TRANSFER_DST | vk::ImageUsageFlags::COLOR_ATTACHMENT | read)
            .image_sharing_mode(vk::SharingMode::EXCLUSIVE)
            .pre_transform(caps.current_transform)
            .composite_alpha(alpha)
            .present_mode(mode)
            .clipped(true)
            .old_swapchain(old_handle);
        if covers_monitor && self.exclusive_control {
            info = info.push_next(&mut composed);
        }
        // (Not with FSR frame generation: its swapchain's handle is not Vulkan's, which Reflex takes.)
        let reflex = reflex.filter(|_| self.low_latency.is_some() && !through_fsr);
        let mut latency = vk::SwapchainLatencyCreateInfoNV::default().latency_mode_enable(true);
        if reflex.is_some() {
            info = info.push_next(&mut latency);
        }
        let device = self.device.handle();
        let (handle, fsr_chain) = match (old, fsr_queues) {
            // FSR's swapchain made again in place: the same stand-in.
            (Some(old), _) if old.fsr.is_some() => {
                let chain = old.fsr.take().expect("FSR's swapchain");
                if let Err(e) = chain.ffx.remake_swapchain(&chain.functions, device, old.handle, &info) {
                    old.fsr = Some(chain);
                    return Err(e);
                }
                let handle = std::mem::replace(&mut old.handle, vk::SwapchainKHR::null());
                (handle, Some(chain))
            }
            (old, Some((ffx, queues))) => {
                let (context, handle, functions) = ffx.frame_generation_swapchain(device, self.physical, &info, old_handle, &queues)?;
                *self.fsr_presenting.lock().unwrap_or_else(|e| e.into_inner()) = Some((ffx.clone(), context.id()));
                // The old one is FSR's to destroy, and it has.
                if let Some(old) = old {
                    old.handle = vk::SwapchainKHR::null();
                }
                (handle, Some(FsrChain { ffx: ffx.clone(), context: Some(context), functions }))
            }
            (_, None) => (unsafe { self.swapchain_fn.create_swapchain(&info, None) }.map_err(vk_err("create swapchain"))?, None),
        };
        sb4_perf::milestone("swapchain created by the driver");
        let mut reflex_on = false;
        if let (Some(boost), Some(low_latency)) = (reflex, &self.low_latency) {
            // No least interval: the window's own frame-rate cap paces the frames.
            let mode = vk::LatencySleepModeInfoNV::default().low_latency_mode(true).low_latency_boost(boost).minimum_interval_us(0);
            match unsafe { low_latency.set_latency_sleep_mode(handle, Some(&mode)) } {
                Ok(()) => {
                    reflex_on = true;
                    if old_handle == vk::SwapchainKHR::null() {
                        eprintln!("[render] Reflex Low Latency on{}", if boost { ", with boost" } else { "" });
                    }
                }
                Err(e) => eprintln!("[render] Reflex could not be turned on: {e}"),
            }
        }
        if just_in_time && old_handle == vk::SwapchainKHR::null() {
            eprintln!("[render] low latency on, with {count} swapchain images");
        }
        let through_fsr = fsr_chain.is_some();
        let mut made = Swapchain {
            handle,
            images: Vec::new(),
            views: Vec::new(),
            format: format.format,
            signal,
            readable,
            extent,
            mode,
            rendered: Vec::new(),
            presented,
            low_latency: reflex_on,
            just_in_time,
            fsr: fsr_chain,
        };
        // What it holds, each as it is made: on a failure, what was made is let go with it
        // (FSR's swapchain and context too, which nothing else holds now).
        let filled = (|| -> Result<()> {
            made.images = match &made.fsr {
                Some(chain) => chain.images(device, handle),
                None => unsafe { self.swapchain_fn.get_swapchain_images(handle) },
            }
            .map_err(vk_err("get swapchain images"))?;
            for &image in &made.images {
                made.rendered.push(unsafe { self.device.create_semaphore(&vk::SemaphoreCreateInfo::default(), None) }.map_err(vk_err("create semaphore"))?);
                let info = vk::ImageViewCreateInfo::default()
                    .image(image)
                    .view_type(vk::ImageViewType::TYPE_2D)
                    .format(format.format)
                    .subresource_range(vk::ImageSubresourceRange::default().aspect_mask(vk::ImageAspectFlags::COLOR).level_count(1).layer_count(1));
                made.views.push(unsafe { self.device.create_image_view(&info, None) }.map_err(vk_err("create swapchain image view"))?);
            }
            Ok(())
        })();
        if let Err(e) = filled {
            self.destroy_swapchain(made);
            return Err(e);
        }
        if through_fsr && old_handle == vk::SwapchainKHR::null() {
            eprintln!("[render] FSR frame generation's swapchain: {}x{}, {:?}", extent.width, extent.height, format.format);
        }
        Ok(Some(made))
    }

    /// Lets go of `s`, with the GPU done with it: its views and semaphores, and the swapchain
    /// itself unless another took it over (see [`Gpu::create_swapchain`]).
    pub fn destroy_swapchain(&self, mut s: Swapchain) {
        unsafe {
            for &sem in &s.rendered {
                self.device.destroy_semaphore(sem, None);
            }
            for &view in &s.views {
                self.device.destroy_image_view(view, None);
            }
            if s.handle == vk::SwapchainKHR::null() {
                return;
            }
            match s.fsr.take() {
                Some(mut chain) => {
                    if let Some(shown) = chain.functions.shown {
                        let shown = shown(s.handle);
                        eprintln!("[render] FSR frame generation: {shown} pictures shown, {} of them drawn by the game", s.presented);
                    }
                    if let Some(context) = chain.context.take() {
                        self.fsr_presenting.lock().unwrap_or_else(|e| e.into_inner()).take_if(|(_, id)| *id == context.id());
                        chain.ffx.destroy_swapchain(context, &chain.functions, self.device.handle(), s.handle);
                    }
                }
                None => self.swapchain_fn.destroy_swapchain(s.handle, None),
            }
        }
    }

    /// The next image of `sc` to draw on, signalling `acquired` when it may be: its index, and
    /// whether the swapchain should be made again (suboptimal).
    pub fn acquire(&self, sc: &Swapchain, acquired: vk::Semaphore) -> std::result::Result<(u32, bool), vk::Result> {
        match &sc.fsr {
            Some(chain) => {
                let mut index = 0;
                let r = unsafe { (chain.functions.acquire_next_image)(self.device.handle(), sc.handle, u64::MAX, acquired, vk::Fence::null(), &mut index) };
                match r {
                    vk::Result::SUCCESS => Ok((index, false)),
                    vk::Result::SUBOPTIMAL_KHR => Ok((index, true)),
                    e => Err(e),
                }
            }
            None => unsafe { self.swapchain_fn.acquire_next_image(sc.handle, u64::MAX, acquired, vk::Fence::null()) },
        }
    }

    /// Hands `info`'s image of `sc` to the screen from the game's queue: whether the swapchain
    /// should be made again (suboptimal).
    pub fn present(&self, sc: &Swapchain, info: &vk::PresentInfoKHR) -> std::result::Result<bool, vk::Result> {
        static FIRST: std::sync::Once = std::sync::Once::new();
        FIRST.call_once(|| sb4_perf::milestone("first picture handed to the screen"));
        match &sc.fsr {
            Some(chain) => match unsafe { (chain.functions.queue_present)(self.queue, info) } {
                vk::Result::SUCCESS => Ok(false),
                vk::Result::SUBOPTIMAL_KHR => Ok(true),
                e => Err(e),
            },
            None => unsafe { self.swapchain_fn.queue_present(self.queue, info) },
        }
    }

    pub fn create_image(
        &self,
        alloc: &mut Allocator,
        format: vk::Format,
        extent: vk::Extent2D,
        levels: u32,
        usage: vk::ImageUsageFlags,
        aspect: vk::ImageAspectFlags,
    ) -> Result<Image> {
        self.create_multisampled_image(alloc, format, extent, levels, vk::SampleCountFlags::TYPE_1, usage, aspect)
    }

    /// As [`Gpu::create_image`], with `samples` samples a pixel.
    #[allow(clippy::too_many_arguments)]
    pub fn create_multisampled_image(
        &self,
        alloc: &mut Allocator,
        format: vk::Format,
        extent: vk::Extent2D,
        levels: u32,
        samples: vk::SampleCountFlags,
        usage: vk::ImageUsageFlags,
        aspect: vk::ImageAspectFlags,
    ) -> Result<Image> {
        let info = vk::ImageCreateInfo::default()
            .image_type(vk::ImageType::TYPE_2D)
            .format(format)
            .extent(vk::Extent3D { width: extent.width, height: extent.height, depth: 1 })
            .mip_levels(levels)
            .array_layers(1)
            .samples(samples)
            .tiling(vk::ImageTiling::OPTIMAL)
            .usage(usage)
            .sharing_mode(vk::SharingMode::EXCLUSIVE)
            .initial_layout(vk::ImageLayout::UNDEFINED);
        let image = unsafe { self.device.create_image(&info, None) }.map_err(vk_err("create image"))?;
        let req = unsafe { self.device.get_image_memory_requirements(image) };
        // A failure part of the way gives back what was made so far: callers may carry on (an HD
        // texture that does not fit is skipped, not fatal).
        let memory = match alloc.alloc(self, req) {
            Ok(memory) => memory,
            Err(e) => {
                unsafe { self.device.destroy_image(image, None) };
                return Err(e);
            }
        };
        let undo = |alloc: &mut Allocator| {
            unsafe { self.device.destroy_image(image, None) };
            alloc.free(&self.device, memory);
        };
        if let Err(e) = unsafe { self.device.bind_image_memory(image, memory.memory, memory.offset) } {
            undo(alloc);
            return Err(vk_err("bind image memory")(e).into());
        }
        let view_info = vk::ImageViewCreateInfo::default()
            .image(image)
            .view_type(vk::ImageViewType::TYPE_2D)
            .format(format)
            .subresource_range(vk::ImageSubresourceRange::default().aspect_mask(aspect).level_count(levels).layer_count(1));
        let view = match unsafe { self.device.create_image_view(&view_info, None) } {
            Ok(view) => view,
            Err(e) => {
                undo(alloc);
                return Err(vk_err("create image view")(e).into());
            }
        };
        Ok(Image { image, view, memory, extent, format })
    }

    pub fn destroy_image(&self, alloc: &mut Allocator, image: &Image) {
        unsafe {
            self.device.destroy_image_view(image.view, None);
            self.device.destroy_image(image.image, None);
        }
        alloc.free(&self.device, image.memory);
    }

    pub fn create_host_buffer(&self, size: u64, usage: vk::BufferUsageFlags) -> Result<HostBuffer> {
        create_host_buffer(&self.device, &self.memory, size, usage)
    }

    /// A device-local buffer for `units` elements of `unit_size` bytes.
    pub fn create_arena(&self, units: u64, unit_size: u64, usage: vk::BufferUsageFlags) -> Result<Arena> {
        let info = vk::BufferCreateInfo::default()
            .size(units * unit_size)
            .usage(usage | vk::BufferUsageFlags::TRANSFER_DST)
            .sharing_mode(vk::SharingMode::EXCLUSIVE);
        let buffer = unsafe { self.device.create_buffer(&info, None) }.map_err(vk_err("create buffer"))?;
        let req = unsafe { self.device.get_buffer_memory_requirements(buffer) };
        let type_index = self.memory_type(req.memory_type_bits, vk::MemoryPropertyFlags::DEVICE_LOCAL).ok_or("no device-local memory type")?;
        let alloc = vk::MemoryAllocateInfo::default().allocation_size(req.size).memory_type_index(type_index);
        let memory = unsafe { self.device.allocate_memory(&alloc, None) }.map_err(vk_err("allocate geometry memory"))?;
        unsafe { self.device.bind_buffer_memory(buffer, memory, 0) }.map_err(vk_err("bind geometry memory"))?;
        Ok(Arena { buffer, memory, bytes: req.size, units, free: vec![(0, units)] })
    }

    pub fn destroy_arena(&self, a: &Arena) {
        unsafe {
            self.device.destroy_buffer(a.buffer, None);
            self.device.free_memory(a.memory, None);
        }
    }

    pub fn destroy_host_buffer(&self, b: &mut HostBuffer) {
        destroy_host_buffer(&self.device, b);
    }

    /// Makes sure `b` holds at least `size` bytes, replacing it (contents lost) if not. Only
    /// call while the GPU is not using it.
    /// Makes `b` hold at least `size` bytes; whether it had to be replaced (its contents gone).
    pub fn ensure_host_buffer(&self, b: &mut HostBuffer, size: u64, usage: vk::BufferUsageFlags) -> Result<bool> {
        if b.size >= size {
            return Ok(false);
        }
        self.destroy_host_buffer(b);
        *b = self.create_host_buffer(size.next_power_of_two().max(1 << 20), usage)?;
        Ok(true)
    }
}

/// An image layout transition (whole image, all levels).
pub fn barrier(
    device: &ash::Device,
    cmd: vk::CommandBuffer,
    image: vk::Image,
    aspect: vk::ImageAspectFlags,
    from: (vk::ImageLayout, vk::PipelineStageFlags2, vk::AccessFlags2),
    to: (vk::ImageLayout, vk::PipelineStageFlags2, vk::AccessFlags2),
) {
    let b = [vk::ImageMemoryBarrier2::default()
        .image(image)
        .old_layout(from.0)
        .src_stage_mask(from.1)
        .src_access_mask(from.2)
        .new_layout(to.0)
        .dst_stage_mask(to.1)
        .dst_access_mask(to.2)
        .subresource_range(
            vk::ImageSubresourceRange::default()
                .aspect_mask(aspect)
                .level_count(vk::REMAINING_MIP_LEVELS)
                .layer_count(vk::REMAINING_ARRAY_LAYERS),
        )];
    unsafe { device.cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().image_memory_barriers(&b)) };
}

/// One image layout transition for [`barriers`]: the image, its aspect, from and to.
pub type Transition = (vk::Image, vk::ImageAspectFlags, (vk::ImageLayout, vk::PipelineStageFlags2, vk::AccessFlags2), (vk::ImageLayout, vk::PipelineStageFlags2, vk::AccessFlags2));

/// Layout transitions of up to eight different images (whole images, all levels) in one
/// command, as [`barrier`] for each would do them: each has its own stages and accesses, and no
/// image may be in the list twice.
pub fn barriers(device: &ash::Device, cmd: vk::CommandBuffer, transitions: &[Transition]) {
    assert!(transitions.len() <= 8, "more than eight transitions in one barrier");
    debug_assert!(transitions.iter().enumerate().all(|(i, a)| transitions[..i].iter().all(|b| b.0 != a.0)), "an image twice in one barrier");
    let mut b = [vk::ImageMemoryBarrier2::default(); 8];
    for (b, &(image, aspect, from, to)) in b.iter_mut().zip(transitions) {
        *b = vk::ImageMemoryBarrier2::default()
            .image(image)
            .old_layout(from.0)
            .src_stage_mask(from.1)
            .src_access_mask(from.2)
            .new_layout(to.0)
            .dst_stage_mask(to.1)
            .dst_access_mask(to.2)
            .subresource_range(
                vk::ImageSubresourceRange::default()
                    .aspect_mask(aspect)
                    .level_count(vk::REMAINING_MIP_LEVELS)
                    .layer_count(vk::REMAINING_ARRAY_LAYERS),
            );
    }
    unsafe { device.cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().image_memory_barriers(&b[..transitions.len()])) };
}

impl Gpu {
    /// Waits for the GPU to be done with all it was given (`vkDeviceWaitIdle`), through the
    /// upscaler's kit while it runs (Streamline hooks it).
    pub fn wait_idle(&self) -> ash::prelude::VkResult<()> {
        // FSR frame generation presents from threads of its own, on queues of the device's:
        // they are done first, as no queue may be at work while the device is waited on.
        if let Some((ffx, id)) = &*self.fsr_presenting.lock().unwrap_or_else(|e| e.into_inner()) {
            ffx.wait_for_presents_of(*id);
        }
        match self.kit_wait_idle.filter(|_| self.kit_running.load(std::sync::atomic::Ordering::Relaxed)) {
            Some(wait) => unsafe { wait(self.device.handle()) }.result(),
            None => unsafe { self.device.device_wait_idle() },
        }
    }

    /// The upscaler's kit was shut down: its functions are not called again.
    pub fn kit_shut_down(&self) {
        self.kit_running.store(false, std::sync::atomic::Ordering::Relaxed);
    }

    #[cfg_attr(not(windows), allow(dead_code))]
    fn kit_runs(&self) -> bool {
        self.kit_running.load(std::sync::atomic::Ordering::Relaxed)
    }

    /// Destroys a window surface: through the kit while it runs, where it made it (Streamline
    /// keeps the window it found by it till then).
    fn destroy_surface(&self, surface: vk::SurfaceKHR) {
        #[cfg(windows)]
        if let Some((_, kit)) = self.kit_surface.as_ref().filter(|_| self.kit_runs()) {
            unsafe { kit.destroy_surface(surface, None) };
            return;
        }
        unsafe { self.surface_fn.destroy_surface(surface, None) }
    }
}

impl Drop for Gpu {
    fn drop(&mut self) {
        unsafe {
            let _ = self.device.device_wait_idle();
            self.device.destroy_device(None);
            self.destroy_surface(self.surface);
            self.instance.destroy_instance(None);
        }
    }
}

/// Whether the depth test has to stay out of the pipelines' dynamic state. RADV in Mesa 26.3.0
/// and 26.3.1 crashes in the first draw whose pipeline takes the depth test's on and off as
/// dynamic state while its pixel shader writes depth, as the Z-texture draws' do: the crash is in
/// `vkCmdDrawIndexed`, goes with 26.3.2, and is the one its release notes list as fixed ("radv:
/// segfault in radv_shader_part_cache_get when depth test enable is dynamic and the FS writes
/// depth"). Tried on a Radeon 660M: 26.3.1 crashed within 3 seconds of the title screen in every
/// run, and with the depth test kept in the pipelines played on.
/// `SB4_STATIC_DEPTH_TEST=1` or `0` forces it either way.
/// It is returned with the driver's name and what the driver says of itself (its version), which
/// come from the same question to the card.
fn static_depth_test(instance: &ash::Instance, physical: vk::PhysicalDevice, driver_version: u32) -> ((String, String), bool) {
    let forced = std::env::var("SB4_STATIC_DEPTH_TEST").ok();
    let mut v12 = vk::PhysicalDeviceVulkan12Properties::default();
    unsafe { instance.get_physical_device_properties2(physical, &mut vk::PhysicalDeviceProperties2::default().push_next(&mut v12)) };
    let text = |chars: &[std::ffi::c_char]| unsafe { CStr::from_ptr(chars.as_ptr()) }.to_string_lossy().into_owned();
    let driver = (text(&v12.driver_name), text(&v12.driver_info));
    let affected = radv_dynamic_depth_crash(v12.driver_id, driver_version);
    let on = match forced.as_deref().map(str::to_ascii_lowercase).as_deref() {
        Some("0" | "off" | "false" | "no") => false,
        Some("1" | "on" | "true" | "yes") => true,
        Some(other) => {
            eprintln!("[render] SB4_STATIC_DEPTH_TEST={other} is neither 1 nor 0: left out of account");
            affected
        }
        None => affected,
    };
    if on {
        let why = if affected { "RADV from Mesa 26.3.0 or 26.3.1, whose dynamic depth test crashes (fixed in Mesa 26.3.2)" } else { "SB4_STATIC_DEPTH_TEST is set" };
        eprintln!("[render] the depth test is kept in the pipelines that write depth: {why}");
    } else if affected {
        eprintln!("[render] RADV from Mesa 26.3.0 or 26.3.1 with SB4_STATIC_DEPTH_TEST off: the game may crash at the title");
    }
    (driver, on)
}

/// The graphics card and its driver, as the log's line says them. A driver gives its name
/// ("radv", "NVIDIA") and a line of its own with its version ("Mesa 26.3.1", "566.36"); one
/// that gives neither is left out.
fn driver_line(card: &str, driver: &str, info: &str) -> String {
    let driver = [driver.trim(), info.trim()].iter().filter(|part| !part.is_empty()).copied().collect::<Vec<_>>().join(" ");
    if driver.is_empty() { format!("[render] graphics card: {card}") } else { format!("[render] graphics card: {card}, driver: {driver}") }
}

/// RADV from Mesa 26.3.0 or 26.3.1, whose driver version is Mesa's own version made as Vulkan's
/// (`VK_MAKE_VERSION`).
fn radv_dynamic_depth_crash(driver: vk::DriverId, version: u32) -> bool {
    driver == vk::DriverId::MESA_RADV && (vk::make_api_version(0, 26, 3, 0)..vk::make_api_version(0, 26, 3, 2)).contains(&version)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_log_names_the_card_and_its_driver() {
        assert_eq!(driver_line("AMD Radeon 660M (RADV REMBRANDT)", "radv", "Mesa 26.3.1"), "[render] graphics card: AMD Radeon 660M (RADV REMBRANDT), driver: radv Mesa 26.3.1");
        assert_eq!(driver_line("NVIDIA GeForce RTX 5090", "NVIDIA", "566.36"), "[render] graphics card: NVIDIA GeForce RTX 5090, driver: NVIDIA 566.36");
        assert_eq!(driver_line("Apple M2", "", " "), "[render] graphics card: Apple M2");
    }

    #[test]
    fn radv_versions_with_the_dynamic_depth_crash() {
        let radv = vk::DriverId::MESA_RADV;
        let mesa = |minor, patch| vk::make_api_version(0, 26, minor, patch);
        assert!(radv_dynamic_depth_crash(radv, mesa(3, 0)));
        assert!(radv_dynamic_depth_crash(radv, mesa(3, 1)));
        assert!(!radv_dynamic_depth_crash(radv, mesa(3, 2)));
        assert!(!radv_dynamic_depth_crash(radv, mesa(2, 8)));
        assert!(!radv_dynamic_depth_crash(vk::DriverId::AMD_PROPRIETARY, mesa(3, 1)));
    }

    #[test]
    fn swapchain_alpha_preserves_opaque_and_accepts_android_inherit_only() {
        use vk::CompositeAlphaFlagsKHR as A;
        assert_eq!(swapchain_composite_alpha(A::OPAQUE | A::INHERIT), Some(A::OPAQUE));
        assert_eq!(swapchain_composite_alpha(A::INHERIT), Some(A::INHERIT));
        assert_eq!(swapchain_composite_alpha(A::POST_MULTIPLIED), Some(A::POST_MULTIPLIED));
        assert_eq!(swapchain_composite_alpha(A::empty()), None);
    }

    #[test]
    fn swapchain_asks_for_one_image_over_the_least_unless_it_is_to_be_the_fewest() {
        // MoltenVK: at least 2, at most 3.
        assert_eq!(swapchain_image_count(2, 3, false), 3);
        assert_eq!(swapchain_image_count(2, 3, true), 2);
        // A surface with no most; one that allows no more than the least.
        assert_eq!(swapchain_image_count(2, 0, false), 3);
        assert_eq!(swapchain_image_count(2, 0, true), 2);
        assert_eq!(swapchain_image_count(3, 3, false), 3);
        // The fewest is never one image, which the screen would hold while the next is drawn,
        // unless that is all the surface has.
        assert_eq!(swapchain_image_count(1, 8, true), 2);
        assert_eq!(swapchain_image_count(1, 1, true), 1);
        // A surface that wants more than two keeps its least.
        assert_eq!(swapchain_image_count(4, 8, true), 4);
    }

    fn arena(units: u64) -> Arena {
        Arena { buffer: vk::Buffer::null(), memory: vk::DeviceMemory::null(), bytes: 0, units, free: vec![(0, units)] }
    }

    #[test]
    fn shares_cover_every_byte_once_in_even_parts() {
        let data: Vec<u8> = (0..=255u8).cycle().take(10_000).collect();
        // Copies of assorted sizes, one empty, at offsets with gaps between.
        let sizes = [3000, 0, 1, 4999, 2000];
        let (mut copies, mut at, mut offset) = (Vec::new(), 0, 7);
        for size in sizes {
            copies.push((offset, &data[at..at + size]));
            (at, offset) = (at + size, offset + size + 13);
        }
        for threads in 1..=5 {
            let split = shares(&copies, threads);
            assert_eq!(split.len(), threads);
            // Written out, the pieces give what the copies give.
            let mut want = vec![0u8; offset];
            for &(o, d) in &copies {
                want[o..o + d.len()].copy_from_slice(d);
            }
            let mut got = vec![0u8; offset];
            let mut written = vec![false; offset];
            for &(o, d) in split.iter().flatten() {
                assert!(written[o..o + d.len()].iter().all(|w| !w), "a byte written twice");
                written[o..o + d.len()].fill(true);
                got[o..o + d.len()].copy_from_slice(d);
            }
            assert_eq!(got, want);
            let total: usize = sizes.iter().sum();
            for share in &split {
                let size: usize = share.iter().map(|p| p.1.len()).sum();
                assert!(size <= total.div_ceil(threads), "{threads} threads: a share of {size}");
            }
        }
    }

    #[test]
    fn the_surface_format_follows_what_is_wanted_as_far_as_it_is_offered() {
        use vk::ColorSpaceKHR as C;
        use vk::Format as F;
        let f = |format, color_space| vk::SurfaceFormatKHR { format, color_space };
        let sdr = [f(F::B8G8R8A8_SRGB, C::SRGB_NONLINEAR), f(F::B8G8R8A8_UNORM, C::SRGB_NONLINEAR)];
        let ten = f(F::A2B10G10R10_UNORM_PACK32, C::SRGB_NONLINEAR);
        let hdr10 = f(F::A2B10G10R10_UNORM_PACK32, C::HDR10_ST2084_EXT);
        let scrgb = f(F::R16G16B16A16_SFLOAT, C::EXTENDED_SRGB_LINEAR_EXT);
        let all = [sdr[0], sdr[1], ten, hdr10, scrgb];
        let pick = |offered: &[vk::SurfaceFormatKHR], wanted, scrgb_first| pick_format(offered, wanted, scrgb_first).map(|(f, s)| (f.format, f.color_space, s));
        // Plain: the 8-bit format that is not sRGB-encoded, whatever else there is.
        assert_eq!(pick(&all, Wanted::Sdr8, false), Some((F::B8G8R8A8_UNORM, C::SRGB_NONLINEAR, Signal::Sdr)));
        assert_eq!(pick(&all, Wanted::Sdr10, false), Some((F::A2B10G10R10_UNORM_PACK32, C::SRGB_NONLINEAR, Signal::Sdr)));
        assert_eq!(pick(&all, Wanted::Hdr, false), Some((F::A2B10G10R10_UNORM_PACK32, C::HDR10_ST2084_EXT, Signal::Hdr10)));
        assert_eq!(pick(&all, Wanted::Hdr, true), Some((F::R16G16B16A16_SFLOAT, C::EXTENDED_SRGB_LINEAR_EXT, Signal::ScRgb)));
        // A 10-bit format in the SDR colour space is not HDR, and the other way round.
        assert_eq!(pick(&[sdr[1], ten], Wanted::Hdr, false).map(|p| p.2), Some(Signal::Sdr));
        assert_eq!(pick(&[sdr[1], ten], Wanted::Hdr, false).map(|p| p.0), Some(F::A2B10G10R10_UNORM_PACK32));
        assert_eq!(pick(&[sdr[1], hdr10], Wanted::Sdr10, false), Some((F::B8G8R8A8_UNORM, C::SRGB_NONLINEAR, Signal::Sdr)));
        assert_eq!(pick(&[sdr[1], scrgb], Wanted::Hdr, false).map(|p| p.2), Some(Signal::ScRgb));
        // Nothing asked for is there: 8 bits; nothing known: the first; nothing at all: none.
        assert_eq!(pick(&sdr, Wanted::Hdr, false), Some((F::B8G8R8A8_UNORM, C::SRGB_NONLINEAR, Signal::Sdr)));
        assert_eq!(pick(&sdr[..1], Wanted::Sdr8, false).map(|p| p.0), Some(F::B8G8R8A8_SRGB));
        assert_eq!(pick(&[], Wanted::Sdr8, false), None);
    }

    #[test]
    fn the_card_the_settings_name_is_taken_before_a_faster_kind() {
        use vk::PhysicalDeviceType as T;
        let (fast, slow) = ("NVIDIA GeForce RTX 5090", "Intel(R) UHD Graphics 770");
        // Nothing named, or a name no card has: the discrete one.
        for wanted in ["", "  ", "Some Other Card"] {
            assert!(pick_score(T::DISCRETE_GPU, fast, wanted) > pick_score(T::INTEGRATED_GPU, slow, wanted));
        }
        assert!(pick_score(T::INTEGRATED_GPU, slow, " intel(r) uhd graphics 770 ") > pick_score(T::DISCRETE_GPU, fast, slow));
        assert!(pick_score(T::DISCRETE_GPU, fast, fast) > pick_score(T::INTEGRATED_GPU, slow, fast));
    }

    /// FSR frame generation's queues on the cards' families as their drivers list them.
    #[test]
    fn frame_generations_queues_are_two_more_the_card_has() {
        use vk::QueueFlags as Q;
        let family = |queue_flags, queue_count| vk::QueueFamilyProperties { queue_flags, queue_count, ..Default::default() };
        let all = |_| true;
        // NVIDIA: 16 queues that draw, 2 that copy, 8 that compute: two more of the game's family.
        let nvidia = [family(Q::GRAPHICS | Q::COMPUTE | Q::TRANSFER, 16), family(Q::TRANSFER, 2), family(Q::COMPUTE | Q::TRANSFER, 8)];
        assert_eq!(frame_generation_queues(&nvidia, 0, all), Some([(0, 1), (0, 2)]));
        // AMD and Intel: one queue that draws, then compute and copy queues of their own.
        let amd = [family(Q::GRAPHICS | Q::COMPUTE | Q::TRANSFER, 1), family(Q::COMPUTE | Q::TRANSFER, 4), family(Q::TRANSFER, 2)];
        assert_eq!(frame_generation_queues(&amd, 0, all), Some([(1, 0), (1, 1)]));
        // Only the copying family presents there: it presents, a compute queue takes images.
        assert_eq!(frame_generation_queues(&amd, 0, |f| f != 1), Some([(2, 0), (1, 0)]));
        // A family that cannot present is never the one presenting.
        assert_eq!(frame_generation_queues(&amd, 0, |f| f == 0), None);
        // One queue in all: none.
        assert_eq!(frame_generation_queues(&[family(Q::GRAPHICS | Q::COMPUTE, 1)], 0, all), None);
        // Two: the one beside the game's presents, and nothing is left to take images with.
        assert_eq!(frame_generation_queues(&[family(Q::GRAPHICS, 2)], 0, all), None);
    }

    /// A kit's queues follow the game's: graphics in the game's family, compute in a family of
    /// their own where there is one, optical flow alone in its family.
    #[test]
    fn a_kits_queues_come_after_the_games() {
        use vk::QueueFlags as Q;
        let family = |queue_flags, queue_count| vk::QueueFamilyProperties { queue_flags, queue_count, ..Default::default() };
        // NVIDIA's RTX cards: drawing, copying, compute, video, optical flow.
        let nvidia = [
            family(Q::GRAPHICS | Q::COMPUTE | Q::TRANSFER, 16),
            family(Q::TRANSFER, 2),
            family(Q::COMPUTE | Q::TRANSFER, 8),
            family(Q::VIDEO_DECODE_KHR, 1),
            family(Q::OPTICAL_FLOW_NV, 1),
        ];
        // No kit queues: the game's one, and where Streamline's would begin.
        let (queues, places) = plan_queues(&nvidia, 0, &[], KitQueues::default());
        assert_eq!(queues, vec![(0, 1)]);
        assert_eq!(places, Some(KitQueuePlaces { graphics: (0, 1), compute: (0, 1), optical_flow: None }));
        // DLSS frame generation's: one of each.
        let kit = KitQueues { graphics: 1, compute: 1, optical_flow: Some((4, 1)) };
        let (queues, places) = plan_queues(&nvidia, 0, &[], kit);
        assert_eq!(queues, vec![(0, 2), (2, 1), (4, 1)]);
        assert_eq!(places, Some(KitQueuePlaces { graphics: (0, 1), compute: (2, 0), optical_flow: Some(4) }));
        // After FSR's two in the game's family.
        let (queues, places) = plan_queues(&nvidia, 0, &[(0, 1), (0, 2)], kit);
        assert_eq!(queues, vec![(0, 4), (2, 1), (4, 1)]);
        assert_eq!(places.unwrap().graphics, (0, 3));
        // No compute family of its own: after the graphics ones, in the game's.
        let one = [family(Q::GRAPHICS | Q::COMPUTE | Q::TRANSFER, 4)];
        let (queues, places) = plan_queues(&one, 0, &[], KitQueues { graphics: 1, compute: 2, optical_flow: None });
        assert_eq!(queues, vec![(0, 4)]);
        assert_eq!(places, Some(KitQueuePlaces { graphics: (0, 1), compute: (0, 2), optical_flow: None }));
        // Too few: none of the kit's.
        let (queues, places) = plan_queues(&one, 0, &[], KitQueues { graphics: 2, compute: 2, optical_flow: None });
        assert_eq!((queues, places), (vec![(0, 1)], None));
        // An optical-flow family the game uses already is not the kit's.
        let (_, places) = plan_queues(&nvidia, 0, &[], KitQueues { graphics: 0, compute: 0, optical_flow: Some((0, 1)) });
        assert_eq!(places.unwrap().optical_flow, None);
    }

    #[test]
    fn arena_places_pieces_one_after_another_and_reuses_freed_room() {
        let mut a = arena(100);
        assert_eq!(a.alloc(30), Some(0));
        assert_eq!(a.alloc(30), Some(30));
        assert_eq!(a.alloc(30), Some(60));
        assert_eq!(a.alloc(30), None);
        a.free(30, 30);
        // Room left in the middle is not enough for more than it holds.
        assert_eq!(a.alloc(40), None);
        assert_eq!(a.alloc(10), Some(30));
        a.free(0, 30);
        a.free(30, 10);
        a.free(60, 30);
        // Everything freed is one range again.
        assert_eq!(a.free, vec![(0, 100)]);
    }
}
