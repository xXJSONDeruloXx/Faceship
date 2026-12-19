// SPDX-License-Identifier: GPL-3.0-or-later
#![cfg(target_os = "android")]

use sb4_gx::Frame;
use sb4_gx::frame::{Clear, Command, CopyFilter, Rect};
use std::ffi::{CString, c_char, c_int};
use std::time::{Duration, Instant};

#[link(name = "log")]
unsafe extern "C" {
    fn __android_log_write(priority: c_int, tag: *const c_char, text: *const c_char) -> c_int;
}

fn report(priority: c_int, text: &str) {
    if let Ok(text) = CString::new(text) {
        unsafe { __android_log_write(priority, c"FaceShipRendererSmoke".as_ptr(), text.as_ptr()) };
    }
}

// SDLActivity invokes this with SDL's Android thread and lifecycle initialized.
#[unsafe(no_mangle)]
pub extern "C" fn SDL_main(_argc: c_int, _argv: *mut *mut c_char) -> c_int {
    sb4_render::on_failure(|why| report(6, why));
    let options = sb4_render::Options {
        title: "FaceShip Renderer Smoke".into(),
        settings: sb4_render::example_settings(),
        aspect_from_window: false,
        display: sb4_settings::DisplaySettings::default(),
        validation: false, background: false,
        overlay: sb4_settings::PerformanceOverlay::Off,
        game_files: std::path::PathBuf::new(),
        vr: None, settings_file: None, hd_keys: None, hd_pack_built: false,
        texture_pack_files: None, menu_host: None, hdr_calibration: false, early_start: None,
    };
    let (display, mut sink) = match sb4_render::create(options) {
        Ok(pair) => pair,
        Err(e) => { report(6, &e); return 1; }
    };
    report(4, "SDL Android surface and FaceShip Vulkan renderer initialized");
    std::thread::spawn(move || {
        let start = Instant::now();
        for number in 1..=900u64 {
            let mut frame = Frame::default();
            let screen = Rect { x: 0, y: 0, width: 640, height: 480 };
            let square = Rect { x: (number * 5 % 520) as i32, y: 160, width: 120, height: 120 };
            for (rect, color, depth) in [
                (screen, [15, 90, 180, 255], Some(1.0)),
                (square, [250, 230, 40, 255], None),
            ] {
                frame.commands.push(Command::Clear(Clear {
                    rect, color, clear_color: true, clear_alpha: true, depth,
                }));
            }
            frame.commands.push(Command::Present { source: screen, filter: CopyFilter::NONE, gamma: 1.0 });
            frame.number = number;
            frame.picture = number;
            sink(frame);
            let next = start + Duration::from_secs_f64(number as f64 / 30.0);
            std::thread::sleep(next.saturating_duration_since(Instant::now()));
        }
        report(4, "Synthetic frame stream completed");
        sb4_render::exit(0);
    });
    display.run()
}
