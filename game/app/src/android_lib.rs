// SPDX-License-Identifier: GPL-3.0-or-later
//! Entry point for a private, locally generated Android build. No game input is bundled.
#![cfg(all(target_os = "android", feature = "android-entry"))]

#[macro_use(eprintln)]
extern crate sb4_runtime;

#[path = "main.rs"]
mod game;

use std::ffi::{CStr, c_char, c_int};
use std::process::ExitCode;

/// SDLActivity has already initialized the Android native thread.
/// # Safety
/// SDL supplies argc accessible argv slots; nonnull slots must point to C strings
/// for the duration of the call.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn SDL_main(argc: c_int, argv: *mut *mut c_char) -> c_int {
    if !(1..=128).contains(&argc) || argv.is_null() {
        return 1;
    }
    let raw = unsafe { std::slice::from_raw_parts(argv, argc as usize) };
    let mut args = Vec::new();
    for &argument in &raw[1..] {
        if argument.is_null() {
            return 1;
        }
        let Ok(value) = unsafe { CStr::from_ptr(argument) }.to_str() else {
            return 1;
        };
        args.push(value.to_owned());
    }
    if game::run_game(args.into_iter()) == ExitCode::SUCCESS { 0 } else { 1 }
}
