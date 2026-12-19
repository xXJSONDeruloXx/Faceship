//! `sb4 setup`: from a copy of the game to a launcher ready to play, in one program.
//!
//! Built with a release's source inside it (`SB4_SETUP_SOURCE` when it is compiled: see
//! `build.rs`), `sb4` is that release's setup program, and started with nothing (a double-click)
//! it runs this. Every question comes first, so that nobody has to wait by it: where FaceShip goes,
//! which copy of the game (a disc image or an extracted folder, found by itself beside the program
//! or in the usual folders), the Wii's common key for an encrypted image (checked against the
//! disc), what building needs that is missing (Rust; on Windows Microsoft's C++ build tools; on
//! Linux and macOS the system's packages), the optional parts and the shortcuts. Then it works on
//! its own: it installs what was agreed to, unpacks the source, puts the game's files in
//! `extracted/`, builds everything as `sb4 build` does, adds shortcuts and starts the launcher.
//! Run again, or a newer one, it updates the same folder and keeps the game's files, the choices
//! and the HD pack. In a checkout, `sb4 setup` does the same with the checkout's own source.
//!
//! The setup programs of a release are built with the `gui` feature: then the questions are asked
//! in a small window (`gui.rs`), which runs this, with the answers as options and `--yes` for the
//! installs agreed to there, and shows how far it has got.

use crate::build::{OLDEST_RUST, RustVersion, command, oldest_rust_text};
use crate::{AnyResult, Args, build, build_options, checkout_root, is_checkout, require_game};
use sb4_disc::{DiscHeader, PartitionInfo, PartitionKind, PartitionReader, load_key_file, open_image, read_partition_table};
use sb4_hd::choices::{Choices, Part};
use std::collections::BTreeSet;
use std::io::{BufRead, Read, Write};
use std::path::{Component, Path, PathBuf};
use std::process::{Command, Stdio};

#[cfg(setup_source)]
const SOURCE: Option<&[u8]> = Some(include_bytes!(concat!(env!("OUT_DIR"), "/source.zip")));
#[cfg(not(setup_source))]
const SOURCE: Option<&[u8]> = None;

/// Whether this program carries a release's source, and so is the setup program.
pub fn is_setup_program() -> bool {
    SOURCE.is_some()
}

/// The file in FaceShip's folder that lists the source files setup wrote, so that the next one
/// removes those a newer release no longer has, and nothing else.
const MANIFEST: &str = ".setup-files";

/// The disc images `sb4_disc` reads, by their names' endings.
pub(crate) const IMAGE_EXTENSIONS: &[&str] = &["iso", "wbfs", "ciso", "wia", "rvz"];

/// What the extracted game takes on the drive (1.3 GB), with a margin.
pub(crate) const GAME_GB: f64 = 2.0;

/// What a first install of Rust takes (the minimal profile and the build's caches), with a margin.
pub(crate) const RUST_GB: f64 = 1.5;

/// Microsoft's licence for its C++ build tools, which installing them accepts.
#[cfg(any(windows, feature = "gui"))]
pub(crate) const MICROSOFT_LICENCE: &str = "https://visualstudio.microsoft.com/license-terms/";

/// Where text is wrapped.
const WIDTH: usize = 96;

/// Files a file manager leaves in folders, which do not make a folder kept.
const LITTER: &[&str] = &[".DS_Store", "Thumbs.db", "desktop.ini"];

/// What setup's window keeps of what setup printed, in FaceShip's folder.
pub(crate) const LOG: &str = "setup-log.txt";

/// What setup puts in its folder before it unpacks anything (the log, the C toolchain and SDL 3 it
/// downloaded, cargo's settings pointing at them), which do not make a folder one with other things
/// in it: a run that stopped after them is run again in the same folder.
const LEFT_BY_SETUP: &[&str] = &[LOG, "toolchain", "sdl", ".cargo"];

/// A person typing at this program, or nobody: then every question takes its default, and
/// nothing is installed, unless the installs were agreed to beforehand (`--yes`, which the setup
/// window gives once its Install button is pressed).
struct Ask {
    can: bool,
    agreed: bool,
}

impl Ask {
    /// The answer to `question`, trimmed; `None` when nobody can answer.
    fn line(&self, question: &str) -> Option<String> {
        if !self.can {
            return None;
        }
        print!("{question} ");
        let _ = std::io::stdout().flush();
        let mut answer = String::new();
        match std::io::stdin().lock().read_line(&mut answer) {
            Ok(0) | Err(_) => None,
            Ok(_) => Some(answer.trim().to_string()),
        }
    }

    fn yes(&self, question: &str, default: bool) -> bool {
        let hint = if default { "[Y/n]" } else { "[y/N]" };
        loop {
            let Some(answer) = self.line(&format!("{question} {hint}")) else { return default };
            match answer.to_ascii_lowercase().as_str() {
                "" => return default,
                "y" | "yes" => return true,
                "n" | "no" => return false,
                _ => println!("Please answer y or n."),
            }
        }
    }

    /// A yes to install something on this PC: only from a person who answers (Enter is yes, as
    /// the question shows), never from nobody or the end of the input.
    fn install(&self, question: &str) -> bool {
        if self.agreed {
            println!("{question} Yes (agreed to beforehand).");
            return true;
        }
        loop {
            let Some(answer) = self.line(&format!("{question} [Y/n]")) else { return false };
            match answer.to_ascii_lowercase().as_str() {
                "" | "y" | "yes" => return true,
                "n" | "no" => return false,
                _ => println!("Please answer y or n."),
            }
        }
    }
}

fn say(text: &str) {
    println!("{}", build::wrap(text, WIDTH));
}

fn heading(text: &str) {
    println!("\n== {text}");
}

/// A copy of the game: an extracted folder (the one with `sys` in it), or a disc image.
#[derive(Clone, Debug, PartialEq)]
pub(crate) enum Game {
    Folder(PathBuf),
    Image(PathBuf),
}

/// Something to install before building, agreed to while the questions were asked.
#[derive(Debug)]
pub(crate) enum Install {
    /// Visual Studio Build Tools with the C++ workload, through winget, or by Microsoft's own
    /// installer where winget is not there or does not do it.
    #[cfg(windows)]
    BuildTools,
    /// The C++ tools added to the Visual Studio at this path, by its installer.
    #[cfg(windows)]
    CppIntoVisualStudio { path: String, workload: &'static str },
    /// The system's packages the game needs that nothing else gives (the Vulkan loader, and SDL 3
    /// where the system has a package of it), each with its own command, run with the password.
    #[cfg(target_os = "linux")]
    Packages { commands: Vec<(crate::linux::Want, Vec<String>)>, elevate: crate::linux::Elevate },
    /// FaceShip's own C toolchain (Zig), downloaded into its folder: no administrator rights.
    #[cfg(target_os = "linux")]
    Toolchain,
    /// SDL 3 from Debian's package, unpacked beside the programs, where the system has none.
    #[cfg(target_os = "linux")]
    Sdl,
    /// Apple's command line tools: macOS installs them in a window of its own.
    #[cfg(target_os = "macos")]
    AppleTools,
    /// MoltenVK and SDL 3 from their makers' releases, where Homebrew has none.
    #[cfg(target_os = "macos")]
    MacLibs { moltenvk: bool, sdl: bool },
    /// Rust, through rustup's installer.
    Rust,
    /// A newer Rust, through the rustup already there.
    RustUpdate { rustup: PathBuf },
}

/// Everything, as the module says. `alone` is a start with no arguments (a double-click).
pub fn run(args: &Args, alone: bool) -> AnyResult<()> {
    let ask = Ask { can: build::on_a_terminal(), agreed: args.flags.contains_key("yes") };
    println!("FaceShip {} setup", env!("CARGO_PKG_VERSION"));
    println!();
    say(
        "This builds FaceShip on this PC from your own copy of the game: nothing of the game is downloaded, and \
         everything stays in one folder. Rust, the build's libraries and any optional parts you choose come from the \
         internet. The questions come first; then it works on its own, for about 15 minutes the first time (longer if \
         Rust or the build tools are installed first, and about 50 minutes more for the HD texture pack).",
    );
    if alone && !ask.can {
        say("Nobody can answer questions here, so every question takes its default, and nothing is installed.");
    }

    heading("Where FaceShip goes");
    let (root, unpack, remember) = place(args, &ask)?;
    println!("Folder: {}", root.display());

    heading("Your game");
    let game = find_game(args, &ask, &root)?;
    let key = match &game {
        Game::Image(image) => key_for(image, args, &ask)?,
        Game::Folder(_) => None,
    };

    heading("What building needs");
    let installs = plan_installs(&ask)?.list;

    heading("Optional parts");
    let options = build_options(args)?;
    let had_choices = Choices::path(&root).is_file();
    let (mut choices, mut wanted, mut changed) =
        build::settle(&root, &options, ask.can, &mut std::io::stdin().lock(), &mut std::io::stdout(), &sb4_hd::choices::nvidia_card);
    if had_choices && !changed {
        // Chosen at an earlier setup: kept, unless the player wants to change them (to add the
        // HD texture pack, say).
        println!("As chosen before (kept in hd/choices.txt).");
        if ask.yes("Change which optional parts are built?", false) {
            let parts: Vec<Part> = Part::ALL.into_iter().filter(|part| build::KITS || !part.is_kit()).collect();
            for (part, on) in build::ask(&parts, &wanted, &mut std::io::stdin().lock(), &mut std::io::stdout()) {
                choices.set(part, on);
            }
            wanted = choices.wanted(&root, sb4_hd::choices::nvidia_card());
            changed = true;
        }
    } else if !changed {
        let parts: Vec<String> = Part::ALL
            .into_iter()
            .filter(|part| build::KITS || !part.is_kit())
            .map(|part| format!("{}: {}", part.title(), if wanted.get(part) { "yes" } else { "no" }))
            .collect();
        println!("Built as they come: {}.", parts.join("; "));
    }
    let shortcuts = cfg!(windows) && !args.flags.contains_key("no-shortcuts") && ask.yes("Put FaceShip on the desktop and in the Start menu?", true);

    // Room for all of it, before any of it starts.
    let mut need = build::needed_gb(&root, &wanted);
    if !matches!(&game, Game::Folder(dir) if dir.starts_with(root.join("extracted"))) {
        need += GAME_GB;
    }
    need += installs.iter().map(Install::gb).sum::<f64>();
    if installs.iter().any(Install::is_microsoft) {
        need += build_tools_gb(&root);
    }
    if let Some(free) = build::free_space_gb(&root)
        && free < need
    {
        return Err(format!(
            "there is not enough room on the drive: {free:.1} GB free, and this needs about {need:.1} GB. Free some space, or choose a folder on another drive, and run setup again"
        )
        .into());
    }

    println!();
    say("That is all the questions. The rest works on its own.");
    std::fs::create_dir_all(&root)?;

    if !installs.is_empty() {
        heading("Installing what building needs");
        for install in &installs {
            install.run(&root)?;
        }
    }
    check_rust()?;

    if unpack {
        heading("FaceShip's source");
        unpack_source(&root)?;
        if remember {
            remember_folder(&root);
        }
    }
    if changed && let Err(e) = choices.write(&root) {
        println!("note: your choices could not be kept ({e}); the build asks again");
    }

    heading("The game's files");
    let folder = put_game(&root, &game, key.as_ref())?;

    heading("Building");
    build::build(&root, &folder, &options)?;

    if shortcuts {
        add_shortcuts(&root);
    }
    heading("Done");
    let launcher = launcher_path(&root);
    let later = if cfg!(windows) && shortcuts {
        "the FaceShip shortcut on the desktop or in the Start menu, or "
    } else if cfg!(target_os = "linux") && !args.flags.contains_key("no-desktop") {
        "FaceShip Launcher in the desktop's app menu, or "
    } else {
        ""
    };
    println!("To play later, start {later}{}", launcher.display());
    say(
        "To update FaceShip, run a newer setup program and choose this folder: it keeps your game's files, your choices \
         and the HD pack. To add or leave out an optional part, run this one again and change them.",
    );
    if let Some(missing) = missing_to_play(&root) {
        say(&format!("The launcher is not started: {missing}"));
    } else if launcher.exists() && !args.flags.contains_key("no-start") {
        match start_launcher(&launcher, &root) {
            Ok(()) => say("The launcher is starting: choose your controls there and press Play."),
            Err(e) => println!("note: the launcher could not be started ({e}); start it from {}", launcher.display()),
        }
    }
    Ok(())
}

/// The program that plays: the launcher, or on macOS the app the build makes (the launcher and
/// the game in one).
pub(crate) fn launcher_path(root: &Path) -> PathBuf {
    let release = root.join("target").join("release");
    let app = release.join("FaceShip.app");
    if cfg!(target_os = "macos") && app.is_dir() {
        return app;
    }
    release.join(format!("sb4-launcher{}", std::env::consts::EXE_SUFFIX))
}

/// Waits for Enter where a person started this program with nothing, so that the window it opened
/// does not close before what it says is read.
pub fn pause() {
    if build::on_a_terminal() {
        print!("\nPress Enter to finish.");
        let _ = std::io::stdout().flush();
        let _ = std::io::stdin().lock().read_line(&mut String::new());
    }
}

// ---------------------------------------------------------------------------------------------
// Where FaceShip goes
// ---------------------------------------------------------------------------------------------

/// The folder FaceShip goes in, whether this program's source is to be unpacked there, and
/// whether the folder was chosen here (and so is remembered for the next setup).
fn place(args: &Args, ask: &Ask) -> AnyResult<(PathBuf, bool, bool)> {
    if SOURCE.is_none() {
        if args.flags.contains_key("out") {
            return Err("--out is for the setup program: a checkout is built where it is".into());
        }
        let root = checkout_root()?;
        println!("This checkout's own source is built.");
        return Ok((root, false, false));
    }
    let (chosen, remember) = match args.flags.get("out") {
        Some(dir) => (absolute(Path::new(dir)), false),
        None => {
            let suggested = suggested_folder();
            let typed = ask.line(&format!("FaceShip goes in {}.\nPress Enter for that, or type (or drag in) another folder:", suggested.display()));
            match typed {
                Some(typed) if !typed.is_empty() => (absolute(Path::new(&unquote(&typed))), true),
                _ => (suggested, ask.can),
            }
        }
    };
    let (root, unpack) = resolve_folder(&chosen)?;
    if !unpack {
        println!("That is a git checkout of FaceShip: its own source is built, and nothing is unpacked into it.");
        return Ok((root, false, false));
    }
    Ok((root, true, remember))
}

/// FaceShip's name as its folder and its shortcuts have it.
const NAME: &str = "FaceShip";
/// What FaceShip was called until version 1.0.0: its folder and its shortcuts had this name.
const OLD_NAME: &str = "Starship";
/// How the trial builds of 1.0.1 wrote the name. Where file names tell capitals apart (Linux), a
/// folder of that name is another folder than `NAME`'s, and a copy in it is looked for too.
const TRIAL_NAME: &str = "Faceship";

/// Where FaceShip goes unless the player says otherwise: beside this program when it is in a
/// FaceShip folder already, else where the last setup put it, else where one is in the home folder
/// under one of its names, else FaceShip in the home folder.
pub(crate) fn suggested_folder() -> PathBuf {
    suggested_in(program_folder(), remembered_folder(), &home())
}

/// The folder a player sees this program in: its own, or, for the setup program of macOS, which
/// is an app (`<folder>/FaceShip Setup.app/Contents/MacOS/<program>`), the folder the app is in.
pub(crate) fn program_folder() -> Option<PathBuf> {
    let exe = std::env::current_exe().ok()?;
    #[cfg(target_os = "linux")]
    if let (Some(image), Some(appdir)) = (std::env::var_os("APPIMAGE"), std::env::var_os("APPDIR")) {
        if let Some(parent) = outer_appimage_folder(&exe, Path::new(&image), Path::new(&appdir)) {
            return Some(parent);
        }
    }
    folder_of_program(&exe)
}

#[cfg(any(target_os = "linux", test))]
fn outer_appimage_folder(exe: &Path, image: &Path, appdir: &Path) -> Option<PathBuf> {
    // The inner executable lives in the mount or extraction directory, not beside the user’s copy.
    if image.is_absolute() && image.is_file() && appdir.is_absolute() &&
        appdir != Path::new("/") && exe.starts_with(appdir) && !image.starts_with(appdir)
    {
        return image.parent().map(Path::to_path_buf);
    }
    None
}

fn folder_of_program(exe: &Path) -> Option<PathBuf> {
    let dir = exe.parent()?;
    let app = dir.parent().and_then(Path::parent).filter(|app| dir.ends_with("Contents/MacOS") && app.extension().is_some_and(|ext| ext == "app"));
    Some(app.and_then(Path::parent).unwrap_or(dir).to_path_buf())
}

/// [`suggested_folder`] with the places it looks at given: the folder of this program, the one
/// the last setup remembered, and the home folder.
fn suggested_in(here: Option<PathBuf>, remembered: Option<PathBuf>, home: &Path) -> PathBuf {
    here.filter(|dir| is_install(dir))
        .or_else(|| remembered.filter(|dir| is_install(dir)))
        .or_else(|| copy_in(home))
        .unwrap_or_else(|| home.join(NAME))
}

/// The copy of FaceShip that `dir` holds under one of its names: today's first, then the trial
/// builds', then version 1.0.0's.
fn copy_in(dir: &Path) -> Option<PathBuf> {
    [NAME, TRIAL_NAME, OLD_NAME].iter().map(|name| dir.join(name)).find(|copy| is_install(copy))
}

/// The folder FaceShip really goes in for a chosen one, and whether the source is unpacked there
/// (not into a git checkout of FaceShip, which is built as it is). A folder with other things in
/// it gets FaceShip in a folder of its own (the one already there, if it is there under an older
/// name).
pub(crate) fn resolve_folder(chosen: &Path) -> Result<(PathBuf, bool), String> {
    let mut root = chosen.to_path_buf();
    if root.join(".git").exists() && is_checkout(&root) {
        return Ok((root, false));
    }
    // Litter, and the log of a setup that stopped before it unpacked anything, leave a folder
    // empty.
    let full = |dir: &Path| {
        dir.is_dir()
            && !is_install(dir)
            && std::fs::read_dir(dir).is_ok_and(|entries| entries.flatten().any(|entry| {
                let name = entry.file_name();
                !LEFT_BY_SETUP.iter().any(|left| name == *left) && !LITTER.iter().any(|litter| name == *litter)
            }))
    };
    if full(&root) {
        root = copy_in(&root).unwrap_or_else(|| root.join(NAME));
        if full(&root) {
            return Err(format!("{} has other things in it: choose another folder", root.display()));
        }
    }
    if root.is_file() {
        return Err(format!("{} is a file, not a folder: choose a folder for FaceShip", root.display()));
    }
    Ok((root, true))
}

/// A folder FaceShip was put in before, by setup (even an unpacking that was stopped) or as a
/// checkout.
pub(crate) fn is_install(dir: &Path) -> bool {
    is_checkout(dir) || dir.join(MANIFEST).is_file()
}

fn home() -> PathBuf {
    let var = if cfg!(windows) { "USERPROFILE" } else { "HOME" };
    std::env::var_os(var).map(PathBuf::from).unwrap_or_else(|| PathBuf::from("."))
}

/// The file where setup keeps the folder it put FaceShip in, beside the settings.
fn remembered_file() -> Option<PathBuf> {
    let dir = if cfg!(windows) {
        PathBuf::from(std::env::var_os("APPDATA")?)
    } else if cfg!(target_os = "macos") {
        home().join("Library").join("Application Support")
    } else {
        std::env::var_os("XDG_CONFIG_HOME").map(PathBuf::from).unwrap_or_else(|| home().join(".config"))
    };
    Some(dir.join("sb4-recomp").join("setup-folder.txt"))
}

fn remembered_folder() -> Option<PathBuf> {
    let text = std::fs::read_to_string(remembered_file()?).ok()?;
    Some(PathBuf::from(text.trim())).filter(|p| p.is_absolute())
}

pub(crate) fn remember_folder(root: &Path) {
    if let Some(file) = remembered_file() {
        let _ = file.parent().map(std::fs::create_dir_all);
        let _ = std::fs::write(file, root.to_string_lossy().as_bytes());
    }
}

fn absolute(path: &Path) -> PathBuf {
    let path = match path.strip_prefix("~") {
        Ok(rest) if !cfg!(windows) => home().join(rest),
        _ => path.to_path_buf(),
    };
    std::path::absolute(&path).unwrap_or(path)
}

/// A path as a terminal pastes it when a file is dragged in: in quotes (Windows, and macOS for
/// some names), with `& ` before it (PowerShell), or with its spaces and signs escaped by
/// backslashes (macOS and Linux terminals).
fn unquote(typed: &str) -> String {
    let mut text = typed.trim();
    if let Some(rest) = text.strip_prefix("& ") {
        text = rest.trim();
    }
    for quote in ['"', '\''] {
        if text.len() >= 2 && text.starts_with(quote) && text.ends_with(quote) {
            return text[1..text.len() - 1].to_string();
        }
    }
    if cfg!(windows) {
        return text.to_string();
    }
    let mut out = String::with_capacity(text.len());
    let mut chars = text.chars();
    while let Some(c) = chars.next() {
        match c {
            '\\' => out.extend(chars.next()),
            c => out.push(c),
        }
    }
    out
}

// ---------------------------------------------------------------------------------------------
// The game
// ---------------------------------------------------------------------------------------------

/// What `path` is, as a copy of this game: an error that says why when it is not one.
pub(crate) fn identify(path: &Path) -> Result<Game, String> {
    if path.is_dir() {
        let dir = [path.to_path_buf(), path.join("DATA")]
            .into_iter()
            .find(|dir| dir.join("sys").join("main.dol").is_file() && dir.join("sys").join("boot.bin").is_file())
            .ok_or_else(|| format!("{} is not an extracted game folder (it has no sys/main.dol)", path.display()))?;
        let mut id = [0u8; 6];
        std::fs::File::open(dir.join("sys").join("boot.bin"))
            .and_then(|mut f| f.read_exact(&mut id))
            .map_err(|e| format!("{}: {e}", dir.display()))?;
        require_game(&String::from_utf8_lossy(&id), &path.display().to_string()).map_err(|e| e.to_string())?;
        return Ok(Game::Folder(dir));
    }
    if !path.is_file() {
        return Err(format!("{} was not found", path.display()));
    }
    let mut image = open_image(path).map_err(|e| format!("{} can't be read as a disc image: {e}", path.display()))?;
    let header = DiscHeader::read(image.as_mut()).map_err(|e| format!("{} can't be read as a disc image: {e}", path.display()))?;
    require_game(&header.game_id, &path.display().to_string()).map_err(|e| e.to_string())?;
    Ok(Game::Image(path.to_path_buf()))
}

/// Copies of the game where a player keeps such things: beside this program, in the folder it
/// was started from, and in Downloads, the desktop, Documents and the home folder (not below them).
pub(crate) fn found_games() -> Vec<PathBuf> {
    let mut places: Vec<PathBuf> = Vec::new();
    places.extend(program_folder());
    places.extend(std::env::current_dir().ok());
    let home = home();
    places.extend(["Downloads", "Desktop", "Documents"].iter().map(|name| home.join(name)));
    places.push(home);
    let mut seen = BTreeSet::new();
    let mut found = Vec::new();
    for place in places {
        if !seen.insert(place.clone()) {
            continue;
        }
        let Ok(entries) = std::fs::read_dir(&place) else { continue };
        for entry in entries.flatten() {
            let path = entry.path();
            let image = path.is_file()
                && path.extension().and_then(|e| e.to_str()).is_some_and(|e| IMAGE_EXTENSIONS.iter().any(|known| e.eq_ignore_ascii_case(known)));
            let folder = path.is_dir() && (path.join("sys").join("boot.bin").is_file() || path.join("DATA").join("sys").join("boot.bin").is_file());
            if (image || folder) && identify(&path).is_ok() && !found.contains(&path) {
                found.push(path);
            }
        }
    }
    found
}

/// The game's files where setup puts them in `root`, as setup put them or as Dolphin did (`DATA`).
pub(crate) fn extracted_game(root: &Path) -> Option<PathBuf> {
    let have = root.join("extracted");
    match identify(&have) {
        Ok(Game::Folder(dir)) if dir.starts_with(&have) => Some(dir),
        _ => None,
    }
}

fn find_game(args: &Args, ask: &Ask, root: &Path) -> AnyResult<Game> {
    if let Some(dir) = extracted_game(root) {
        println!("Your game's files are in {} already.", root.join("extracted").display());
        return Ok(Game::Folder(dir));
    }
    if let Some(given) = args.positional.first() {
        let game = identify(&absolute(Path::new(given)))?;
        println!("The game: {given}");
        return Ok(game);
    }
    let found = found_games();
    match found.len() {
        0 => {}
        1 => {
            if ask.yes(&format!("Found your game: {}\nUse it?", found[0].display()), true) {
                return Ok(identify(&found[0])?);
            }
        }
        _ => {
            println!("Found these copies of the game:");
            for (i, path) in found.iter().enumerate() {
                println!("  {}. {}", i + 1, path.display());
            }
            loop {
                let Some(answer) = ask.line("Which one? Type its number (Enter for 1, or 0 for another):") else { return Ok(identify(&found[0])?) };
                match answer.parse::<usize>() {
                    _ if answer.is_empty() => return Ok(identify(&found[0])?),
                    Ok(0) => break,
                    Ok(n) if n <= found.len() => return Ok(identify(&found[n - 1])?),
                    _ => println!("Please type a number from 0 to {}.", found.len()),
                }
            }
        }
    }
    if found.is_empty() {
        say("No copy of the game was found beside this program or in your Downloads, Desktop or Documents.");
    }
    loop {
        let question = "Drag your disc image (ISO, WBFS, CISO, WIA or RVZ) or extracted game folder into this window, then press Enter:";
        let Some(typed) = ask.line(question) else {
            // By this program's own file name: a player of a release has no `sb4`.
            let program = std::env::current_exe().ok().and_then(|exe| exe.file_name().map(|name| name.to_string_lossy().into_owned())).unwrap_or_else(|| "sb4".into());
            return Err(format!("no copy of the game was found: put your disc image beside this program and run it again, or start it from a terminal as `{program} setup <disc image>`").into());
        };
        if typed.is_empty() {
            return Err("setup stopped: no game was given".into());
        }
        match identify(&absolute(Path::new(&unquote(&typed)))) {
            Ok(game) => return Ok(game),
            Err(e) => println!("{e}. Try again, or press Enter alone to stop."),
        }
    }
}

/// Whether `key` opens the image's game partition: opening it checks the decrypted data against
/// the partition's own header, so a wrong key is told at once, not half way through extracting.
fn key_opens(image: &Path, key: &[u8; 16]) -> bool {
    let check = || -> Result<(), sb4_disc::Error> {
        let mut disc = open_image(image)?;
        let header = DiscHeader::read(disc.as_mut())?;
        let entries = read_partition_table(disc.as_mut())?;
        let entry = entries
            .iter()
            .find(|entry| entry.kind == PartitionKind::Data)
            .ok_or_else(|| sb4_disc::Error::Format("no game data partition".into()))?;
        let info = PartitionInfo::read(disc.as_mut(), *entry)?;
        PartitionReader::open(disc.as_mut(), &header, &info, Some(key))?;
        Ok(())
    };
    check().is_ok()
}

/// What to do about an encrypted image with no key.
const NO_KEY: &str = "this disc image is encrypted and needs the Wii's common key, which FaceShip does not include. Put the key file \
    beside the image (with \"key\" in its name) and run setup again, or give it as --common-key <file>. Or make an RVZ \
    image of the game with Dolphin (right-click it, Convert File): an RVZ image needs no key";

/// Whether an image keeps the game encrypted (ISO, WBFS, CISO), and so needs the common key.
pub(crate) fn needs_key(image: &Path) -> AnyResult<bool> {
    let mut disc = open_image(image)?;
    let header = DiscHeader::read(disc.as_mut())?;
    Ok(!header.encryption_disabled && !disc.keeps_decrypted())
}

/// A key file beside the image or this program: a small file with "key" in its name that opens
/// the disc.
pub(crate) fn find_key_file(image: &Path) -> Option<PathBuf> {
    let mut places: Vec<PathBuf> = image.parent().map(Path::to_path_buf).into_iter().collect();
    places.extend(program_folder());
    for place in places {
        let Ok(entries) = std::fs::read_dir(&place) else { continue };
        for entry in entries.flatten() {
            let path = entry.path();
            let name = entry.file_name().to_string_lossy().to_ascii_lowercase();
            let small = entry.metadata().is_ok_and(|m| m.is_file() && m.len() <= 128);
            if small
                && name.contains("key")
                && let Ok(key) = load_key_file(&path)
                && key_opens(image, &key)
            {
                return Some(path);
            }
        }
    }
    None
}

/// Whether the key in `file` opens the image: an error that says why not.
pub(crate) fn check_key_file(image: &Path, file: &Path) -> Result<(), String> {
    match load_key_file(file) {
        Ok(key) if key_opens(image, &key) => Ok(()),
        Ok(_) => Err("that key does not open this disc image: it is not the Wii's common key".into()),
        Err(e) => Err(format!("that key file can't be used: {e}")),
    }
}

/// The Wii's common key, for an image that keeps the game encrypted (ISO, WBFS, CISO): given,
/// found beside the image or this program (a small file with "key" in its name that opens the
/// disc), or dragged in.
fn key_for(image: &Path, args: &Args, ask: &Ask) -> AnyResult<Option<[u8; 16]>> {
    if !needs_key(image)? {
        return Ok(None);
    }
    if let Some(file) = args.flags.get("common-key") {
        let key = load_key_file(Path::new(file))?;
        if !key_opens(image, &key) {
            return Err(format!("the key in {file} does not open this disc image: it is not the Wii's common key").into());
        }
        return Ok(Some(key));
    }
    if let Some(path) = find_key_file(image) {
        println!("The common key: {}", path.display());
        return Ok(Some(load_key_file(&path)?));
    }
    say(
        "This disc image keeps the game encrypted, so reading it needs the Wii's common key, which FaceShip does not \
         include. (An RVZ or WIA image made with Dolphin needs no key.)",
    );
    loop {
        let Some(typed) = ask.line("Drag the key file (16 bytes, or 32 hex digits in a text file) into this window, then press Enter:") else {
            return Err(NO_KEY.into());
        };
        if typed.is_empty() {
            return Err(NO_KEY.into());
        }
        let file = absolute(Path::new(&unquote(&typed)));
        match check_key_file(image, &file) {
            Ok(()) => return Ok(Some(load_key_file(&file)?)),
            Err(e) => println!("T{}. Try again, or press Enter alone to stop.", e.strip_prefix('t').unwrap_or(&e)),
        }
    }
}

/// Puts the game's files in `<root>/extracted`, from the image or the folder: built in a
/// `.partial` folder first, which becomes `extracted` once whole.
fn put_game(root: &Path, game: &Game, key: Option<&[u8; 16]>) -> AnyResult<PathBuf> {
    let dest = root.join("extracted");
    if let Game::Folder(dir) = game
        && dir.starts_with(&dest)
    {
        println!("Already there.");
        return Ok(dir.clone());
    }
    if dest.exists() {
        // Something that is not a whole game folder: kept, under another name.
        let empty = std::fs::read_dir(&dest).is_ok_and(|mut d| d.next().is_none());
        if empty {
            std::fs::remove_dir(&dest)?;
        } else {
            let aside = (1..).map(|n| root.join(format!("extracted.old-{n}"))).find(|p| !p.exists()).expect("a free name");
            std::fs::rename(&dest, &aside)?;
            println!("{} was not a whole game folder: it is kept as {} (yours to delete).", dest.display(), aside.display());
        }
    }
    let partial = root.join("extracted.partial");
    let marker = partial.join(".sb4-setup-partial");
    if partial.exists() {
        let ours = marker.is_file() || std::fs::read_dir(&partial).is_ok_and(|mut d| d.next().is_none());
        if !ours {
            return Err(format!("{} is in the way: move or remove it, and run setup again", partial.display()).into());
        }
        std::fs::remove_dir_all(&partial)?;
    }
    std::fs::create_dir_all(&partial)?;
    std::fs::write(&marker, b"")?;
    let mut shown = usize::MAX;
    let mut progress = |done: usize, total: usize| {
        let percent = (done * 100).checked_div(total).unwrap_or(100);
        if percent / 5 != shown {
            shown = percent / 5;
            print!("\r  {percent}%");
            let _ = std::io::stdout().flush();
        }
    };
    match game {
        Game::Image(image) => {
            println!("Extracting {} ...", image.display());
            sb4_disc::extract_image(image, key, &partial, |done, total, _| {
                progress(done, total);
                Ok(())
            })?;
        }
        Game::Folder(dir) => {
            println!("Copying {} ...", dir.display());
            let mut files = Vec::new();
            list_files(dir, &mut files)?;
            for (i, file) in files.iter().enumerate() {
                let to = partial.join(file.strip_prefix(dir)?);
                if let Some(parent) = to.parent() {
                    std::fs::create_dir_all(parent)?;
                }
                std::fs::copy(file, &to).map_err(|e| sb4_kits::net::file_error(&to, &e))?;
                progress(i + 1, files.len());
            }
        }
    }
    println!();
    std::fs::remove_file(&marker)?;
    std::fs::rename(&partial, &dest)?;
    println!("The game's files are in {}.", dest.display());
    Ok(dest)
}

fn list_files(dir: &Path, out: &mut Vec<PathBuf>) -> std::io::Result<()> {
    for entry in std::fs::read_dir(dir)? {
        let entry = entry?;
        if entry.file_type()?.is_dir() {
            list_files(&entry.path(), out)?;
        } else {
            out.push(entry.path());
        }
    }
    Ok(())
}

// ---------------------------------------------------------------------------------------------
// What building needs
// ---------------------------------------------------------------------------------------------

/// What building needs that is missing: the installs, and what the player is told besides.
pub(crate) struct Needs {
    pub list: Vec<Install>,
    #[cfg_attr(not(feature = "gui"), allow(dead_code))]
    pub notes: Vec<String>,
}

/// What is missing for the build, each install asked about now and done once every question is
/// answered. A missing part that nobody agrees to install stops setup here, before anything is
/// done, where the build could not go without it.
fn plan_installs(ask: &Ask) -> AnyResult<Needs> {
    let mut needs = Needs { list: Vec::new(), notes: Vec::new() };
    #[cfg(windows)]
    needs.list.extend(plan_build_tools(ask)?);
    #[cfg(target_os = "linux")]
    plan_linux(ask, &mut needs)?;
    #[cfg(target_os = "macos")]
    plan_mac(ask, &mut needs)?;
    needs.list.extend(plan_rust(ask)?);
    Ok(needs)
}

/// What building needs that is missing, as setup's window shows it before Install is pressed
/// (which agrees to them): an error when something is missing that setup cannot install.
#[cfg(feature = "gui")]
pub(crate) fn planned_installs() -> AnyResult<Needs> {
    plan_installs(&Ask { can: false, agreed: true })
}

impl Needs {
    /// Each install as setup's window lists it: its words, whether it accepts Microsoft's licence,
    /// and the room it takes where FaceShip goes, in gigabytes.
    #[cfg(feature = "gui")]
    pub(crate) fn listed(&self) -> Vec<(String, bool, f64)> {
        // Linux, where the system's package for SDL 3 is asked for too: the download is then what
        // is done if that package does not give it, and is said so (not as a second SDL 3, with
        // no password, under one with a password).
        #[cfg(target_os = "linux")]
        let packaged_sdl = self.list.iter().any(|install| matches!(install, Install::Packages { commands, .. } if commands.iter().any(|(want, _)| *want == crate::linux::Want::Sdl)));
        self.list
            .iter()
            .map(|install| {
                let words = match install {
                    #[cfg(target_os = "linux")]
                    Install::Sdl if packaged_sdl => "Debian's SDL 3 where that package does not give it (under 1 MB, no password)".to_string(),
                    other => other.describe(),
                };
                (words, install.is_microsoft(), install.gb())
            })
            .collect()
    }
}

/// What Microsoft's C++ tools take, in gigabytes, as `Install::describe` says it.
#[cfg(windows)]
const BUILD_TOOLS_GB: f64 = 5.0;

/// What Microsoft's C++ tools take of the drive that holds `root`. They go where Visual Studio
/// does, on the system's drive, wherever FaceShip goes: they count where that is the same drive.
pub(crate) fn build_tools_gb(root: &Path) -> f64 {
    #[cfg(windows)]
    {
        let system = std::env::var_os("ProgramFiles(x86)").or_else(|| std::env::var_os("SystemDrive")).map(PathBuf::from);
        if let (Some(here), Some(there)) = (drive_of(root), system.as_deref().and_then(drive_of))
            && here == there
        {
            return BUILD_TOOLS_GB;
        }
    }
    let _ = root;
    0.0
}

/// The letter of the drive a path is on.
#[cfg(windows)]
fn drive_of(path: &Path) -> Option<u8> {
    use std::path::{Component, Prefix};
    match std::path::absolute(path).ok()?.components().next()? {
        Component::Prefix(prefix) => match prefix.kind() {
            Prefix::Disk(letter) | Prefix::VerbatimDisk(letter) => Some(letter.to_ascii_uppercase()),
            _ => None,
        },
        _ => None,
    }
}

impl Install {
    /// What this install is, in a few words, with its size.
    #[cfg_attr(not(feature = "gui"), allow(dead_code))]
    pub(crate) fn describe(&self) -> String {
        match self {
            #[cfg(windows)]
            Install::BuildTools => "Microsoft's C++ build tools (about 5 GB)".into(),
            #[cfg(windows)]
            Install::CppIntoVisualStudio { .. } => "the C++ tools for your Visual Studio (or Microsoft's Build Tools, about 5 GB, where they cannot be added to it)".into(),
            #[cfg(target_os = "linux")]
            Install::Packages { commands, .. } => format!("the system's package for {} (with your password)", commands.iter().map(|(want, _)| want.name()).collect::<Vec<_>>().join(" and ")),
            #[cfg(target_os = "linux")]
            Install::Toolchain => format!("a C toolchain, Zig (about {} MB, no password)", crate::toolchain::download_mb()),
            #[cfg(target_os = "linux")]
            Install::Sdl => "SDL 3 (under 1 MB, no password)".into(),
            #[cfg(target_os = "macos")]
            Install::AppleTools => "Apple's command line tools (about 1 GB, macOS installs them)".into(),
            #[cfg(target_os = "macos")]
            Install::MacLibs { moltenvk, sdl } => {
                let parts: Vec<&str> = [(*moltenvk, "MoltenVK (about 60 MB)"), (*sdl, "SDL 3 (about 29 MB)")].iter().filter(|(on, _)| *on).map(|(_, name)| *name).collect();
                parts.join(" and ")
            }
            Install::Rust => "Rust (about 1 GB)".into(),
            Install::RustUpdate { .. } => "a newer Rust".into(),
        }
    }

    /// What this takes on the drive FaceShip goes on, in gigabytes, with a margin. Microsoft's
    /// tools go on the system's drive, which may be another: see `build_tools_gb`.
    pub(crate) fn gb(&self) -> f64 {
        match self {
            Install::Rust => RUST_GB,
            #[cfg(target_os = "linux")]
            Install::Toolchain => crate::toolchain::DISK_GB + 0.1,
            #[cfg(target_os = "macos")]
            Install::AppleTools => 1.5,
            #[cfg(target_os = "macos")]
            Install::MacLibs { .. } => 0.3,
            _ => 0.0,
        }
    }

    /// Whether this is Microsoft's: installing it accepts Microsoft's licence, and it goes on
    /// the system's drive.
    pub(crate) fn is_microsoft(&self) -> bool {
        #[cfg(windows)]
        if matches!(self, Install::BuildTools | Install::CppIntoVisualStudio { .. }) {
            return true;
        }
        false
    }
}

impl Install {
    fn run(&self, root: &Path) -> AnyResult<()> {
        let _ = root;
        match self {
            #[cfg(windows)]
            Install::BuildTools => {
                // Through winget where it is there and does it; where it is not (a Windows
                // without the Store's programs), or leaves the tools out, by Microsoft's own
                // installer, which is what winget runs.
                let status = command("winget")
                    .args(["install", "--id", "Microsoft.VisualStudio.2022.BuildTools", "--exact", "--source", "winget"])
                    .args(["--accept-package-agreements", "--accept-source-agreements", "--override", BUILD_TOOLS_WORKLOAD])
                    .status();
                // (Where winget could not even start, nothing of Microsoft's is at work for it:
                // no waiting for an installer then.)
                let (started, how) = match status {
                    Ok(status) if status.success() => (true, Ended::Done),
                    Ok(status) => {
                        println!("winget stopped ({status}).");
                        (true, winget_ended(status.code()))
                    }
                    Err(e) => {
                        println!("winget could not start ({e}).");
                        (false, Ended::Failed)
                    }
                };
                // A cancel, or another install in the way, where winget says which: said as it
                // is, with no second installer.
                if let Some(why) = stopped_by(how) {
                    return Err(why.into());
                }
                let mut restart = how == Ended::RestartFirst;
                if !(if started { cpp_tools_once_installed() } else { msvc_found() }) {
                    restart |= build_tools_by_installer(None)?;
                }
                if !cpp_tools_once_installed() {
                    return Err(format!("the C++ build tools were not installed{}. {}", restart_first(restart), cpp_by_hand()).into());
                }
                if restart {
                    println!("{RESTART_NOTE}");
                }
                println!("Microsoft C++ build tools: installed.");
            }
            #[cfg(windows)]
            Install::CppIntoVisualStudio { path, workload } => {
                let status = command(vs_installer_dir().join("setup.exe"))
                    .args(["modify", "--installPath", path, "--add", workload, "--includeRecommended", "--passive", "--norestart"])
                    .status();
                let started = status.is_ok();
                let how = match status {
                    Ok(status) => ended(status.code()),
                    Err(e) => {
                        println!("The Visual Studio Installer could not start ({e}).");
                        Ended::Failed
                    }
                };
                // Cancelled, or not started because its window is open: said as it is, with
                // no second installer and no waiting for one that is not at work.
                if let Some(why) = stopped_by(how) {
                    return Err(why.into());
                }
                let mut restart = how == Ended::RestartFirst;
                // (Its installer hands the work to a process with the administrator's rights
                // and may be back before that is done: asked at once, the tools were "not
                // added" while they were still coming.)
                if !(if started { cpp_tools_once_installed() } else { msvc_found() }) {
                    // It did not add them: Microsoft's installer of the Build Tools, which
                    // changes the Build Tools that are there, or puts them beside another
                    // Visual Studio.
                    println!("The Visual Studio Installer did not add the C++ tools: trying Microsoft's installer of the Build Tools.");
                    let its_own = (*workload == BUILD_TOOLS_CPP).then_some(path.as_str());
                    restart |= build_tools_by_installer(its_own)?;
                }
                if !cpp_tools_once_installed() {
                    return Err(format!("the C++ tools were not added to Visual Studio{}. {}", restart_first(restart), cpp_by_hand()).into());
                }
                if restart {
                    println!("{RESTART_NOTE}");
                }
                println!("Microsoft C++ build tools: added.");
            }
            #[cfg(target_os = "linux")]
            Install::Packages { commands, elevate } => {
                let failed = crate::linux::run_packages(commands, *elevate);
                if !failed.is_empty() {
                    say(&format!(
                        "{} could not be installed from the system's packages (a refused password, no network, or no such package here). The build goes on: what FaceShip can download itself it does, and what is still missing is said at the end.",
                        failed.join(" and ")
                    ));
                }
            }
            #[cfg(target_os = "linux")]
            Install::Toolchain => {
                crate::toolchain::install(root)?;
            }
            #[cfg(target_os = "linux")]
            Install::Sdl => {
                // A package may have given it by now; else Debian's, kept in sdl/ and put beside the
                // programs once they are built. It is for running, not for building: a download that
                // fails does not stop the build, and the end says what is missing.
                if !crate::libs::system_sdl_version().is_some_and(|version| version >= crate::libs::SDL_OLDEST) {
                    match crate::libs::linux_sdl(&root.join("sdl")) {
                        Ok(library) => {
                            if let Err(e) = crate::libs::sdl_loads(&library) {
                                say(&format!("SDL 3 was fetched but does not load on this system ({e}). {}. The build goes on.", crate::libs::sdl_load_hint(&e)));
                            }
                        }
                        Err(e) => say(&format!("SDL 3 could not be fetched ({e}). The build goes on, and the game does not start until SDL 3 is installed.")),
                    }
                }
            }
            #[cfg(target_os = "macos")]
            Install::AppleTools => install_apple_tools()?,
            #[cfg(target_os = "macos")]
            Install::MacLibs { moltenvk, sdl } => {
                // For running, not for building: a download that fails does not stop the build,
                // and the end says what is missing.
                let cache = root.join("sdl");
                if *moltenvk
                    && let Err(e) = crate::libs::mac_moltenvk(&cache)
                {
                    say(&format!("MoltenVK could not be fetched ({e}). The build goes on, and the game does not start until MoltenVK is installed (`brew install molten-vk`)."));
                }
                if *sdl
                    && let Err(e) = crate::libs::mac_sdl(&cache)
                {
                    say(&format!("SDL 3 could not be fetched ({e}). The build goes on without it."));
                }
            }
            Install::Rust => install_rust()?,
            Install::RustUpdate { rustup } => {
                let ok = command(rustup).args(["update", "stable"]).status().is_ok_and(|s| s.success());
                if !ok {
                    return Err("`rustup update stable` did not succeed: run it in a terminal, then run setup again".into());
                }
            }
        }
        Ok(())
    }
}

/// The host's name for rustup's installer.
fn rustup_target() -> Option<&'static str> {
    Some(match (std::env::consts::OS, std::env::consts::ARCH) {
        ("windows", "x86_64") => "x86_64-pc-windows-msvc",
        ("windows", "aarch64") => "aarch64-pc-windows-msvc",
        ("linux", "x86_64") => "x86_64-unknown-linux-gnu",
        ("linux", "aarch64") => "aarch64-unknown-linux-gnu",
        ("macos", "aarch64") => "aarch64-apple-darwin",
        ("macos", "x86_64") => "x86_64-apple-darwin",
        _ => return None,
    })
}

/// The checksum a `.sha256` file gives (its first word), when it is one.
fn sha256_in(text: &str) -> Option<String> {
    let word = text.split_whitespace().next()?.to_ascii_lowercase();
    (word.len() == 64 && word.bytes().all(|b| b.is_ascii_hexdigit())).then_some(word)
}

/// A program of Rust's: in rustup's own folder (`~/.cargo/bin`) first, which is the one builds
/// use (it is put first on their path), else on the path.
fn rust_program(name: &str) -> Option<PathBuf> {
    let home = std::env::var_os("CARGO_HOME").map(PathBuf::from).unwrap_or_else(|| home().join(".cargo"));
    build::find_on_path(name, Some(home.join("bin").as_os_str())).or_else(|| build::find_on_path(name, std::env::var_os("PATH").as_deref()))
}

fn installed_rust() -> Option<RustVersion> {
    let out = command(rust_program("rustc")?).arg("--version").output().ok()?;
    build::rust_version(&String::from_utf8_lossy(&out.stdout))
}

fn plan_rust(ask: &Ask) -> AnyResult<Option<Install>> {
    let oldest = oldest_rust_text();
    if build::cargo_found() {
        let Some(version) = installed_rust().filter(|version| *version < OLDEST_RUST) else {
            println!("Rust: found.");
            return Ok(None);
        };
        println!("Rust {} is here, and FaceShip needs {oldest} or newer.", build::rust_version_text(version));
        let Some(rustup) = rust_program("rustup") else {
            say(&format!(
                "This Rust is your system's own (from its packages), which FaceShip does not touch. rustup's own Rust {oldest} or newer is installed next to it, in your home folder (about 1 GB), and builds use that one."
            ));
            if !ask.install("Install Rust through rustup now?") {
                return Err(format!("Rust {oldest} or newer is needed: install it from https://rustup.rs, then run setup again").into());
            }
            rustup_target().ok_or("rustup has no installer for this system: install Rust from https://rustup.rs and run setup again")?;
            return Ok(Some(Install::Rust));
        };
        if !ask.install("Update Rust now (rustup update stable)?") {
            return Err(format!("Rust {oldest} or newer is needed: run `rustup update stable`, then run setup again").into());
        }
        return Ok(Some(Install::RustUpdate { rustup }));
    }
    say(
        "Rust, the language FaceShip is written in, is needed to build it. Its installer, rustup, comes from rust-lang.org: \
         it puts Rust in your home folder (about 1 GB) and sets your terminal up to find it.",
    );
    if !ask.install("Install Rust now?") {
        return Err("Rust is needed to build the game: install it from https://rustup.rs and run setup again".into());
    }
    rustup_target().ok_or("rustup has no installer for this system: install Rust from https://rustup.rs and run setup again")?;
    Ok(Some(Install::Rust))
}

/// Rust, installed by rustup's installer from rust-lang.org, checked against the checksum
/// rust-lang.org gives for it. It is downloaded into a new folder of its own (made new, and on
/// Linux and macOS only for this user, so that nobody else can swap the file), and run from there.
fn install_rust() -> AnyResult<()> {
    let target = rustup_target().ok_or("rustup has no installer for this system")?;
    let file = format!("rustup-init{}", std::env::consts::EXE_SUFFIX);
    let url = format!("https://static.rust-lang.org/rustup/dist/{target}/{file}");
    let nanos = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.subsec_nanos()).unwrap_or(0);
    let dir = std::env::temp_dir().join(format!("faceship-setup-{}-{nanos}", std::process::id()));
    #[allow(unused_mut)] // the folder is set to this user only where there are such modes
    let mut folder = std::fs::DirBuilder::new();
    #[cfg(unix)]
    {
        use std::os::unix::fs::DirBuilderExt;
        folder.mode(0o700);
    }
    folder.create(&dir).map_err(|e| format!("a folder for the Rust installer could not be made ({}): {e}", dir.display()))?;
    let result = (|| -> AnyResult<()> {
        let (init, sums) = (dir.join(&file), dir.join(format!("{file}.sha256")));
        println!("Downloading {url} ...");
        sb4_kits::net::download_capped(&format!("{url}.sha256"), &sums, 4096)?;
        sb4_kits::net::download_capped(&url, &init, 64 << 20)?;
        let want = std::fs::read_to_string(&sums).ok().and_then(|text| sha256_in(&text));
        let got = {
            use sha2::{Digest, Sha256};
            Sha256::digest(std::fs::read(&init)?).iter().map(|b| format!("{b:02x}")).collect::<String>()
        };
        if want.as_deref() != Some(got.as_str()) {
            return Err("the Rust installer did not match the checksum rust-lang.org gives for it, so it was not run: try again, or install Rust from https://rustup.rs".into());
        }
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            std::fs::set_permissions(&init, std::fs::Permissions::from_mode(0o700))?;
        }
        // (A Rust from the system's packages is no reason to refuse: rustup's goes beside it.)
        let status = command(&init).args(["-y", "--profile", "minimal", "--default-toolchain", "stable"]).env("RUSTUP_INIT_SKIP_PATH_CHECK", "yes").status();
        match status {
            Ok(status) if status.success() => Ok(()),
            Ok(status) => Err(format!("the Rust installer stopped ({status}): install Rust from https://rustup.rs and run setup again").into()),
            Err(e) => Err(format!("the Rust installer could not start: {e}").into()),
        }
    })();
    let _ = std::fs::remove_dir_all(&dir);
    result?;
    println!("Rust: installed.");
    Ok(())
}

/// After the installs: cargo, and a new enough Rust, are there.
fn check_rust() -> AnyResult<()> {
    if !build::cargo_found() {
        return Err("Rust's cargo was not found: install Rust from https://rustup.rs (or open a new window), then run setup again".into());
    }
    if let Some(version) = installed_rust()
        && version < OLDEST_RUST
    {
        return Err(format!("Rust {} is here, and FaceShip needs {} or newer: run `rustup update stable`, then run setup again", build::rust_version_text(version), oldest_rust_text()).into());
    }
    Ok(())
}

#[cfg(windows)]
fn vs_installer_dir() -> PathBuf {
    let programs = std::env::var_os("ProgramFiles(x86)").map(PathBuf::from).unwrap_or_else(|| PathBuf::from(r"C:\Program Files (x86)"));
    programs.join("Microsoft Visual Studio").join("Installer")
}

/// What vswhere says of the newest Visual Studio with `requires` (none: any), as asked.
#[cfg(windows)]
fn vswhere(requires: Option<&str>, property: &str) -> Option<String> {
    let mut vswhere = command(vs_installer_dir().join("vswhere.exe"));
    vswhere.args(["-latest", "-products", "*"]);
    if let Some(component) = requires {
        vswhere.args(["-requires", component]);
    }
    let out = vswhere.args(["-property", property]).output().ok()?;
    let text = String::from_utf8_lossy(&out.stdout).trim().to_string();
    (out.status.success() && !text.is_empty()).then_some(text)
}

/// Whether Microsoft's C++ build tools (the compiler, the linker and the Windows SDK, which
/// Rust needs on Windows) are installed, as the Visual Studio Installer's vswhere reports.
#[cfg(windows)]
fn msvc_found() -> bool {
    vswhere(Some("Microsoft.VisualStudio.Component.VC.Tools.x86.x64"), "installationPath").is_some()
}

/// What to do where setup could not install the C++ tools. (The page this named,
/// visualstudio.microsoft.com/visual-cpp-build-tools, is gone, 404 on 17 December 2026; the
/// installer itself is where it was.)
#[cfg(windows)]
fn cpp_by_hand() -> &'static str {
    "If the Visual Studio Installer is still at work, let it finish and run setup again. Else install Visual Studio Build \
     Tools with \"Desktop development with C++\": download and run Microsoft's installer, \
     https://aka.ms/vs/17/release/vs_BuildTools.exe (also on https://visualstudio.microsoft.com/downloads/ under \"Tools \
     for Visual Studio\"), tick \"Desktop development with C++\" there, then run setup again"
}

/// Microsoft's own installer of the Build Tools (a small program that fetches the rest), which
/// winget runs too.
#[cfg(windows)]
const BUILD_TOOLS_INSTALLER: &str = "https://aka.ms/vs/17/release/vs_BuildTools.exe";

/// What that installer is told: the C++ tools and what Microsoft recommends with them (the
/// Windows SDK), with a small window that shows how far it is, to stay until it is done, and
/// not to restart Windows by itself (which, with a window that asks nothing, it otherwise does
/// where a restart is needed: it ends with 3010 instead).
#[cfg(any(windows, test))]
const BUILD_TOOLS_WORKLOAD: &str = "--wait --passive --norestart --add Microsoft.VisualStudio.Workload.VCTools --includeRecommended";

/// The C++ tools as the Build Tools name them (a whole Visual Studio names its own
/// `Microsoft.VisualStudio.Workload.NativeDesktop`).
#[cfg(any(windows, test))]
const BUILD_TOOLS_CPP: &str = "Microsoft.VisualStudio.Workload.VCTools";

/// What Microsoft's installer of the Build Tools is started with: to install them, or, where
/// Build Tools without the C++ tools are at `build_tools`, to add the tools to those.
#[cfg(any(windows, test))]
fn installer_args(build_tools: Option<&str>) -> Vec<String> {
    match build_tools {
        None => BUILD_TOOLS_WORKLOAD.split_whitespace().map(String::from).collect(),
        Some(path) => ["modify", "--installPath", path, "--add", BUILD_TOOLS_CPP, "--includeRecommended", "--passive", "--norestart", "--wait"].map(String::from).to_vec(),
    }
}

/// How one of Microsoft's installers of Visual Studio ended, by the number it ended with, as
/// Microsoft lists them ("Use command-line parameters to install Visual Studio", error codes).
#[cfg(any(windows, test))]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Ended {
    /// Done.
    Done,
    /// Done, and Windows is to be restarted before what was installed is whole (3010; 1641,
    /// where it restarts by itself).
    RestartFirst,
    /// Stopped by the player: Cancel, or its window closed.
    Cancelled,
    /// Not started: the Visual Studio Installer is open, Visual Studio is in use, or another
    /// install is running.
    Busy,
    /// Anything else: it failed.
    Failed,
}

#[cfg(any(windows, test))]
fn ended(code: Option<i32>) -> Ended {
    match code {
        Some(0) => Ended::Done,
        Some(3010 | 1641) => Ended::RestartFirst,
        Some(1602 | 5004 | -1073741510) => Ended::Cancelled,
        Some(1001 | 1003 | 1618 | 8006) => Ended::Busy,
        _ => Ended::Failed,
    }
}

/// The same for winget, by its own numbers (Microsoft's list of them, "winget error --output"):
/// it gives these where the package says what its installer's numbers mean, and else one
/// number for every failure, which is read as a failure that another way may mend.
#[cfg(any(windows, test))]
fn winget_ended(code: Option<i32>) -> Ended {
    match code.map(|code| code as u32) {
        Some(0) => Ended::Done,
        // Restart to finish; a restart begun.
        Some(0x8A15_0109 | 0x8A15_010B) => Ended::RestartFirst,
        Some(0x8A15_010C) => Ended::Cancelled,
        // The application runs; another install is in progress; a file is in use; in use by
        // another application.
        Some(0x8A15_0101 | 0x8A15_0102 | 0x8A15_0103 | 0x8A15_0111) => Ended::Busy,
        _ => Ended::Failed,
    }
}

/// What to say, and stop with, where an installer was cancelled or could not start for another
/// one: neither is mended by starting one more.
#[cfg(any(windows, test))]
fn stopped_by(how: Ended) -> Option<&'static str> {
    match how {
        Ended::Cancelled => Some("the install of Microsoft's C++ tools was cancelled: run setup again to install them"),
        Ended::Busy => Some("Visual Studio or its Installer is open, or another install is running: close them, or let it finish, then run setup again"),
        Ended::Done | Ended::RestartFirst | Ended::Failed => None,
    }
}

#[cfg(windows)]
fn restart_first(restart: bool) -> &'static str {
    if restart { " (Microsoft's installer asks for Windows to be restarted first: restart, then run setup again)" } else { "" }
}

/// Said where the tools are there and Microsoft's installer asked for a restart all the same.
#[cfg(windows)]
const RESTART_NOTE: &str = "Microsoft's installer asks for Windows to be restarted. The build goes on; if it does not find the compiler, restart Windows and run setup again.";

/// The Build Tools by Microsoft's installer itself: downloaded from Microsoft into a new folder
/// of its own, run only if Windows finds Microsoft's signature on it whole, and waited for.
/// With `build_tools`, the Build Tools at that path get the C++ tools added instead. Says
/// whether it asked for Windows to be restarted.
#[cfg(windows)]
fn build_tools_by_installer(build_tools: Option<&str>) -> AnyResult<bool> {
    let nanos = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.subsec_nanos()).unwrap_or(0);
    let dir = std::env::temp_dir().join(format!("faceship-setup-{}-{nanos}", std::process::id()));
    std::fs::create_dir(&dir).map_err(|e| format!("a folder for Microsoft's installer could not be made ({}): {e}", dir.display()))?;
    let result = (|| -> AnyResult<bool> {
        let file = dir.join("vs_BuildTools.exe");
        println!("Downloading {BUILD_TOOLS_INSTALLER} ...");
        sb4_kits::net::download_capped(BUILD_TOOLS_INSTALLER, &file, 64 << 20)?;
        if !signed_by_microsoft(&file) {
            return Err(format!("Windows did not confirm Microsoft's signature on what {BUILD_TOOLS_INSTALLER} gave, so it was not run. {}", cpp_by_hand()).into());
        }
        println!("Starting Microsoft's installer: Windows asks to let it make changes.");
        let args = installer_args(build_tools);
        let status = match command(&file).args(&args).status() {
            // (Windows starts no program that asks for the administrator's rights in its own
            // file this way, error 740: through the shell, then, which asks for them.)
            Err(e) if e.raw_os_error() == Some(740) => start_as_administrator(&file, &args),
            other => other,
        };
        match status {
            Ok(status) => match ended(status.code()) {
                Ended::Done => Ok(false),
                Ended::RestartFirst => Ok(true),
                how => match stopped_by(how) {
                    Some(why) => Err(why.into()),
                    None => Err(format!("Microsoft's installer stopped ({status}). {}", cpp_by_hand()).into()),
                },
            },
            Err(e) => Err(format!("Microsoft's installer could not start: {e}. {}", cpp_by_hand()).into()),
        }
    })();
    let _ = std::fs::remove_dir_all(&dir);
    result
}

/// Whether Windows finds a whole signature of Microsoft's on a program (Authenticode, asked of
/// PowerShell, which every Windows has).
#[cfg(windows)]
fn signed_by_microsoft(file: &Path) -> bool {
    let ask = "$s = Get-AuthenticodeSignature -LiteralPath $env:FACESHIP_SIGNED; \
               if ($s.Status -eq 'Valid' -and $s.SignerCertificate.Subject -match '(^|, )O=Microsoft Corporation(,|$)') { exit 0 }; exit 1";
    command("powershell")
        .args(["-NoProfile", "-NonInteractive", "-Command", ask])
        .env("FACESHIP_SIGNED", file)
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .status()
        .is_ok_and(|status| status.success())
}

/// A program started with the administrator's rights, which Windows asks for, and waited for.
#[cfg(windows)]
fn start_as_administrator(file: &Path, args: &[String]) -> std::io::Result<std::process::ExitStatus> {
    // (No argument of ours has a quote in it; a path may have spaces.)
    let line = args.iter().map(|arg| if arg.contains(' ') { format!("\"{arg}\"") } else { arg.clone() }).collect::<Vec<_>>().join(" ");
    let start = "$p = Start-Process -FilePath $env:FACESHIP_START -ArgumentList $env:FACESHIP_ARGS -Verb RunAs -Wait -PassThru; if ($p) { exit $p.ExitCode }; exit 1";
    command("powershell").args(["-NoProfile", "-NonInteractive", "-Command", start]).env("FACESHIP_START", file).env("FACESHIP_ARGS", line).status()
}

/// The programs of Microsoft's installers of Visual Studio, by their names in small letters.
#[cfg(any(windows, test))]
const INSTALLER_PROGRAMS: [&str; 6] = ["vs_installer.exe", "vs_installershell.exe", "vs_installerservice.exe", "vs_setup_bootstrapper.exe", "vs_buildtools.exe", "setup.exe"];

/// Whether `tasks` (what `tasklist /FO CSV /NH` prints) has one of Microsoft's installers of
/// Visual Studio in it. `own` is this program's own name, which is not one of them whatever it
/// is called (a setup program renamed `setup.exe` would wait for itself).
#[cfg(any(windows, test))]
fn installer_among(tasks: &str, own: Option<&str>) -> bool {
    let own = own.map(str::to_ascii_lowercase);
    tasks.lines().filter_map(|line| line.split('"').nth(1)).map(str::to_ascii_lowercase).any(|name| INSTALLER_PROGRAMS.contains(&name.as_str()) && Some(&name) != own.as_ref())
}

/// Whether one of Microsoft's installers of Visual Studio is running.
#[cfg(windows)]
fn installer_at_work() -> bool {
    let Ok(out) = command("tasklist").args(["/FO", "CSV", "/NH"]).output() else { return false };
    let own = std::env::current_exe().ok().and_then(|exe| exe.file_name().map(|name| name.to_string_lossy().into_owned()));
    installer_among(&String::from_utf8_lossy(&out.stdout), own.as_deref())
}

/// Whether the C++ tools are there once Microsoft's installer is done: looked for now, and
/// while an installer is still at work, for two hours at most.
#[cfg(windows)]
fn cpp_tools_once_installed() -> bool {
    if msvc_found() {
        return true;
    }
    if installer_at_work() {
        println!("Microsoft's installer is still at work: waiting for it to finish.");
    } else {
        // (The half minute that is given to an installer between its parts: said, so that
        // nobody takes it for a standstill.)
        println!("The C++ tools are not there yet: looking again for half a minute, in case Microsoft's installer is still starting.");
    }
    // Said again every minute, with what to do where it is only a window left open: nothing
    // else tells an installer at work from one that is waiting to be closed.
    let mut said = 0;
    found_once_done(&msvc_found, &installer_at_work, std::time::Duration::from_secs(5), std::time::Duration::from_secs(2 * 3600), &mut |waited| {
        let minutes = waited.as_secs() / 60;
        if minutes > said {
            said = minutes;
            println!("Still waiting for Microsoft's installer ({minutes} min). If the Visual Studio Installer's window is only open and installs nothing, close it.");
        }
    })
}

/// `found`, asked every `pause` for as long as an installer is `at_work` (and six times more
/// after it was last seen: it starts its parts one after another), `most` at the longest.
/// `waiting` is told how long it has been, each time an installer is seen at work.
/// (Found while an installer is still at work, the tools are not taken as there at once:
/// Visual Studio lists them some seconds before its installer is quite done, 3 s in the runs
/// of 17 December. It is given six looks more to end, and no longer, since a window of it left
/// open would otherwise hold setup up for nothing.)
#[cfg(any(windows, test))]
fn found_once_done(found: &dyn Fn() -> bool, at_work: &dyn Fn() -> bool, pause: std::time::Duration, most: std::time::Duration, waiting: &mut dyn FnMut(std::time::Duration)) -> bool {
    let began = std::time::Instant::now();
    let mut idle = 0;
    let mut closing = 0;
    loop {
        if found() {
            if closing >= 6 || !at_work() {
                return true;
            }
            closing += 1;
            std::thread::sleep(pause);
            continue;
        }
        if at_work() {
            idle = 0;
            waiting(began.elapsed());
        } else {
            idle += 1;
        }
        if idle > 6 || began.elapsed() >= most {
            return false;
        }
        std::thread::sleep(pause);
    }
}

#[cfg(windows)]
fn plan_build_tools(ask: &Ask) -> AnyResult<Option<Install>> {
    if msvc_found() {
        println!("Microsoft C++ build tools: found.");
        return Ok(None);
    }
    let licence = format!("Saying yes accepts Microsoft's licence for them ({MICROSOFT_LICENCE}).");
    // A Visual Studio without its C++ tools: they are added to it, by its own installer.
    if let Some(path) = vswhere(None, "installationPath") {
        let build_tools = vswhere(None, "productId").is_some_and(|id| id.ends_with("BuildTools"));
        let workload = if build_tools { "Microsoft.VisualStudio.Workload.VCTools" } else { "Microsoft.VisualStudio.Workload.NativeDesktop" };
        say(&format!(
            "Visual Studio is installed ({path}) without its C++ tools, which the game is compiled with. Its installer can add \
             them (\"Desktop development with C++\", a few GB). If it does not, Microsoft's installer of the Build Tools is \
             downloaded and adds them. Windows asks to let it make changes. {licence}"
        ));
        if !ask.install("Add them now?") {
            return Err(cpp_by_hand().into());
        }
        return Ok(Some(Install::CppIntoVisualStudio { path, workload }));
    }
    say(&format!(
        "The game is compiled with Microsoft's C++ build tools (Visual Studio Build Tools: the compiler, the linker and the \
         Windows SDK, about 5 GB), free and installed by Windows' own winget, or by Microsoft's installer where winget is \
         not there; Windows asks to let the installer make changes. {licence}"
    ));
    if !ask.install("Install them now?") {
        return Err(cpp_by_hand().into());
    }
    Ok(Some(Install::BuildTools))
}

#[cfg(target_os = "linux")]
fn on_path(name: &str) -> Option<PathBuf> {
    build::find_on_path(name, std::env::var_os("PATH").as_deref())
}

/// Linux: what building and playing need, decided from what is found (`linux.rs`) and said
/// before anything is installed. The C toolchain and SDL 3 are downloaded into FaceShip's own
/// folder (no password); the system's packages are offered only for what cannot be had otherwise.
#[cfg(target_os = "linux")]
fn plan_linux(ask: &Ask, needs: &mut Needs) -> AnyResult<()> {
    let facts = crate::linux::gather();
    let mut plan = crate::linux::plan(&facts);
    if plan.notes.is_empty() {
        println!("System: a C compiler, the Vulkan loader and SDL 3 are here.");
    }
    for note in &plan.notes {
        say(note);
    }
    needs.notes = plan.notes.clone();
    if plan.toolchain && !facts.supported_processor {
        return Err("there is no C compiler that works here, and FaceShip has no toolchain of its own for this processor: install one with your system's packages (README.md, \"Building on Linux\"), then run setup again".into());
    }
    if plan.toolchain || plan.sdl {
        let what: Vec<String> = [(plan.toolchain, format!("the C toolchain (about {} MB)", crate::toolchain::download_mb())), (plan.sdl, "SDL 3 (under 1 MB)".to_string())]
            .into_iter()
            .filter_map(|(on, text)| on.then_some(text))
            .collect();
        let agreed = ask.install(&format!("Download {} now? No password is asked.", what.join(" and ")));
        if !agreed {
            if plan.toolchain {
                return Err("a C compiler is needed to build: run setup again and agree to download FaceShip's own, or install one with your system's packages (README.md, \"Building on Linux\")".into());
            }
            say("The build goes on without SDL 3, and the game does not start until it is installed.");
            plan.sdl = false;
        }
    }
    if let Some(elevate) = plan.elevate.filter(|_| !plan.packages.is_empty()) {
        println!("The system's packages for what is missing come with:");
        for (_, args) in &plan.packages {
            println!("  {}{}", if elevate == crate::linux::Elevate::Root { "" } else { "sudo " }, crate::linux::shell_line(args));
        }
        if ask.install("Run those now? (your password is asked for when the work starts)") {
            needs.list.push(Install::Packages { commands: plan.packages.clone(), elevate });
        } else {
            say("The build goes on without them, and the game does not start until they are installed.");
        }
    }
    if plan.toolchain {
        needs.list.push(Install::Toolchain);
    }
    if plan.sdl {
        needs.list.push(Install::Sdl);
    }
    Ok(())
}

/// Whether Apple's command line tools are installed and their compiler works. (`cc` is not
/// asked before `xcode-select -p` says they are there: without them it opens the installer.)
#[cfg(target_os = "macos")]
fn apple_tools_ready() -> bool {
    command("xcode-select").arg("-p").output().is_ok_and(|out| out.status.success()) && crate::toolchain::system_cc_works().is_ok()
}

/// Apple's command line tools: their installer is started (macOS shows it in a window of its
/// own), and this waits for it to finish, then goes on by itself.
#[cfg(target_os = "macos")]
fn install_apple_tools() -> AnyResult<()> {
    say(
        "macOS is opening a window to install Apple's command line tools. In it, press Install, agree to the licence, and wait: it takes a few minutes. \
         Setup goes on by itself once it is done; you do not need to run it again.",
    );
    let _ = command("xcode-select").arg("--install").status();
    let started = std::time::Instant::now();
    let mut told = 0;
    while !apple_tools_ready() {
        // Tools that are there but whose licence nobody agreed to (a full Xcode) do not become
        // ready by waiting: Apple's compiler says so, and only a password can agree to it.
        if command("xcode-select").arg("-p").output().is_ok_and(|out| out.status.success())
            && let Err(why) = crate::toolchain::system_cc_works()
            && why.to_ascii_lowercase().contains("license")
        {
            return Err("Xcode's licence has not been agreed to: run `sudo xcodebuild -license` in Terminal, then run setup again".into());
        }
        let minutes = started.elapsed().as_secs() / 60;
        if minutes >= 90 {
            return Err("Apple's command line tools were not installed within 90 minutes: run `xcode-select --install` in Terminal, finish it, then run setup again".into());
        }
        if minutes >= told + 2 {
            told = minutes;
            println!("Still waiting for Apple's installer ({minutes} minutes): press Install in its window, then Agree. If you closed it, run `xcode-select --install` in Terminal.");
        }
        std::thread::sleep(std::time::Duration::from_secs(5));
    }
    println!("Apple's command line tools: installed.");
    Ok(())
}

/// macOS: Apple's command line tools, and MoltenVK and SDL 3 where Homebrew has none (their
/// makers' releases, into FaceShip's folder: Homebrew is not needed). The Vulkan loader is not:
/// the game loads MoltenVK itself.
#[cfg(target_os = "macos")]
fn plan_mac(ask: &Ask, needs: &mut Needs) -> AnyResult<()> {
    if apple_tools_ready() {
        println!("Apple's command line tools: found.");
    } else {
        say("Apple's command line tools (the compiler and the linker) are needed. Setup starts their installer, which macOS shows in a window of its own: press Install there, agree to the licence, and wait. Setup goes on by itself when it is done.");
        if !ask.install("Install them now?") {
            return Err("Apple's command line tools are needed: run `xcode-select --install` in Terminal, then run setup again".into());
        }
        needs.list.push(Install::AppleTools);
    }
    let moltenvk = crate::bundle::homebrew_library("molten-vk", "libMoltenVK.dylib").is_none();
    let sdl = crate::bundle::homebrew_library("sdl3", "libSDL3.dylib").is_none();
    if moltenvk || sdl {
        let what: Vec<&str> = [(moltenvk, "MoltenVK (about 60 MB, from Khronos)"), (sdl, "SDL 3 (about 29 MB, from SDL)")].iter().filter(|(on, _)| *on).map(|(_, name)| *name).collect();
        say(&format!("{} come from their makers' own releases into FaceShip's folder: Homebrew is not needed.", what.join(" and ")));
        if !ask.install("Download them now?") {
            if moltenvk {
                return Err("MoltenVK is needed to play: run setup again and agree to download it, or run `brew install molten-vk`".into());
            }
            say("The build goes on without SDL 3: PlayStation and Switch pads then lack their motion, touchpad and vibration.");
        } else {
            needs.list.push(Install::MacLibs { moltenvk, sdl });
        }
    } else {
        println!("MoltenVK and SDL 3: found (Homebrew's).");
    }
    Ok(())
}

/// What the game cannot start without that is still missing, said as what to do; `None` when
/// nothing is.
pub(crate) fn missing_to_play(root: &Path) -> Option<String> {
    #[cfg(target_os = "linux")]
    {
        let beside = root.join("game").join("target").join("release").join("libSDL3.so.0");
        if !crate::libs::system_sdl_version().is_some_and(|version| version >= crate::libs::SDL_OLDEST) && !beside.exists() {
            return Some("the game needs SDL 3.2 or newer, which this system does not have and which could not be downloaded. Run setup again with a network connection, or install your system's SDL 3 package (README.md, \"Building on Linux\"), then start the launcher.".into());
        }
        if !crate::libs::system_has("libvulkan.so.1") {
            return Some("the Vulkan loader (libvulkan.so.1) is not installed. Install it with your system's packages (Ubuntu: libvulkan1; Fedora: vulkan-loader; Arch: vulkan-icd-loader), then start the launcher.".into());
        }
    }
    #[cfg(target_os = "macos")]
    if crate::bundle::homebrew_library("molten-vk", "libMoltenVK.dylib").is_none() && !root.join("sdl").join("libMoltenVK.dylib").is_file() {
        return Some("MoltenVK was not found: run setup again with a network connection, or `brew install molten-vk`, then start the app.".into());
    }
    let _ = root;
    None
}

// ---------------------------------------------------------------------------------------------
// The source
// ---------------------------------------------------------------------------------------------

/// Whether `rel` stays inside the folder it is joined to.
fn inside(rel: &Path) -> bool {
    rel.components().all(|c| matches!(c, Component::Normal(_)))
}

/// Whether a folder on the way from `root` to `path` is a link (a symlink or a junction), which a
/// removal would follow out of FaceShip's folder.
fn through_link(root: &Path, path: &Path) -> bool {
    path.ancestors().skip(1).take_while(|dir| *dir != root).any(|dir| std::fs::symlink_metadata(dir).is_ok_and(|m| m.file_type().is_symlink()))
        || std::fs::symlink_metadata(path).is_ok_and(|m| m.file_type().is_symlink())
}

/// The key a name is compared by where the drive tells no capitals apart (Windows, macOS): a file
/// renamed only in its capitals is the same file there, not one to remove.
fn same_name(name: &str) -> String {
    if cfg!(any(windows, target_os = "macos")) { name.to_lowercase() } else { name.to_string() }
}

/// Removes `dir` if nothing but a file manager's litter is left in it.
fn remove_if_empty(dir: &Path) -> bool {
    let Ok(entries) = std::fs::read_dir(dir) else { return false };
    let names: Vec<_> = entries.flatten().map(|entry| entry.file_name()).collect();
    if !names.iter().all(|name| LITTER.iter().any(|litter| name.as_os_str() == *litter)) {
        return false;
    }
    for name in &names {
        let _ = std::fs::remove_file(dir.join(name));
    }
    std::fs::remove_dir(dir).is_ok()
}

/// Writes the source this program carries into `root`: files that are the same already are left
/// as they are (so that cargo does not build them again), and the files the last setup wrote that
/// this release no longer has are removed, with folders that are left empty. The list of what it
/// writes goes first (with the old one's), so that an unpacking stopped half way leaves a folder
/// the next setup knows as its own.
fn unpack_source(root: &Path) -> AnyResult<()> {
    let Some(source) = SOURCE else { return Ok(()) };
    let mut archive = zip::ZipArchive::new(std::io::Cursor::new(source))?;
    std::fs::create_dir_all(root)?;
    let manifest = root.join(MANIFEST);
    let old: BTreeSet<String> = std::fs::read_to_string(&manifest).map(|text| text.lines().map(str::to_string).collect()).unwrap_or_default();
    let mut new = BTreeSet::new();
    for i in 0..archive.len() {
        let entry = archive.by_index(i)?;
        if let Some(rel) = entry.enclosed_name().filter(|_| !entry.is_dir()) {
            new.insert(rel.to_string_lossy().replace('\\', "/"));
        }
    }
    let write_list = |names: &BTreeSet<String>| -> std::io::Result<()> {
        let list: Vec<&str> = names.iter().map(String::as_str).collect();
        std::fs::write(&manifest, list.join("\n") + "\n")
    };
    write_list(&old.union(&new).cloned().collect())?;
    let (mut written, mut same) = (0, 0);
    for i in 0..archive.len() {
        let mut entry = archive.by_index(i)?;
        let Some(rel) = entry.enclosed_name() else { continue };
        let path = root.join(&rel);
        if entry.is_dir() {
            std::fs::create_dir_all(&path)?;
            continue;
        }
        let mut data = Vec::with_capacity(entry.size() as usize);
        entry.read_to_end(&mut data)?;
        if std::fs::read(&path).is_ok_and(|have| have == data) {
            same += 1;
        } else {
            if let Some(parent) = path.parent() {
                std::fs::create_dir_all(parent)?;
            }
            std::fs::write(&path, &data).map_err(|e| sb4_kits::net::file_error(&path, &e))?;
            written += 1;
        }
    }
    let kept: BTreeSet<String> = new.iter().map(|name| same_name(name)).collect();
    let mut removed = 0;
    for gone in old.difference(&new) {
        let rel = Path::new(gone);
        if !inside(rel) || kept.contains(&same_name(gone)) {
            continue;
        }
        let path = root.join(rel);
        if through_link(root, &path) {
            continue;
        }
        if path.is_file() && std::fs::remove_file(&path).is_ok() {
            removed += 1;
            // Folders left empty: an empty crate folder would stop the workspace from loading.
            for dir in path.ancestors().skip(1).take_while(|dir| *dir != root) {
                if !remove_if_empty(dir) {
                    break;
                }
            }
        }
    }
    write_list(&new)?;
    println!("Written: {written} files ({same} were the same already{}).", if removed > 0 { format!(", {removed} old ones removed") } else { String::new() });
    Ok(())
}

// ---------------------------------------------------------------------------------------------
// At the end
// ---------------------------------------------------------------------------------------------

/// The script that makes the shortcuts, over the folders `SHORTCUT_FOLDERS` names.
#[cfg(windows)]
const SHORTCUT_SCRIPT: &str = "$shell = New-Object -ComObject WScript.Shell; \
    foreach ($dir in @([Environment]::GetFolderPath('Programs'), [Environment]::GetFolderPath('Desktop'))) { \
    $old = Join-Path $dir ($env:SB4_OLD_NAME + '.lnk'); \
    if ((Test-Path -LiteralPath $old) -and ($shell.CreateShortcut($old).TargetPath -eq $env:SB4_LAUNCHER)) { Remove-Item -LiteralPath $old -Force } \
    $path = Join-Path $dir ($env:SB4_NAME + '.lnk'); \
    if (Test-Path -LiteralPath $path) { \
    if ($shell.CreateShortcut($path).TargetPath -ne $env:SB4_LAUNCHER) { Write-Output \"kept $path\"; continue } \
    Remove-Item -LiteralPath $path -Force } \
    $link = $shell.CreateShortcut($path); \
    $link.TargetPath = $env:SB4_LAUNCHER; $link.WorkingDirectory = $env:SB4_ROOT; \
    $link.IconLocation = $env:SB4_LAUNCHER + ',0'; $link.Description = 'FaceShip Launcher'; $link.Save(); \
    Write-Output \"made $path\" }";
/// The part of the script a test swaps for folders of its own, so that no desktop is touched.
#[cfg(all(windows, test))]
const SHORTCUT_FOLDERS: &str = "@([Environment]::GetFolderPath('Programs'), [Environment]::GetFolderPath('Desktop'))";

/// FaceShip's launcher on the desktop and in the Start menu, as shortcuts made by Windows' own
/// scripting (the paths go in as variables, so that no name needs quoting).
#[cfg(windows)]
fn add_shortcuts(root: &Path) {
    let launcher = root.join("target").join("release").join("sb4-launcher.exe");
    if !launcher.is_file() {
        return;
    }
    // A shortcut named FaceShip that starts another copy (one put there by hand, say) is left as
    // it is. One with the old name that starts this copy gives way to the new one, and this
    // copy's own is made anew, so that its file has the name as it is written today (Windows
    // would keep the letters a trial build of 1.0.1 gave it: Faceship).
    let output = command("powershell")
        .args(["-NoProfile", "-NonInteractive", "-Command", SHORTCUT_SCRIPT])
        .env("SB4_LAUNCHER", &launcher)
        .env("SB4_ROOT", root)
        .env("SB4_NAME", NAME)
        .env("SB4_OLD_NAME", OLD_NAME)
        .stdin(Stdio::null())
        .output();
    match output {
        Ok(out) if out.status.success() => {
            for line in String::from_utf8_lossy(&out.stdout).lines() {
                if let Some(path) = line.strip_prefix("made ") {
                    println!("Shortcut: {path}");
                } else if let Some(path) = line.strip_prefix("kept ") {
                    println!("note: {path} starts another copy of FaceShip, so it was left as it is");
                }
            }
        }
        _ => println!("note: the shortcuts could not be made; start the launcher from {}", launcher.display()),
    }
}

#[cfg(not(windows))]
fn add_shortcuts(_root: &Path) {}

/// Starts the launcher on its own, so that it stays when this program's window closes.
pub(crate) fn start_launcher(launcher: &Path, root: &Path) -> std::io::Result<()> {
    // An app is started as the Finder starts one.
    let mut command = if launcher.extension().is_some_and(|e| e == "app") {
        let mut open = Command::new("open");
        open.arg(launcher);
        open
    } else {
        Command::new(launcher)
    };
    command.current_dir(root).stdin(Stdio::null()).stdout(Stdio::null()).stderr(Stdio::null());
    #[cfg(unix)]
    {
        use std::os::unix::process::CommandExt;
        command.process_group(0);
    }
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        // DETACHED_PROCESS | CREATE_NEW_PROCESS_GROUP
        command.creation_flags(0x0000_0008 | 0x0000_0200);
    }
    command.spawn().map(drop)
}

/// macOS, where the app was started with no terminal (a double-click) and its window could not
/// open: opens the program again in Terminal, so that it can ask its questions there. The copy
/// it opens has a terminal, so it never opens another.
#[cfg(target_os = "macos")]
pub fn reopen_in_terminal() -> bool {
    let Ok(exe) = std::env::current_exe() else { return false };
    Command::new("open").args(["-a", "Terminal"]).arg(&exe).status().is_ok_and(|status| status.success())
}

/// Where a Linux desktop started this program with no terminal (a double-click in a file
/// manager): opens it again in one, so that it can ask its questions. False when none is found.
/// The copy it opens has a terminal, so it never opens another.
#[cfg(target_os = "linux")]
pub fn reopen_in_terminal() -> bool {
    if std::env::var_os("DISPLAY").is_none() && std::env::var_os("WAYLAND_DISPLAY").is_none() {
        return false;
    }
    let Ok(exe) = std::env::current_exe() else { return false };
    let terminals: [(&str, &[&str]); 9] = [
        ("x-terminal-emulator", &["-e"]),
        ("gnome-terminal", &["--"]),
        ("kgx", &["--"]),
        ("konsole", &["-e"]),
        ("xfce4-terminal", &["-x"]),
        ("alacritty", &["-e"]),
        ("kitty", &[]),
        ("foot", &[]),
        ("xterm", &["-e"]),
    ];
    terminals.iter().any(|(terminal, args)| on_path(terminal).is_some() && Command::new(terminal).args(*args).arg(&exe).spawn().is_ok())
}

#[cfg(test)]
mod tests {
    /// The setup program of macOS is an app: "beside the program" is beside the app, where a
    /// player would put their disc image, not inside it.
    #[test]
    fn beside_the_program_is_beside_the_app_it_is_in() {
        use std::path::{Path, PathBuf};
        let folder = |exe: &str| super::folder_of_program(Path::new(exe));
        assert_eq!(folder("/Users/a/Downloads/FaceShip Setup.app/Contents/MacOS/faceship-setup"), Some(PathBuf::from("/Users/a/Downloads")));
        assert_eq!(folder("/home/a/Downloads/FaceShip-Setup-v1.0.1-linux-x86_64"), Some(PathBuf::from("/home/a/Downloads")));
        // A folder that only looks like an app's, and a program one level too deep or too high.
        assert_eq!(folder("/Users/a/Contents/MacOS/sb4"), Some(PathBuf::from("/Users/a/Contents/MacOS")));
        assert_eq!(folder("/Users/a/X.app/Contents/MacOS/bin/sb4"), Some(PathBuf::from("/Users/a/X.app/Contents/MacOS/bin")));
        assert_eq!(folder("/Users/a/X.app/Contents/sb4"), Some(PathBuf::from("/Users/a/X.app/Contents")));
        // An app at the top of a drive has no folder above it to look in but the top itself.
        assert_eq!(folder("/X.app/Contents/MacOS/sb4"), Some(PathBuf::from("/")));
    }

    /// Microsoft's installer is waited for: the tools are looked for while it is at work, and a
    /// little longer, and no longer than the most.
    #[test]
    fn the_cpp_tools_are_looked_for_until_microsofts_installer_is_done() {
        use std::cell::Cell;
        use std::time::Duration;
        let none = Duration::ZERO;
        let long = Duration::from_secs(3600);
        // There already: not asked twice.
        let asked = Cell::new(0);
        let quiet = &mut |_: Duration| {};
        assert!(super::found_once_done(&|| { asked.set(asked.get() + 1); true }, &|| false, none, long, quiet));
        assert_eq!(asked.get(), 1);
        // The installer works for twenty looks, and the tools are there after it: found.
        let looks = Cell::new(0);
        let mut told = 0;
        assert!(super::found_once_done(&|| looks.get() > 20, &|| { looks.set(looks.get() + 1); looks.get() <= 20 }, none, long, &mut |_| told += 1));
        assert_eq!(told, 20, "told of the wait each time the installer was seen at work");
        // It came back at once and went on under another name for three looks: still found.
        let looks = Cell::new(0);
        assert!(super::found_once_done(&|| { looks.set(looks.get() + 1); looks.get() > 3 }, &|| false, none, long, quiet));
        // Nothing at work and nothing there: given up after a few looks, not waited out.
        let looks = Cell::new(0);
        assert!(!super::found_once_done(&|| { looks.set(looks.get() + 1); false }, &|| false, none, long, quiet));
        assert_eq!(looks.get(), 7);
        // An installer that never ends: no longer than the most.
        assert!(!super::found_once_done(&|| false, &|| true, Duration::from_millis(1), Duration::from_millis(20), quiet));
        // The tools are listed while the installer is still closing: it is let end first (three
        // looks here), and one that does not end is given six looks and no more.
        let looks = Cell::new(0);
        assert!(super::found_once_done(&|| true, &|| { looks.set(looks.get() + 1); looks.get() <= 3 }, none, long, quiet));
        assert_eq!(looks.get(), 4);
        let looks = Cell::new(0);
        assert!(super::found_once_done(&|| true, &|| { looks.set(looks.get() + 1); true }, none, long, quiet));
        assert_eq!(looks.get(), 6);
    }

    /// Microsoft's installer is told to install the Build Tools with the C++ tools, or to add
    /// them to Build Tools that are there, and to stay until it is done either way.
    #[test]
    fn microsofts_installer_installs_the_cpp_tools_or_adds_them_to_the_build_tools_there() {
        let install = super::installer_args(None);
        assert_eq!(install, ["--wait", "--passive", "--norestart", "--add", "Microsoft.VisualStudio.Workload.VCTools", "--includeRecommended"]);
        let path = r"C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools";
        let add = super::installer_args(Some(path));
        assert_eq!(add[..3], ["modify", "--installPath", path]);
        assert!(add.windows(2).any(|pair| pair == ["--add", super::BUILD_TOOLS_CPP]));
        assert!(add.iter().any(|arg| arg == "--wait") && add.iter().any(|arg| arg == "--passive"));
        assert!(super::BUILD_TOOLS_WORKLOAD.contains(super::BUILD_TOOLS_CPP));
        // With a window that asks nothing, the installer restarts Windows by itself unless told not to.
        assert!(install.iter().any(|arg| arg == "--norestart") && add.iter().any(|arg| arg == "--norestart"));
    }

    /// How Microsoft's installer ended decides what comes next: a restart is said, a cancel and
    /// an installer that is open already stop setup with those words, anything else is a failure
    /// that another way may mend.
    #[test]
    fn what_microsofts_installer_ended_with_is_read_as_microsoft_lists_it() {
        use super::{Ended, ended, stopped_by};
        assert_eq!(ended(Some(0)), Ended::Done);
        assert_eq!((ended(Some(3010)), ended(Some(1641))), (Ended::RestartFirst, Ended::RestartFirst));
        for cancelled in [1602, 5004, -1073741510] {
            assert_eq!(ended(Some(cancelled)), Ended::Cancelled);
        }
        for busy in [1001, 1003, 1618, 8006] {
            assert_eq!(ended(Some(busy)), Ended::Busy);
        }
        assert_eq!((ended(Some(1)), ended(Some(5003)), ended(None)), (Ended::Failed, Ended::Failed, Ended::Failed));
        assert!(stopped_by(Ended::Cancelled).unwrap().contains("cancelled"));
        assert!(stopped_by(Ended::Busy).unwrap().contains("Visual Studio or its Installer is open"));
        assert!(stopped_by(Ended::Done).is_none() && stopped_by(Ended::RestartFirst).is_none() && stopped_by(Ended::Failed).is_none());
        // winget's own numbers, as a process gives them (signed): a cancel, another install in
        // progress, a restart to finish; its one number for every other failure is a failure.
        use super::winget_ended;
        assert_eq!(winget_ended(Some(0)), Ended::Done);
        assert_eq!(winget_ended(Some(-1978334964)), Ended::Cancelled);
        assert_eq!((winget_ended(Some(-1978334974)), winget_ended(Some(-1978334975))), (Ended::Busy, Ended::Busy));
        assert_eq!((winget_ended(Some(-1978334967)), winget_ended(Some(-1978334965))), (Ended::RestartFirst, Ended::RestartFirst));
        assert_eq!((winget_ended(Some(-1978335226)), winget_ended(Some(1)), winget_ended(None)), (Ended::Failed, Ended::Failed, Ended::Failed));
    }

    /// Microsoft's installers are known by their names in the list of running programs, and
    /// this program is not one of them even when it was renamed to one of those names.
    #[test]
    fn microsofts_installers_are_found_among_the_running_programs_and_this_one_is_not_one() {
        let idle = "\"System Idle Process\",\"0\",\"Services\",\"0\",\"8 K\"\r\n\"explorer.exe\",\"4120\",\"Console\",\"1\",\"180,112 K\"\r\n";
        assert!(!super::installer_among(idle, None));
        assert!(!super::installer_among("", None));
        let working = format!("{idle}\"setup.exe\",\"9912\",\"Console\",\"1\",\"95,004 K\"\r\n");
        assert!(super::installer_among(&working, None));
        assert!(super::installer_among(&working, Some("FaceShip-Setup-v1.0.1-windows-x64.exe")));
        // Renamed to setup.exe, this program is what was seen: not an installer of Microsoft's.
        assert!(!super::installer_among(&working, Some("Setup.exe")));
        // The one that fetches the rest, as it is named when it is downloaded.
        assert!(super::installer_among(&format!("{idle}\"vs_BuildTools.exe\",\"77\",\"Console\",\"1\",\"9 K\"\r\n"), Some("setup.exe")));
        // A name that only holds one of them is another program.
        assert!(!super::installer_among("\"mysetup.exe\",\"5\",\"Console\",\"1\",\"9 K\"\r\n", None));
    }

    /// The page setup used to send people to is gone: what it says now is where the installer is.
    #[cfg(windows)]
    #[test]
    fn what_to_do_by_hand_names_an_address_that_is_there() {
        let text = super::cpp_by_hand();
        assert!(!text.contains("visual-cpp-build-tools"));
        assert!(text.contains(super::BUILD_TOOLS_INSTALLER) && super::BUILD_TOOLS_INSTALLER.starts_with("https://"));
        assert!(super::BUILD_TOOLS_WORKLOAD.split_whitespace().any(|word| word == "Microsoft.VisualStudio.Workload.VCTools"));
        assert!(super::BUILD_TOOLS_WORKLOAD.split_whitespace().any(|word| word == "--wait"));
    }

    use super::*;

    #[test]
    fn dragged_paths_lose_their_quotes_and_escapes() {
        assert_eq!(unquote("  \"C:\\Games\\My Disc.wbfs\" "), "C:\\Games\\My Disc.wbfs");
        assert_eq!(unquote("& 'C:\\Games\\My Disc.rvz'"), "C:\\Games\\My Disc.rvz");
        assert_eq!(unquote("'/home/a/My Disc.iso'"), "/home/a/My Disc.iso");
        if cfg!(windows) {
            assert_eq!(unquote("C:\\Games\\disc.iso"), "C:\\Games\\disc.iso");
        } else {
            assert_eq!(unquote("/Users/a/My\\ Disc\\ \\(USA\\).rvz "), "/Users/a/My Disc (USA).rvz");
        }
    }

    #[test]
    fn a_sha256_file_gives_its_first_word() {
        let hash = "a".repeat(64);
        assert_eq!(sha256_in(&format!("{hash} *rustup-init.exe\n")), Some(hash.clone()));
        assert_eq!(sha256_in(&format!("{}  ./rustup-init", hash.to_ascii_uppercase())), Some(hash));
        assert_eq!(sha256_in("<html>Not Found</html>"), None);
        assert_eq!(sha256_in(""), None);
    }

    #[test]
    fn every_system_built_for_has_a_rust_installer() {
        assert!(rustup_target().is_some());
    }

    #[test]
    fn removed_files_stay_inside_the_folder() {
        assert!(inside(Path::new("crates/old/src/lib.rs")));
        assert!(!inside(Path::new("../outside.txt")));
        assert!(!inside(Path::new("/etc/passwd")));
        assert!(!inside(Path::new("crates/../../x")));
    }

    #[test]
    fn a_folder_with_litter_only_is_removed() {
        let dir = std::env::temp_dir().join(format!("sb4-setup-litter-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join(".DS_Store"), b"x").unwrap();
        std::fs::write(dir.join("Thumbs.db"), b"x").unwrap();
        assert!(remove_if_empty(&dir) && !dir.exists());
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("notes.txt"), b"mine").unwrap();
        assert!(!remove_if_empty(&dir) && dir.join("notes.txt").exists());
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn a_folder_setup_stopped_in_after_its_downloads_is_used_again_where_it_is() {
        let parent = std::env::temp_dir().join(format!("sb4-setup-rerun-{}", std::process::id()));
        let dir = parent.join("FaceShip [SD 1] (copy)");
        for left in ["toolchain", "sdl", ".cargo"] {
            std::fs::create_dir_all(dir.join(left)).unwrap();
        }
        std::fs::write(dir.join(LOG), b"the last run").unwrap();
        assert_eq!(resolve_folder(&dir).unwrap(), (dir.clone(), true), "the downloads are not other things");
        // A folder with something of the player's in it still gets a folder of its own.
        std::fs::write(dir.join("notes.txt"), b"mine").unwrap();
        assert_eq!(resolve_folder(&dir).unwrap().0, dir.join(NAME));
        assert_eq!(NAME, "FaceShip");
        std::fs::remove_dir_all(&parent).unwrap();
    }

    /// A copy made by version 1.0.0, which was called Starship, in a home folder of its own.
    fn old_install(name: &str) -> (PathBuf, PathBuf) {
        let home = std::env::temp_dir().join(format!("sb4-setup-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&home);
        let install = home.join(OLD_NAME);
        std::fs::create_dir_all(&install).unwrap();
        std::fs::write(install.join(MANIFEST), "Cargo.toml\ncrates/old/src/lib.rs\n").unwrap();
        (home, install)
    }

    #[test]
    fn a_copy_made_under_the_old_name_is_the_folder_offered_for_the_update() {
        let (home, install) = old_install("offered");
        // Where it is remembered, and where it is not (the home folder's Starship), and with
        // another remembered folder that is no copy of FaceShip at all.
        assert_eq!(suggested_in(None, Some(install.clone()), &home), install);
        assert_eq!(suggested_in(None, None, &home), install);
        assert_eq!(suggested_in(None, Some(home.join("gone")), &home), install);
        // Run from inside it: that one.
        assert_eq!(suggested_in(Some(install.clone()), None, &home), install);
        // Nothing of either name: a new FaceShip folder.
        assert_eq!(suggested_in(None, None, &home.join("elsewhere")), home.join("elsewhere").join("FaceShip"));
        // A copy under today's name beside the old one (set up with --out, so not remembered) is
        // the one offered, and so is one a trial build of 1.0.1 made as "Faceship".
        for name in [TRIAL_NAME, NAME] {
            let newer = home.join(name);
            std::fs::create_dir_all(&newer).unwrap();
            std::fs::write(newer.join(MANIFEST), "Cargo.toml\n").unwrap();
            let offered = suggested_in(None, None, &home);
            assert!(is_install(&offered) && offered != install, "{}", offered.display());
            assert_eq!(offered.file_name().unwrap().to_string_lossy().to_lowercase(), "faceship");
            std::fs::remove_dir_all(&newer).unwrap();
        }
        // A folder the player points at that holds the old copy among other things gives the old copy.
        std::fs::write(home.join("notes.txt"), b"mine").unwrap();
        assert_eq!(resolve_folder(&home).unwrap(), (install.clone(), true));
        // And the old copy itself is taken as it is.
        assert_eq!(resolve_folder(&install).unwrap(), (install, true));
        std::fs::remove_dir_all(&home).unwrap();
    }

    #[cfg(windows)]
    #[test]
    fn the_old_shortcut_of_this_copy_gives_way_and_another_copys_does_not() {
        let (home, install) = old_install("shortcuts");
        let (start, desktop) = (home.join("start"), home.join("desktop"));
        std::fs::create_dir_all(&start).unwrap();
        std::fs::create_dir_all(&desktop).unwrap();
        let launcher = install.join("target").join("release").join("sb4-launcher.exe");
        std::fs::create_dir_all(launcher.parent().unwrap()).unwrap();
        std::fs::write(&launcher, b"MZ").unwrap();
        let other = home.join("other.exe");
        std::fs::write(&other, b"MZ").unwrap();
        let shortcut = |path: &Path, target: &Path| {
            let script = "$l = (New-Object -ComObject WScript.Shell).CreateShortcut($env:T_LINK); $l.TargetPath = $env:T_TARGET; $l.Save()";
            let status = command("powershell").args(["-NoProfile", "-NonInteractive", "-Command", script]).env("T_LINK", path).env("T_TARGET", target).status().unwrap();
            assert!(status.success());
        };
        // The Start menu has the old shortcut to this copy, and one to it that a trial build of
        // 1.0.1 made (Faceship); the desktop has one called FaceShip to another copy.
        shortcut(&start.join("Starship.lnk"), &launcher);
        shortcut(&start.join("Faceship.lnk"), &launcher);
        shortcut(&desktop.join("FaceShip.lnk"), &other);
        let script = SHORTCUT_SCRIPT.replace(SHORTCUT_FOLDERS, "@($env:T_START, $env:T_DESKTOP)");
        let out = command("powershell")
            .args(["-NoProfile", "-NonInteractive", "-Command", &script])
            .env("SB4_LAUNCHER", &launcher)
            .env("SB4_ROOT", &install)
            .env("SB4_NAME", NAME)
            .env("SB4_OLD_NAME", OLD_NAME)
            .env("T_START", &start)
            .env("T_DESKTOP", &desktop)
            .output()
            .unwrap();
        let said = String::from_utf8_lossy(&out.stdout).into_owned();
        assert!(out.status.success(), "{said}{}", String::from_utf8_lossy(&out.stderr));
        assert!(!start.join("Starship.lnk").exists(), "the old shortcut to this copy is gone");
        assert!(start.join("FaceShip.lnk").exists() && said.contains("made"), "{said}");
        // This copy's shortcut has the name as it is written today, letter for letter, and is the only one there.
        let names: Vec<String> = std::fs::read_dir(&start).unwrap().flatten().map(|entry| entry.file_name().to_string_lossy().into_owned()).collect();
        assert_eq!(names, ["FaceShip.lnk"], "{said}");
        assert!(said.contains("kept") && desktop.join("FaceShip.lnk").exists(), "the one to another copy stays: {said}");
        std::fs::remove_dir_all(&home).unwrap();
    }

    #[cfg(windows)]
    #[test]
    fn microsofts_tools_count_where_faceship_goes_on_the_systems_drive() {
        let system = std::env::var_os("ProgramFiles(x86)").map(PathBuf::from).and_then(|dir| drive_of(&dir)).expect("Windows has a Program Files folder on a drive");
        let on_it = PathBuf::from(format!("{}:\\Users\\Someone\\FaceShip", system as char));
        assert_eq!(build_tools_gb(&on_it), BUILD_TOOLS_GB);
        assert_eq!(build_tools_gb(Path::new(&format!("{}:\\", (system as char).to_ascii_lowercase()))), BUILD_TOOLS_GB);
        // Another drive: the tools take none of its room.
        let other = if system == b'Q' { 'R' } else { 'Q' };
        assert_eq!(build_tools_gb(Path::new(&format!("{other}:\\Games\\FaceShip"))), 0.0);
        assert_eq!(drive_of(Path::new(r"\\server\share\FaceShip")), None);
        assert!(Install::BuildTools.is_microsoft() && !Install::Rust.is_microsoft());
        assert!(Install::BuildTools.describe().contains(&format!("about {BUILD_TOOLS_GB:.0} GB")));
    }

    #[test]
    fn the_wine_notice_names_the_linux_program_and_where_to_get_it() {
        let notice = wine_notice("9.0");
        assert!(notice.contains("Wine or Proton (9.0)") && notice.contains("linux-x86_64") && notice.contains("github.com/tangerineturtle1/Faceship"));
        // The file's name as the release has it, with the v of its tag.
        assert!(notice.contains(&format!("FaceShip-Setup-v{}-linux-x86_64", env!("CARGO_PKG_VERSION"))));
    }

    #[test]
    fn a_folder_that_is_not_the_game_is_told_apart() {
        let dir = std::env::temp_dir().join(format!("sb4-setup-test-{}", std::process::id()));
        let sys = dir.join("game").join("sys");
        std::fs::create_dir_all(&sys).unwrap();
        assert!(identify(&dir.join("game")).unwrap_err().contains("no sys/main.dol"));
        std::fs::write(sys.join("main.dol"), b"").unwrap();
        std::fs::write(sys.join("boot.bin"), b"RMGE01").unwrap();
        assert!(identify(&dir.join("game")).unwrap_err().contains("SB4E01"));
        std::fs::write(sys.join("boot.bin"), b"SB4E01").unwrap();
        assert_eq!(identify(&dir.join("game")), Ok(Game::Folder(dir.join("game"))));
        assert!(identify(&dir.join("missing.iso")).unwrap_err().contains("not found"));
        std::fs::remove_dir_all(&dir).unwrap();
    }
}

// ---------------------------------------------------------------------------------------------
// Wine and Proton
// ---------------------------------------------------------------------------------------------

/// What a player is told who started the Windows setup program on Linux through Wine or Proton
/// (a Steam Deck player tried it): it would build a Windows game that Linux cannot run well, so
/// it stops at once, and says where the Linux program is.
#[cfg_attr(not(windows), allow(dead_code))]
pub(crate) fn wine_notice(wine: &str) -> String {
    format!(
        "This is FaceShip's Windows setup program, and it is running under Wine or Proton ({wine}). It cannot build for this system: FaceShip has a Linux setup program of its own, which builds the Linux game, and needs no Wine.\n\n\
         Download FaceShip-Setup-v{}-linux-x86_64 from the Releases page of https://github.com/tangerineturtle1/Faceship, allow it to run as a program (chmod +x, or the file manager's Properties), and start it. On a Steam Deck, do this in Desktop Mode.",
        env!("CARGO_PKG_VERSION")
    )
}

/// The version of Wine this program runs under, when it does: Wine's own `ntdll.dll` has a function
/// no Windows has, which asks it.
#[cfg(windows)]
pub(crate) fn wine_version() -> Option<String> {
    use windows_sys::Win32::System::LibraryLoader::{GetModuleHandleW, GetProcAddress};
    let name: Vec<u16> = "ntdll.dll\0".encode_utf16().collect();
    // SAFETY: a null-terminated name of a library every Windows program has loaded.
    let module = unsafe { GetModuleHandleW(name.as_ptr()) };
    if module.is_null() {
        return None;
    }
    // SAFETY: a null-terminated function name.
    let function = unsafe { GetProcAddress(module, c"wine_get_version".as_ptr().cast()) }?;
    // SAFETY: Wine's function takes nothing and returns its version as a C string.
    let version = unsafe { std::mem::transmute::<unsafe extern "system" fn() -> isize, unsafe extern "C" fn() -> *const std::ffi::c_char>(function)() };
    // SAFETY: the string is Wine's own, ended by a zero.
    (!version.is_null()).then(|| unsafe { std::ffi::CStr::from_ptr(version) }.to_string_lossy().into_owned())
}

/// Says the notice where a windowed program can: in a message box, and on the terminal it was
/// started from.
#[cfg(windows)]
pub(crate) fn tell_wine(notice: &str) {
    use windows_sys::Win32::UI::WindowsAndMessaging::{MB_ICONINFORMATION, MB_OK, MessageBoxW};
    eprintln!("{notice}");
    let wide = |text: &str| -> Vec<u16> { text.encode_utf16().chain(Some(0)).collect() };
    // SAFETY: two null-terminated strings, and no owner window.
    unsafe { MessageBoxW(std::ptr::null_mut(), wide(notice).as_ptr(), wide("FaceShip setup").as_ptr(), MB_OK | MB_ICONINFORMATION) };
}
