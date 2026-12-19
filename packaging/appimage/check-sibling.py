#!/usr/bin/env python3
"""Check the setup discovery prompt only, with no real game files or user input."""

import os
from pathlib import Path
import pty
import select
import shutil
import subprocess
import sys
import tempfile
import time


def discovery(exe, flags, wanted):
    with tempfile.TemporaryDirectory(prefix="faceship-discovery-") as tmp:
        base = Path(tmp)
        shelf, home, cwd = (base / name for name in ("nonstandard shelf", "home", "launch cwd"))
        for folder in (shelf, home, cwd):
            folder.mkdir()
        app = shelf / Path(exe).name
        shutil.copy2(exe, app)
        game = shelf / "synthetic-game"
        sysdir = game / "sys"
        sysdir.mkdir(parents=True)
        (sysdir / "boot.bin").write_bytes(b"SB4E01")
        (sysdir / "main.dol").touch()
        env = dict(os.environ, HOME=str(home))
        for name in ("APPIMAGE", "APPDIR", "OWD"):
            env.pop(name, None)
        master, slave = pty.openpty()
        try:
            proc = subprocess.Popen([str(app), *flags, "setup", "--out", str(base / "never-install")],
                                    cwd=cwd, env=env, stdin=slave, stdout=slave, stderr=slave,
                                    start_new_session=True)
        finally:
            os.close(slave)
        try:
            output = bytearray()
            until = time.monotonic() + 25
            while time.monotonic() < until:
                if not select.select([master], [], [], 0.25)[0]:
                    continue
                try:
                    data = os.read(master, 8192)
                except OSError:
                    break
                if not data:
                    break
                output.extend(data)
                if b"Found your game: " + os.fsencode(str(game)) in output:
                    found = True
                    break
                if b"No copy of the game was found" in output:
                    found = False
                    break
            else:
                raise AssertionError("Timed out before the discovery prompt")
            if "found" not in locals() or found is not wanted:
                raise AssertionError(output.decode(errors="replace"))
            print(f"{app.name}: {'found' if found else 'missed'} sibling fixture as expected")
        finally:
            # No keypress is sent to setup. Stop the whole AppImage group at the prompt.
            try:
                os.killpg(proc.pid, 15)
            except ProcessLookupError:
                pass
            proc.wait(timeout=5)
            os.close(master)


if __name__ == "__main__":
    standalone, published_image, candidate_image = sys.argv[1:]
    discovery(standalone, [], True)
    discovery(published_image, ["--appimage-extract-and-run"], False)
    discovery(candidate_image, ["--appimage-extract-and-run"], True)
