# SPDX-License-Identifier: GPL-3.0-or-later
import tempfile
from pathlib import Path
import unittest

from content_stamp import FILES, check, stamp

class ContentStampTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name) / "fixture"
        (self.root / "sys").mkdir(parents=True)
        (self.root / "files").mkdir()
        (self.root / "files" / "dummy.dat").write_bytes(b"not game data")
        for name in FILES:
            (self.root / name).write_bytes(f"synthetic {name}".encode())

    def test_matching_tree_has_no_absolute_paths(self):
        expected = stamp(self.root)
        check(self.root, expected)
        self.assertTrue(all(not name.startswith("/") for name in expected["sha256"]))

    def test_program_and_boot_mismatch_fail(self):
        expected = stamp(self.root)
        for name in ("sys/main.dol", "sys/boot.bin"):
            with self.subTest(name=name):
                (self.root / name).write_bytes(b"not the build input")
                with self.assertRaisesRegex(ValueError, name):
                    check(self.root, expected)
                (self.root / name).write_bytes(f"synthetic {name}".encode())

    def test_bad_manifest_and_missing_file_fail(self):
        with self.assertRaises(ValueError):
            check(self.root, {"schema": 1, "sha256": {}})
        (self.root / "sys" / "fst.bin").unlink()
        with self.assertRaises(ValueError):
            stamp(self.root)

    def test_symlinked_program_is_not_accepted(self):
        program = self.root / "sys" / "main.dol"
        program.rename(program.with_name("different"))
        program.symlink_to("different")
        with self.assertRaises(ValueError):
            stamp(self.root)

if __name__ == "__main__":
    unittest.main()
