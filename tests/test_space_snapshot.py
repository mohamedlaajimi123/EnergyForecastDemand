from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from scripts.prepare_space_snapshot import (
    SNAPSHOT_FILES,
    _validate_model_files,
    prepare_space_snapshot,
)


class SpaceSnapshotTests(unittest.TestCase):
    def test_snapshot_contains_only_allowlisted_runtime_files(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            snapshot = prepare_space_snapshot(
                Path(temporary_directory) / "space"
            )
            actual_files = {
                path.relative_to(snapshot).as_posix()
                for path in snapshot.rglob("*")
                if path.is_file()
            }

        self.assertEqual(actual_files, set(SNAPSHOT_FILES.values()))
        self.assertFalse(any(".git" in path.split("/") for path in actual_files))
        self.assertFalse(any(".venv" in path.split("/") for path in actual_files))
        self.assertFalse(any("raw" in path.split("/") for path in actual_files))

    def test_snapshot_rejects_unhydrated_git_lfs_model_pointers(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            model_path = root / "models" / "model.joblib"
            model_path.parent.mkdir()
            model_path.write_bytes(
                b"version https://git-lfs.github.com/spec/v1\n"
                b"oid sha256:0000000000000000000000000000000000000000000000000000000000000000\n"
                b"size 1\n"
            )
            with self.assertRaisesRegex(ValueError, "Git LFS pointer"):
                _validate_model_files(root, ("models/model.joblib",))


if __name__ == "__main__":
    unittest.main()
