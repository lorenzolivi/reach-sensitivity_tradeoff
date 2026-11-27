"""Whole-folder transfer preserves content and refuses partial/unsafe builds."""
import hashlib
import io
from pathlib import Path
import tarfile
import tempfile
import unittest
from unittest.mock import patch

from scripts import archive_exp3_results as archiver


class Exp3ArchiveTests(unittest.TestCase):
    folders = ("exp3_navigation_development_full", "exp3_navigation_validation_full")

    def fixture(self, root):
        for index, name in enumerate(self.folders):
            d = root / "results" / name / "rnn"
            d.mkdir(parents=True)
            (d / "data.bin").write_bytes(bytes(range(256)) * (index+1))
            (d / ".hidden").write_bytes(b"hidden archived content")
            (d / "empty").mkdir()
        return root / "results" / self.folders[0] / "rnn" / "data.bin"

    def test_tar_contains_every_file_and_manifest_hashes_match(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); self.fixture(root)
            output = root / "complete.tar"
            _, planned = archiver.plan_archive(root, output, folders=self.folders)
            self.assertFalse(output.exists())
            result = archiver.build_archive(root, output, folders=self.folders)
            self.assertEqual(output.stat().st_size, planned["tar_bytes"])
            self.assertEqual(hashlib.sha256(output.read_bytes()).hexdigest(), result["sha256"])
            self.assertFalse(Path(str(output)+".partial").exists())
            self.assertEqual(Path(str(output)+".sha256").read_text(), result["sha256"]+"  complete.tar\n")
            with tarfile.open(output) as tf:
                names = tf.getnames()
                self.assertIn(archiver.INSTRUCTIONS, names)
                manifest = tf.extractfile(archiver.MANIFEST).read().decode()
                declared = {}
                for line in manifest.splitlines():
                    digest, name = line.split("  ", 1)
                    self.assertTrue(name.startswith("results/"))
                    self.assertNotIn("..", Path(name).parts)
                    declared[name] = digest
                    self.assertEqual(hashlib.sha256(tf.extractfile(name).read()).hexdigest(), digest)
                    self.assertEqual(hashlib.sha256((root/name).read_bytes()).hexdigest(), digest)
                self.assertEqual(len(declared), 4)
                self.assertEqual(set(declared), {e.name for e in tf if e.isfile()} - {archiver.MANIFEST, archiver.INSTRUCTIONS})

    def test_outputs_never_overwrite_and_cannot_be_inside_sources(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); self.fixture(root)
            with self.assertRaises(ValueError):
                archiver.plan_archive(root, root/"results"/self.folders[0]/"bad.tar", folders=self.folders)
            for suffix in ("", ".partial", ".sha256", ".sha256.partial"):
                output = root / "existing.tar"
                target = Path(str(output)+suffix)
                target.write_bytes(b"keep")
                with self.subTest(suffix=suffix), self.assertRaises(FileExistsError):
                    archiver.build_archive(root, output, folders=self.folders)
                self.assertEqual(target.read_bytes(), b"keep")
                target.unlink()

    def test_escaping_symlink_is_rejected_without_writing(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); source = self.fixture(root)
            outside = root / "outside.txt"; outside.write_bytes(b"not an archive input")
            (source.parent / "link").symlink_to(outside)
            with self.assertRaises(ValueError):
                archiver.build_archive(root, root/"no.tar", folders=self.folders)
            self.assertFalse((root/"no.tar.partial").exists())

    def test_capacity_check_does_not_start_a_partial_archive(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); self.fixture(root)
            usage = archiver.shutil.disk_usage(root)._replace(free=0)
            with patch.object(archiver.shutil, "disk_usage", return_value=usage):
                _, plan = archiver.plan_archive(root, root/"no.tar", folders=self.folders)
                self.assertFalse(plan["enough_space"])
                with self.assertRaises(OSError):
                    archiver.build_archive(root, root/"no.tar", folders=self.folders)
            self.assertFalse((root/"no.tar.partial").exists())

    def test_mutating_file_during_stream_never_publishes_archive(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); source = self.fixture(root)
            # Inventory visits this file first, so the mutation occurs while
            # its own descriptor is still being checked after streaming.
            changed_path = source.parent / ".hidden"
            original = archiver.HashReader.read
            changed = False
            def changing(reader, size=-1):
                nonlocal changed
                data = original(reader, size)
                if not changed:
                    with changed_path.open("ab") as handle:
                        handle.write(b"changed")
                    changed = True
                return data
            with patch.object(archiver.HashReader, "read", changing), self.assertRaises(RuntimeError):
                archiver.build_archive(root, root/"no.tar", folders=self.folders)
            self.assertTrue((root/"no.tar.partial").exists())
            self.assertFalse((root/"no.tar").exists())
            self.assertTrue(changed_path.read_bytes().endswith(b"changed"))

    def test_added_source_file_is_detected_by_final_inventory(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); source = self.fixture(root)
            original = archiver.HashReader.read
            def adding(reader, size=-1):
                data = original(reader, size)
                (source.parent / "new-file").write_bytes(b"new")
                return data
            with patch.object(archiver.HashReader, "read", adding), self.assertRaises(RuntimeError):
                archiver.build_archive(root, root/"no.tar", folders=self.folders)
            self.assertTrue((root/"no.tar.partial").exists())
            self.assertFalse((root/"no.tar").exists())

    def test_two_parts_cover_all_eight_complete_folders_with_distinct_manifests(self):
        self.assertEqual(set(archiver.PARTS[1]) | set(archiver.PARTS[2]), set(archiver.FOLDERS))
        self.assertFalse(set(archiver.PARTS[1]) & set(archiver.PARTS[2]))
        self.assertEqual(len(archiver.PARTS[1]), 7)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for folder in archiver.FOLDERS:
                d = root/"results"/folder
                d.mkdir(parents=True)
                (d/"complete.txt").write_text(folder)
            manifests = []
            for part in (1, 2):
                output = root/f"exp3_transfer_0{part}.tar"
                archiver.build_archive(root, output, folders=archiver.PARTS[part], part=part)
                manifest, instructions = archiver.auxiliary_names(part)
                manifests.append(manifest)
                with tarfile.open(output) as tf:
                    self.assertIn(instructions, tf.getnames())
                    lines = tf.extractfile(manifest).read().decode().splitlines()
                    self.assertEqual({line.split("  ", 1)[1] for line in lines},
                                     {"results/"+folder+"/complete.txt" for folder in archiver.PARTS[part]})
            self.assertNotEqual(*manifests)


if __name__ == "__main__":
    unittest.main()
