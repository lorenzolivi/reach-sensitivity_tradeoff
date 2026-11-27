"""Exp2 storage recovery tests; no scientific simulation or training."""
import gzip
import json
import os
from pathlib import Path
import pickle
import socket
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from rstlib.core import navigation_storage as storage


class NavigationStorageTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)
        self.identity = {"source": {"runtime": "abc"}, "config": "def", "frozen": None}
        self.store = storage.CheckpointStore(self.root / "checkpoints", self.identity)

    def tearDown(self):
        self.temporary.cleanup()

    def save(self, value, metadata=None):
        return self.store.save(lambda handle: pickle.dump(value, handle, protocol=5), metadata or {"cursor": value})

    def load(self):
        return self.store.load_latest(pickle.load)

    def test_lossless_compressed_json_csv_and_numeric_archives(self):
        payload = {"values": [1, 2, None], "label": "β", "repeat": "abc" * 5000}
        storage.atomic_write_json_gz(self.root / "bank.json.gz", payload)
        self.assertEqual(storage.read_json(self.root / "bank.json.gz"), payload)
        self.assertLess((self.root / "bank.json.gz").stat().st_size, 1000)
        self.assertEqual(storage.read_json(self.root / "bank.json"), payload)
        self.assertEqual(storage.resolve_artifact(self.root / "bank.json"), self.root / "bank.json.gz")
        storage.atomic_write_json(self.root / "manifest.json", payload)
        self.assertEqual(storage.read_json(self.root / "manifest.json"), payload)
        rows = [{"a": 1, "b": "line\nbreak"}, {"a": 2, "b": "β"}]
        storage.atomic_write_csv_gz(self.root / "table.csv.gz", iter(rows))
        self.assertEqual(storage.read_csv(self.root / "table.csv.gz"),
                         [{"a": str(row["a"]), "b": row["b"]} for row in rows])
        values = np.array([np.nan, np.inf, -0.0, np.nextafter(1., 2.)], dtype=np.float64)
        storage.atomic_save_npz(self.root / "raw.npz", values=values, ints=np.arange(10))
        with np.load(self.root / "raw.npz", allow_pickle=False) as archive:
            self.assertEqual(archive["values"].tobytes(), values.tobytes())
            np.testing.assert_array_equal(archive["ints"], np.arange(10))
        with self.assertRaisesRegex(ValueError, "object"):
            storage.atomic_save_npz(self.root / "bad.npz", unsafe=np.array([{}], dtype=object))
        self.assertFalse((self.root / "bad.npz").exists())

    def test_failed_atomic_replace_preserves_old_artifact(self):
        path = self.root / "record.json.gz"
        storage.atomic_write_json_gz(path, {"good": 1})
        with patch.object(storage.os, "replace", side_effect=OSError("crash before rename")):
            with self.assertRaisesRegex(OSError, "crash"):
                storage.atomic_write_json_gz(path, {"good": 2})
        self.assertEqual(storage.read_json(path), {"good": 1})
        self.assertEqual(list(self.root.glob(".*.tmp")), [])
        with self.assertRaises(ValueError):
            storage.atomic_write_json_gz(path, {"invalid": float("nan")})
        self.assertEqual(storage.read_json(path), {"good": 1})

    def test_checkpoint_callback_roundtrip_and_exact_metadata(self):
        value = {"array": np.arange(10), "rng": ("complete", 42), "nested": {"optimizer": [1.5, 2.]}}
        self.save(value, {"phase": "branch", "step": 17, "terminal_numerical_failure": False})
        recovered, metadata, generation = self.load()
        np.testing.assert_array_equal(recovered["array"], value["array"])
        self.assertEqual(recovered["rng"], value["rng"])
        self.assertEqual(metadata["step"], 17)
        self.assertEqual(generation, 1)
        self.assertFalse(self.store.last_recovery["fallback"])
        self.assertTrue((self.store.directory / "generation-000000000001.bin.gz").exists())

    def test_killed_temporary_write_and_failed_callback_do_not_commit(self):
        self.save("first")
        # A SIGKILL can leave an arbitrary partial temporary, which recovery
        # ignores even if its name resembles a new generation.
        (self.store.directory / ".generation-000000000002.bin.gz.dead.tmp").write_bytes(b"partial")
        def broken(handle):
            handle.write(b"partial")
            raise RuntimeError("interrupted write")
        with self.assertRaisesRegex(RuntimeError, "interrupted"):
            self.store.save(broken, {"cursor": "uncommitted"})
        self.assertEqual(self.load(), ("first", {"cursor": "first"}, 1))
        self.assertEqual(len(list(self.store.directory.glob("*.manifest.json.gz"))), 1)

    def test_manifest_commit_failure_preserves_previous_generation(self):
        self.save("first")
        original_replace = storage.os.replace
        def fail_manifest(source, target):
            if Path(target).name == "generation-000000000002.manifest.json.gz":
                raise OSError("commit interrupted")
            return original_replace(source, target)
        with patch.object(storage.os, "replace", side_effect=fail_manifest):
            with self.assertRaisesRegex(OSError, "commit interrupted"):
                self.save("second")
        self.assertEqual(self.load()[0], "first")
        self.save("third")
        self.assertEqual(self.load()[0], "third")
        self.assertFalse((self.store.directory / "generation-000000000002.bin.gz").exists())

    def test_corrupt_newest_falls_back_to_verified_previous_generation(self):
        self.save("first")
        second = self.save("second")
        (self.store.directory / second["payload_file"]).write_bytes(b"corrupt")
        self.assertEqual(self.load(), ("first", {"cursor": "first"}, 1))
        self.assertTrue(self.store.last_recovery["fallback"])
        self.assertEqual(len(self.store.last_recovery["rejected_generations"]), 1)
        self.save("third")
        self.assertEqual(self.load()[0], "third")
        self.assertEqual(len(list(self.store.directory.glob("*.manifest.json.gz"))), 2)

    def test_corrupt_manifest_and_uncommitted_latest_pointer_recover(self):
        self.save("first")
        self.save("second")
        newest = self.store.directory / "generation-000000000002.manifest.json.gz"
        newest.write_bytes(b"partial gzip")
        self.assertEqual(self.load()[0], "first")
        self.assertTrue(self.store.last_recovery["fallback"])

    def test_corrupt_metadata_and_all_bad_fail_closed(self):
        first = self.save("first")
        second = self.save("second")
        (self.store.directory / second["metadata_file"]).write_bytes(b"corrupt")
        self.assertEqual(self.load()[0], "first")
        (self.store.directory / first["metadata_file"]).write_bytes(b"corrupt")
        with self.assertRaisesRegex(storage.CheckpointIntegrityError, "no verified"):
            self.load()

    def test_bad_identity_is_never_a_reason_to_start_over(self):
        self.save("first")
        changed = storage.CheckpointStore(self.store.directory, {**self.identity, "config": "changed"})
        with self.assertRaisesRegex(storage.IdentityMismatch, "identity differs"):
            changed.load_latest(pickle.load)
        with self.assertRaises(storage.IdentityMismatch):
            changed.save(lambda handle: pickle.dump("replacement", handle), {})
        self.assertEqual(self.load()[0], "first")
        (self.store.directory / "identity.json.gz").unlink()
        with self.assertRaisesRegex(storage.CheckpointIntegrityError, "identity envelope is missing"):
            self.load()

    def test_retention_is_bounded_and_latest_pointer_is_not_required(self):
        for number in range(5):
            self.save(number)
        self.assertEqual(len(list(self.store.directory.glob("generation-*.*"))), 6)
        (self.store.directory / "latest.json.gz").write_text("broken")
        self.assertEqual(self.load()[0], 4)
        self.assertEqual(self.load()[2], 5)
        with self.assertRaises(ValueError):
            storage.CheckpointStore(self.root, self.identity, retain=1)

    def test_empty_store_returns_none_and_no_payload_is_deserialized(self):
        self.assertIsNone(self.load())
        self.assertFalse(self.store.directory.exists())

    def test_concurrent_writer_rejected_then_released_lock_reusable(self):
        with storage.exclusive_lock(self.root):
            with self.assertRaisesRegex(storage.LockBusy, "another writer"):
                with storage.exclusive_lock(self.root):
                    self.fail("second writer entered")
        with storage.exclusive_lock(self.root):
            pass
        owner = storage.read_json(self.root / ".navigation.lock.owner.json.gz")
        self.assertEqual(owner["status"], "released")

    def test_process_crash_releases_lock_and_dead_local_owner_recovers(self):
        code = "import os,sys; from rstlib.core.navigation_storage import exclusive_lock\nwith exclusive_lock(sys.argv[1]): os._exit(17)"
        completed = subprocess.run([sys.executable, "-c", code, str(self.root)], check=False,
                                   capture_output=True, text=True)
        self.assertEqual(completed.returncode, 17, completed.stderr)
        owner = storage.read_json(self.root / ".navigation.lock.owner.json.gz")
        self.assertEqual(owner["status"], "active")
        with storage.exclusive_lock(self.root):
            pass

    def test_remote_or_live_owner_never_cleared_automatically(self):
        owner_path = self.root / ".navigation.lock.owner.json.gz"
        for hostname, pid, message in [(socket.gethostname() + "-remote", 123, "remote"),
                                       (socket.gethostname(), os.getpid(), "still alive")]:
            storage.atomic_write_json_gz(owner_path, {"status": "active", "hostname": hostname, "pid": pid})
            with self.subTest(hostname=hostname), self.assertRaisesRegex(storage.LockBusy, message):
                with storage.exclusive_lock(self.root):
                    self.fail("unsafe ownership takeover")
            self.assertEqual(storage.read_json(owner_path)["pid"], pid)


if __name__ == "__main__":
    unittest.main()
