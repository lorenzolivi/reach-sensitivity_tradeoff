"""Python 3.13 origin paths load on 3.11 without relaxing archive verification."""
import io
import pathlib
import pickle
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from rstlib.core import navigation_storage as storage
from rstlib.experiments import rnn_navigation_audit as audit


def relocated_path(name="PosixPath", value="relative/origin"):
    # Explicit protocol-0 fixture is independent of the Python running tests.
    return f"cpathlib._local\n{name}\n(V{value}\ntR.".encode("ascii")


class OriginPortabilityTests(unittest.TestCase):
    def test_private_module_can_be_unavailable(self):
        for name in ("PosixPath", "PurePosixPath", "PureWindowsPath", "Path", "PurePath"):
            with self.subTest(name=name), patch.dict(sys.modules, {"pathlib._local": None}):
                raw = relocated_path(name)
                with self.assertRaises(ModuleNotFoundError):
                    pickle.loads(raw)
                restored = audit._load_frozen_origin(io.BytesIO(raw))
                expected = getattr(pathlib, name)("relative/origin")
                self.assertEqual(type(restored), type(expected))
                self.assertEqual(restored, expected)

    def test_other_classes_are_not_remapped(self):
        with patch.dict(sys.modules, {"pathlib._local": None}):
            with self.assertRaises(ModuleNotFoundError):
                audit._load_frozen_origin(io.BytesIO(relocated_path("UnexpectedClass")))
        # Old public-module pickles continue to load identically.
        public = relocated_path().replace(b"pathlib._local", b"pathlib")
        self.assertEqual(audit._load_frozen_origin(io.BytesIO(public)), pickle.loads(public))

    def test_tensor_and_array_state_preserved(self):
        torch = audit.navigation.shared._torch()
        original = dict(model={"weight": torch.arange(12).reshape(3, 4)},
            actuator_rng=np.random.default_rng(7).bit_generator.state,
            rates=np.linspace(.001, .1, 8), metadata={"prefix": Path("saved/origin")})
        encoded = pickle.dumps(original, protocol=5)
        with patch.dict(sys.modules, {"pathlib._local": None}):
            restored = audit._load_frozen_origin(io.BytesIO(encoded))
        self.assertTrue(torch.equal(original["model"]["weight"], restored["model"]["weight"]))
        np.testing.assert_array_equal(original["rates"], restored["rates"])
        self.assertEqual(original["metadata"], restored["metadata"])
        self.assertEqual(original["actuator_rng"], restored["actuator_rng"])

    def test_origin_hashes_identity_and_original_bytes_still_checked(self):
        record = dict(candidate_id="k000_e000", seed=17, origin_model_sha256="model-hash")
        manifest = dict(scientific_config_sha256="config", source_hashes={"source": "hash"},
            stage="development", planned_seeds=[17], contract="navigation", device="cpu")
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp)
            directory = source / "checkpoints/origins/k000_e000_s17"
            identity = dict(manifest, candidate_id=record["candidate_id"], seed=record["seed"])
            store = storage.CheckpointStore(directory, identity)
            marker = store.save(lambda f: f.write(relocated_path()), {})
            before = {p.name: p.read_bytes() for p in directory.iterdir() if p.is_file()}
            with patch.dict(sys.modules, {"pathlib._local": None}):
                payload, provenance = audit.origin_payload(source, manifest, record)
            self.assertEqual(payload, Path("relative/origin"))
            self.assertFalse(provenance["recovery"]["fallback"])
            self.assertEqual(before, {p.name: p.read_bytes() for p in directory.iterdir() if p.is_file()})
            with self.assertRaises(storage.IdentityMismatch):
                audit.origin_payload(source, dict(manifest, scientific_config_sha256="changed"), record)
            # A compatible decoder must never be called for corrupt bytes.
            (directory / marker["payload_file"]).write_bytes(b"corrupt payload")
            with patch.object(audit, "_load_frozen_origin", side_effect=AssertionError("decoded unchecked bytes")):
                with self.assertRaisesRegex(storage.CheckpointIntegrityError, "checksum differs"):
                    audit.origin_payload(source, manifest, record)


if __name__ == "__main__":
    unittest.main()
