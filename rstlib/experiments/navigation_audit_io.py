"""Incremental, verified storage for read-only Exp2 measurement audits."""
from __future__ import annotations

import pickle
import hashlib
import os
import time
from pathlib import Path

from rstlib.core import navigation_storage as storage


class AuditJob:
    """One resumable measurement, under the caller's campaign writer lock.

    Committed raw chunks are immutable. A corrupt latest generation or chunk
    may fall back to the preceding verified state; no scientific retry occurs.
    """

    def __init__(self, directory, identity, *, resume=False):
        self.directory = Path(directory)
        self.store = storage.CheckpointStore(self.directory / "checkpoint", identity)
        self.state = {}
        self.recovery = None
        self.started = time.monotonic()
        if not resume and self.directory.exists() and any(self.directory.iterdir()):
            raise ValueError(f"audit job already exists; use --resume: {self.directory}")
        self.directory.mkdir(parents=True, exist_ok=True)
        if resume:
            receipt = self.directory / "terminal.json.gz"
            if receipt.exists():
                envelope = storage.read_json(receipt)
                if (envelope["identity_sha256"] != self.store.identity_sha256 or
                        hashlib.sha256(storage._canonical(envelope["state"])).hexdigest() != envelope["state_sha256"]):
                    raise storage.CheckpointIntegrityError("audit terminal receipt identity/checksum differs")
                self._verify_artifacts(envelope["state"])
                loaded = (envelope["state"], {}, None)
                self.store.last_recovery = dict(terminal_receipt=True, fallback=False)
            else:
                # A forensic failure archive is evidence that a failed path
                # must not be replayed if its terminal receipt was interrupted.
                if (self.directory / "numerical_failure.npz").exists():
                    raise storage.CheckpointIntegrityError("failure evidence without terminal receipt; inspect before continuing")
                loaded = self.store.load_latest(self._read_verified)
            if loaded is not None:
                self.state = loaded[0]
                self.recovery = self.store.last_recovery
                # Separate durable ledger survives rollback of scientific state.
                path = self.directory / "resume_events.json.gz"
                events = storage.read_json(path) if path.exists() else []
                events.append(dict(time_unix=time.time(), recovery=self.recovery,
                    replay_note="saved state restored; CUDA replay need not be bitwise identical"))
                storage.atomic_write_json_gz(path, events)
                self._quarantine_rejected()

    def _quarantine_rejected(self):
        rejected = (self.recovery or {}).get("rejected_generations", [])
        if not rejected:
            return
        target = self.store.directory / "rejected" / str(time.time_ns())
        target.mkdir(parents=True)
        for item in rejected:
            marker = Path(item["manifest"])
            if marker.name != str(marker) or not marker.name.startswith("generation-"):
                raise storage.CheckpointIntegrityError("invalid rejected manifest path")
            stem = marker.name.removesuffix(".manifest.json.gz")
            # Remove the commit marker first. Generic pruning must not count a
            # checkpoint whose external raw chunks failed verification.
            for suffix in (".manifest.json.gz", ".metadata.json.gz", ".bin.gz"):
                path = self.store.directory / (stem + suffix)
                if path.exists():
                    os.replace(path, target / path.name)
        storage._fsync_directory(target)
        storage._fsync_directory(self.store.directory)

    def _read_verified(self, handle):
        state = pickle.load(handle)
        if not isinstance(state, dict):
            raise storage.CheckpointIntegrityError("audit state must be a mapping")
        self._verify_artifacts(state)
        return state

    def _verify_artifacts(self, state):
        for name, digest in state.get("_artifacts", {}).items():
            path = self._artifact_path(name)
            if not path.is_file() or storage._sha_file(path) != digest:
                raise storage.CheckpointIntegrityError(f"audit chunk checksum differs: {name}")

    def _artifact_path(self, name):
        path = Path(name)
        if path.name != str(path) or path.suffix != ".npz":
            raise ValueError("audit chunks must be local .npz filenames")
        return self.directory / path

    def save_npz(self, name, **arrays):
        path = self._artifact_path(name)
        artifacts = self.state.setdefault("_artifacts", {})
        if name in artifacts:
            raise ValueError(f"cannot overwrite a referenced audit chunk: {name}")
        storage.atomic_save_npz(path, **arrays)
        artifacts[name] = storage._sha_file(path)
        return path

    def commit(self):
        now = time.monotonic()
        self.state["_elapsed_seconds"] = self.state.get("_elapsed_seconds", 0.) + now - self.started
        self.started = now
        terminal = None
        if "result" in self.state:
            terminal = {k: self.state[k] for k in ("identity_hash", "result") if k in self.state}
        elif self.state.get("reach", {}).get("status") in ("complete", "numerical_failure"):
            terminal = dict(reach={k: self.state["reach"][k] for k in ("identity", "status", "report")})
        if terminal is not None:
            terminal.update(_artifacts=self.state.get("_artifacts", {}),
                            _elapsed_seconds=self.state["_elapsed_seconds"])
            # This independent commit precedes rolling-checkpoint replacement.
            # Corrupt-latest fallback cannot retry an observed terminal failure.
            storage.atomic_write_json_gz(self.directory / "terminal.json.gz", dict(
                identity_sha256=self.store.identity_sha256, state=terminal,
                state_sha256=hashlib.sha256(storage._canonical(terminal)).hexdigest()))
        self.store.save(lambda handle: pickle.dump(self.state, handle, protocol=5),
                        dict(raw_chunks=len(self.state.get("_artifacts", {}))))
