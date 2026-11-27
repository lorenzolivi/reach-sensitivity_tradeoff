"""Durable, compressed storage for Exp2; no learner or torch dependency.

A checkpoint generation commits only when its manifest is durable.  Readers
verify compressed bytes and identities before deserializing.  An incomplete or
corrupt newest generation falls back to a previous verified generation; a
configuration/source identity mismatch never does.  Callers must restore all
scientific state from the returned payload, not reconstruct missing state.
"""
from __future__ import annotations

import contextlib
import csv
import errno
import gzip
import hashlib
import io
import json
import os
from pathlib import Path
import socket
import tempfile
import time
import uuid

import numpy as np


class StorageError(RuntimeError):
    """A storage operation could not be completed safely."""


class IdentityMismatch(StorageError):
    """A checkpoint belongs to another scientific configuration or source."""


class CheckpointIntegrityError(StorageError):
    """No complete, verified checkpoint generation can be recovered."""


class LockBusy(StorageError):
    """Another writer, or an unverifiable remote owner, owns this directory."""


def _canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"),
                      allow_nan=False, ensure_ascii=False).encode("utf-8")


def _sha_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _fsync_directory(directory):
    descriptor = os.open(str(directory), os.O_RDONLY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


@contextlib.contextmanager
def _atomic_binary(path):
    """Yield a temporary file; fsync and replace only after its writer succeeds."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    temporary = Path(temporary)
    try:
        with os.fdopen(descriptor, "wb") as handle:
            yield handle
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
        _fsync_directory(path.parent)
    finally:
        # A killed process may leave an uncommitted temporary file.  Readers
        # ignore it; only this invocation removes its own temporary file.
        temporary.unlink(missing_ok=True)


def atomic_write_json(path, payload):
    with _atomic_binary(path) as handle:
        handle.write(_canonical(payload))
        handle.write(b"\n")


def atomic_write_json_gz(path, payload, *, compresslevel=6):
    with _atomic_binary(path) as handle:
        with gzip.GzipFile(fileobj=handle, mode="wb", compresslevel=compresslevel, mtime=0) as compressed:
            # Stream JSON to avoid making an additional complete bank copy.
            for part in json.JSONEncoder(sort_keys=True, separators=(",", ":"),
                    allow_nan=False, ensure_ascii=False).iterencode(payload):
                compressed.write(part.encode("utf-8"))
            compressed.write(b"\n")


def resolve_artifact(path):
    """Resolve historical plain names to compressed artifacts without ambiguity.

    An explicitly existing path wins.  Otherwise, a requested plain filename
    resolves to its ``.gz`` counterpart when present.  Missing artifacts retain
    the original path so callers can use ``exists()`` or get a normal I/O error.
    """
    path = Path(path)
    compressed = Path(str(path) + ".gz")
    return compressed if not path.exists() and path.suffix != ".gz" and compressed.exists() else path


def read_json(path):
    path = resolve_artifact(path)
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8") as handle:
        return json.load(handle)


def atomic_write_csv_gz(path, rows, fieldnames=None, *, compresslevel=6):
    # A list allows field discovery without dropping columns found in later rows.
    if fieldnames is None:
        rows = list(rows)
        fieldnames = list(dict.fromkeys(key for row in rows for key in row))
    with _atomic_binary(path) as handle:
        with gzip.GzipFile(fileobj=handle, mode="wb", compresslevel=compresslevel, mtime=0) as compressed:
            text = io.TextIOWrapper(compressed, encoding="utf-8", newline="")
            try:
                writer = csv.DictWriter(text, fieldnames=fieldnames)
                writer.writeheader()
                writer.writerows(rows)
                text.flush()
            finally:
                # Leave ownership of the gzip/binary streams to their contexts.
                text.detach()


def read_csv(path):
    path = resolve_artifact(path)
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def atomic_save_npz(path, **arrays):
    """Lossless compressed numerical archive, rejecting pickle/object arrays."""
    clean = {name: np.asarray(value) for name, value in arrays.items()}
    if any(value.dtype.hasobject for value in clean.values()):
        raise ValueError("navigation numerical archives cannot contain object arrays")
    with _atomic_binary(path) as handle:
        np.savez_compressed(handle, **clean)


def _pid_alive(pid):
    if isinstance(pid, bool) or not isinstance(pid, int) or pid <= 0:
        raise LockBusy("writer lock contains an invalid process ID; inspect it manually")
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


@contextlib.contextmanager
def exclusive_lock(directory, *, filename=".navigation.lock"):
    """Exclusive crash-recoverable Unix writer lock, without unsafe lock unlinking.

    Kernel flock is released by process death.  The persistent ownership record
    additionally refuses an active live PID or a remote owner, even if a broken
    network lock implementation reports availability.  PID reuse conservatively
    requires manual inspection rather than risking a second writer.
    """
    import fcntl

    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / filename
    owner_path = directory / (filename + ".owner.json.gz")
    descriptor = os.open(path, os.O_RDWR | os.O_CREAT, 0o600)
    locked = False
    acquired = False
    owner = {"pid": os.getpid(), "hostname": socket.gethostname(),
             "token": uuid.uuid4().hex, "status": "active", "started_unix": time.time()}

    def replace_record(record):
        # Ownership is atomic separately from the persistent flock inode.  A
        # process killed while updating ownership cannot leave a truncated lock.
        atomic_write_json_gz(owner_path, record)

    try:
        try:
            fcntl.flock(descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as error:
            if error.errno in (errno.EACCES, errno.EAGAIN):
                raise LockBusy(f"another writer holds {path}") from error
            raise
        locked = True
        if owner_path.exists():
            try:
                previous = read_json(owner_path)
            except (OSError, EOFError, ValueError, UnicodeError) as error:
                raise LockBusy(f"writer ownership record is unreadable: {path}; inspect it manually") from error
            if not isinstance(previous, dict) or previous.get("status") not in ("active", "released"):
                raise LockBusy(f"writer ownership record is invalid: {path}; inspect it manually")
            if previous["status"] == "active":
                if previous.get("hostname") != owner["hostname"]:
                    raise LockBusy(f"writer lock belongs to remote host {previous.get('hostname')}; inspect it manually")
                if _pid_alive(previous.get("pid")):
                    raise LockBusy(f"writer process {previous['pid']} is still alive for {path}")
        replace_record(owner)
        _fsync_directory(directory)
        acquired = True
        yield owner
    finally:
        try:
            if acquired:
                replace_record({**owner, "status": "released", "released_unix": time.time()})
        finally:
            if locked:
                fcntl.flock(descriptor, fcntl.LOCK_UN)
            os.close(descriptor)


class CheckpointStore:
    """Two-or-more generation checkpoint transaction with verified fallback.

    ``state_writer(binary_file)`` and ``state_reader(binary_file)`` can be
    ``torch.save`` / ``torch.load`` wrappers.  The compressed payload is not
    interpreted here.  Only trusted local checkpoint files may be deserialized.
    """

    FORMAT = "exp2_checkpoint_generation_v1"

    def __init__(self, directory, identity, retain=2, compresslevel=3):
        if isinstance(retain, bool) or int(retain) != retain or retain < 2:
            raise ValueError("retain must keep at least two checkpoint generations")
        if isinstance(compresslevel, bool) or int(compresslevel) != compresslevel or not 1 <= compresslevel <= 9:
            raise ValueError("compresslevel must be an integer between 1 and 9")
        self.compresslevel = int(compresslevel)
        self.directory = Path(directory)
        # Round-trip removes caller mutability and checks JSON compatibility.
        self.identity = json.loads(_canonical(identity))
        self.identity_sha256 = hashlib.sha256(_canonical(self.identity)).hexdigest()
        self.retain = int(retain)
        self.last_recovery = None

    def _check_identity(self, *, create=False):
        path = self.directory / "identity.json.gz"
        if not path.exists():
            if not create:
                if self._manifests():
                    raise CheckpointIntegrityError("checkpoint identity envelope is missing")
                return
            atomic_write_json_gz(path, {"identity": self.identity, "identity_sha256": self.identity_sha256})
        try:
            stored = read_json(path)
            actual = hashlib.sha256(_canonical(stored["identity"])).hexdigest()
            if actual != stored["identity_sha256"]:
                raise CheckpointIntegrityError("checkpoint identity envelope checksum differs")
            if actual != self.identity_sha256 or stored["identity"] != self.identity:
                raise IdentityMismatch("checkpoint scientific/source/frozen identity differs")
        except (OSError, EOFError, ValueError, KeyError, TypeError) as error:
            raise CheckpointIntegrityError("checkpoint identity envelope is unreadable") from error

    def _manifests(self):
        if not self.directory.exists():
            return []
        return sorted(self.directory.glob("generation-*.manifest.json.gz"), reverse=True)

    def _paths(self, generation):
        stem = f"generation-{generation:012d}"
        return (self.directory / f"{stem}.bin.gz", self.directory / f"{stem}.metadata.json.gz",
                self.directory / f"{stem}.manifest.json.gz")

    def _verify(self, manifest_path):
        manifest = read_json(manifest_path)
        generation = manifest["generation"]
        if isinstance(generation, bool) or not isinstance(generation, int) or generation < 1:
            raise CheckpointIntegrityError("checkpoint generation is invalid")
        payload, metadata, expected_manifest = self._paths(generation)
        if expected_manifest != manifest_path or manifest.get("format") != self.FORMAT:
            raise CheckpointIntegrityError("checkpoint manifest format/path differs")
        if manifest["identity_sha256"] != self.identity_sha256:
            raise CheckpointIntegrityError("checkpoint generation identity differs from the verified store identity")
        # Reconstruct names from generation instead of trusting paths in files.
        if manifest["payload_file"] != payload.name or manifest["metadata_file"] != metadata.name:
            raise CheckpointIntegrityError("checkpoint manifest contains unexpected artifact paths")
        if _sha_file(payload) != manifest["payload_sha256"] or _sha_file(metadata) != manifest["metadata_sha256"]:
            raise CheckpointIntegrityError("checkpoint artifact checksum differs")
        metadata_value = read_json(metadata)
        if metadata_value["identity_sha256"] != self.identity_sha256 or metadata_value["generation"] != generation:
            raise CheckpointIntegrityError("checkpoint metadata envelope differs")
        return manifest, metadata_value["metadata"], payload

    def save(self, state_writer, metadata):
        self.directory.mkdir(parents=True, exist_ok=True)
        with exclusive_lock(self.directory, filename=".checkpoint.lock"):
            self._check_identity(create=True)
            # Include orphan artifact names in generation allocation; never
            # overwrite a previous attempt whose manifest failed to commit.
            generations = []
            for path in self.directory.glob("generation-*.*"):
                try:
                    generations.append(int(path.name.split(".", 1)[0].split("-", 1)[1]))
                except (ValueError, IndexError):
                    continue
            generation = max(generations, default=0) + 1
            payload_path, metadata_path, manifest_path = self._paths(generation)
            with _atomic_binary(payload_path) as handle:
                with gzip.GzipFile(fileobj=handle, mode="wb", compresslevel=self.compresslevel, mtime=0) as compressed:
                    state_writer(compressed)
            atomic_write_json_gz(metadata_path, {"generation": generation,
                "identity_sha256": self.identity_sha256, "metadata": metadata})
            manifest = {"format": self.FORMAT, "generation": generation,
                "identity_sha256": self.identity_sha256, "compression": {"format": "gzip", "level": self.compresslevel},
                "payload_file": payload_path.name,
                "payload_sha256": _sha_file(payload_path), "metadata_file": metadata_path.name,
                "metadata_sha256": _sha_file(metadata_path)}
            atomic_write_json_gz(manifest_path, manifest)  # transaction commit
            # This pointer is informational; recovery scans committed manifests.
            atomic_write_json_gz(self.directory / "latest.json.gz", manifest)
            self._prune()
            return manifest

    def load_latest(self, state_reader):
        self._check_identity()
        manifests = self._manifests()
        if not manifests:
            # No committed generation means no previous scientific work can be
            # resumed.  Partial first saves are never mistaken for a checkpoint.
            self.last_recovery = None
            return None
        invalid = []
        for path in manifests:
            try:
                manifest, metadata, payload_path = self._verify(path)
                with gzip.open(payload_path, "rb") as handle:
                    state = state_reader(handle)
                    # Consume to the end to check gzip CRC even if the reader
                    # stops after its object (pickle, for example, often does).
                    while handle.read(1024 * 1024):
                        pass
                self.last_recovery = {"generation": manifest["generation"],
                    "fallback": bool(invalid), "rejected_generations": invalid}
                return state, metadata, manifest["generation"]
            except IdentityMismatch:
                raise
            except Exception as error:
                # Deserialization failures are unusable generations too.  They
                # are recorded, never replaced with fabricated scientific state.
                invalid.append({"manifest": path.name, "error_type": type(error).__name__, "error": str(error)})
        raise CheckpointIntegrityError(f"no verified checkpoint generation remains: {invalid}")

    def _prune(self):
        valid = []
        for path in self._manifests():
            try:
                manifest, _, _ = self._verify(path)
                valid.append(manifest["generation"])
            except IdentityMismatch:
                raise
            except (StorageError, OSError, EOFError, ValueError, KeyError, TypeError):
                continue
        keep = set(valid[:self.retain])
        # After a successful commit, remove obsolete/corrupt/uncommitted older
        # generations, retaining at least the two newest verified generations.
        # Diagnostic recovery errors are exposed through last_recovery so the
        # caller can preserve them in its campaign audit before the next save.
        obsolete = []
        for path in self.directory.glob("generation-*.*"):
            try:
                generation = int(path.name.split(".", 1)[0].split("-", 1)[1])
            except (ValueError, IndexError):
                continue
            if generation not in keep:
                obsolete.append(path)
        markers = [path for path in obsolete if path.name.endswith(".manifest.json.gz")]
        for path in markers:
            path.unlink(missing_ok=True)
        if markers:
            _fsync_directory(self.directory)
        for path in obsolete:
            if path not in markers:
                path.unlink(missing_ok=True)
        # A killed writer may have left these uncommitted temporary files.  No
        # other checkpoint writer can be active while this store lock is held.
        for pattern in (".generation-*.tmp", ".latest.json.gz.*.tmp", ".identity.json.gz.*.tmp"):
            for path in self.directory.glob(pattern):
                path.unlink(missing_ok=True)
        _fsync_directory(self.directory)


def completed_result(directory, identity):
    """Verify and reuse terminal work without recording a fictitious resume."""
    directory = Path(directory)
    path = directory / "terminal.json.gz"
    if not path.exists():
        return None
    envelope = read_json(path)
    expected = hashlib.sha256(_canonical(identity)).hexdigest()
    state = envelope["state"]
    if (envelope["identity_sha256"] != expected or
            envelope["state_sha256"] != hashlib.sha256(_canonical(state)).hexdigest()):
        raise CheckpointIntegrityError("measurement terminal receipt identity/checksum differs")
    for name, digest in state.get("_artifacts", {}).items():
        if Path(name).name != name or Path(name).suffix != ".npz":
            raise CheckpointIntegrityError("invalid terminal artifact path")
        if not (directory/name).is_file() or _sha_file(directory/name) != digest:
            raise CheckpointIntegrityError(f"measurement artifact checksum differs: {name}")
    if "result" not in state:
        raise CheckpointIntegrityError("measurement terminal receipt lacks its result")
    return dict(state["result"], elapsed_seconds=state.get("_elapsed_seconds", 0.))

