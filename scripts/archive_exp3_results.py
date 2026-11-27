#!/usr/bin/env python3
"""Package complete Exp3 folders into two sequential tar files.

Part 1 contains seven full folders; part 2 contains the full validation folder.
Each plain tar includes a SHA-256 manifest. Files are hashed while streaming,
so building does not require a second full read of the source data. A failed
build retains only an explicitly named .partial file; no source is removed.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
import hashlib
import io
import json
import math
import os
from pathlib import Path
import shutil
import stat
import sys
import tarfile
import tempfile
import time


FOLDERS = (
    "exp3_navigation_development_full", "exp3_navigation_reach_full",
    "exp3_navigation_fiber_full", "exp3_navigation_precision_full",
    "exp3_navigation_readout_full", "exp3_navigation_freeze_full",
    "exp3_navigation_validation_full", "exp3_navigation_lyapunov_calibration_full",
)
PARTS = {1: tuple(f for f in FOLDERS if f != "exp3_navigation_validation_full"),
         2: ("exp3_navigation_validation_full",)}
MANIFEST = "EXP3_TRANSFER_SHA256SUMS"
INSTRUCTIONS = "EXP3_TRANSFER_README.txt"


def auxiliary_names(part):
    return ((f"EXP3_TRANSFER_PART{part}_SHA256SUMS", f"EXP3_TRANSFER_PART{part}_README.txt")
            if part is not None else (MANIFEST, INSTRUCTIONS))


def instructions(folders, part):
    manifest, _ = auxiliary_names(part)
    label = f"Part {part} of 2" if part is not None else "Complete-folder archive"
    return (f"""Complete Exp3 result-folder transfer: {label}

This tar contains all files in these official folders, under results/:
""" + "".join("  "+f+"/\n" for f in folders) + f"""
It contains no subset of checkpoints, no new measurements and no code checkout.
Synchronize the repository code separately before running new measurements.

From the destination repository root, extract this plain tar:
  tar -xf /path/to/exp3_transfer_0{part or 'N'}.tar
Then verify every extracted regular file:
  sha256sum -c {manifest}
On macOS the equivalent is:
  shasum -a 256 -c {manifest}

Extract into an empty destination, or one where the listed result folders are
absent, to avoid overwriting an existing result archive. Other result folders
need not be removed. Keep the complete source folders until transfer verifies.
The outer .tar.sha256 sidecar is optional for transfer; its digest verifies the
archive itself. The manifest inside this single tar verifies every data file.
Build part 1 first. Transfer, extract and verify it before deleting its local
tar to make room for part 2. The script never deletes either source data or an
existing tar, and refuses to build when free space is insufficient.
Follow latex/PENDING_EXPERIMENTS.md in the synchronized code for run order.
""").encode("utf-8")


def signature(s):
    return (s.st_dev, s.st_ino, s.st_mode, s.st_size, s.st_mtime_ns, s.st_ctime_ns)


@dataclass(frozen=True)
class Entry:
    path: Path
    name: str
    snapshot: os.stat_result

    def info(self):
        t = tarfile.TarInfo(self.name)
        t.mode = stat.S_IMODE(self.snapshot.st_mode)
        t.mtime = self.snapshot.st_mtime
        t.type = tarfile.DIRTYPE if stat.S_ISDIR(self.snapshot.st_mode) else tarfile.REGTYPE
        t.size = 0 if t.isdir() else self.snapshot.st_size
        return t


class Progress:
    def __init__(self, interval=20):
        self.last = 0.0
        self.interval = interval

    def show(self, message, force=False):
        now = time.monotonic()
        if force or now - self.last >= self.interval:
            print(message, flush=True)
            self.last = now


def inventory(root, folders=FOLDERS, progress=None):
    root = Path(root).resolve()
    if (root / "results").is_symlink():
        raise ValueError("The source results directory must not be a symlink.")
    entries = []
    for folder in folders:
        source = root / "results" / folder
        if not source.is_dir() or source.is_symlink():
            raise ValueError(f"Missing complete source folder, or symlink: {source}")
        pending = [source]
        while pending:
            p = pending.pop()
            s = p.lstat()
            if not (stat.S_ISREG(s.st_mode) or stat.S_ISDIR(s.st_mode)):
                raise ValueError(f"Only regular files and directories are supported; refused: {p}")
            name = p.relative_to(root).as_posix()
            if any(c in name for c in ("\n", "\r", "\\")):
                raise ValueError(f"Filename cannot be represented safely in the checksum manifest: {p!r}")
            name.encode("utf-8", errors="strict")
            entries.append(Entry(p, name, s))
            if stat.S_ISDIR(s.st_mode):
                pending.extend(sorted(p.iterdir(), reverse=True))
            if progress:
                progress.show(f"[inventory] {len(entries):,} entries")
    return entries


def auxiliary_info(name, size):
    t = tarfile.TarInfo(name)
    t.mode = 0o644
    t.size = size
    return t


def member_bytes(info):
    return len(info.tobuf(format=tarfile.PAX_FORMAT)) + ((info.size + 511) // 512) * 512


def plan_archive(root, output, *, folders=FOLDERS, part=None, progress=None):
    root, output = Path(root).resolve(), Path(output).expanduser().absolute()
    if output.suffix != ".tar":
        raise ValueError("Use a .tar output: sources are already compressed and this creates one plain tar.")
    if not output.parent.is_dir():
        raise ValueError(f"Destination directory does not exist: {output.parent}")
    output = output.parent.resolve() / output.name
    if any(c in output.name for c in ("\n", "\r", "\\")):
        raise ValueError("The output filename cannot contain newline or backslash characters.")
    for folder in folders:
        source = root / "results" / folder
        if output == source or source in output.parents:
            raise ValueError("Archive output must be outside every input folder.")
    for p in (output, Path(str(output)+".partial"), Path(str(output)+".sha256"),
              Path(str(output)+".sha256.partial")):
        if p.exists() or p.is_symlink():
            raise FileExistsError(f"Will not overwrite existing output: {p}")
    entries = inventory(root, folders, progress)
    manifest_name, instructions_name = auxiliary_names(part)
    readme = instructions(folders, part)
    manifest_size = sum(67 + len(e.name.encode("utf-8")) for e in entries if stat.S_ISREG(e.snapshot.st_mode))
    size = sum(member_bytes(e.info()) for e in entries)
    size += member_bytes(auxiliary_info(instructions_name, len(readme)))
    size += member_bytes(auxiliary_info(manifest_name, manifest_size)) + 1024
    size = ((size + tarfile.RECORDSIZE - 1) // tarfile.RECORDSIZE) * tarfile.RECORDSIZE
    margin = max(1024**3, math.ceil(size * 0.01))
    free = shutil.disk_usage(output.parent).free
    report = dict(output=str(output), part=part, folders=["results/"+f for f in folders],
        files=sum(stat.S_ISREG(e.snapshot.st_mode) for e in entries),
        source_bytes=sum(e.snapshot.st_size for e in entries if stat.S_ISREG(e.snapshot.st_mode)),
        tar_bytes=size, margin_bytes=margin, required_free_bytes=size+margin,
        destination_free_bytes=free, enough_space=free >= size+margin,
        compression="none; complete original files retained")
    return entries, report


class HashWriter:
    def __init__(self, stream):
        self.stream, self.digest, self.bytes = stream, hashlib.sha256(), 0

    def write(self, data):
        n = self.stream.write(data)
        if n != len(data):
            raise OSError("Short archive write")
        self.digest.update(data)
        self.bytes += n
        return n


class HashReader:
    def __init__(self, stream, progress=None):
        self.stream, self.digest, self.progress = stream, hashlib.sha256(), progress

    def read(self, size=-1):
        data = self.stream.read(size)
        self.digest.update(data)
        if self.progress:
            self.progress()
        return data


def build_archive(root, output, *, folders=FOLDERS, part=None, progress=None):
    progress = progress or Progress()
    entries, report = plan_archive(root, output, folders=folders, part=part, progress=progress)
    if not report["enough_space"]:
        raise OSError(f"Insufficient space: need {report['required_free_bytes'] / 1024**3:.2f} GiB "
                      f"including margin, have {report['destination_free_bytes'] / 1024**3:.2f} GiB.")
    output = Path(report["output"])
    partial, checksum = Path(str(output)+".partial"), Path(str(output)+".sha256")
    checksum_partial = Path(str(checksum)+".partial")
    manifest_name, instructions_name = auxiliary_names(part)
    readme = instructions(folders, part)
    files = 0
    with partial.open("xb") as raw, tempfile.TemporaryFile(mode="w+b") as manifest:
        writer = HashWriter(raw)
        with tarfile.open(mode="w|", fileobj=writer, format=tarfile.PAX_FORMAT,
                          bufsize=1024**2, copybufsize=1024**2) as archive:
            archive.addfile(auxiliary_info(instructions_name, len(readme)), io.BytesIO(readme))
            for e in entries:
                if signature(e.path.lstat()) != signature(e.snapshot):
                    raise RuntimeError(f"Source changed since inventory: {e.path}")
                info = e.info()
                if info.isdir():
                    archive.addfile(info)
                    continue
                fd = os.open(e.path, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0))
                with os.fdopen(fd, "rb") as source:
                    if signature(os.fstat(source.fileno())) != signature(e.snapshot):
                        raise RuntimeError(f"Source changed before reading: {e.path}")
                    reader = HashReader(source, lambda: progress.show(
                        f"[archive] {files:,}/{report['files']:,} files; {writer.bytes / 1024**3:.2f} GiB written"))
                    archive.addfile(info, reader)
                    if (signature(os.fstat(source.fileno())) != signature(e.snapshot)
                            or signature(e.path.lstat()) != signature(e.snapshot)):
                        raise RuntimeError(f"Source changed while reading: {e.path}")
                manifest.write((reader.digest.hexdigest()+"  "+e.name+"\n").encode("utf-8"))
                files += 1
                progress.show(f"[archive] {files:,}/{report['files']:,} files; {writer.bytes / 1024**3:.2f} GiB written")
            progress.show("[verify] Rechecking complete source inventory for changes", force=True)
            final = inventory(root, folders, progress)
            if [(e.name, signature(e.snapshot)) for e in final] != [(e.name, signature(e.snapshot)) for e in entries]:
                raise RuntimeError("Source folders changed during archive creation; archive not published.")
            manifest.seek(0, os.SEEK_END)
            length = manifest.tell()
            manifest.seek(0)
            archive.addfile(auxiliary_info(manifest_name, length), manifest)
        raw.flush()
        os.fsync(raw.fileno())
        if writer.bytes != report["tar_bytes"]:
            raise RuntimeError(f"Unexpected tar size: {writer.bytes} != {report['tar_bytes']}")
    digest = writer.digest.hexdigest()
    with checksum_partial.open("x", encoding="utf-8") as f:
        f.write(digest+"  "+output.name+"\n")
        f.flush()
        os.fsync(f.fileno())
    # Linking publishes a complete file atomically and fails if a destination
    # appeared meanwhile. Unlike rename/replace it cannot overwrite an archive.
    os.link(partial, output)
    os.link(checksum_partial, checksum)
    partial.unlink()
    checksum_partial.unlink()
    progress.show(f"[complete] {output}\nSHA256 {digest}", force=True)
    return dict(report, sha256=digest, checksum_file=str(checksum))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--part", required=True, type=int, choices=(1, 2),
                        help="1: seven complete folders; 2: complete validation folder")
    parser.add_argument("--output", required=True, type=Path, help="Destination .tar outside the source folders")
    parser.add_argument("--plan-only", action="store_true", help="Inspect sizes and capacity without creating files")
    args = parser.parse_args(argv)
    root = Path(__file__).resolve().parents[1]
    try:
        if args.plan_only:
            _, report = plan_archive(root, args.output, folders=PARTS[args.part], part=args.part, progress=Progress())
        else:
            report = build_archive(root, args.output, folders=PARTS[args.part], part=args.part)
        print(json.dumps(report, indent=2), flush=True)
        return 0
    except (OSError, ValueError, RuntimeError, tarfile.TarError) as error:
        print(f"Error: {error}", file=sys.stderr, flush=True)
        print("Sources were not deleted. Any .partial files belong to this failed build; "
              "do not transfer them as a completed archive. Choose a fresh output or remove only "
              "those partial outputs before retrying. Publication requires a filesystem supporting hard links.",
              file=sys.stderr, flush=True)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
