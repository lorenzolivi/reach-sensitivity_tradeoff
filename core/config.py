"""Configuration loading with a tiny YAML-subset parser.

The project keeps dependencies minimal for smoke tests. If PyYAML is available
we use it; otherwise profiles are parsed with the simple two-level YAML subset
used in configs/*.yaml.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[1]
CONFIG_DIR = PROJECT_ROOT / "configs"


def _parse_scalar(value: str) -> Any:
    value = value.strip()
    if value.lower() in {"true", "false"}:
        return value.lower() == "true"
    try:
        if any(ch in value for ch in (".", "e", "E")):
            return float(value)
        return int(value)
    except ValueError:
        return value.strip("\"'")


def _fallback_yaml(text: str) -> dict[str, dict[str, Any]]:
    data: dict[str, dict[str, Any]] = {}
    section: str | None = None
    for raw in text.splitlines():
        line = raw.split("#", 1)[0].rstrip()
        if not line.strip():
            continue
        if not line.startswith(" ") and line.endswith(":"):
            section = line[:-1].strip()
            data[section] = {}
            continue
        if section is None:
            raise ValueError(f"Key outside section in config line: {raw!r}")
        if ":" not in line:
            raise ValueError(f"Unsupported config line: {raw!r}")
        key, value = line.split(":", 1)
        data[section][key.strip()] = _parse_scalar(value)
    return data


def load_profile(profile: str) -> dict[str, dict[str, Any]]:
    path = CONFIG_DIR / f"{profile}.yaml"
    if not path.exists():
        raise FileNotFoundError(f"Unknown profile {profile!r}: {path}")
    text = path.read_text()
    try:
        import yaml  # type: ignore

        loaded = yaml.safe_load(text)
        if not isinstance(loaded, dict):
            raise ValueError(f"Profile did not parse to a mapping: {path}")
        return loaded
    except ModuleNotFoundError:
        return _fallback_yaml(text)
