"""YAML configuration loading with inheritance and deep merge."""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any, Dict, List, Mapping, MutableMapping, Optional, Union

import yaml


def _deep_merge(base: MutableMapping[str, Any], override: Mapping[str, Any]) -> MutableMapping[str, Any]:
    """Recursively merge *override* into *base* (in-place) and return *base*."""
    for key, value in override.items():
        if (
            key in base
            and isinstance(base[key], MutableMapping)
            and isinstance(value, Mapping)
        ):
            _deep_merge(base[key], value)  # type: ignore[arg-type]
        else:
            base[key] = copy.deepcopy(value)
    return base


def _load_yaml(path: Path) -> Dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f)
    if data is None:
        return {}
    if not isinstance(data, dict):
        raise ValueError(f"Config root must be a mapping: {path}")
    return data


def load_config(
    path: Union[str, Path],
    overrides: Optional[Mapping[str, Any]] = None,
) -> Dict[str, Any]:
    """Load a YAML config with optional ``_base_`` inheritance.

    Supports:
      - ``_base_: configs/base.yaml`` (single parent)
      - ``_base_: [configs/base.yaml, configs/data.yaml]`` (multiple, left-to-right)
    """
    path = Path(path).resolve()
    if not path.is_file():
        raise FileNotFoundError(f"Config not found: {path}")

    raw = _load_yaml(path)
    bases = raw.pop("_base_", None)
    merged: Dict[str, Any] = {}

    if bases is not None:
        if isinstance(bases, str):
            bases = [bases]
        if not isinstance(bases, list):
            raise ValueError(f"_base_ must be str or list in {path}")
        for base_rel in bases:
            base_path = Path(base_rel)
            if not base_path.is_absolute():
                # resolve relative to config file, then project root
                candidates = [
                    path.parent / base_path,
                    Path.cwd() / base_path,
                ]
                found = next((c for c in candidates if c.is_file()), None)
                if found is None:
                    raise FileNotFoundError(
                        f"Base config '{base_rel}' not found for {path}. "
                        f"Tried: {[str(c) for c in candidates]}"
                    )
                base_path = found
            parent = load_config(base_path)
            _deep_merge(merged, parent)

    _deep_merge(merged, raw)
    if overrides:
        _deep_merge(merged, dict(overrides))
    merged["_config_path"] = str(path)
    return merged


def save_config(config: Mapping[str, Any], path: Union[str, Path]) -> None:
    """Write config to YAML (drops internal keys starting with underscore except known)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    to_dump = {k: v for k, v in config.items() if not str(k).startswith("_")}
    with path.open("w", encoding="utf-8") as f:
        yaml.safe_dump(to_dump, f, default_flow_style=False, sort_keys=False)


def get_nested(config: Mapping[str, Any], dotted: str, default: Any = None) -> Any:
    """Get ``config['a']['b']`` via ``get_nested(config, 'a.b')``."""
    cur: Any = config
    for part in dotted.split("."):
        if not isinstance(cur, Mapping) or part not in cur:
            return default
        cur = cur[part]
    return cur


def ensure_list(value: Any) -> List[Any]:
    if value is None:
        return []
    if isinstance(value, list):
        return value
    return [value]
