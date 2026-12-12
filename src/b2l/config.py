"""YAML config loading with `_base_` inheritance, ${ENV} expansion and CLI overrides.

Example:
    cfg = load_config("configs/stage4_mse.yaml", overrides=["train.epochs=3"])
"""
from __future__ import annotations

import copy
import os
import re
from pathlib import Path
from typing import Any, Iterable

import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
_ENV_RE = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)\}")
_FMT_RE = re.compile(r"\{([A-Za-z_][A-Za-z0-9_]*)\}")


class ConfigError(RuntimeError):
    pass


def _deep_merge(base: dict, override: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in override.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _deep_merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def _resolve_cfg_path(path: str | Path) -> Path:
    p = Path(path)
    for cand in (p, REPO_ROOT / p, REPO_ROOT / "configs" / p):
        if cand.exists():
            return cand.resolve()
    raise ConfigError(f"Config file not found: {path}")


def _load_raw(path: str | Path) -> dict:
    path = _resolve_cfg_path(path)
    with open(path) as f:
        cfg = yaml.safe_load(f) or {}
    base = cfg.pop("_base_", None)
    if base:
        cfg = _deep_merge(_load_raw(path.parent / base), cfg)
    return cfg


def _set_dotted(cfg: dict, key: str, value: Any) -> None:
    node = cfg
    parts = key.split(".")
    for p in parts[:-1]:
        node = node.setdefault(p, {})
    node[parts[-1]] = value


def apply_overrides(cfg: dict, overrides: Iterable[str] | None) -> dict:
    for item in overrides or []:
        if "=" not in item:
            raise ConfigError(f"Override must be key=value, got: {item}")
        k, v = item.split("=", 1)
        _set_dotted(cfg, k.strip(), yaml.safe_load(v))
    return cfg


def _expand(obj: Any, ctx: dict) -> Any:
    if isinstance(obj, dict):
        return {k: _expand(v, ctx) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_expand(v, ctx) for v in obj]
    if isinstance(obj, str):
        def env_sub(m: re.Match) -> str:
            name = m.group(1)
            if name not in os.environ:
                raise ConfigError(
                    f"Environment variable ${{{name}}} is not set. Run `source configs/env.sh` first."
                )
            return os.environ[name]

        s = _ENV_RE.sub(env_sub, obj)
        return _FMT_RE.sub(lambda m: str(ctx[m.group(1)]) if m.group(1) in ctx else m.group(0), s)
    return obj


def load_config(path: str | Path, overrides: Iterable[str] | None = None) -> dict:
    cfg = apply_overrides(_load_raw(path), overrides)
    ctx = {
        "subject": cfg.get("subject"),
        "seed": cfg.get("split", {}).get("seed"),
        "mode": cfg.get("split", {}).get("mode"),
    }
    ctx = {k: v for k, v in ctx.items() if v is not None}
    cfg = _expand(cfg, ctx)
    cfg["_config_path"] = str(_resolve_cfg_path(path))
    return cfg


def repo_path(p: str | Path) -> Path:
    """Resolve a path relative to the repository root (absolute paths pass through)."""
    p = Path(p)
    return p if p.is_absolute() else REPO_ROOT / p


def dump_config(cfg: dict, path: str | Path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        yaml.safe_dump(cfg, f, sort_keys=False, allow_unicode=True)
