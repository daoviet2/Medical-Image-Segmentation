import copy
import os
from typing import Any, Dict, Optional, Sequence
import yaml

def deep_merge(base: Dict[str, Any], override: Dict[str, Any]) -> Dict[str, Any]:
    merged = copy.deepcopy(base)
    for k, v in override.items():
        if k in merged and isinstance(merged[k], dict) and isinstance(v, dict):
            merged[k] = deep_merge(merged[k], v)
        else:
            merged[k] = copy.deepcopy(v)
    return merged

def apply_overrides(config: Dict[str, Any], overrides: Sequence[str]) -> Dict[str, Any]:
    if not overrides:
        return config

    for item in overrides:
        if not item or "=" not in item:
            continue
        key_str, val_str = item.split("=", 1)
        key_str = key_str.strip()
        val_str = val_str.strip()

        parsed_val = yaml.safe_load(val_str)

        parts = key_str.split(".")
        current = config
        for part in parts[:-1]:
            if part not in current or not isinstance(current[part], dict):
                current[part] = {}
            current = current[part]
        current[parts[-1]] = parsed_val

    return config

def load_config(
    config_path: str = "configs/base.yaml",
    overrides: Optional[Sequence[str]] = None,
) -> Dict[str, Any]:
    if not os.path.exists(config_path):
        raise FileNotFoundError(f"Không tìm thấy file cấu hình: {config_path}")

    with open(config_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f) or {}

    if "_base_" in cfg:
        base_rel_path = cfg.pop("_base_")

        cfg_dir = os.path.dirname(os.path.abspath(config_path))
        candidate_path = os.path.join(cfg_dir, base_rel_path)
        if not os.path.exists(candidate_path):
            candidate_path = base_rel_path

        base_cfg = load_config(candidate_path)
        cfg = deep_merge(base_cfg, cfg)

    if overrides:
        cfg = apply_overrides(cfg, overrides)

    return cfg
