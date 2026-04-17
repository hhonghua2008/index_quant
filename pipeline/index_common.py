"""index 流水线共用：路径与 YAML 更新（无 numpy / pipeline 重依赖）"""
from pathlib import Path

import yaml


def resolve_path(path_str: str, base: Path) -> Path:
    p = Path(path_str)
    return p if p.is_absolute() else (base / path_str).resolve()


def rel_from_root(p: Path, root: Path) -> str:
    r = p.resolve().relative_to(root.resolve())
    return "./" + r.as_posix()


def load_yaml_config(config_path: Path) -> dict:
    if not config_path.exists():
        raise FileNotFoundError(f"配置不存在: {config_path}")
    with open(config_path, "r", encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}
    if not isinstance(data, dict):
        raise ValueError(f"YAML 根须为 mapping: {config_path}")
    return data


def update_yaml_config(config_path: str, updates: dict, output_path: str) -> str:
    with open(config_path, "r", encoding="utf-8") as f:
        config = yaml.load(f, Loader=yaml.FullLoader)
    for key_path, value in updates.items():
        keys = key_path.split(".")
        target = config
        for i, key in enumerate(keys[:-1]):
            if key.isdigit():
                idx = int(key)
                if not isinstance(target, list):
                    raise ValueError(f"list index in {key_path}: not a list")
                if idx >= len(target):
                    raise ValueError(f"list index {idx} oob in {key_path}")
                target = target[idx]
            else:
                if key not in target:
                    if i + 1 < len(keys) - 1 and keys[i + 1].isdigit():
                        target[key] = []
                    else:
                        target[key] = {}
                target = target[key]
        final_key = keys[-1]
        if final_key.isdigit():
            idx = int(final_key)
            if not isinstance(target, list):
                raise ValueError(f"cannot set list idx in {key_path}")
            while len(target) <= idx:
                target.append({})
            target[idx] = value
        else:
            if not isinstance(target, dict):
                raise ValueError(f"cannot set {final_key} in {key_path}")
            target[final_key] = value
    with open(output_path, "w", encoding="utf-8") as f:
        yaml.dump(config, f, default_flow_style=False, allow_unicode=True, sort_keys=False)
    return output_path
