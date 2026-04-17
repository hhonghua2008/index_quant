#!/usr/bin/env python3
"""
根据 Rama dump 的 features.npy / label.npy 更新 atom YAML 中的占位 shape（999001..999004）与 fea_* .dimension。

默认路径面向 resource/index（指数日线窄宇宙）；调度器在 patch_atom 步骤传入 --features / --label / --atom-yaml。

用法:
  python resource/index/scripts/patch_atom_shapes.py
  python resource/index/scripts/patch_atom_shapes.py \\
    --features run_dir/index/<date>/features/index_m/features.npy \\
    --label run_dir/index/<date>/features/index_label/label.npy \\
    --atom-yaml resource/index/yamls/atom_index.yaml
"""
import argparse
import re
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
DEFAULT_FEA = ROOT / "run_dir/index/features/index_m/features.npy"
DEFAULT_LAB = ROOT / "run_dir/index/features/index_label/label.npy"
DEFAULT_ATOM = ROOT / "resource/index/yamls/atom_index.yaml"


def _resolve(path_str: str, base: Path) -> Path:
    p = Path(path_str)
    return p if p.is_absolute() else (base / path_str).resolve()


def main():
    ap = argparse.ArgumentParser(description="Patch atom_index.yaml (or sibling) shapes from npy dumps")
    ap.add_argument(
        "--features",
        default=str(DEFAULT_FEA),
        help="features.npy 路径",
    )
    ap.add_argument(
        "--label",
        default=str(DEFAULT_LAB),
        help="label.npy 路径",
    )
    ap.add_argument(
        "--atom-yaml",
        default=str(DEFAULT_ATOM),
        help="待更新的 Atom YAML",
    )
    args = ap.parse_args()

    fea_path = _resolve(args.features, ROOT)
    lab_path = _resolve(args.label, ROOT)
    atom_path = _resolve(args.atom_yaml, ROOT)

    if not fea_path.exists() or not lab_path.exists():
        raise SystemExit(f"缺少 {fea_path} 或 {lab_path}，请先完成 Rama Dump。")
    feat = np.load(fea_path, mmap_mode="r")
    lab = np.load(lab_path, mmap_mode="r")
    if feat.ndim != 3 or lab.ndim != 3:
        raise SystemExit(f"期望 3D 数组，got feat {feat.shape}, lab {lab.shape}")
    d, n, f_dim = feat.shape
    d2, n2, l_dim = lab.shape
    if d != d2 or n != n2:
        raise SystemExit(f"日期/标的维度不一致: feat {feat.shape} vs lab {lab.shape}")
    text = atom_path.read_text(encoding="utf-8")
    text = text.replace("- 999001", f"- {d}", 2)
    text = text.replace("- 999002", f"- {n}", 2)
    text = text.replace("- 999003", f"- {f_dim}", 1)
    text = text.replace("- 999004", f"- {l_dim}", 1)
    if "999001" in text or "999002" in text or "999003" in text or "999004" in text:
        raise SystemExit(f"仍有未替换的占位符，请检查 {atom_path} 是否含 999001..999004。")
    text = re.sub(r"(fea_\w+:\n      dimension: )\d+", rf"\g<1>{f_dim}", text, count=1)
    atom_path.write_text(text, encoding="utf-8")
    print(f"已更新 {atom_path}: D={d}, N={n}, F={f_dim}, L={l_dim}")


if __name__ == "__main__":
    main()
