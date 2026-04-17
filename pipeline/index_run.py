#!/usr/bin/env python3
"""
指数 ETF 流水线：仅支持 develop 形总控（与 resource/develop/yamls/develop.yaml 结构对齐）。

用法:
  python pipeline/index_run.py [--config YAML] [--date PREDICT_END_DATE] STEP

  --config 默认 resource/index/yamls/develop.yaml
  --date   覆盖 YAML 中的 predict_end_date（子目录名）

总控须含 train_start_date、train_end_date、predict_*、base_dir、steps 等，参见 develop.yaml。

STEP 见 argparse choices；别名: download→downloader, rama_features→rama_dump, train→atom_train, predict→atom_predict。

需在项目根目录执行；已配置 TUSHARE_TOKEN。

直接执行本文件时（python pipeline/index_run.py），sys.path 会以 pipeline/ 为首选，
会把同目录下的 pipeline.py 当成顶层模块「pipeline」，导致无法加载包 pipeline。
故先将项目根目录插入 sys.path。
"""
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pipeline.index_common import load_yaml_config, resolve_path as _resolve
from pipeline.index_develop_runner import run_index_develop_pipeline

DEFAULT_PIPELINE_YAML = ROOT / "resource/index/yamls/develop.yaml"


def main():
    p = argparse.ArgumentParser(description="index 官方日线 pipeline（develop 形总控，窄宇宙指数 ts_code）")
    p.add_argument(
        "-c",
        "--config",
        type=str,
        default=str(DEFAULT_PIPELINE_YAML),
        help="总控 YAML（默认: " + str(DEFAULT_PIPELINE_YAML.relative_to(ROOT)) + "）",
    )
    p.add_argument(
        "--date",
        type=str,
        default=None,
        help="覆盖 predict_end_date（如 20251231）",
    )
    p.add_argument(
        "step",
        nargs="?",
        default="all",
        choices=[
            "all",
            "download",
            "downloader",
            "usim",
            "rama_label",
            "rama_mine",
            "rama_features",
            "rama_dump",
            "patch_atom",
            "train",
            "atom_train",
            "predict",
            "atom_predict",
            "holds",
            "backtest",
            "trader",
        ],
        help="要执行的步骤；省略则执行 YAML 中 steps 全部",
    )
    args = p.parse_args()

    cfg_path = _resolve(args.config, ROOT)
    cfg = load_yaml_config(cfg_path)

    if cfg.get("train_start_date") is None:
        print(
            "错误：总控 YAML 缺少 train_start_date。\n"
            "请使用 develop 形配置，例如复制并修改 resource/index/yamls/develop.yaml",
            file=sys.stderr,
        )
        sys.exit(2)

    print(f"[index_run] config={cfg_path}")
    run_index_develop_pipeline(ROOT, cfg, args.date, args.step)


if __name__ == "__main__":
    main()
