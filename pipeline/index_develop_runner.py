"""
指数 ETF develop 形总控：train/eval/predict 日期、backdays、与 resource/develop 相近的模块块与步骤。
由 pipeline/index_run.py 调用。
"""
from __future__ import annotations

import hashlib
import json
import shutil
import subprocess
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import yaml

from pipeline.develop import calculate_develop_dates
from pipeline.index_common import rel_from_root, update_yaml_config


def _normalize_cluster(name: str | None) -> str:
    """main_atom.py 要求 Local / Kubernetes / Slurm（首字母大写）。"""
    raw = (name or "Local").strip()
    m = {"local": "Local", "kubernetes": "Kubernetes", "slurm": "Slurm"}
    if raw.lower() in m:
        return m[raw.lower()]
    if raw in ("Local", "Kubernetes", "Slurm"):
        return raw
    return "Local"


def _tpl_path(root: Path, resource_dir: str | None, path: str, base: str = "yamls") -> Path:
    ps = str(path)
    p = Path(path)
    if p.is_absolute():
        return p.resolve()
    if resource_dir and "/" not in ps:
        return (root / resource_dir / base / path).resolve()
    return (root / path).resolve()


def _build_templates(cfg: dict, root: Path) -> tuple[dict, dict, dict]:
    """返回 (config_templates, holds_options, backtest_options)，路径为绝对 Path。"""
    rd = cfg.get("resource_dir") or "resource/index"
    ct: dict = {}
    holds_opts: dict = {}
    backtest_opts: dict = {}

    dl = cfg.get("downloader") or {}
    t = dl.get("template") if isinstance(dl, dict) else dl
    ct["downloader"] = _tpl_path(root, rd, t) if t else None

    us = cfg.get("usim") or {}
    t = us.get("template") if isinstance(us, dict) else us
    ct["usim"] = _tpl_path(root, rd, t) if t else None

    rama = cfg.get("rama") or {}
    if isinstance(rama, dict):
        label_cfg = rama.get("label") or rama.get("daily_label")
        if label_cfg:
            tt = label_cfg.get("template") if isinstance(label_cfg, dict) else label_cfg
            ct["rama_daily_label"] = _tpl_path(root, rd, tt) if tt else None
        feats = rama.get("features") or rama.get("configs") or []
        rama_configs = []
        for f in feats:
            if not isinstance(f, dict):
                continue
            item = dict(f)
            for k in ("mine_template", "dump_template"):
                v = item.get(k)
                if v:
                    item[k] = _tpl_path(root, rd, v)
            if "dump_template" not in item and item.get("template"):
                item["dump_template"] = _tpl_path(root, rd, item.pop("template"))
            if "db_name" not in item and item.get("name"):
                item["db_name"] = f"{item['name']}.db"
            rama_configs.append(item)
        ct["rama_configs"] = rama_configs

    atom = cfg.get("atom") or {}
    models = atom.get("models") or atom.get("configs") or []
    atom_configs = []
    for m in models:
        if not isinstance(m, dict):
            continue
        item = dict(m)
        tpl = item.get("template")
        if tpl:
            item["template"] = _tpl_path(root, rd, tpl) if isinstance(tpl, str) else tpl
        atom_configs.append(item)
    ct["atom_configs"] = atom_configs

    h = cfg.get("holds") or {}
    if isinstance(h, dict) and h.get("template"):
        ct["holds"] = _tpl_path(root, rd, h["template"])
        holds_opts = {k: v for k, v in h.items() if k != "template"}

    b = cfg.get("backtest") or {}
    if isinstance(b, dict) and b.get("template"):
        bt = b["template"]
        ct["backtest"] = _tpl_path(root, rd, bt) if isinstance(bt, str) else Path(bt).resolve()
        backtest_opts = {k: v for k, v in b.items() if k != "template"}

    tr = cfg.get("trader") or {}
    if isinstance(tr, dict) and tr.get("template"):
        tt = tr["template"]
        ct["trader"] = _tpl_path(root, rd, tt) if isinstance(tt, str) else Path(tt).resolve()

    if not holds_opts.get("pred_signals") and ct.get("atom_configs"):
        holds_opts = dict(holds_opts)
        holds_opts["pred_signals"] = []
        for m in ct["atom_configs"]:
            od = m.get("output_dir", f"predictions/pred_{m.get('name', 'm')}")
            csvn = m.get("csv_name", f"{m.get('name', 'm')}.csv")
            holds_opts["pred_signals"].append({"file": f"{od}/{csvn}", "weight": 1.0})

    return ct, holds_opts, backtest_opts


def _step_alias(step: str) -> str:
    return {
        "download": "downloader",
        "rama_features": "rama_dump",
        "train": "atom_train",
        "predict": "atom_predict",
    }.get(step, step)


def _patch_script_path(cfg: dict, root: Path) -> Path:
    pa = (cfg.get("patch_atom") or {}).get("script", "scripts/patch_atom_shapes.py")
    p = Path(pa)
    if p.is_absolute():
        return p
    rd = cfg.get("resource_dir", "resource/index")
    return (root / rd / pa).resolve()


class IndexDevelopRunner:
    def __init__(self, root: Path, cfg: dict):
        self.root = root
        self.cfg = cfg
        self.resource_dir = cfg.get("resource_dir") or "resource/index"

        base = Path(cfg["base_dir"])
        self.base_dir = base if base.is_absolute() else (root / base).resolve()

        pe = cfg.get("predict_end_date")
        if pe is None:
            raise ValueError("develop 形配置需要 predict_end_date")
        self.date_str = str(int(str(pe).replace("-", "").strip()))
        self.date_dir = self.base_dir / self.date_str
        self.date_dir.mkdir(parents=True, exist_ok=True)

        def mod_dir(section: str, default_name: str) -> Path:
            sec = cfg.get(section) or {}
            d = sec.get("dir") if isinstance(sec, dict) else None
            if d:
                p = Path(d)
                return p if p.is_absolute() else (root / p).resolve()
            return self.date_dir / default_name

        self.raw_data_dir = mod_dir("downloader", "raw_data")
        self.usim_dir = mod_dir("usim", "usim")
        self.rama_db_dir = mod_dir("rama", "rama")

        atom_sec = cfg.get("atom") or {}
        ad = atom_sec.get("dir") if isinstance(atom_sec, dict) else None
        if ad:
            p = Path(ad)
            self.atom_root = p if p.is_absolute() else (root / p).resolve()
        else:
            self.atom_root = self.date_dir / "atom"
        self.atom_root.mkdir(parents=True, exist_ok=True)
        (self.atom_root / "checkpoint").mkdir(parents=True, exist_ok=True)

        holds_sec = cfg.get("holds") or {}
        hd = holds_sec.get("dir") if isinstance(holds_sec, dict) else None
        if hd:
            p = Path(hd)
            self.holds_dir = p if p.is_absolute() else (root / p).resolve()
        else:
            self.holds_dir = self.date_dir / "holds"

        bt_sec = cfg.get("backtest") or {}
        bd = bt_sec.get("dir") if isinstance(bt_sec, dict) else None
        if bd:
            p = Path(bd)
            self.backtest_output_dir = p if p.is_absolute() else (root / p).resolve()
        else:
            self.backtest_output_dir = self.holds_dir

        rama_sec = cfg.get("rama") or {}
        label_sec = (rama_sec.get("label") or {}) if isinstance(rama_sec, dict) else {}
        label_sub = label_sec.get("output_dir", "features/index_label")
        self.label_dir = self.date_dir / label_sub
        self.label_dir.mkdir(parents=True, exist_ok=True)

        self.log_dir = self.date_dir / "logs"
        self.log_dir.mkdir(parents=True, exist_ok=True)
        self.staged_dir = self.date_dir / "yamls"
        self.staged_dir.mkdir(parents=True, exist_ok=True)

        udata = str(self.usim_dir) if (self.usim_dir / "dates.npy").exists() else None
        self.dates = calculate_develop_dates(
            train_start_date=cfg["train_start_date"],
            train_end_date=cfg["train_end_date"],
            eval_start_date=cfg.get("eval_start_date"),
            eval_end_date=cfg.get("eval_end_date"),
            predict_start_date=cfg["predict_start_date"],
            predict_end_date=int(self.date_str),
            backdays=cfg.get("backdays", 365),
            udata_path=udata,
        )

        self.config_templates, self.holds_options, self.backtest_options = _build_templates(cfg, root)

        self.atom_section = cfg.get("atom") or {}
        rsec = cfg.get("rama")
        self.rama_section = rsec if isinstance(rsec, dict) else {}

    def _check_atom_train_done(self):
        if any((self.atom_root / "checkpoint").glob("*.pth.tar")):
            return True
        for m in self.config_templates.get("atom_configs", []):
            name = m.get("name", "atom_model")
            if ((self.atom_root / "checkpoint") / f"{name}.best.pth.tar").exists():
                return True
        return False

    def _check_atom_predict_done(self):
        for m in self.config_templates.get("atom_configs", []):
            out_dir = self.date_dir / m.get("output_dir", f"predictions/pred_{m.get('name', 'm')}")
            csv_name = m.get("csv_name", f"{m.get('name', 'm')}.csv")
            if (out_dir / csv_name).exists():
                return True
        return False

    def _check_rama_dump_done(self):
        for rc in self.config_templates.get("rama_configs") or []:
            out_sub = rc.get("output_dir", f"features/{rc.get('name', 'feature')}")
            if not (self.date_dir / out_sub / "features.npy").exists():
                return False
        return len(self.config_templates.get("rama_configs") or []) > 0

    def _check_rama_mine_done(self):
        rama_configs = self.config_templates.get("rama_configs") or []
        if len(rama_configs) == 0:
            return False
        for rc in rama_configs:
            db_name = rc.get("db_name", f"{rc.get('name', 'feature')}.db")
            if not (self.rama_db_dir / db_name).exists():
                return False
        return True

    def _check_step_completed(self, step: str) -> bool:
        step_checks = {
            "downloader": lambda: (self.raw_data_dir / "tradedays.txt").exists(),
            "usim": lambda: (self.usim_dir / "BaseData" / "close.npy").exists(),
            "rama_mine": self._check_rama_mine_done,
            "rama_label": lambda: (self.label_dir / "label.npy").exists(),
            "rama_dump": self._check_rama_dump_done,
            "patch_atom": lambda: (self.staged_dir / "atom_patched_base.yaml").exists(),
            "atom_train": self._check_atom_train_done,
            "atom_predict": self._check_atom_predict_done,
            "holds": lambda: (self.holds_dir / "hold_top.csv").exists(),
            "backtest": lambda: (self.backtest_output_dir / "backtest_summary.json").exists(),
            "trader": lambda: (self.log_dir / "trader.log").exists(),
        }
        if step in step_checks:
            return step_checks[step]()
        return False

    def rel(self, p: Path) -> str:
        return rel_from_root(p, self.root)

    def _get_progress_file(self) -> Path:
        return self.staged_dir / "progress.json"

    def _get_config_hash(self) -> str:
        config_str = json.dumps(
            {
                "train_start_date": self.cfg.get("train_start_date"),
                "train_end_date": self.cfg.get("train_end_date"),
                "eval_start_date": self.cfg.get("eval_start_date"),
                "eval_end_date": self.cfg.get("eval_end_date"),
                "predict_start_date": self.cfg.get("predict_start_date"),
                "predict_end_date": self.cfg.get("predict_end_date"),
                "base_dir": str(self.base_dir),
                "raw_data_dir": str(self.raw_data_dir),
                "usim_dir": str(self.usim_dir),
                "rama_db_dir": str(self.rama_db_dir),
                "atom_root": str(self.atom_root),
                "holds_dir": str(self.holds_dir),
                "backtest_output_dir": str(self.backtest_output_dir),
                "steps": self.cfg.get("steps", []),
            },
            sort_keys=True,
        )
        return hashlib.md5(config_str.encode()).hexdigest()

    def _load_progress(self) -> dict:
        progress_file = self._get_progress_file()
        if progress_file.exists():
            try:
                with open(progress_file, "r", encoding="utf-8") as f:
                    progress = json.load(f)
                if progress.get("config_hash") == self._get_config_hash():
                    return progress
                print("[index_develop] progress config changed, restart from scratch")
            except Exception as e:
                print(f"[index_develop] failed to load progress: {e}", file=sys.stderr)
        return {"completed_steps": [], "config_hash": None}

    def _save_progress(self, completed_steps):
        progress_file = self._get_progress_file()
        progress_file.parent.mkdir(parents=True, exist_ok=True)
        progress = {
            "completed_steps": completed_steps,
            "config_hash": self._get_config_hash(),
            "last_update": datetime.now().isoformat(),
        }
        with open(progress_file, "w", encoding="utf-8") as f:
            json.dump(progress, f, indent=2, ensure_ascii=False)

    def run_cmd(self, cmd: list):
        print("+", " ".join(str(x) for x in cmd))
        r = subprocess.run([str(x) for x in cmd], cwd=str(self.root))
        if r.returncode != 0:
            sys.exit(r.returncode)

    def step_downloader(self):
        tpl = self.config_templates.get("downloader")
        if not tpl or not Path(tpl).exists():
            raise FileNotFoundError(f"downloader 模板不存在: {tpl}")
        out = self.staged_dir / "downloader.yaml"
        update_yaml_config(
            str(tpl),
            {
                "raw_data_path": self.rel(self.raw_data_dir),
                "start_date": self.dates["usim_start_date"],
                "end_date": self.dates["usim_end_date"],
                "incremental": True,
            },
            str(out),
        )
        self.run_cmd(
            [sys.executable, "downloader/run.py", "-c", str(out), "--log", str(self.log_dir / "downloader.log")]
        )

    def step_usim(self):
        tpl = self.config_templates.get("usim")
        if not tpl or not Path(tpl).exists():
            raise FileNotFoundError(f"usim 模板不存在: {tpl}")
        out = self.staged_dir / "usim.yaml"
        up = self.rel(self.usim_dir).rstrip("/") + "/"
        update_yaml_config(
            str(tpl),
            {
                "raw_data_path": self.rel(self.raw_data_dir),
                "start_date": self.dates["usim_start_date"],
                "end_date": self.dates["usim_end_date"],
                "upath": up,
                "incremental_transform": True,
            },
            str(out),
        )
        self.run_cmd([sys.executable, "usim/run.py", "-c", str(out), "--log", str(self.log_dir / "usim.log")])

    def step_rama_mine(self):
        """Rama 特征挖掘（train 窗），需 rama.features[].mine_template；与 pipeline/develop.py step2_rama_mine 一致。"""
        self.rama_db_dir.mkdir(parents=True, exist_ok=True)
        rcs = self.config_templates.get("rama_configs") or []
        rama_targets = self.rama_section.get("targets")
        rama_target_weights = self.rama_section.get("target_weights")
        up = self.rel(self.usim_dir).rstrip("/") + "/"
        ran_any = False
        for rc in rcs:
            name = rc.get("name", "feature")
            mine_tpl = rc.get("mine_template")
            if not mine_tpl or not Path(mine_tpl).exists():
                print(f"[index_develop] skip rama_mine {name}: 无 mine_template 或文件不存在", file=sys.stderr)
                continue
            dbn = rc.get("db_name", f"{name}.db")
            out = self.staged_dir / f"rama_mine_{name}.yaml"
            updates = {
                "data.upath": up.rstrip("/"),
                "data.start_date": self.dates["train_start_date"],
                "data.end_date": self.dates["train_end_date"],
                "sql.options.database": self.rel(self.rama_db_dir / dbn),
            }
            targets = rc.get("targets") or rama_targets
            target_weights = rc.get("target_weights") or rama_target_weights
            if targets is not None:
                updates["targets"] = targets
                updates["target"] = None
                if target_weights is not None:
                    updates["target_weights"] = target_weights
            update_yaml_config(str(mine_tpl), updates, str(out))
            self.run_cmd(
                [
                    sys.executable,
                    "main_rama.py",
                    str(out),
                    "--runner",
                    "BeamsearchRunner",
                    "--log",
                    str(self.log_dir / f"rama_mine_{name}.log"),
                    "--log-level",
                    "DEBUG",
                ]
            )
            ran_any = True
        if not ran_any:
            print(
                "[index_develop] rama_mine: 无任何 mine_template，本步已跳过。"
                "可只用手写 dump_index_m.yaml 固定特征；若要挖掘请在 rama.features 下配置 mine_template，"
                "或从 steps 中去掉 rama_mine。",
                file=sys.stderr,
            )

    def step_rama_label(self):
        tpl = self.config_templates.get("rama_daily_label")
        if not tpl or not Path(tpl).exists():
            raise FileNotFoundError(f"rama label 模板不存在: {tpl}")
        out = self.staged_dir / "dump_label.yaml"
        ds, de = self.dates["train_start_date"], self.dates["predict_end_date"]
        update_yaml_config(
            str(tpl),
            {
                "data.upath": self.rel(self.usim_dir).rstrip("/"),
                "data.start_date": ds,
                "data.end_date": de,
                "path": self.rel(self.label_dir / "label.npy"),
            },
            str(out),
        )
        self.run_cmd(
            [
                sys.executable,
                "main_rama.py",
                str(out),
                "--runner",
                "DumpRunner",
                "--log",
                str(self.log_dir / "rama_label.log"),
            ]
        )

    def step_rama_dump(self):
        self.rama_db_dir.mkdir(parents=True, exist_ok=True)
        rcs = self.config_templates.get("rama_configs") or []
        ds, de = self.dates["train_start_date"], self.dates["predict_end_date"]
        up = self.rel(self.usim_dir).rstrip("/")
        for rc in rcs:
            name = rc.get("name", "feature")
            dump_tpl = rc.get("dump_template")
            if not dump_tpl or not Path(dump_tpl).exists():
                print(f"[index_develop] skip rama_dump {name}: 无 dump_template", file=sys.stderr)
                continue
            out_sub = rc.get("output_dir", f"features/{name}")
            feat_dir = self.date_dir / out_sub
            feat_dir.mkdir(parents=True, exist_ok=True)
            dbn = rc.get("db_name", f"{name}.db")
            out = self.staged_dir / f"dump_{name}.yaml"
            update_yaml_config(
                str(dump_tpl),
                {
                    "data.upath": up,
                    "data.start_date": ds,
                    "data.end_date": de,
                    "path": self.rel(feat_dir / "features.npy"),
                    "sql.options.database": self.rel(self.rama_db_dir / dbn),
                },
                str(out),
            )
            self.run_cmd(
                [
                    sys.executable,
                    "main_rama.py",
                    str(out),
                    "--runner",
                    "DumpRunner",
                    "--log",
                    str(self.log_dir / f"rama_dump_{name}.log"),
                ]
            )

    def step_patch_atom(self):
        script = _patch_script_path(self.cfg, self.root)
        if not script.exists():
            raise FileNotFoundError(f"patch_atom 脚本不存在: {script}")
        acs = self.config_templates.get("atom_configs") or []
        if not acs:
            raise ValueError("未配置 atom.models，无法 patch_atom")
        ac0 = acs[0]
        fdir = self.date_dir / ac0.get("feature_dir", "features/index_m")
        feat_npy = fdir / "features.npy"
        lab_npy = self.label_dir / "label.npy"
        staged_atom = self.staged_dir / "atom_patched_base.yaml"
        tpl = ac0.get("template")
        if not tpl or not Path(tpl).exists():
            raise FileNotFoundError(f"atom 模板不存在: {tpl}")
        shutil.copy2(str(tpl), str(staged_atom))
        self.run_cmd(
            [
                sys.executable,
                str(script),
                "--features",
                str(feat_npy),
                "--label",
                str(lab_npy),
                "--atom-yaml",
                str(staged_atom),
            ]
        )

    def _indices_for_atom(self, tpl_path: Path, feature_name: str):
        with open(tpl_path, "r", encoding="utf-8") as f:
            orig = yaml.load(f, Loader=yaml.FullLoader)
        predict_sub = (orig.get("data") or {}).get("predict", {}).get("subdataset_list", [])
        label_idx = feature_idx = None
        for i, sub in enumerate(predict_sub or []):
            if isinstance(sub, dict):
                for k in sub.keys():
                    if k == "label":
                        label_idx = i
                    elif k == feature_name:
                        feature_idx = i
        return label_idx, feature_idx

    def step_atom_train(self):
        acs = self.config_templates.get("atom_configs") or []
        if not acs:
            raise ValueError("未配置 atom.models")
        label_file = self.label_dir / "label.npy"
        if not label_file.exists():
            raise FileNotFoundError(f"缺少标签: {label_file}")
        label_shape = list(np.load(str(label_file), allow_pickle=True).shape)
        ckpt_rel = self.rel(self.atom_root / "checkpoint")
        logs_rel = self.rel(self.log_dir / "atom").rstrip("/") + "/"
        out_rel = self.rel(self.atom_root / "model").rstrip("/") + "/"
        tb_rel = self.rel(self.atom_root / "tensorboard")
        train_runner = self.atom_section.get("train_runner", "Simple")
        cluster = _normalize_cluster(self.atom_section.get("cluster"))

        for ac in acs:
            name = ac["name"]
            tpl = Path(ac["template"])
            fn = ac.get("feature_name", f"fea_{name}")
            fdir = self.date_dir / ac.get("feature_dir", f"features/{name}")
            ff = fdir / "features.npy"
            if not ff.exists():
                raise FileNotFoundError(f"缺少特征: {ff}")
            fshape = list(np.load(str(ff), allow_pickle=True).shape)
            staged = self.staged_dir / f"atom_train_{name}.yaml"
            base_yaml = self.staged_dir / "atom_patched_base.yaml"
            src = base_yaml if base_yaml.exists() else tpl
            label_idx, feature_idx = self._indices_for_atom(Path(str(src)), fn)
            updates = {
                "data.train.start_date": self.dates["train_start_date"],
                "data.train.end_date": self.dates["train_end_date"],
                "data.eval.start_date": self.dates["eval_start_date"],
                "data.eval.end_date": self.dates["eval_end_date"],
                "data.train.valid": self.rel(self.label_dir / "valid.npy"),
                "data.eval.valid": self.rel(self.label_dir / "valid.npy"),
                "main.checkpoint_dir": ckpt_rel,
                "main.logs_path": logs_rel,
                "main.output_path": out_rel,
                "main.tensorboard_path": tb_rel,
                # 多模型场景强制设置唯一 model.name，避免 checkpoint 命名冲突
                "model.name": name,
            }
            if label_idx is not None:
                lp = self.rel(self.label_dir)
                updates[f"data.train.subdataset_list.{label_idx}.label.data_path"] = lp
                updates[f"data.train.subdataset_list.{label_idx}.label.shape"] = label_shape
                updates[f"data.eval.subdataset_list.{label_idx}.label.data_path"] = lp
                updates[f"data.eval.subdataset_list.{label_idx}.label.shape"] = label_shape
            if feature_idx is not None:
                fp = self.rel(fdir)
                updates[f"data.train.subdataset_list.{feature_idx}.{fn}.data_path"] = fp
                updates[f"data.train.subdataset_list.{feature_idx}.{fn}.shape"] = fshape
                updates[f"data.eval.subdataset_list.{feature_idx}.{fn}.data_path"] = fp
                updates[f"data.eval.subdataset_list.{feature_idx}.{fn}.shape"] = fshape
            update_yaml_config(str(src), updates, str(staged))
            self.run_cmd(
                [
                    sys.executable,
                    "main_atom.py",
                    "train",
                    "-c",
                    str(staged),
                    "--runner",
                    str(train_runner),
                    "--cluster",
                    str(cluster),
                ]
            )

    def step_atom_predict(self):
        acs = self.config_templates.get("atom_configs") or []
        exp_id = self.atom_section.get("experiment_id")
        predict_runner = self.atom_section.get("predict_runner", "Simple")
        cluster = _normalize_cluster(self.atom_section.get("cluster"))
        label_file = self.label_dir / "label.npy"
        if not label_file.exists():
            raise FileNotFoundError(f"缺少标签: {label_file}")
        label_shape = list(np.load(str(label_file), allow_pickle=True).shape)
        usim_slash = self.rel(self.usim_dir).rstrip("/") + "/"
        ps, pe = self.dates["predict_start_date"], self.dates["predict_end_date"]
        ckpt_dir = self.atom_root / "checkpoint"

        for ac in acs:
            name = ac["name"]
            eid = exp_id or ac.get("experiment_id") or name
            tpl = Path(ac["template"])
            model_path = ckpt_dir / f"{name}.best.pth.tar"
            if not model_path.exists():
                raise FileNotFoundError(f"模型不存在: {model_path}，请先 atom_train")
            fn = ac.get("feature_name", f"fea_{name}")
            fdir = self.date_dir / ac.get("feature_dir", f"features/{name}")
            ff = fdir / "features.npy"
            if not ff.exists():
                raise FileNotFoundError(f"缺少特征: {ff}")
            fshape = list(np.load(str(ff), allow_pickle=True).shape)
            out_dir = self.date_dir / ac.get("output_dir", f"predictions/pred_{name}")
            out_dir.mkdir(parents=True, exist_ok=True)
            base_yaml = self.staged_dir / "atom_patched_base.yaml"
            src = base_yaml if base_yaml.exists() else tpl
            label_idx, feature_idx = self._indices_for_atom(Path(str(src)), fn)
            staged = self.staged_dir / f"atom_predict_{name}.yaml"
            valid_p = self.rel(self.label_dir / "valid.npy")
            updates = {
                "data.predict.start_date": ps,
                "data.predict.end_date": pe,
                "data.predict.export_result_dir": self.rel(out_dir).rstrip("/") + "/",
                "data.predict.valid": valid_p,
                "data.predict.model_path": self.rel(model_path),
                "data.predict.upath": usim_slash,
                "data.train.valid": valid_p,
                "data.eval.valid": valid_p,
                "main.checkpoint_dir": self.rel(ckpt_dir),
                "main.logs_path": self.rel(self.log_dir / "atom").rstrip("/") + "/",
                "model.name": name,
            }
            if label_idx is not None:
                lp = self.rel(self.label_dir)
                updates[f"data.predict.subdataset_list.{label_idx}.label.data_path"] = lp
                updates[f"data.predict.subdataset_list.{label_idx}.label.shape"] = label_shape
            if feature_idx is not None:
                fp = self.rel(fdir)
                updates[f"data.predict.subdataset_list.{feature_idx}.{fn}.data_path"] = fp
                updates[f"data.predict.subdataset_list.{feature_idx}.{fn}.shape"] = fshape
            update_yaml_config(str(src), updates, str(staged))
            self.run_cmd(
                [
                    sys.executable,
                    "main_atom.py",
                    "predict",
                    "-c",
                    str(staged),
                    "--runner",
                    str(predict_runner),
                    "--cluster",
                    str(cluster),
                    "--upath",
                    usim_slash,
                    "--experiment-id",
                    str(eid),
                ]
            )

    def step_holds(self):
        tpl = self.config_templates.get("holds")
        if not tpl or not Path(tpl).exists():
            raise ValueError("未配置 holds.template")
        opts = self.holds_options or {}
        updates = {
            "base_dir": str(self.base_dir.resolve()),
            "date": self.date_str,
            "hold_output_dir": str(self.holds_dir.resolve()),
            "hold_output": "hold_top.csv",
            "usim_path": str(self.usim_dir.resolve()),
            "start_date": self.dates["predict_start_date"],
            "end_date": self.dates["predict_end_date"],
        }
        pred_signals = opts.get("pred_signals") or opts.get("signals")
        if pred_signals:
            resolved = []
            for s in pred_signals:
                fp = (s.get("file") or s.get("path")) if isinstance(s, dict) else s
                w = s.get("weight", 1.0) if isinstance(s, dict) else 1.0
                if fp and not Path(fp).is_absolute():
                    fp = str(self.date_dir / fp)
                resolved.append({"file": fp, "weight": w})
            updates["pred_signals"] = resolved
        extra_keys = [
            "strategy",
            "strategy_kwargs",
            "topk",
            "n_drop",
            "weight_method",
            "weight_method_kwargs",
            "stop_loss",
            "max_stocks_per_class",
            "max_stocks_per_industry",
            "class_type",
            "industry_type",
            "class_indices",
            "index_pool",
            "vol_scaling",
        ]
        for k in extra_keys:
            if k in opts:
                updates[k] = opts[k]
        out = self.staged_dir / "holds.yaml"
        update_yaml_config(str(tpl), updates, str(out))
        self.run_cmd([sys.executable, "holds/run.py", "--config", str(out)])

    def step_backtest(self):
        hold_file = self.holds_dir / "hold_top.csv"
        if not hold_file.exists():
            raise FileNotFoundError(f"缺少持仓: {hold_file}")
        tpl = self.config_templates.get("backtest")
        if not tpl or not Path(tpl).exists():
            raise ValueError("未配置 backtest.template")
        opts = dict(self.backtest_options or {})
        out_dir = self.backtest_output_dir
        out_dir.mkdir(parents=True, exist_ok=True)
        # 与 pipeline/develop.py step6_backtest 一致：develop.yaml 里 backtest 除 template 外整段并入，再由流水线覆盖路径与日期
        updates = dict(opts)
        updates.update(
            {
                "base_dir": str(self.base_dir.resolve()),
                "date": self.date_str,
                "usim_path": str(self.usim_dir.resolve()),
                "qlib_dir": str((out_dir / "qlib").resolve()),
                "output_dir": str(out_dir.resolve()),
                "hold_path": str(hold_file.resolve()),
                "start_date": self.dates["predict_start_date"],
                "end_date": self.dates["predict_end_date"],
            }
        )
        out = self.staged_dir / "backtest.yaml"
        update_yaml_config(str(tpl), updates, str(out))
        self.run_cmd(
            [
                sys.executable,
                "backtest/backtest.py",
                "--config",
                str(out),
                "--log",
                str(self.log_dir / "backtest.log"),
            ]
        )

    def step_trader(self):
        hold_file = self.holds_dir / "hold_top.csv"
        if not hold_file.exists():
            raise FileNotFoundError(f"缺少持仓: {hold_file}")
        tpl = self.config_templates.get("trader")
        if not tpl or not Path(tpl).exists():
            raise ValueError("未配置 trader.template")
        out = self.staged_dir / "trader.yaml"
        update_yaml_config(
            str(tpl),
            {
                "hold_path": str(hold_file.resolve()),
                "upath": str(self.usim_dir.resolve()).rstrip("/") + "/",
                "start_date": self.dates["predict_start_date"],
                "end_date": self.dates["predict_end_date"],
            },
            str(out),
        )
        self.run_cmd(
            [
                sys.executable,
                "trader/trader.py",
                "--config",
                str(out),
                "--log",
                str(self.log_dir / "trader.log"),
            ]
        )

    def run_step(self, step: str):
        step = _step_alias(step)
        dispatch = {
            "downloader": self.step_downloader,
            "usim": self.step_usim,
            "rama_mine": self.step_rama_mine,
            "rama_label": self.step_rama_label,
            "rama_dump": self.step_rama_dump,
            "patch_atom": self.step_patch_atom,
            "atom_train": self.step_atom_train,
            "atom_predict": self.step_atom_predict,
            "holds": self.step_holds,
            "backtest": self.step_backtest,
            "trader": self.step_trader,
        }
        if step not in dispatch:
            print(f"[index_develop] 未知步骤，跳过: {step}", file=sys.stderr)
            return
        print(f"[index_develop] === {step} ===")
        dispatch[step]()

    def run(self, steps=None, resume: bool = True):
        if steps is None:
            steps = self.cfg.get("steps") or []

        completed_steps = set()
        if resume:
            progress = self._load_progress()
            completed_steps = set(progress.get("completed_steps", []))
            if completed_steps:
                print(f"[index_develop] loaded progress: {sorted(completed_steps)}")

        executed_steps = []
        try:
            for step in steps:
                step = _step_alias(step)
                if resume and step in completed_steps:
                    if self._check_step_completed(step):
                        print(f"[index_develop] === {step} (skip: marked completed) ===")
                        executed_steps.append(step)
                        continue
                    print(f"[index_develop] === {step} (rerun: progress exists but outputs missing) ===")
                    completed_steps.discard(step)

                self.run_step(step)
                executed_steps.append(step)
                if resume:
                    self._save_progress(executed_steps)

            if resume:
                progress_file = self._get_progress_file()
                if progress_file.exists():
                    progress_file.unlink()
        except Exception:
            if resume:
                self._save_progress(executed_steps)
            raise


def run_index_develop_pipeline(root: Path, cfg: dict, cli_date: str | None, step: str):
    cfg = dict(cfg)
    if cli_date:
        cfg["predict_end_date"] = int(str(cli_date).replace("-", "").strip())
    runner = IndexDevelopRunner(root, cfg)
    if step in (None, "all"):
        steps = cfg.get("steps")
        if not steps:
            raise ValueError("develop 形 YAML 须配置 steps 列表")
        runner.run(steps, resume=True)
    else:
        runner.run_step(step)
