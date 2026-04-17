import os,sys
import optuna
import concurrent.futures
from concurrent.futures import ProcessPoolExecutor
from optuna.samplers import TPESampler
import random
import subprocess
import shutil
import copy
import re
import pandas as pd
import numpy as np
import itertools
import argparse
import yaml
from dataclasses import dataclass, field, asdict
from typing import List, Dict

sys.path.insert(0, ".")

class HoldEstimator:
    @dataclass
    class config:
        usim_path: str
        base_yaml_path: str
        hold_dir: str
        start_date: int
        end_date: int
        yaml_dir: str
        sig2hold_dir: str
        task_id: int
        task_prefix: str
        search_params: Dict[str, str] = field(default_factory = dict)


    def __init__(self, **config):
        logger = None
        if 'logger' in config:
            logger = config['logger']

        self.init_logger(logger)

        filtered_config = self.filter_params(self.config, config)
        self.config = self.config(**filtered_config)


    def init_logger(self, logger):
        if logger == None:
            class_name = type(self).__name__
            self.logger = get_logger(f'./{class_name}.log')
        else:
            self.logger = logger


    def filter_params(self, data_class, data):
        fields = data_class.__dataclass_fields__.keys()
        return {k:v for k, v in data.items() if k in fields}


    def set_nested_key(self, config, keys, value):
        if len(keys) == 1:
            config[keys[0]] = value
        else:
            if keys[0] not in config:
                config[keys[0]] = {}
            self.set_nested_key(config[keys[0]], [keys[1]], value)


    def set_yaml_params(self, yaml_dict):
        for key, value in self.config.search_params.items():
            keys = key.split('.')
            self.set_nested_key(yaml_dict, keys, value)
        return yaml_dict


    def gen_yaml(self):
        with open(self.config.base_yaml_path) as f:
            base_yaml_dict = yaml.load(f, Loader = yaml.FullLoader)

        new_yaml_dict = copy.deepcopy(base_yaml_dict)

        new_yaml_dict = self.set_yaml_params(new_yaml_dict)

        task_name = self.config.task_prefix + '_' + str(self.config.task_id)

        result_to = self.config.hold_dir + '/' + task_name

        new_yaml_dict['result_to'] = result_to

        return task_name, new_yaml_dict


    def save_yaml(self, name, yaml_dict):
        if not os.path.exists(self.config.yaml_dir):
            os.makedirs(self.config.yaml_dir)

        path = self.config.yaml_dir + '/' + name + '.yaml'

        with open(path, 'w') as f:
            yaml.dump(yaml_dict, f)

        return

    def get_run_cmd(self, task_name):
        sig2hold_dir = self.config.sig2hold_dir
        path = self.config.yaml_dir + '/' + task_name + '.yaml'
        cmd = f'python   main_sig2hold.py -c {path} --debug --log=./logs/{task_name}.log'
        return cmd


    def execute_cmd(self, cmd):
        result = subprocess.run(cmd, shell = True, stdout = subprocess.PIPE, stderr = subprocess.PIPE, text = True)
        return result


    def run_yaml(self, name):
        cmd = self.get_run_cmd(name)
        result = self.execute_cmd(cmd)
        self.logger.info(f'{result}')
        return result.returncode, result.stdout.strip()


    def get_barra_cov_manual(self, univ, path, barra_factors, prefix):
        m_global_cov = []
        for date in univ.dates:
            yy, mm, dd = str(date)[:4], str(date)[4:6], str(date)[6:8]
            cov = pd.read_csv(f'{path}/{yy}/{mm}/{dd}/{yy}-{mm}-{dd}-Covariance.txt', sep = '|', index_col = [0])
            cov.index = [str(name)[str(name).index(']') + 1:] for name in cov.index]
            cov.columns = [str(name)[str(name).index(']') + 1:] for name in cov.columns]
            cov = cov.loc[barra_factors]
            cov = cov[barra_factors]
            m_global_cov.append(cov)
        m_global_cov = np.stack(m_global_cov, axis = 0)
        return pearson.utils.delay(m_global_cov)


    def calc_risk(self, univ, total_hold):
        barra_loading = univ.get_barra_loading(self.barra_factors, normalize = False)
        barra_loading = barra_loading.reshape(-1, univ.shape[-1], barra_loading.shape[-1])
        barra_covariance = self.get_barra_cov_manual(univ, '/dat/all/Equity/Barra/ine2/data/', self.barra_factors, 'INE2S')
        barra_covariance = np.repeat(barra_covariance[:, np.newaxis, :, :], univ.shape[1], axis = 1).reshape(-1, len(self.barra_factors), len(self.barra_factors))

        srisk = univ.load('Barra/SpecRisk.bin')
        srisk = np.repeat(srisk[:, np.newaxis, :], univ.shape[1], axis = 1).reshape(-1, univ.shape[-1])
        srisk[~np.isfinite(srisk)] = 0.

        meta_exposure = univ.calc_barra_exposure(total_hold, barra_loading)
        f_risk = meta_exposure[:, np.newaxis, :] @ barra_covariance @ meta_exposure[:, :, np.newaxis]
        f_risk = f_risk[..., 0, 0]
        s_risk = ((total_hold * srisk) ** 2).sum(axis = 1)
        ttrisk = (f_risk + srisk) ** 0.5
        return np.sqrt(np.nanmean(s_risk)), np.sqrt(np.nanmean(f_risk)), np.nanmean(ttrisk)


    def score(self, X = None, y = None):
        metrics = {}
        task_name, yaml_dict = self.gen_yaml()
        self.save_yaml(task_name, yaml_dict)
        retcode, pnl = self.run_yaml(task_name)
        if retcode != 0:
            self.logger.info(f'failed to run {task_name}')
            metrics['pnl'] = -1.0
        else:
            metrics['pnl'] = float(pnl)  
            metrics['task_name'] = task_name
        self.logger.info(f'metrics = {metrics}')
        return metrics


