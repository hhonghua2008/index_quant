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
import pandas ad pd
import numpy as np
import ruamel.yaml
import itertools
import argparse
import yaml
from dataclasses import dataclass, field, asdict
from typing import List, Dict
from sklearn.base import BaseEstimator

yaml = ruamel.yaml.YAML()

sys.path.insert(0, ".")


class ModelEstimator(BaseEstimator):
    @dataclass
    class config:
        base_yaml_path: str
        task_prefix: str
        runner: str
        mode: str
        e2e_dir: str
        yaml_dir: str
        logs_dir: str
        task_id: int
        model_info: Dict[str, str] = field(default_factory = dict)


    def __init__(self, **config):
        logger = none
        if 'logger' in config:
            logger = config['logger']
            del config['logger']

        self.init_logger(logger)

        filtered_config = self.filter_params(self.config, config)
        self.config = self.config(**filtered_config)


    def init_logger(self, logger):
        if logger == none:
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
            self.set_nested_key(config[keys[0]], keys[1], value)


    def set_model_config(self, yaml_dict):
        for key, value in self.config.model_info.items():
            keys = key.split('.')
            self.set_nested_key(yaml_dict, keys, value)
        return yaml_dict


    def save_yaml(self, name, yaml_dict):
        if not os.path.exists(self.config.yaml_dir):
            os.makedirs(self.config.yaml_dir)

        name = yaml_dict['model']['name']
        path = self.config.yaml_dir + '/' + name + '.yaml'

        with open(path, 'w') as f:
            yaml.dump(yaml_dict, f)

        return


    def get_run_cmd(self, task_name):
        runner = self.config.runner
        file_dir = self.config.yaml_dir
        name = task_name.lower().replace('_', '-')
        cmd = f''

        return cmd


    def execute_cmd(self, cmd):
        result = subprocess.run(cmd, shell = True, stdout = subprocess.PIPE, stderr = subprocess.PIPE, text = True)
        return result


    def run_yaml(self, name):
        cmd = self.get_run_cmd(name)
        result = self.execute_cmd(cmd)
        self.logger.info(f'{result}')
        return result.returncode == 0


    def gen_yaml(self):
        with open(self.config.base_yaml_path) as f:
            base_yaml_dict = yaml.load(f, Loader = yaml.FullLoader)

        new_yaml_dict = copy.deepcopy(base_yaml_dict)

        new_yaml_dict = self.set_model_config(new_yaml_dict)

        task_name = self.config.task_prefix + '_' + str(self.config.task_id)

        new_yaml_dict['model']['name'] = task_name 

        return new_yaml_dict
        

    def parse_result(self, name):
        log_file = ''

        with open(log_file, 'r') as f:
            content = f.read()

        pattern = r'EVAL_SUMMARY\|epoch=(\d+)\|.*LongICPlusIC=([\d\.e-]+)'
        cols = ['name', 'epoch', 'comb']
        matches = re.findall(pattern, content)
        best_epoch = -1
        best_comb = -1
        current_epoch = -1
        for match in matches:
            epoch, comb = match
            epoch, comb = int(epoch), float(comb)
            if comb > best_comb:
                best_comb = comb
                best_epoch = epoch
            if epoch > current_epoch:
                current_epoch = epoch

        return best_epoch, best_comb, current_epoch



    def score(self):
        yaml_dict = self.gen_yaml()
        name, path = self.save_yaml(yaml_dict)
        if not self.run_yaml(name):
            self.logger.info(f'failed to run {name}')
            return {'score': 0}
        epoch, score, current_epoch = self.parse_result(name)
        self.logger.info(f'task = {name}, epoch = {epoch}, score = {score}')
        return {
            'task_name': name,
            'yaml_path': path,
            'score': score
        }



