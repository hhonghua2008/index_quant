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

yaml = ruamel.yaml.YAML()

sys.path.insert(0, ".")


class EmptyTrial:
    def __init__(self):
        print(f'create EmptyTrial')

    def suggest_categorical(self, name, values):
        return values[0]

    def suggest_int(self, name, min_val, max_val, step):
        return min_val

    def suggest_float(self, name, min_val, max_val, step):
        return min_val

class SearcherBase:
    @dataclass
    class config:
        base_yaml_path: str
        task_prefix: str
        runner: str
        mode: str
        e2e_dir: str
        yaml_dir: str
        logs_dir: str
        study_name: str
        storage_db: str
        n_trials: int = 10
        n_jobs: int = 2
        labels: list[str] = field(default_factory = list)
        basic_parameters: dict[str, str] = field(default_factory=dict)
        net_parameters: dict[str, str] = field(default_factory=dict)
        feature_parameters: dict[str, str] = field(default_factory=dict)
        loss_parameters: dict[str, str] = field(default_factory=dict)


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

    
    def get_nested_value(self, yaml_dict, key):
        keys = key.split('.')
        value = yaml_dict
        for k in keys:
            value = value.get(k)
            if value is None:
                return None
        return value


    def init_input(self, trial, feature_parameters, param_dict, prefix = 'model.'):
        input_groups = []
        inputs = feature_parameters['input']
        combs = []
        for i in range(1, feature_parameters['max_search_group_num'] + 1):
            comb_i = list(itertools.combinations(inputs, i))
            combs += comb_i

        input_groups = trial.suggest_categorical(f'{prefix}input', combs)
        
        input_groups = list(input_groups)
        if 'base_input' in feature_parameters:
            input_groups += feature_parameters['base_input']

        self.logger.info(f'{prefix}input: {input_groups}')
        param_dict[f'{prefix}input'] = input_groups
        return param_dict


    def init_basic_parameters(self, trial, param_dict):
        param_dict['labels.all_labels'] = self.config.labels

        for name, values in self.config.basic_parameters.items():
            if values['type'] == 'int':
                param = trial.suggest_int(f'{name}', values['min'], values['max'], step = values['step'])
                param_dict[f'{name}'] = param
            elif values['type'] == 'float':
                param = trial.suggest_float(f'{name}', values['min'], values['max'], step = values['step'])
                param_dict[f'{name}'] = param
            elif values['type'] == 'category':
                param = trial.suggest_categorical(f'{name}', values['values'])
                param_dict[f'{name}'] = param
        if 'data.train.seq_len' in param_dict:
            param_dict['data.eval.seq_len'] = param_dict['data.train.seq_len']
            param_dict['model.seq_len'] = param_dict['data.train.seq_len']
            param_dict['params.seq_len'] = param_dict['data.train.seq_len']

        return param_dict


    def init_mlp_net_parameters(self, trial, net_info, param_dict, prefix = 'model.'):
        param_dict = self.init_input(trial, net_info['feature_parameters'], param_dict, prefix = f'{prefix}')

        hidden_units = self.init_dnn_hidden_parameters(trial, net_info, prefix = f'{prefix}mlp.')
        param_dict[f'{prefix]hidden_units'] = hidden_units

        for param in ['dropout_rate', 'input_dropout']:
            value = trial.suggest_float(f'{prefix}{param}', net_info[param]['min'], net_info[param]['max'], step = net_info[param]['step'])
            param_dict[f'{prefix}{param}'] = value

        return param_dict


    def init_dnn_hidden_parameters(self, trial, net_parameters, prefix = 'mlp.'):
        n_layers_values = net_parameters['n_layers']
        n_layers = trial.suggest_int(f'{prefix}n_layers', n_layers_values['min'], n_layers_values['max'])
        hidden_units_values = net_parameters['hidden_units']
        hidden_units = [trial.suggest_int(f'{prefix}hidden_units_{i}', hidden_units_values['min'], hidden_units_values['max'], hidden_units_values['step']) for i in range(n_layers)]
        hidden_units = [unit * hidden_units_values['times'] for unit in hidden_units]

        return hidden_units


    def print_params_and_score(self, study, trial):
        if trial.state == optuna.trial.TrialState.COMPLETE:
            score = trial.values
            self.logger.info(f'Trial {traial.number} finished with parameters: {trial.params}, metrics: {score}')
        elif trial.state == optuna.trial.TrialState.PRUNED:
            self.logger.info(f'Trial {traial.number} was pruned with parameters: {trial.params}')
   
    
    def process(self):
        study = optuna.create_study(
            direction = 'maximize',
            storage = f'{sqlite:///{self.config.storage_db}',
            study_name = self.config.study_name,
            load_if_exists = True)

        n_trials = self.config.n_trials
        n_jobs = self.config.n_jobs

        with ProcessPoolExecutor(max_workers = n_jobs) as executor:
            study.optimize(
                self.objective,
                n_trials = n_trials,
                n_jobs = n_jobs,
                callbacks = [self.print_params_and_score]
            )

        trials = [t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE]
        for trial in trials:
            metrics = trial.user_attr['metrics']
            self.logger.info(f'Trial {trial.number}, parameters: {trial.params}, metrics: {metrics}')

        result = {}
        for trial in trials:
            metrics = trial.user_attr['metrics']
            result[trial.number] = [metrics['score'], metrics, trial.params]

        sorted_list = sorted(result.items(),key = lambda item: item[1][0])

        for item in sorted_list:
            self.logger.info(f'{item}')


    def get_estimator(self, param_dict, task_id)
        config_dict = asdict(self.config)

        config_dict['model_info'] = param_dict

        self.logger.info(config_dict)

        estimator = ModelEstimator(**config_dict, logger = self.logger, task_id = task_id)

        return estimator


    def objective(self, trial):
        param_dict = self.init_model_info(trial)

        estimator = self.get_estimator(param_dict, trial.number)

        metrics = estimator.score()
        trial.set_user_attr('metrics', metrics)

        return metrics['score']


class MLPModelSearcher(SeacherBase):
    @dataclass
    class config:
        base_yaml_path: str
        task_prefix: str
        runner: str
        mode: str
        e2e_dir: str
        yaml_dir: str
        logs_dir: str
        study_name: str
        storage_db: str
        n_trials: int = 10
        n_jobs: int = 2
        labels: list[str] = field(default_factory = list)
        basic_parameters: dict[str, str] = field(default_factory=dict)
        net_parameters: dict[str, str] = field(default_factory=dict)
        feature_parameters: dict[str, str] = field(default_factory=dict)
        loss_parameters: dict[str, str] = field(default_factory=dict)


    def __init__(self, **config):
        super().__init__(**config)
        logger = none
        if 'logger' in config:
            logger = config['logger']

        self.init_logger(logger)

        filtered_config = self.filter_params(self.config, config)
        self.config = self.config(**filtered_config)

    
    def init_model_info(self, trial):
        param_dict = {]

        if self.config.net_parameters is not None and len(self.config.net_parameters) > 0:
            param_dict = self.init_mlp_net_parameters(trial, self.config.net_parameters, param_dict, prefix = 'model.')

        param_dict = self.init_basic_parameters(trial, param_dict)
        return param_dict





