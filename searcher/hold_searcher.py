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

from config.log_utils import get_logger
from searcher.hold_estimator import HoldEstimator

class HoldSearcher:
    @dataclass
    class config:
        usim_path: str
        base_yaml_path: str
        hold_dir: str
        train_start_date: int
        train_end_date: int
        eval_start_date: int
        eval_end_date: int
        yaml_dir: str
        sig2hold_dir: str
        task_prefix: str
        capital: int
        storage_db: str
        study_name: str
        n_trials: int = 10
        n_jobs: int = 2
        objectives: list[str] = field(default_factory=list)
        directions: list[str] = field(default_factory=list)
        signal_info: dict[str, str] = field(default_factory=dict)
        basic_parameters: dict[str, str] = field(default_factory=dict)
        evaluate_yamls: list[str] = field(default_factory=list)


    def __init__(self, **config):
        logger = None
        if 'logger' in config:
            logger = config['logger']
            del config['logger']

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

    
    def prepare_data(self):
        for target, signal_path in self.config.signal_info.items():
            signal = pd.read_csv(signal_path, index_col = [0])

            train_signal = signal[signal.index.get_level_values(0) >= self.config.train_start_date]
            train_signal = train_signal[train_signal.index.get_level_values(0) <= self.config.train_end_date]

            eval_signal = signal[signal.index.get_level_values(0) >= self.config.eval_start_date]
            eval_signal = eval_signal[eval_signal.index.get_level_values(0) <= self.config.eval_end_date]

            data_path = f'{self.config.hold_dir}/train/{target}/'
            if not os.path.exists(data_path):
                os.makedirs(data_path)
            train_signal.to_csv(f'{data_path}/signal.csv')

            data_path = f'{self.config.hold_dir}/eval/{target}/'
            if not os.path.exists(data_path):
                os.makedirs(data_path)
            eval_signal.to_csv(f'{data_path}/signal.csv')

            self.logger.info(f'prepared data for target {target}')

        return


    def init_basic_parameters(self, trial, param_dict):
        for name, values in self.config.basic_parameters.items():
            if values['type'] == 'int':
                param = trial.suggest_int(f'{name}', values['min'], values['max'], step = values['step'])
                param_dict[f'{name}'] = param
            elif values['type'] == 'float':
                param = trial.suggest_float(f'{name}', values['min'], values['max'])
                param_dict[f'{name}'] = param
            elif values['type'] == 'category':
                param = trial.suggest_category(f'{name}', values['values'])
                param_dict[f'{name}'] = param
            elif values['type'] == 'float_list':
                param_list = []
                for i in range(values['len']):
                    param = trial.suggest_float(f'{name}{i}', values['min'][i], values['max'][i], step = values['step'][i])
                    param_list.append(param)
                if sum(param_list) == 0:
                    raise optuna.exceptions.TrialPruned()
                param_dict[f'{name}'] = param_list
            elif values['type'] == 'int_list':
                param_list = []
                for i in range(values['len']):
                    param = trial.suggest_int(f'{name}{i}', values['min'][i], values['max'][i], step = values['step'][i])
                    param_list.append(param)
                if sum(param_list) == 0:
                    raise optuna.exceptions.TrialPruned()
                param_dict[f'{name}'] = param_list
        return param_dict


    def init_signal_parameters(self, trial, param_dict, mode):
        signal = []
        for target, signal_path in self.config.signal_info.items():
            signal_path = f'{self.config.hold_dir}/{mode}/{target}/signal.csv'
            signal.append(signal_path)
        param_dict['signal'] = signal
        self.logger.info(f'signal = {signal}')
        return param_dict


    def objective(self, trial):
        param_dict = {}
        param_dict = self.init_basic_parameters(trial, param_dict)
        param_dict = self.init_signal_parameters(trial, param_dict, self.mode)
        
        self.logger.info(f'param_dict = {param_dict}')
        config_dict = asdict(self.config)
        config_dict['search_params'] = param_dict

        config_dict['start_date'] = self.config.train_start_date
        config_dict['end_date'] = self.config.train_end_date

        estimator = HoldEstimator(**config_dict, logger = self.logger, task_id = trial.number)

        metrics = estimator.score()
        trial.set_user_attr('metrics', metrics)
        return metrics['pnl']


    def print_params_and_score(self, study, trial):
        if trial.state == optuna.trial.TrialState.PRUNED:
            self.logger.info(f'Trial {trial.number} was pruned with parameters: {trial.params}')
        else:
            self.logger.info(f'Trial {trial.number} finished with parameters: {trial.params}')
    

    def train(self):
        study = optuna.create_study(
            directions = self.config.directions,
            storage = f'sqlite:///{self.config.storage_db}',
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
            metrics = trial.user_attrs['metrics']
            self.logger.info(f'Trial {trial.number} parameters: {trial.params}, metrics: {metrics}')

        result = {}
        for trial in trials:
            metrics = trial.user_attrs['metrics']
            result[trial.number] = [metrics['pnl'], metrics, trial.params]

        sorted_list = sorted(result.items(), key = lambda item: item[1][0])

        for item in sorted_list:
            self.logger.info(f'{item}')

        return


    def evaluate(self):
        metrics = pd.DataFrame()
        futures = []
        with ProcessPoolExecutor(max_workers = min(10, len(self.config.evaluate_yamls))) as executor:
            for eval_yaml in self.config.evaluate_yamls:
                eval_path = self.config.yaml_dir + '/' + eval_yaml
                param_dict = {'base_yaml_path': eval_path}

                config_dict = asdict(self.config)
                param_dict = self.init_signal_parameters(None, param_dict, self.mode)
                cofnig_dict['search_params'] = param_dict
                config_dict['base_yaml_path'] = eval_path

                config_dict['start_date'] = self.config.eval_start_date
                config_dict['end_date'] = self.config.eval_end_date
                
                estimator = HoldEstimator(**config_dict, logger = self.logger)
                futures.append(executor.submit(estimator.score))

            for future in concurrent.futures.as_completed(futures):
                metric = future.result()
                series = pd.Series(metric)
                df = pd.DataFrame([series])
                metrics = pd.concat([metrics, df], axis = 0)

        metrics = metrics.sort_values(by = ['pnl'], ascending = False)
        self.logger.info(f'evaluate result: \n {metrics}')


    def process(self, mode):
        self.mode = mode
        if mode == 'prepare':
            self.prepare_data()
        elif mode == 'train':
            self.prepare_data()
            self.train()
        elif mode == 'eval':
            self.evaluate()


def cmd_parser():
    parser = argparse.ArgumentParser()
    parser.add_argument('-m', '--mode', type = str, required = True)
    parser.add_argument('-c', '--config', type = str, required = True)
    parser.add_argument('-l', '--log', type = str, required = False)
    args = parser.parse_args()
    return args

if __name__ == '__main__':
    args = cmd_parser()
    with open(args.config) as f:
        import yaml
        config = yaml.load(f, Loader = yaml.FullLoader)
        log_file = args.log
        if log_file is None:
            log_file = './logs/hold_searcher.log'
        logger = get_logger(f'./{log_file}')
        searcher = HoldSearcher(**config, logger = logger)
        searcher.process(args.mode)

