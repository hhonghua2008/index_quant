import optuna
import numpy as np
import logging
import warnings
import dataclasses
import rama.expressions
from rama.expressions import Expression, Terminal
from rama.utils.common import (
    get_subclass_by_name,
    all_init_parameters,
    instantiate,
)

from rama.utils import distributed as dist_utils

optuna.logging.set_verbosity(optuna.logging.CRITICAL)
warnings.simplefilter("ignore", category = optuna.exceptions.ExperimentalWarning)
warnings.simplefilter("ignore", category = FutureWarning)

def get_base_terminal(expr):
    if isinstance(expr, Terminal):
        return expr.name.value
    else:
        return get_base_terminal(expr.input)

class BeamsearchGenerator:
    @dataclasses.dataclass
    class BeamsearchConfig:
        functors: list[str]
        arguments: list[str]
        parameters: dict = dataclasses.field(default_factory = list)

        def __post_init__(self):
            for name in self.parameters:
                if not isinstance(self.parameters[name], list):
                    self.parameters[name] = [self.parameters[name]]

    def __init__(self, **config):
        self.config = self.BeamsearchConfig(**config)

    def __call__(self, trial):
        functor_name = trial.suggest_categorical("functor", self.config.functors)
        functor = get_subclass_by_name(Expression, functor_name)
        init_dict = {}
        init_args_params = all_init_parameters(functor)
        init_args = {name: info for name, info in init_args_params.items() if info.annotation is Expression}
        init_params = {name: init_args_params[name] for name in self.config.parameters if name in init_args_params}
        for name, info in init_args.items():
            if info.annotation is Expression:
                arg = trial.suggest_categorical(name, self.config.arguments)
                init_dict[name] = Expression.from_str(arg)
        for name, info in init_params.items():
            suggest_name = name
            rule_found = False
            for i, rule in enumerate(self.config.parameters[name]):
                if not isinstance(rule, dict):
                    rule_found = True
                    init_dict[name] = rule
                    break
                if eval(rule.get('condition', 'True')):
                    rule_found = True
                    suggest_type = rule['type']
                    suggest_kwargs = rule['kwargs']
                    init_dict[name] = getattr(trial, f'suggest_{suggest_type}')(
                        suggest_name + f'_rule_{i}', **suggest_kwargs
                    )
                    break
            if not rule_found:
                raise RuntimeError(f'No suggest rule found for {name} in {functor_name}!')
        expr = functor(**init_dict)
        return expr


class OptunaSuggest:
    @dataclasses.dataclass
    class StudyConfig:
        direction: str = None
        directions: list[str] = None
        sampler: dict = dataclasses.field(default_factory = dict)
        pruner: dict = dataclasses.field(default_factory = dict)
    
    TrialState = optuna.trial.TrialState

    def __init__(self, study, generator):
        study = self.StudyConfig(**study)
        sampler = instantiate(
            optuna.samplers.BaseSampler,
            study.sampler,
            optuna.samplers.NSGAIISampler,
        )
        pruner = instantiate(
            optuna.pruners.BasePruner,
            study.pruner,
            optuna.pruners.NopPruner,
        )
        self.study = optuna.create_study(
            directions = study.directions,
            direction = study.direction,
            sampler = sampler,
            pruner = pruner
        )
        self.generator = generator

    def ask(self):
        trial = self.study.ask()
        return trial, self.generator(trial)

    def tell(self, trial, score):
        if isinstance(score, optuna.trial.TrialState):
            self.study.tell(trial, state = score)
        else:
            self.study.tell(trial, score)

    def best_item(self):
        trial = self.study.best_trial
        return self.generator(trial)

    def best_items(self):
        trials = self.study.best_trials
        return [self.generator(trial) for trial in trials]

    def best_score(self):
        return self.study.best_value

    def best_scores(self):
        trials = self.study.best_trials
        return [trial.values for trial in trials]

    def report(self, trial, score, step):
        trail.report(score, step)
        return trial.should_prune()

    def n_trials(self, states = None):
        return len(self.study.get_trials(deepcopy = False, states = states))

    def get_trials(self, deepcopy = False, states = [optuna.trial.TrialState.COMPLETE]):
        return self.study.get_trials(deepcopy = deepcopy, states = states)

    def enqueue_trials(self, trials):
        if isinstance(trials, optuna.trial.Trial):
            trials = [trials]
        for trial in trials:
            self.study.enqueue_trials(trial.params)



