import dataclasses
import numpy as np

import rama.utils
import rama.dataloaders
import rama.expressions
import rama.models
import rama.transforms
import rama.suggests
import rama.metrics
import rama.runners

from rama.utils import (
    get_all_subclasses,
    get_subclass_by_name,
    instantiate,
    CallableError
)

from rama.utils import distributed as dist_utils
from rama.expressions import Expression, Terminal

from .basic import BasicRunner


class BeamsearchRunner(BasicRunner):
    @dataclasses.dataclass
    class SuggestConfig:
        candidates_per_round: int = None
        params: dict = dataclasses.field(default_factory = dict)
        functors: list = None
        threshold: float = 0.0
        max_alphas: int = None
        max_height: int = None
        study_config: dict = dataclasses.field(default_factory = dict)

        @staticmethod
        def load_suggest_functors(functor_rules):
            all_functors = set(
                functor
                for functor in get_all_subclasses(Expression)
                if not functor.virtual() and functor is not Terminal
            )
            functors = all_functors
            if functor_rules is not None:
                for rule in functor_rules:
                    if rule.startswith('*'):
                        exempt_class = get_subclass_by_name(Expression, rule[1:])
                        exempt_functors = set(
                            functor
                            for functor in all_functors
                            if issubclass(functor, exempt_class)
                        )
                        functors = functors - exempt_functors
                    else:
                        added_class = get_subclass_by_name(Expression, rule)
                        added_functors = set(
                            functor
                            for functor in all_functors
                            if issubclass(functor, added_class)
                        )
                        functors = functors.union(added_functors)
            return sorted([i.__name__ for i in functors])

        def __post_init__(self):
            self.functors = self.load_suggest_functors(self.functors)
            dist_utils.master_info(f'functors: {self.functors}')
    

    @dataclasses.dataclass
    class Config(BasicRunner.Config):
        suggest: dict = dataclasses.field(default_factory = CallableError(KeyError('Missing suggest in config!')))

    def load_suggest_config(self):
        self.suggest_config = self.SuggestConfig(**self.config.suggest)
        if 'csgroup' not in self.suggest_config.params:
            self.suggest_config.params.update(
                {
                    "csgroup": {
                        "type": "categorical",
                        "kwargs": {"choices": list(self.config.groups.keys())},
                    }
                }
            )

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.load_suggest_config()
    

    def get_metric(self, target=None):
        """target: 单 tensor 或 list of tensors（residual 时）。None 表示用 target_samples_list。"""
        if target is None:
            labels = self.target_samples_list
        elif isinstance(target, (list, tuple)):
            labels = target
        else:
            labels = [target]
        weights = self.config.target_weights
        target_names = self.config.targets
        if len(labels) == 1:
            return instantiate(
                rama.metrics.BaseMetric,
                self.config.metric,
                rama.metrics.ICMetric,
                dict(label=labels[0]),
            )
        metric_type = (self.config.metric or {}).get("type", "ICMetric")
        if "Rank" in metric_type:
            cls = rama.metrics.WeightedRankICMetric
        else:
            cls = rama.metrics.WeightedICMetric
        return cls(labels=labels, weights=weights, target_names=target_names)


    def get_generator(self):
        suggest_exprs = []
        for expr_str in set(self.alphas.keys()).union(
            list(self.config.features.keys())
        ):
            expr = Expression.from_str(expr_str)
            if rama.expressions.expr_height(expr) < self.suggest_config.max_height:
                suggest_exprs.append(expr_str)
        generator = rama.suggests.BeamsearchGenerator(
            functors = self.suggest_config.functors,
            arguments = suggest_exprs,
            parameters = self.suggest_config.params,
        )
        return generator

    def get_suggest(self):
        return rama.suggests.OptunaSuggest(
            dict(
                direction = "maximize",
                **self.suggest_config.study_config
            ),
            generator = self.get_generator(),
        )

    def run(self):
        self.update_alphas()
        while True:
            dist_utils.master_debug('Training model ...')
            model = self.get_model(device = self.config.device)
            model.train()
            pred = model.predict()
            metric = self.get_metric()
            current_score = metric(pred)
            if hasattr(metric, 'get_per_target_scores'):
                per_target = metric.get_per_target_scores(pred)
                ic_str = ", ".join(f"{name}: {ic:.4f}" for name, ic in per_target)
                dist_utils.master_info(f'Meta size: {len(self.alphas)}, weighted_score: {current_score:.4f}, per_target: [{ic_str}]')
            else:
                dist_utils.master_info(f'Meta size: {len(self.alphas)}, score: {current_score}')
            weights = model.weights().tolist()
            for name, w in zip(self.alphas, weights):
                self.alphas[name].update({"weight": w})
            del model
            if self.config.store_on_cpu:
                self.meta = self.meta.cpu()

            if len(self.target_samples_list) > 1:
                current_targets = [t - pred for t in self.target_samples_list]
            else:
                current_targets = self.target_samples - pred
            if len(self.alphas) >= self.suggest_config.max_alphas:
                return current_score
            dist_utils.master_debug('Searching for alphas ...')
            metric = self.get_metric(current_targets)
            
            if dist_utils.is_master():
                suggest = self.get_suggest()
                for i in range(self.suggest_config.candidates_per_round):
                    trial_id, expr = suggest.ask()
                    dist_utils.broadcast_object(expr.str())
                    x = expr(self.input_dict)
                    data = self.transform(x)
                    score = metric(data)
                    suggest.tell(trial_id, score)
                best_expr = suggest.best_item()
                best_score = suggest.best_score()
                if hasattr(metric, 'get_per_target_scores'):
                    expr = best_expr  # best_item() 返回 Expression 对象，无需 from_str
                    best_data = self.transform(expr(self.input_dict))
                    per_target = metric.get_per_target_scores(best_data)
                    ic_str = ", ".join(f"{name}: {ic:.4f}" for name, ic in per_target)
                    dist_utils.master_info(f'Best alpha: {best_expr}, weighted_score: {best_score:.4f}, per_target: [{ic_str}]')
                else:
                    dist_utils.master_info(f'Best alpha: {best_expr}, score: {best_score}.')
                self.update_alphas({best_expr.str(): {"score": best_score, "when": len(self.alphas)}})
            else:
                for i in range(self.suggest_config.candidates_per_round):
                    expr = Expression.from_str(dist_utils.broadcast_object())
                    data = expr(self.input_dict)
                    metric(self.transform(data))
                self.update_alphas()


