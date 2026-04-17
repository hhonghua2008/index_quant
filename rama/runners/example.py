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


class ExampleRunner(BasicRunner):
    @dataclasses.dataclass
    class SuggestConfig:
        candidates_per_round: int = None
        params: dict = dataclasses.field(default_factory = dict)
        functors: list = None
        max_alphas: int = None
        max_height: int = None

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
                        exempt_class = get_subclass_by_name(Expression, rule[1])
                        exempt_functors = set(
                            functor
                            for functor in all_functors
                            if issubclass(functor, exempt_class)
                        )
                        functors = functors - exempt_functors
                    else:
                        added_class = get_subclass_by_name(Expression, rule[1])
                        added_functors = set(
                            functor
                            for functor in all_functors
                            if issubclass(functor, added_class)
                        )
                        functors = functors.union(added_functors)
            return sorted([i.__name__ for i in functors])

        def __post__init__(self):
            self.functors = self.load_suggest_functors(self.functors)
    

    @dataclasses.dataclass
    class Config(BasicRunner.Config):
        suggest: dict = dataclasses.field(default_factory = CallableError(KeyError('Missing suggest in config!')))

    def load_suggest_config(self):
        self.suggest_config = sefl.SuggestConfig(**self.config.suggest)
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

    def get_generator(self):
        suggest_exprs = []
        for expr_str in set(self.alphas.keys()).union(
            list(self.config.features.keys())
        ):
            expr = Expression.from_str(expr_str)
            if rama.expressions.expr_height(expr) < self.suggest_config.max_height:
                suggest_exprs.append(expr_str)
        generator = rama.suggest.BeamsearchGenerator(
            functors = self.suggest_config.functors,
            arguments = suggest_exprs,
            parameters = self.suggest_config.params,
        )
        return generator

    def get_suggest(self):
        return rama.suggests.OptunaSuggest(
            dict(
                direction = "maximize",
            ),
            generator = self.get_generator(),
        )

    def metric(self, alpha):
        alpha_corr_metric = rama.metrics.DistICMetric(alpha)
        max_corr = 0
        for i in range(len(self.meta)):
            corr = alpha_corr_metric(self.meta[i])
            if corr > max_corr:
                max_corr = corr
        if max_corr > 0.95:
            return -np.inf
        else:
            return alpha_corr_metric(self.target_samples)

    def run(self):
        self.update_alphas()
        while True:
            dist_utils.master_debug('Training model ...')
            model = self.get_model(device = self.config.device)
            model.train()
            pred = model.predict()
            current_score = self.get_metrics()(pred)
            dist_utils.master_info(f'Meta size: {len(self.alphas)}, score: {current_score}')
            weights = model.weights().tolist()
            for name, w in zip(self.alphas, weights):
                self.alphas[name].update({"weight": w})
            del model
            if len(self.alphas) >= self.suggest_config.max_alphas:
                return current_score
            dist_utils.master_debug('Searching for alphas ...')

            if dist_utils.is_master():
                suggest = self.get_suggest()
                for i in range(self.suggest_config.candidates_per_round):
                    trial_id, expr = suggest.ask()
                    dist_utils.broadcast_object(expr.str())
                    data = expr(self.input_dict)
                    score = self.metric(self.transform(data))
                    suggest.tell(trial_id, score)
                best_expr = suggest.best_item()
                best_score= suggest.best_score()
                dist_utils.master_info(f'Best alpha: {best_expr}, score: {best_score}.')
                self.update_alphas({best_expr.str(): {"score": best_score, "when": len(self.alphas)}})
            else:
                for i in range(self.suggest_config.candidates_per_round):
                    expr = Expression.from_str(dist_utils.broadcast_object())
                    data = expr(self.input_dict)
                    self.metric(self.transform(data))
                self.update_alphas()


 
