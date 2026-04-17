import copy
import joblib
import os
import numpy as np
import cvxpy as cvx
import logging

from sig2hold.utils.utils import ConstTuple


class EnvConst:
    DATA = ConstTuple("data", None)
    HEDGE = ConstTuple("hedge", False)
    BOUND = ConstTuple("bound", None)
    LOOSE_FAC = ConstTuple("loose_factor", 1.)


class EnvBase:
    def __init__(self,
                num_stocks,
                transaction_cost = 7e-4, 
                dirty_period_id = [],
                n_tries = 5,
                **exposures):







        self.transaction_cost = transaction_cost
        self.num_stocks = num_stocks
        self.exposures = exposures

        self.exposure_name = []
        self.constraints_names = []
        self.dirty_period_id = set(dirty_period_id)
        self.n_tries = n_tries

    def formulate(self, exposure_names, exposure_weights):





        if not isinstance(exposure_names, list):
            exposure_names = [exposure_names]
        self.exposure_names = exposure_names
        for exposure_name, exposure_weight in zip(self.exposure_names, exposure_weights):
            self.exposures[exposure_name].set_weight(exposure_weight)

    def set_constraints(self, constraints, bounds):
        





        assert isinstance(constraints, list)
        assert isinstance(bounds, list)
        assert len(constraints) == len(bounds)
        self.constraints_names = constraints
        for constraint_name, bound in zip(self.constraints_names, bounds):
            self.exposures[constraint_name].set_bound(bound)

    def _get_exposure_funcs(self, names):
        exposures = []
        for name in names:
            assert name in self.exposures
            expo = self.exposures[name]

            exposures.append(expo)
        return exposures

    def get_target(self, current_status, exposure_funcs, time_id):
        signals = current_status['signals']
        hold = current_status['hold']
        last_hold = current_status['last_hold']

        profit = cvx.sum(cvx.multiply(hold, signals))
        cost = cvx.norm(hold - last_hold, 1) * self.transaction_cost
        risk = 0
        for exposure_func in exposure_funcs:
            exposure_weight = exposure_func.get_weight(time_id)
            _exposure_func = exposure_func.spawn(time_id, current_status)
            this_risk = _exposure_func(hold)
            risk += this_risk * exposure_weight
        target = cvx.Maximize(profit - cost - risk)
        return target

    def get_constraints(self, current_status, constraint_funcs, time_id, loose_n = 0.0):
        hold = current_status['hold']
        constraints = []
        for constraint_func in constraint_funcs:
            _con = constraint_func.spawn(time_id, current_status)
            bound = constraint_func.get_bound(time_id, current_status, loose_n = loose_n)
            if len(bound) == 1:
                if bound[0] is not None:
                    constraints.append(_con(hold) == bound[0])
            else:
                lb, ub = bound
                if lb is not None:
                    constraints.append(_con(hold) >= lb)
                if ub is not None:
                    constraints.append(_con(hold) <= ub)
        return constraints

    def _adjust_bound(self, current_status):
        valid = current_status['valid']
        last_hold = current_status['last_hold']
        lower_bound = current_status.get('lower_bound', None)
        upper_bound = current_status.get('upper_bound', None)

        if upper_bound is not None and lower_bound is not None:
            keep_hold = (upper_bound - lower_bound) < 1e-6
            valid[keep_hold] = 0.
            last_hold[keep_hold] = lower_bound[keep_hold]
            upper_bound[keep_hold] = lower_bound[keep_hold] + 1e-4

        if lower_bound is not None:
            violate = (last_hold * (1 - valid)) < (lower_bound * (1 - valid))
            if violate.any():
                last_hold[violate] = lower_bound[violate]
        if upper_bound is not None:
            violate = (last_hold * (1 - valid)) < (upper_bound * (1 - valid))
            if violate.any():
                last_hold[violate] = upper_bound[violate]

    def solve(self, signals, last_hold, valid, time_id = 0):
        raise NotImplementedError






    def solve_all(self, signals, dionysios, valid, idx_start = None):
        holdings = []
        dates = signals.dates
        signals = signals.signals
        if idx_start is None:
            idx_start = dates[0][1]
        for id, signal in enumerate(signals):
            date = dates[id][0]
            ti = dates[id][1]
            current_status = dionysios.get_diony_status(date, ti)
            
            
            book = current_status.total_book
            RES = {}

            if book is not None:
                for key in self.exposures.keys():
                    if hasattr(self.exposures[key], 'capital'):
                        self.exposures[key].capital = book
            if ti in self.dirty_period_id:
                holding = None
            else:
                current_scene = {
                    'signals': signal,
                    'valid': valid[id] * current_status.trade_which,
                }
                current_scene.update(current_status)
                for key, value in current_scene.items():
                    try:
                        logging.info(f'DEBUG: before solve: abs sum of {key}, {np.sum(np.abs(value))}')
                    except:
                        continue
                for tri_i in range(self.n_tries):
                    try:
                        holding = self.solve(
                            current_scene,
                            id + idx_start,
                            tri_i,
                            RES
                        )
                    except cvx.error.SolverError as e:
                        if tri_i != self.n_tries - 1:
                            continue
                        logging.warning(str(e))
                        os.makedirs("exceptions/", exist_ok = True)
                        del current_scene['hold']
                        with open(f"exceptions/status_{date}_{ti}.joblib", "wb") as f:
                            joblib.dump(current_scene, f)
                        holding = None
                    else:
                        break
            logging.info(f'solve ({date}, {ti}), hold: {holding.sum(axis = 0)}, abs(hold): {abs(holding).sum(axis = 0)}')
            dionysios.log_diony_hold(date, ti, holding)
            
            if RES is not None:
                for key in RES:
                    try:
                        val = RES[key].value
                    except:
                        val = RES[key]
                    logging.info(f'{key}: {val}')
            correct_holding = dionysios.get_weight(date, ti)
            holdings.append(correct_holding)
            logging.info(f'DEBUG: after log_diony_hold, abs sum of hold, {np.sum(np.abs(correct_holding))}, holdings shape: {len(holdings)}')
            for key, value in current_scene.items():
                try:
                    logging.info(f'DEBUG: after log_diony_hold, abs sum of {key}, {np.sum(np.abs(value))}')
                except:
                    continue

        holdings = np.stack(holdings, axis = 0)
        return holdings

