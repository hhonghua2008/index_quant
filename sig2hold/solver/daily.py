import os
import copy
#import joblib
import logging
import numpy as np
import cvxpy as cvx

from sig2hold.solver.base import EnvBase
from sig2hold.utils.utils import Namespace


class DailyEnv(EnvBase):
    def get_target(self, current_status, exposure_funcs, time_id, RES = None):
        signals = current_status['signals']
        hold = current_status['hold']
        last_hold = current_status['last_hold']
        valid = current_status['valid']

        profit = cvx.sum(cvx.multiply(hold, signals))
        cost = 0.
        if signals.shape[0] > 1:
            cost += cvx.norm(hold[1:] - hold[:signals.shape[0] - 1], 1) * self.transaction_cost
        cost += cvx.norm(hold[0] - last_hold, 1) * self.transaction_cost
        risk = 0
        for exposure_func in exposure_funcs:
            exposure_weight = exposure_func.get_weight(time_id)
            for i in range(signals.shape[0]):
                if i > 0:
                    temp_last_hold = hold[i-1]
                else:
                    temp_last_hold = last_hold
                _exposure_func = exposure_func.spawn(
                    time_id,
                    {"last_hold": temp_last_hold, "valid": valid}
                )
                this_risk = _exposure_func(hold[i])
                risk += this_risk * exposure_weight
        target = cvx.Maximize(profit - cost - risk)

        if RES is not None:
            RES['profit'] = profit
            RES['cost'] = cost
            RES['risk'] = risk
            RES['target'] = target

        return target

    def get_constraints(self, current_status, constraint_funcs, time_id, loose_n = 0.0):
        hold = current_status['hold']
        signals = current_status['signals']
        last_hold = current_status['last_hold']
        valid = current_status['valid']

        constraints = []
        for i in range(signals.shape[0]):
            h = hold[i]
            if i > 0:
                temp_last_hold = hold[i-1]
            else:
                temp_last_hold = last_hold
            for constraint_func in constraint_funcs:
                _con = constraint_func.spawn(
                    time_id,
                    {"last_hold": temp_last_hold, "valid": valid}
                )
                bound = constraint_func.get_bound(time_id, current_status, loose_n = loose_n)
                if len(bound) == 1:
                    if bound[0] is not None:
                        constraints.append(_con(h) == bound[0])
                else:
                    lb, ub = bound
                    if lb is not None:
                        constraints.append(_con(h) >= lb)
                    if ub is not None:
                        constraints.append(_con(h) <= ub)
        return constraints

    def solve(self, current_status, time_id, loose_times = 0, RES = None):






        self._adjust_bound(current_status)
        valid = current_status['valid']
        last_hold = current_status['last_hold']
        signals = current_status['signals']
        lower_bound = current_status.get('lower_bound', None)
        upper_bound = current_status.get('upper_bound', None)
#        logging.debug(f'lower_bound = {lower_bound}, upper_bound = {upper_bound}')
        if (valid == 0).all():
            return last_hold
        exposure_funcs = self._get_exposure_funcs(self.exposure_names)
        constraint_funcs = self._get_exposure_funcs(self.constraints_names)
        raw_hold = cvx.Variable((signals.shape[0], signals.shape[1]))
        valid = np.repeat(valid[np.newaxis, ...], signals.shape[0], axis = 0)
        hold = cvx.multiply(raw_hold, valid) + last_hold * (1 - valid)
        current_status['hold'] = hold
        target = self.get_target(current_status, exposure_funcs, time_id, RES)
        constraints = self.get_constraints(current_status, constraint_funcs, time_id, loose_times)
        if lower_bound is not None:
            if isinstance(lower_bound, np.ndarray):
                lower_bound = np.repeat(lower_bound[np.newaxis, ...], signals.shape[0], axis = 0)
            constraints.append(hold >= lower_bound)
        if upper_bound is not None:
            if isinstance(upper_bound, np.ndarray):
                upper_bound = np.repeat(upper_bound[np.newaxis, ...], signals.shape[0], axis = 0)
            constraints.append(hold <= upper_bound)
        
        prob = cvx.Problem(target, constraints)
        logging.debug("start solving")
        logging.debug("finished solving")
#        prob.solve(solver = cvx.MOSEK)
        prob.solve(solver = cvx.ECOS)
#        prob.solve(solver = cvx.SCS)
        if prob.status in ['infeasible', 'unbounded']:
            raise cvx.error.SolverError(f"Problem is {prob.status} for {loose_times + 1} times, please check constraints")
        logging.info(f'hold shape = {hold.value.shape}')
        return np.array(hold.value[0])

