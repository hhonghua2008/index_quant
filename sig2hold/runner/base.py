


import os
import logging
import scipy
import numpy as np
import pandas as pd

from sig2hold.utils.utils import *
from sig2hold.runner.constant import RunnerConst
from sig2hold.runner.constant import RUNNER_UNIV_DICT
from sig2hold.formula.constant import FormulaConst
from sig2hold.formula.formula import BaseFormula
from pearson.utils.UsimUniverse import UsimUniv


class RunnerBase:







    def __init__(self, config, dates=None):



        self.config = config
        self.start_date = self.config.get('start_date', None)
        self.end_date = self.config.get('end_date', None)
 
        self.pearson_univ_type = RUNNER_UNIV_DICT[self.__class__.__name__]
       
        self.dates = dates
        self.tickers = self.get_tickers()
        self.signals = self.load_signals()


        pearson_config = self.config[RunnerConst.PEARSON.name]
        self.univ_path = pearson_config[RunnerConst.PEARSON_UNIV_PATH.name]
        max_backdays = pearson_config.get(*RunnerConst.PEARSON_MAX_BACKDAYS)
        self.univ, self.valid_backdays = self.get_univ(self.univ_path, max_backdays = max_backdays)
        self.commission_fee = self.get_commission_fee(pearson_config)


        volatility_type = pearson_config.get(*RunnerConst.PEARSON_VOLATILITY_TYPE)
        self.volatility = self.get_volatility(volatility_type)


        self.env = self.load_env()
        self.could_trade = self.could_trade_which()
        self.dionysios = self.get_dionysios()
    
    def get_commission_fee(self, pearson_config):
        return float(pearson_config.get(*RunnerConst.PEARSON_COMMISSION_FEE))

    def get_tickers(self):
        pearson_config = self.config[RunnerConst.PEARSON.name]
        univ_path = pearson_config[RunnerConst.PEARSON_UNIV_PATH.name]
        univ = UsimUniv(path = univ_path, name = 'univequity').load()
#        tickers = [i.decode() for i in univ.univinfo.inst_list]
        tickers = [i for i in univ.univinfo.inst_list]
        return tickers

    def load_signals(self):
        raise NotImplementedError

    def reweight_signals(self, signals):



        signal_weight = self.config.get(*RunnerConst.SIGNAL_WEIGHT)
        if signal_weight is not None:
            assert isinstance(signal_weight, list) and len(signal_weight) == self.signals.shape[1], \
                "len of signal_weight should be same with num of metas"
            signal_weight = np.array(signal_weight)
            signal_weight = signal_weight[np.newaxis, :, np.newaxis]
            signals = (signals * signal_weight).sum(axis = 1, keepdims = True)
        signals = scipy.stats.zscore(signals, axis = -1, nan_policy = 'omit')
        logging.info("shape of signal is %s" % str(signals.shape))
        return signals

    def get_univ(self, univ_path, max_backdays = None):
        raise NotImplementedError




    def _read_volatility(self, volatility_type):
        
        logging.info("start loading volatility ...")
#        volatility = self.univ.load(f"BARRA/{volatility_type}.npy")[self.valid_backdays:]
        volatility = np.ones((self.univ.shape))[self.valid_backdays:]
        volatility = (volatility ** 0.5) / 100.
        volatility = fillna(volatility, fill_value = None)
        return volatility

    def get_predict_score(self, standard_signals, volatility):
        signal_clip_min = self.config.get(*RunnerConst.SIGNAL_CLIP_MIN)
        signal_clip_max = self.config.get(*RunnerConst.SIGNAL_CLIP_MAX)
        standard_signals = np.clip(standard_signals, signal_clip_min, signal_clip_max)
        if isinstance(volatility, list):
            volatility = np.stack(volatility, axis = 1)
            signal_weight = self.config.get(*RunnerConst.SIGNAL_WEIGHT)
            signal_weight = np.array(signal_weight)
            signal_weight = signal_weight[np.newaxis, :, np.newaxis]
            standard_signals = standard_signals * signal_weight
            standard_signals *= volatility
            standard_signals[~np.isfinite(standard_signals)] = 0.
            standard_signals = standard_signals.sum(axis = 0)
        else:
            standard_signals *= volatility
            standard_signals[~np.isfinite(standard_signals)] = 0.
        return standard_signals

    def load_env(self):



        raise NotImplementedError

    def load_exposures(self):
        
        logging.info("start loading formulas")
        exposure_defs_config = self.config[RunnerConst.EXPOSURES_DEFS.name]
        exposure_defs = {}
        for name, defs in exposure_defs_config.items():
            formula_defs = {
                FormulaConst.NAME.name: name,
                FormulaConst.BACKDAYS.name: self.valid_backdays,
                FormulaConst.UNIV.name: self.univ,
            }
            for field, value in defs.items():
                formula_defs[field] = value
            cls_name = defs[RunnerConst.EXPOSURES_TYPE.name]
            exposure_defs[name] = get_subclass_by_name(BaseFormula, cls_name)(**formula_defs)
        return exposure_defs

    def _register_risk(self, env):

        formulations = self.config.get(RunnerConst.FORMULATION.name, RunnerConst.FORMULATION.value)
        exposure_names = []
        exposure_weights = []
        for exposure_name, exposure_weight in formulations.items():
            exposure_names.append(exposure_name)
            exposure_weights.append(exposure_weight)
        env.formulate(exposure_names, exposure_weights)

    def _register_constraints(self, env):
        
        constraints = self.config.get(RunnerConst.CONSTRAINTS.name, RunnerConst.CONSTRAINTS.value)
        constraint_names = []
        constraint_bounds = []
        for constraint_name, bound in constraints.items():
            constraint_names.append(constraint_name)
            constraint_bounds.append(bound)
        env.set_constraints(constraint_names, constraint_bounds)

    def could_trade_which(self):
        raise NotImplementedError






    def get_dionysios(self):
        raise NotImplementedError

    def save_hold(self, holdings, experiment_id = None):
        result_to = self.config.get(RunnerConst.RESULT_TO.name, RunnerConst.RESULT_TO.value)
        if result_to is not None:
            file_name = "hold"
            if experiment_id is not None:
                file_name += "_%s" % str(experiment_id)
            file_name += '.csv'
            file_name = os.path.join(result_to, file_name)
            os.makedirs(result_to, exist_ok = True)
            holding_pd = pd.DataFrame(holdings, index = self.dates, columns = self.tickers)
            holding_pd.to_csv(file_name)

    def run(self, **redundant):
        raise NotImplementedError
