import os,sys
import time
import json
import yaml
import copy
import numpy as np
import requests
import argparse
import logging
import multiprocessing
from multiprocessing import Pool

from sig2hold.runner.base import RunnerBase
from sig2hold.runner.base import ConstValue
from sig2hold.runner.base import get_subclass_by_name


os.environ['MOSEKLM_LICENSE_FILE'] = "/opt/3rd/mosek/9.0/mosek.lic"
os.environ['NUMEXPR_MAX_THREADS'] = '96'


class MainConst:

    STATUS = ConstValue("status")
    METRIC = ConstValue("metric")
    FAILED = ConstValue("FAILED")
    RUNNING = ConstValue("RUNNING")
    SUMMARY = ConstValue("summary")
    SUCCEEDED = ConstValue("SUCCEEDED")


class SophonClient:
    '''sophon client for 'user'''

    def __int__(self, url):
        self.url = url

    def update(self, id, content):
        headers = {'Content-Type': 'application/json'}
        data = json.dumps({'id':id, 'content':json.dumps(content)})
        resp = requests.put(
                url = self.url, headers = headers, data = data)
        return resp


def sophon_update(runner, sophoncli, id, content, retry_times = 3, interval = 1):
    for retry in range(retry_times):
        try:
            resp = sophoncli.update(id, content)
            if resp.ok:
                runner.logger.info(f'update {content} succeeded!')
                break
            else:
                runner.logger.error(f'update {content} failed with '
                        f'{resp}, and retry({retry})')
        except Exception as e:
            runner.logger.exception(f'update {content} failed with exception, '
                    f'and retry({retry})')
            if retry == retry_times - 1:
                raise e 
        time.sleep(interval)


def _subprocess_run(process_id, config_template, dates):
    this_config = copy.deepcopy(config_template)
    this_config['metric'] = None
    this_config['result_to'] = None
    experiment_id = f'{dates[0]}-{dates[-1]}'.replace(" ", "").replace(",", "_").replace("(", "").replace(")", "")
    with semaphores['init_semaphore']:
        this_runner = get_subclass_by_name(RunnerBase, args.runner)(this_config, dates = dates)
        this_runner.regist_last_holding(None)

    if args.experiment_id is not None:
        experiment_id = f"{args.experiment_id}_{experiment_id}"
    holding, _ = this_runner.run(experiment_id)
    logging.info("finish!")
    return holding


def parallel_run(args, main_runner):
    with open(args.config, "r") as f:
        config = yaml.load(f, Loader = yaml.FullLoader)
    ti_in_day = main_runner.univ.univ.univinfo.total_time_slots
    ti_in_day = max(1, ti_in_day)
    index = main_runner.dates
    n_days = len(index) // ti_in_day
    par_di = np.arange(args.backdays, n_days)
    par_di = np.array_split(par_di, args.parallel)

    parallel_index = []
    for _par_di in par_di:
        if len(_par_di) == 0:
            continue
        par_start_di = (_par_di[0] - args.backdays) * ti_in_day
        par_end_di = (_par_di[-1] + 1) * ti_in_day

        parallel_index.append(index[par_start_di:par_end_di])

    runners = []
    pool = Pool(processes = len(parallel_index))
    for i, index in enumerate(parallel_index):
        runners.append(pool.apply_async(_subprocess_run, args = (i, config, index)))
    pool.close()
    pool.join()

    holdings = []
    for i, sub_runner in enumerate(runners):
        if i == 0:
            holdings.append(sub_runner.get())
        else:
            holdings.append(sub_runner.get()[args.backdays * ti_in_day:])

    holdings = np.concatenate(holdings, axis = 0)

    metrics = main_runner.get_metric(holdings)
    main_runner.save_hold(holdings, args.experiment_id)
    return holdings, metrics


#def main(args):
#    with open(args.config, "r") as f:
#        config = yaml.load(f, Loader = yaml.FullLoader)
#    if args.parallel != 1:
#
#        config["constraints"] = []
#        config["dionysios_config"]["trading_constraints"] = []
#        config["exposure_defs"] = {}
#        config["formulation"] = {]
#        config["signal_combine_config"] = {}
#    runner = get_subclass_by_name(RunnerBase, args.runner)(config)
#
#    if args.last_hold is not None:
#        last_hold_all = pd.read_csv(args.last_hold, index_col = [0, 1]).reindex(columns = runner.univ.tickers).iloc[-1].values
#        last_hold_pos = np.where(last_hold_all > 0, last_hold_all, 0)
#        last_hold_neg = np.where(last_hold_all < 0, last_hold_all, 0)
#        last_hold = np.stack

def main(args):
    with open(args.config, "r") as f:
        config = yaml.load(f, Loader = yaml.FullLoader)

    runner = get_subclass_by_name(RunnerBase, args.runner)(config)
    runner.regist_last_holding(None)
    simulate_real = True
    if args.close_sim:
        simulate_real = False
    sophoncli = None
    if args.automl:
        sophoncli = SophonClient(args.automl)
        sophon_udpate(
            runner, sophoncli, args.experiment_id,
            {MainConst.STATUS.value: MainConst.RUNNING.value})

    try:
        _, result = runner.run(args.experiment_id, simulate_real = simulate_real)
        if sophoncli:
            content = {
                MainConst.METRIC.value:float(
                    result),
                MainConst.STATUS.value: MainConst.SUCCEEDED.value}
            sophon_update(runner, sophoncli, args.experiment_id, content)
    except Exception as e:
        if sophoncli:
            sophon_update(runner, sophoncli, args.experiment_id,
                {MainConst.STATUS.value: MainConst.FAILED.value})
        raise e
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--experiment_id', type = str, default = None)
    parser.add_argument('--automl', type = str, default = None)
    parser.add_argument('-c', '--config', default = None)
    parser.add_argument('--debug', action = 'store_true')
    parser.add_argument('--close_sim', action = 'store_true')
    parser.add_argument('--runner', default = 'DailyRunner')
    parser.add_argument('-l', '--log', default = './logs/sig2hold.log')
    args = parser.parse_args()
    if args.debug:
        logging.basicConfig(level = logging.DEBUG, format = '%(asctime)s %(levelname)s %(message)s', filename = args.log, filemode = 'w')
    else:
        logging.basicConfig(level = logging.INFO, format = '%(asctime)s %(levelname)s %(message)s', filename = args.log, filemode = 'w')
    result = main(args)
    print(result)
    sys.exit(0)

