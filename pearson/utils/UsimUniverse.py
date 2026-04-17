
import os
import numpy as np








class UsimTiTime(object):
    def __init__(self, path, name = None):
        self.path = path
        self.name = name
#        self.filename = os.path.join(path, '._' + name + '_univ_titime')
        self.filename = None
        
        self.titime = []

    def load(self):
        if self.filename is not None:
            if os.path.isfile(self.filename):
                with open(self.filename, 'rb') as f:
                    self.titime = np.fromfile(f, dtype = np.int32)
        return self

class UsimTradingDays(object):
    def __init__(self, path, name = None):
        self.path = path
        self.name = name
#        self.filename = os.path.join(path, '._' + name + '_univ_tradedays')
        self.filename = os.path.join(path, 'dates.npy')

        self.days = []


    def load(self):
        self.days = np.load(self.filename, allow_pickle = True)
        return self

class UsimInstList(object):
    def __init__(self, path, name = None):
        self.path = path
        self.name = name
#        self.filename = os.path.join(path, '._' + name + '_univ_instlist')
        self.filename = os.path.join(path, 'tickers.npy')

        self.inst_list = []


    def load(self):
        self.inst_list = np.load(self.filename, allow_pickle = True)
        return self












class UsimUnivInfo(object):
    def __init__(self, path, name = None):
        self.path = path
        self.name = name
#        self.filename = os.path.join(path, '._' + name + '_univ_info')
        self.dates_file = os.path.join(path, 'dates.npy')
        self.tickers_file = os.path.join(path, 'tickers.npy')
        
        self.start_date = None
        self.end_date = None
        self.inst_num = None
        self.total_time_slots = 1

    def load(self):
        self.dates = np.load(self.dates_file, allow_pickle = True)
        self.tickers = np.load(self.tickers_file, allow_pickle = True)
        
        self.start_date = self.dates[0]
        self.end_date = self.dates[-1]
        self.inst_num = len(self.tickers)
        self.inst_list = self.tickers
        return self


























class UsimUniv(object):
    def __init__(self, path, name = None):
        self.path = path
        self.name = name


        self.tradingdays = UsimTradingDays(path, name)
        self.instlist = UsimInstList(path, name)
        self.univinfo = UsimUnivInfo(path, name)
        self.titime = UsimTiTime(path, name)

    def load(self):
        tm = self.titime.load()
        t = self.tradingdays.load()
        u = self.univinfo.load()
        i = self.instlist.load()

        mask = (t.days >= u.start_date) & (t.days <= u.end_date)
        t.days = t.days[mask]
        u.inst_list = u.inst_list[:u.inst_num]

        return self

if __name__ == '__main__':
    def parse_args():
        import argparse
        default_path = './stock_data/usim/'
        parser = argparse.ArgumentParser(description = 'read udata from file')
        parser.add_argument('path', nargs = '?', type = str, default = default_path, help = 'path to usim universe')
        args = parser.parse_args()
        return args
    args = parse_args()
    univ = UsimUniv(args.path)
    u = univ.load()

    print(u.univinfo.start_date)
    print(u.univinfo.end_date)
    print(u.univinfo.total_time_slots)
    print(u.tradingdays.days)
    print(u.titime.titime)
    print(u.instlist.inst_list)

