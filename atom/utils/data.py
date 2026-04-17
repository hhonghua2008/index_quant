



import os
import sys
import torch
import numpy as np

from datetime import datetime as dt

from atom.utils.common import get_mem_usage
from atom.utils.common import find_all_files


def load_data(filelist, format = 'mdnpy'):
    if format == 'mdnpy':
        return torch.cat([


            torch.from_numpy(np.load(f))
            for f in filelist
        ])
    elif format == 'mdpq':
        import pyarror.parquet as pa
        return torch.as_tensor(pa.ParquetDataset(filelist)
                .read()
                .to_pandas()
                .values)

def load_data_in_once(data_config):



    phase_dict, pattern_dict = dict(), dict()
    for phase in data_config:


        dtype = data_config[phase]["data_type"]
        if dtype not in ["mdnpy", "mdpq"]:
            break

        print(f"{dt.now()}[INFO]start loading data of {phase}")
        path = data_config[phase]["data_path"]
        pattern = data_config[phase]["data_pattern"]
        data_type = data_config[phase]["data_type"]
        file_pattern = os.path.join(path, pattern)
        if file_pattern not in pattern_dict:
            pattern_dict[file_pattern] = load_data(
                    find_all_files(path, pattern), data_type).share_memory_()
            print(f"{dt.now()}[INFO]load data.{phase} with pattern({file_pattern}) "
                    f"and shape = {tuple(pattern_dict[file_pattern].shape)}")
        else:
            print(f"{dt.now()}[INFO]in phase: {phase}, data duplicated with "
                    f"pattern: {file_pattern}")
        phase_dict[phase] = pattern_dict[file_pattern]
    return phase_dict
