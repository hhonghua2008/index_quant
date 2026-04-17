


import logging
import operator

from sig2hold.utils.utils import get_subclass_by_name
from sig2hold.metric.metric import BaseMetric
from sig2hold.utils.utils import ConstTuple


_OP = {
    "ADD": operator.add,
    "SUB": operator.sub,
    "MUL": operator.mul,
    "DIV": operator.truediv,
    "POW": operator.pow,
    "LT": operator.lt,
    "LE": operator.le,
    "GT": operator.gt,
    "GE": operator.ge,
    "EQ": operator.eq,
    "NE": operator.ne,
}


def compute(metric_string, **kwargs):



    metric_string = metric_string.strip()
    left_bracket_idx = metric_string.find('(')
    if left_bracket_idx == -1:
        try:
            return float(metric_string)
        except ValueError:
            left_bracket_idx = metric_string.find('[')
            if left_bracket_idx != -1:
                assert metric_string[-1] == ']'
                metric_name = metric_string[:left_bracket_idx]
                metric_param_list = metric_string[left_bracket_idx + 1: -1].split()
            else:
                metric_name = metric_string
                metric_param_list = []
            metric = get_subclass_by_name(BaseMetric, metric_name)(*metric_param_list, **kwargs)
            return float(metric())
    assert metric_string[-1] == ')'


    comma_idx = metric_string.find(',')
    num_left_bracket = 0
    temp_left_bracket = metric_string.find('(', left_bracket_idx + 1, comma_idx)
    if temp_left_bracket != -1:
        num_left_bracket += 1
    while num_left_bracket != 0:
        temp_left_bracket += 1
        if metric_string[temp_left_bracket] == '(':
            num_left_bracket += 1
        elif metric_string[temp_left_bracket] == ')':
            num_left_bracket -= 1
            comma_idx = metric_string.find(',', temp_left_bracket + 1)

    metric_first = compute(metric_string[left_bracket_idx + 1: comma_idx], **kwargs)
    metric_second = compute(metric_string[comma_idx + 1: -1], **kwargs)

    operator = metric_string[:left_bracket_idx]
    operator = operator.strip()
    if operator not in _OP:
        raise RuntimeError(f"Found invalid operator {operator} in metric_string")
    return float(_OP[operator](metric_first, metric_second))
