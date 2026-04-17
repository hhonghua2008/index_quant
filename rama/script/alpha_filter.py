from rama.expressions import Expression
import yaml
import json


def express_totalts(express, ti, limit, tsgroup = 60, validgroup = 3):
    express_dict = express.dict()

    def mask_datatype(node_data):
        daily_or_intra = 'daily'
        if node_data['class'] == 'Terminal':
            daily_or_intra = 'daily' if node_data['parameters']['name'].startswith('daily') else 'intra'
        else:
            for e in node_data['arguments']:
                mask_datatype(e)
            daily_or_intra = mask_datatype(node_data['arguments'][0])

        node_data['daily_or_intra'] = daily_or_intra
        return daily_or_intra

    def calculate_ts(node_data):
        ts = 0
        if node_data['class'] == 'Terminal':
            return ts
        else:
            if 'timestep' in node_data['parameters']:
                ts = node_data['parameters']['timestep']
                if node_data['daily_or_intra'] == 'intra':
                    ts = ts / ti
                if 'tsgroup' in node_data['parameters'] and node_data['parameters']['tsgroup'] is not None:
                    if node_data['parameters']['tsgroup'] == 'valid':
                        ts = ts * validgroup
                    else:
                        ts = ts * tsgroup

            sub_ts = 0
            for e in node_data['arguments']:
                sub_ts = max(sub_ts, calculate_ts(e))
            return sub_ts + ts

    mask_datatype(express_dict)
    total_ts = calculate_ts(express_dict)
    return total_ts <= limit, total_ts

def express_totalts_compact(express, ti, limit, tsgroup = 60, validgroup = 3):
    express_dict = express.dict()

    def mask_datatype(node_data):
        daily_or_intra = 'daily'
        if node_data['class'] == 'Terminal':
            daily_or_intra = 'daily' if node_data['parameters']['name'].startswith('daily') else 'intra'
        else:
            for e in node_data['arguments']:
                mask_datatype(e)
            daily_or_intra = mask_datatype(node_data['arguments'][0])

        node_data['daily_or_intra'] = daily_or_intra
        return daily_or_intra

    def calculate_ts(node_data):
        ts = 0
        if node_data['class'] == 'Terminal':
            return ts
        else:
            if 'timestep' in node_data['parameters']:
                ts = node_data['parameters']['timestep']
                if node_data['daily_or_intra'] == 'intra':
                    ts = ts / ti
                if 'tsgroup' in node_data['parameters'] and node_data['parameters']['tsgroup'] is not None:
                    if node_data['parameters']['tsgroup'] == 'valid':
                        ts = ts * validgroup
                    else:
                        ts = ts * tsgroup

            sub_ts = 0
            for e in node_data['arguments']:
                sub_ts = max(sub_ts, calculate_ts(e))
            return sub_ts + ts
    
    mask_datatype(express_dict)
    total_ts = calculate_ts(express_dict)

    compact_factor = 1.
    if limit < total_ts:
        compact_factor = limit / total_ts


    def iter_node(compact_factor, node_data):
        if node_data['class'] == 'Terminal':
            return
        else:
            if 'timestep' in node_data['parameters']:
                ts = node_data['parameters']['timestep']
                newts = max(1, int(ts * compact_factor))
                node_data['parameters']['timestep'] = newts

            for e in node_data['arguments']:
                iter_node(compact_factor, e)

    if compact_factor < 1.:
        iter_node(compact_factor, express_dict)
    expr = Expression.from_dict(express_dict)
    return expr, compact_factor



TI = 302
limit = 8

with open("test.yaml", 'r') as f:
    alpha_conf = yaml.load(f, Loader = yaml.FullLoader)
    expressions = alpha_conf['expressions']
    new_expressions = []
    cnt = 0
    bd_cnt = {}
    for e in expressions:
        expr = Expression.from_str(e)
        new_expr, compact_factor = express_totalts_compact(expr, TI, limit)
#        new_expr, compact_factor = express_totalts(expr, TI, limit)
        if compact_factor < 1.:
            cnt += 1
            print(cnt, compact_factor, flush = True)
        new_expressions.append(new_expr.str())

with open('test_new.yaml', 'w') as wf:
    alpha_conf['expressions'] = sorted(new_expressions, key = lambda x: len(x))
    wf.write(yaml.dump(alpha_conf, sort_keys = False))
