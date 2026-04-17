#!/usr/bin/env python3
"""
批量创建 6 组 target 实验的 atom 配置文件
"""
import os
import yaml

BASE_CONFIG = {
    'data': {
        'predict': {
            'batch_size': 10240,
            'data_type': 'SuperDataSet',
            'export_result_dir': './run_dir/offline/atom/predictions/EXP_NAME/',
            'model_path': './run_dir/offline/atom/checkpoint/EXP_NAME.best.pth.tar',
            'sample_list': ['label', 'fea_daily_m'],
            'sampler': {'shuffle': False, 'type': 'DistributedBatchSampler'},
            'seq_len': 1,
            'start_date': 20260127,
            'end_date': 20260227,
            'subdataset_list': [
                {
                    'label': {
                        'data_path': '/home/hehonghua/workspace/end2end/run_dir/offline/20260227/features/daily_label',
                        'data_pattern': 'label.npy',
                        'data_type': 'mdnpy',
                        'shape': [18, 5522, 6],
                        'subdataset_type': 'PlainMetaSet'
                    }
                },
                {
                    'fea_daily_m': {
                        'data_path': '/home/hehonghua/workspace/end2end/run_dir/offline/20260227/features/daily_m',
                        'data_pattern': 'features.npy',
                        'data_type': 'mdnpy',
                        'shape': [18, 5522, 30],
                        'subdataset_type': 'PlainMetaSet'
                    }
                }
            ],
            'valid': '/home/hehonghua/workspace/end2end/run_dir/offline/20260227/features/daily_label/valid.npy',
            'window': True
        },
        'eval': {
            'batch_size': 10240,
            'data_type': 'SuperDataSet',
            'model_path': './run_dir/offline/atom/checkpoint/EXP_NAME.best.pth.tar',
            'sample_list': ['label', 'fea_daily_m'],
            'sampler': {'shuffle': False, 'type': 'DistributedBatchSampler'},
            'seq_len': 1,
            'start_date': 20260127,
            'end_date': 20260227,
            'subdataset_list': [
                {
                    'label': {
                        'data_path': '/home/hehonghua/workspace/end2end/run_dir/offline/20260227/features/daily_label',
                        'data_pattern': 'label.npy',
                        'data_type': 'mdnpy',
                        'shape': [18, 5522, 6],
                        'subdataset_type': 'PlainMetaSet'
                    }
                },
                {
                    'fea_daily_m': {
                        'data_path': '/home/hehonghua/workspace/end2end/run_dir/offline/20260227/features/daily_m',
                        'data_pattern': 'features.npy',
                        'data_type': 'mdnpy',
                        'shape': [18, 5522, 30],
                        'subdataset_type': 'PlainMetaSet'
                    }
                }
            ],
            'valid': '/home/hehonghua/workspace/end2end/run_dir/offline/20260227/features/daily_label/valid.npy',
            'window': True
        },
        'train': {
            'batch_size': 10240,
            'data_type': 'SuperDataSet',
            'sample_list': ['label', 'fea_daily_m'],
            'sampler': {'shuffle': True, 'type': 'DistributedBatchSampler'},
            'seq_len': 1,
            'start_date': 20260127,
            'end_date': 20260227,
            'subdataset_list': [
                {
                    'label': {
                        'data_path': '/home/hehonghua/workspace/end2end/run_dir/offline/20260227/features/daily_label',
                        'data_pattern': 'label.npy',
                        'data_type': 'mdnpy',
                        'shape': [18, 5522, 6],
                        'subdataset_type': 'PlainMetaSet'
                    }
                },
                {
                    'fea_daily_m': {
                        'data_path': '/home/hehonghua/workspace/end2end/run_dir/offline/20260227/features/daily_m',
                        'data_pattern': 'features.npy',
                        'data_type': 'mdnpy',
                        'shape': [18, 5522, 30],
                        'subdataset_type': 'PlainMetaSet'
                    }
                }
            ],
            'valid': '/home/hehonghua/workspace/end2end/run_dir/offline/20260227/features/daily_label/valid.npy',
            'window': True
        }
    },
    'features': {
        'all_features': ['fea_daily_m'],
        'feature_defs': {
            'fea_daily_m': {
                'dimension': 30,
                'group': ['nasnet', 'dense_feat'],
                'idx': 6,
                'type': 'DenseFeat'
            }
        }
    },
    'labels': {
        'all_labels': [],
        'label_defs': {}
    },
    'main': {
        'checkpoint_dir': './run_dir/offline/atom/checkpoint',
        'checkpoint_frq': '50batch',
        'checkpoint_mode': 'dormant',
        'early_stop': False,
        'gpu_id': 0,
        'log_level': 'INFO',
        'logs_path': './run_dir/offline/atom/logs/EXP_NAME/',
        'logs_schema': 'ttt-line:logs',
        'max_epochs': 5,
        'mode': 'train',
        'nfolder_rate': 0.1,
        'output_group': 'default',
        'output_path': './run_dir/offline/atom/model/EXP_NAME/',
        'runner': {
            'checkpoint': 'StockCheckPoint',
            'evaluator': 'StockEvaluator',
            'preprocessor': 'StockPreProcessor',
            'tracer': 'StockTracer',
            'trainer': 'StockTrainer'
        },
        'save_best': True,
        'save_best_metric': 'PearsonCorrelation',
        'target_id_to_export': 0,
        'tensorboard_path': './run_dir/offline/atom/tensorboard/EXP_NAME',
        'user_tensorboard': True,
        'world_size': 'ENV_WORLD_SIZE'
    },
    'model': {
        'c_ratio': 0,
        'dropout_rate': 0,
        'embedding_type': 'CompactEmbedding',
        'hidden_units': [1],
        'input': ['nasnet'],
        'input_dropout': 0,
        'log_feq': 10,
        'init_method': 'zero',
        'loss_func': {'length': 1, 'type': 'ScaledMSELoss'},
        'metrics': {
            'IR': {},
            'LongICPlusIC': {'long_weight': 2, 'rescale': True},
            'PearsonCorrelation': {'long_only': True},
            'PearsonCorrelationAll': {'avg_len': 1},
            'FlattenIC': {'avg_len': 1}
        },
        'name': 'EXP_NAME',
        'optimizer': {'lr': 0.001, 'type': 'Adam'},
        'reduce_ratio': 0.8,
        'seq_len': 1,
        'task': {'type': 'Regression', 'use_bias': False},
        'type': 'LinearRegression'
    },
    'params': {
        'loss_len': 1,
        'num_targets': 1,
        'reshape_metric': 'normal',
        'runner_type': 'normal',
        'seq_len': 1,
        'window': True
    }
}

# 6 组实验配置
EXPERIMENTS = [
    ('exp1_H_vwap', 'daily_H_vwap', 0, '短期 2 天 VWAP'),
    ('exp2_M_vwap', 'daily_M_vwap', 1, '中期 5 天 VWAP(基准)'),
    ('exp3_L_vwap', 'daily_L_vwap', 2, '长期 21 天 VWAP'),
    ('exp4_H_open', 'daily_H_open', 3, '2 天开盘'),
    ('exp5_M_open', 'daily_M_open', 4, '5 天开盘'),
    ('exp6_L_open', 'daily_L_open', 5, '21 天开盘'),
]

OUTPUT_DIR = '/home/hehonghua/workspace/end2end/yamls/atom/experiments'
os.makedirs(OUTPUT_DIR, exist_ok=True)

print("创建 6 组 atom 实验配置...")
print("=" * 60)

for exp_name, target, idx, desc in EXPERIMENTS:
    config = BASE_CONFIG.copy()
    
    # 替换 EXP_NAME
    config_str = str(config).replace('EXP_NAME', exp_name)
    config = eval(config_str)
    
    # 设置 label
    config['labels']['all_labels'] = [target]
    config['labels']['label_defs'] = {
        target: {
            'dtype': None,
            'idx': idx,
            'shape': 1,
            'type': 'RegressionLabel'
        }
    }
    
    # 设置 model name
    config['model']['name'] = exp_name
    
    # 设置路径
    config['main']['logs_path'] = f'./run_dir/offline/atom/logs/{exp_name}/'
    config['main']['output_path'] = f'./run_dir/offline/atom/model/{exp_name}/'
    config['main']['tensorboard_path'] = f'./run_dir/offline/atom/tensorboard/{exp_name}'
    config['data']['predict']['export_result_dir'] = f'./run_dir/offline/atom/predictions/{exp_name}/'
    config['data']['predict']['model_path'] = f'./run_dir/offline/atom/checkpoint/{exp_name}.best.pth.tar'
    config['data']['eval']['model_path'] = f'./run_dir/offline/atom/checkpoint/{exp_name}.best.pth.tar'
    
    # 保存配置
    output_file = os.path.join(OUTPUT_DIR, f'{exp_name}.yaml')
    with open(output_file, 'w') as f:
        yaml.dump(config, f, default_flow_style=False, allow_unicode=True)
    
    print(f"✓ 实验{list(EXPERIMENTS).index((exp_name, target, idx, desc)) + 1}: {exp_name}")
    print(f"  Target: {target} (idx={idx})")
    print(f"  描述：{desc}")
    print(f"  配置：{output_file}")
    print()

print("=" * 60)
print("✅ 所有配置创建完成！")
print(f"位置：{OUTPUT_DIR}/")
