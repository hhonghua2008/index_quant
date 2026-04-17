#!/usr/bin/env python3
"""
生成 atom_config.yaml 脚本

根据 base.yaml 中的配置，修改 atom_base_config 中的 train/eval 部分的
start_idx, end_idx，以及 label/feature 的 data_path 和 shape, valid 等字段

使用统一的元数据管理模块来简化流程。
"""

import os
import sys
import yaml
import numpy as np
from pathlib import Path

# 添加项目根目录到路径
parent_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
sys.path.insert(0, parent_dir)

from atom.utils.metadata import MetadataManager, load_metadata_from_npy


def load_yaml(file_path):
    """加载 YAML 文件"""
    with open(file_path, 'r', encoding='utf-8') as f:
        return yaml.safe_load(f)


def save_yaml(data, file_path):
    """保存 YAML 文件"""
    with open(file_path, 'w', encoding='utf-8') as f:
        yaml.dump(data, f, default_flow_style=False, allow_unicode=True, sort_keys=False)


def main():
    # 1. 读取 base.yaml
    base_config_path = 'yamls/script/base.yaml'
    if not os.path.exists(base_config_path):
        base_config_path = os.path.join(parent_dir, base_config_path)
    
    base_config_path = os.path.abspath(base_config_path)
    base_config = load_yaml(base_config_path)
    
    # 处理相对路径的函数
    # 如果路径以 ./ 开头，相对于项目根目录；否则相对于 base.yaml 所在目录
    base_dir = os.path.dirname(base_config_path)
    def resolve_path(path):
        if os.path.isabs(path):
            return path
        # 处理以 ./ 开头的相对路径（相对于项目根目录）
        if path.startswith('./'):
            return os.path.join(parent_dir, path[2:])
        # 其他相对路径相对于 base.yaml 所在目录
        return os.path.join(base_dir, path)
    
    # 2. 读取相关配置文件路径
    atom_base_config_path = resolve_path(base_config['atom_base_config'])
    rama_feature_config_path = resolve_path(base_config['rama_feature_config'])
    label_feature_config_path = resolve_path(base_config['label_feature_config'])
    atom_config_path = base_config['atom_config']
    
    # 获取日期范围
    train_start_date = base_config['train_start_date']
    train_end_date = base_config['train_end_date']
    eval_start_date = base_config['eval_start_date']
    eval_end_date = base_config['eval_end_date']
    
    # 3. 读取配置文件
    atom_base_config = load_yaml(atom_base_config_path)
    rama_feature_config = load_yaml(rama_feature_config_path)
    label_feature_config = load_yaml(label_feature_config_path)
    
    # 4. 获取特征和标签的路径
    feature_path = rama_feature_config.get('path', '')
    label_path = label_feature_config.get('path', '')
    
    # 转换为绝对路径（如果需要）
    def resolve_data_path(path):
        if os.path.isabs(path):
            return path
        # 相对于配置文件所在目录
        return os.path.join(parent_dir, path)
    
    feature_path = resolve_data_path(feature_path)
    label_path = resolve_data_path(label_path)
    
    # 获取特征和标签的目录（用于 valid.npy）
    feature_dir = os.path.dirname(feature_path)
    label_dir = os.path.dirname(label_path)
    
    # 5. 使用元数据管理器（优先从 metadata.json 加载，否则从 rama 配置创建）
    print("Loading metadata...")
    metadata_manager = None
    
    # 尝试从特征文件的 metadata.json 加载
    metadata_manager = load_metadata_from_npy(feature_path)
    
    # 如果 metadata.json 不存在，从 rama 配置创建 MetadataManager
    if metadata_manager is None:
        print("metadata.json not found, creating MetadataManager from rama config")
        metadata_manager = MetadataManager(rama_config_path=rama_feature_config_path)
    
    # 6. 获取 shape（使用 MetadataManager 的方法）
    feature_shape = metadata_manager.get_data_shape(feature_path)
    label_shape = metadata_manager.get_data_shape(label_path)
    
    print(f"Feature shape: {feature_shape}")
    print(f"Label shape: {label_shape}")
    
    # 7. 计算 train 和 eval 的 start_idx 和 end_idx（使用 MetadataManager）
    train_start_idx, train_end_idx = metadata_manager.get_date_indices(train_start_date, train_end_date)
    eval_start_idx, eval_end_idx = metadata_manager.get_date_indices(eval_start_date, eval_end_date)
    
    print(f"Train: start_idx={train_start_idx}, end_idx={train_end_idx}")
    print(f"Eval: start_idx={eval_start_idx}, end_idx={eval_end_idx}")
    
    # 8. 验证索引范围
    total_days = len(metadata_manager.univ.dates)
    if train_start_idx < 0 or train_end_idx > total_days:
        print(f"Warning: Train indices out of range. start_idx={train_start_idx}, end_idx={train_end_idx}, total_days={total_days}")
    if eval_start_idx < 0 or eval_end_idx > total_days:
        print(f"Warning: Eval indices out of range. start_idx={eval_start_idx}, end_idx={eval_end_idx}, total_days={total_days}")
    
    # 9. 更新 atom_base_config
    # 更新 train 的 start_idx 和 end_idx
    atom_base_config['data']['train']['start_idx'] = train_start_idx
    atom_base_config['data']['train']['end_idx'] = train_end_idx
    
    # 更新 eval 的 start_idx 和 end_idx
    atom_base_config['data']['eval']['start_idx'] = eval_start_idx
    atom_base_config['data']['eval']['end_idx'] = eval_end_idx
    
    # 更新 subdataset_list 中的 data_path 和 shape
    # 找到 label 和 feature 的配置
    # 注意：eval 的 subdataset_list 可能引用 train 的（使用 YAML anchor），所以先更新 train 的
    train_subdataset_list = atom_base_config['data']['train']['subdataset_list']
    eval_subdataset_list = atom_base_config['data']['eval'].get('subdataset_list', train_subdataset_list)
    
    label_updated = False
    feature_updated = False
    
    def update_subdataset_list(subdataset_list, list_name):
        """更新 subdataset_list 中的配置"""
        nonlocal label_updated, feature_updated
        for subdataset in subdataset_list:
            if 'label' in subdataset:
                # 更新 label 的配置
                label_config = subdataset['label']
                label_config['data_path'] = label_dir
                label_config['shape'] = label_shape
                label_updated = True
                print(f"Updated label config in {list_name}: data_path={label_dir}, shape={label_shape}")
            
            # 查找 feature 配置（可能是 fea_daily_h 或其他名称）
            for key in subdataset.keys():
                if key != 'label' and isinstance(subdataset[key], dict):
                    feature_config = subdataset[key]
                    if 'data_path' in feature_config:
                        # 更新 feature 的配置
                        feature_config['data_path'] = feature_dir
                        feature_config['shape'] = feature_shape
                        feature_updated = True
                        print(f"Updated feature '{key}' config in {list_name}: data_path={feature_dir}, shape={feature_shape}")
    
    # 更新 train 的 subdataset_list
    update_subdataset_list(train_subdataset_list, 'train')
    
    # 如果 eval 的 subdataset_list 是独立的（不是引用），也需要更新
    if eval_subdataset_list is not train_subdataset_list:
        update_subdataset_list(eval_subdataset_list, 'eval')
    
    # 更新 valid 路径（使用 MetadataManager 的方法）
    valid_path = metadata_manager.get_valid_path(label_dir)
    if valid_path:
        atom_base_config['data']['train']['valid'] = valid_path
        atom_base_config['data']['eval']['valid'] = valid_path
        print(f"Updated valid path: {valid_path}")
    
    if not label_updated:
        print("Warning: Label configuration not found in subdataset_list")
    if not feature_updated:
        print("Warning: Feature configuration not found in subdataset_list")
    
    # 10. 保存更新后的配置
    output_path = resolve_path(atom_config_path) if not os.path.isabs(atom_config_path) else atom_config_path
    
    # 确保输出目录存在
    output_dir = os.path.dirname(output_path)
    os.makedirs(output_dir, exist_ok=True)
    
    save_yaml(atom_base_config, output_path)
    print(f"Generated atom_config.yaml saved to: {output_path}")


if __name__ == '__main__':
    main()
