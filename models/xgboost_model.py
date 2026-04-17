"""
XGBoost模型
"""
from xgboost import XGBRegressor, XGBClassifier


def create_xgboost_model(X_train, y_train, config, weights_train=None, is_classification=False):
    """
    创建并返回XGBoost模型实例
    
    Args:
        X_train: 训练特征数据
        y_train: 训练目标数据
        config: 配置字典
        weights_train: 样本权重（可选）
        is_classification: 是否为分类任务
    
    Returns:
        XGBRegressor 或 XGBClassifier 实例
    """
    model_params = config['model']['params'].get('xgboost', {})
    task_params = model_params.get('classification' if is_classification else 'regression', {})
    
    if is_classification:
        model = XGBClassifier(**task_params)
    else:
        model = XGBRegressor(**task_params)
    
    return model


def get_feature_importance(model):
    """
    获取特征重要性
    
    Args:
        model: 训练好的XGBoost模型
    
    Returns:
        特征重要性数组 (numpy array)
    """
    return model.feature_importances_
