"""
线性回归模型（基于 PyTorch）
使用 rama/models/linear.py 类似的实现方法
"""
import torch
from torch import nn
import numpy as np
from sklearn.preprocessing import StandardScaler


class LinearRegressionModel:
    """
    线性回归模型（PyTorch实现）
    类似于 rama/models/linear.py 的实现
    """
    def __init__(self, X, y, weights=None, device='cpu', dropout=0.0, 
                 learning_rate=0.001, loss_func='mse'):
        """
        初始化线性回归模型
        
        Args:
            X: 特征数据 (numpy array 或 pandas DataFrame)
            y: 目标数据 (numpy array 或 pandas Series)
            weights: 样本权重 (可选)
            device: 计算设备 ('cpu' 或 'cuda')
            dropout: Dropout率
            learning_rate: 学习率
            loss_func: 损失函数类型 ('mse' 或 'mae')
        """
        # 转换为numpy数组
        if hasattr(X, 'values'):
            X = X.values
        if hasattr(y, 'values'):
            y = y.values
        
        # 转换为torch tensor
        self.X = torch.tensor(X, dtype=torch.float32).to(device)
        self.y = (torch.tensor(y, dtype=torch.float32).unsqueeze(-1) 
                  if y.ndim == 1 else torch.tensor(y, dtype=torch.float32)).to(device)
        
        self.device = device
        self.dropout = dropout
        self.learning_rate = learning_rate
        
        # 样本权重
        if weights is not None:
            if hasattr(weights, 'values'):
                weights = weights.values
            self.weights = torch.tensor(weights, dtype=torch.float32).to(device)
        else:
            self.weights = None
        
        # 初始化模型
        self.model_init(weights=None)  # weights参数用于模型权重初始化，不是样本权重
        
        # 优化器和损失函数
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=learning_rate)
        
        if loss_func == 'mse':
            self.loss_func = nn.MSELoss(reduction='none' if self.weights is not None else 'mean')
        elif loss_func == 'mae':
            self.loss_func = nn.L1Loss(reduction='none' if self.weights is not None else 'mean')
        else:
            raise ValueError(f"不支持的损失函数类型: {loss_func}")
    
    def model_init(self, weights=None):
        """初始化模型结构"""
        if self.X.shape[-1] > 0:
            self.model = nn.Sequential(
                nn.Dropout(self.dropout),
                nn.Linear(self.X.shape[-1], 1, bias=True)
            )
            
            # 初始化偏置为0
            nn.init.constant_(self.model[1].bias, 0)
            
            # 初始化权重
            if weights is None:
                torch.nn.init.constant_(self.model[1].weight, 0.0)
            else:
                self.model[1].weight.data[:] = torch.tensor(weights).reshape(
                    self.model[1].weight.shape
                )
        else:
            # 如果没有特征，使用常数模型
            class ConstantModel(nn.Module):
                def __init__(self):
                    super().__init__()
                    self.bias = nn.Parameter(torch.zeros(1))
                
                def forward(self, X):
                    return self.bias
            
            self.model = nn.Sequential(
                nn.Dropout(self.dropout),
                ConstantModel()
            )
        
        self.model.to(self.device)
    
    def train(self, epochs=10, batch_size=None):
        """
        训练模型
        
        Args:
            epochs: 训练轮数
            batch_size: 批次大小，如果为 None 则使用全量数据训练
        """
        self.model.train()
        
        # 如果没有指定 batch_size 或 batch_size >= 数据量，使用全量训练
        if batch_size is None or batch_size >= len(self.X):
            for i in range(epochs):
                self.optimizer.zero_grad()
                
                # 前向传播
                pred = self.model(self.X)
                loss = self.loss_func(pred, self.y)
                
                # 如果有样本权重，应用权重
                if self.weights is not None:
                    loss = (loss * self.weights.unsqueeze(-1)).mean()
                
                # 反向传播
                loss.backward()
                self.optimizer.step()
        else:
            # 使用 batch 训练
            import torch.utils.data as data
            from torch.utils.data import TensorDataset, DataLoader
            
            # 创建 Dataset 和 DataLoader
            if self.weights is not None:
                dataset = TensorDataset(self.X, self.y, self.weights)
            else:
                dataset = TensorDataset(self.X, self.y)
            
            dataloader = DataLoader(
                dataset, 
                batch_size=batch_size, 
                shuffle=True,
                pin_memory=self.device != 'cpu'
            )
            
            for epoch in range(epochs):
                epoch_loss = 0.0
                num_batches = 0
                
                for batch_data in dataloader:
                    self.optimizer.zero_grad()
                    
                    if self.weights is not None:
                        X_batch, y_batch, w_batch = batch_data
                    else:
                        X_batch, y_batch = batch_data
                        w_batch = None
                    
                    # 前向传播
                    pred = self.model(X_batch)
                    loss = self.loss_func(pred, y_batch)
                    
                    # 如果有样本权重，应用权重
                    if w_batch is not None:
                        loss = (loss * w_batch.unsqueeze(-1)).mean()
                    else:
                        loss = loss.mean()
                    
                    # 反向传播
                    loss.backward()
                    self.optimizer.step()
                    
                    epoch_loss += loss.item()
                    num_batches += 1
                
                if num_batches > 0:
                    avg_loss = epoch_loss / num_batches
                    if epoch % 10 == 0 or epoch == epochs - 1:
                        print(f"  Epoch {epoch+1}/{epochs}, Average Loss: {avg_loss:.6f}")
    
    def predict(self, X=None):
        """
        预测
        
        Args:
            X: 特征数据（可选，如果不提供则使用训练数据）
        
        Returns:
            预测值 (numpy array)
        """
        self.model.eval()
        with torch.no_grad():
            if X is not None:
                # 预测新数据
                if hasattr(X, 'values'):
                    X = X.values
                X_tensor = torch.tensor(X, dtype=torch.float32).to(self.device)
                pred = self.model(X_tensor).detach().flatten()
            else:
                # 预测训练数据
                pred = self.model(self.X).detach().flatten()
            
            return pred.cpu().numpy()
    
    def get_weights(self):
        """
        获取模型权重
        
        Returns:
            权重数组 (numpy array)
        """
        self.model.eval()
        with torch.no_grad():
            if hasattr(self.model[1], 'weight'):
                weights = self.model[1].weight.data.flatten().clone()
            else:
                # ConstantModel 没有权重
                weights = torch.zeros(0)
            return weights.cpu().numpy()
    
    def get_feature_importance(self):
        """
        获取特征重要性（使用权重绝对值）
        
        Returns:
            特征重要性数组 (numpy array)
        """
        weights = self.get_weights()
        return np.abs(weights)


def create_linear_model(X_train, y_train, config, weights_train=None):
    """
    创建并返回线性回归模型实例
    
    Args:
        X_train: 训练特征数据
        y_train: 训练目标数据
        config: 配置字典
        weights_train: 样本权重（可选）
    
    Returns:
        LinearRegressionModel 实例
    """
    model_params = config['model']['params'].get('linear', {}).get('regression', {})
    
    # 从配置中获取device，如果没有则从model_params中获取，默认'cpu'
    device = config.get('device') or model_params.get('device', 'cpu')
    dropout = model_params.get('dropout', 0.0)
    learning_rate = model_params.get('learning_rate', 0.001)
    loss_func = model_params.get('loss_func', 'mse')
    
    model = LinearRegressionModel(
        X=X_train,
        y=y_train,
        weights=weights_train,
        device=device,
        dropout=dropout,
        learning_rate=learning_rate,
        loss_func=loss_func
    )
    
    return model
