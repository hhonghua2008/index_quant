import torch
from torch import nn
import torch.distributed as dist
from rama.utils import distributed as dist_utils


class ConstantModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.bias = nn.Parameter(torch.zeros(1))
        self.weight = torch.empty(0)

    def forward(self, X):
        return self.bias.expand(X.shape[0], 1)


class LinearRegression:
    def model_init(self, weights = None):
        if self.X.shape[-1] > 0:
            self.model = nn.Sequential(
                nn.Dropout(self.dropout),
                nn.Linear(self.X.shape[-1], 1, bias = True)
            )

            nn.init.constant_(self.model[1].bias, 0)
            if weights is None:
                torch.nn.init.constant_(self.model[1].weight, 0.0)
            else:
                self.model[1].weight.data[:] = torch.tensor(weights).reshape(
                    self.model[1].weight.shape
                )
        else:
            self.model = nn.Sequential(
                nn.Dropout(self.dropout),
                ConstantModel()
            )
        self.model.to(self.X.device)

    def __init__(self, y, X, weights = None, device = 'cuda', DDP = None, dropout = 0):
        if DDP is None:
            DDP = dist.is_initialized()
        self.y = (y.unsqueeze(-1) if y.dim() == 1 else y).to(device)
        self.X = X.to(device)
        self.dropout = dropout
        self.model_init(weights)
        self.DDP = DDP
        if self.DDP:
            self.mode = nn.parallel.DistributedDataParallel(self.model)
        self.optimizer = torch.optim.Adam(self.model.parameters())
        self.loss_func = nn.MSELoss()

    def train(self, epochs = 50):
        self.model.train()
        for i in range(epochs):
            self.optimizer.zero_grad()
            pred = self.model(self.X)
            loss = self.loss_func(pred, self.y)
            loss.backward()
            self.optimizer.step()

    def predict(self):
        self.model.eval()
        with torch.no_grad():
            return self.model(self.X).detach().flatten()


    def loss(self):
        self.model.eval()
        with torch.no_grad():
            return self.loss_func(self.model(self.X), self.y).detach()


    def weights(self):
        if self.DDP:
            return self.model.module[1].weight.data.flatten().clone()
        else:
            return self.model[1].weight.data.flatten().clone()


