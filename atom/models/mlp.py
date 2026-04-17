


import copy
import torch
import torch.nn as nn
import atom.layers.dnn as dnn
import torch.nn.functional as F

from atom.models.basemodel import BaseModel
from atom.utils.common import ConstValue
from atom.utils.atom_logger import get_logger

logger = get_logger()

class SimpleConst():
    INPUT_NAME = ConstValue("input")
    GATE_INPUT_NAME = ConstValue("gate_input")

import torch.nn.init as init


def init_normal(m):
    if isinstance(m, nn.Linear):
        init.normal_(m.weight, mean = 0, std = 1e-4)


class LinearRegression(BaseModel):
    
    _REQUIRED_PARAMS = []

    def __init__(self, **kwargs):
        super(LinearRegression, self).__init__(**kwargs)
        self.input = kwargs['input']
        self.dropout_rate = kwargs['dropout_rate']
        self.num_targets = int(kwargs.get('num_targets', 1))

        
        self.input_dim = 0

        for group in self.input:
            self.input_dim += self.input_groups[group]

        self.model = nn.Sequential(
            nn.Dropout(self.dropout_rate),
            nn.Linear(self.input_dim, self.num_targets, bias=True),
        )
        print(self)

    def forward(self, x):
        comb = []
        emb = self._embedding(x)
        for group in self.input:
            comb.append(emb[group])

        x = torch.cat(comb, dim=-1)

        out = self.model(x)
        if self.num_targets == 1:
            out = out.squeeze(-1)
        return out


class MLPHhhe(BaseModel):
    



    _REQUIRED_PARAMS = []

    def __init__(self, **kwargs):
        super(MLPHhhe, self).__init__(**kwargs)
        self.input = kwargs['input']
        self.input_dropout = kwargs['input_dropout']
        self.hidden_units = kwargs['hidden_units']
        self.seq_len = kwargs['seq_len']
        self.num_targets = int(kwargs.get('num_targets', 1))
        self.num_stocks = int(kwargs.get('num_stocks', self.num_targets if self.num_targets > 1 else 1))
        self.shared_dim = int(kwargs.get('shared_dim', 32))
        self.use_shared_index_encoder = bool(kwargs.get('use_shared_index_encoder', False))
        self.use_cross_attention = bool(kwargs.get('use_cross_attention', False))
        self.attention_heads = int(kwargs.get('attention_heads', 4))

        





        self.input_dim = 0

        for group in self.input:
            self.input_dim += self.input_groups[group]

        self.dnn = dnn.DNN(input_dim = self.input_dim, **kwargs)
        if self.use_shared_index_encoder:
            assert self.num_stocks > 1, "use_shared_index_encoder requires num_stocks > 1"
            assert self.input_dim % self.num_stocks == 0, \
                f"input_dim={self.input_dim} must be divisible by num_stocks={self.num_stocks}"
            self.per_stock_dim = self.input_dim // self.num_stocks
            self.shared_encoder = nn.Linear(self.per_stock_dim, self.shared_dim)
            if self.use_cross_attention:
                assert self.shared_dim % self.attention_heads == 0, \
                    "shared_dim must be divisible by attention_heads"
                self.cross_attention = nn.MultiheadAttention(
                    embed_dim=self.shared_dim,
                    num_heads=self.attention_heads,
                    batch_first=True,
                )
            self.cs_input_dim = self.num_stocks * self.shared_dim * 2
            self.cs_dnn = dnn.DNN(input_dim=self.cs_input_dim, **kwargs)
        self.out = torch.nn.Linear(self.hidden_units[-1], self.num_targets)
        print(self)


    def forward(self, x):
        comb = []
        emb = self._embedding(x)
        for group in self.input:
            comb.append(emb[group])

        x = torch.cat(comb, dim = -1)
        if self.use_shared_index_encoder:
            batch_size = x.shape[0]
            x = x.view(batch_size, self.num_stocks, self.per_stock_dim)
            h = self.shared_encoder(x)
            if self.use_cross_attention:
                attn_out, _ = self.cross_attention(h, h, h)
                h = h + attn_out
            global_vec = h.mean(dim=1, keepdim=True).expand(-1, self.num_stocks, -1)
            x = torch.cat([h, global_vec], dim=-1).reshape(batch_size, -1)

        x = F.dropout(x, p = self.input_dropout, training = self.training)

#        if len(x.shape) >= 3 and x.shape[1] > 1:
#            x = x.reshape(x.shape[0], 1, -1)

        if self.use_shared_index_encoder:
            out = self.cs_dnn(x)
        else:
            out = self.dnn(x)
        out = self.out(out)
        if self.num_targets == 1:
            out = out.squeeze(-1)
        


        return out


class GateModel(BaseModel):

    _REQUIRED_PARAMS = []

    def __init__(self, **kwargs):
        super(GateModel, self).__init__(**kwargs)

        self.input = kwargs[SimpleConst.INPUT_NAME.value]
        self.input_dim = 0

        for group in self.input:
            self.input_dim += self.input_groups[group]

        self.dnn = dnn.DNN(input_dim = self.input_dim, **kwargs)
        self.hidden_units = kwargs['hidden_units']
        self.gate_hidden_units = kwargs['gate_hidden_units']
        self.num_targets = int(kwargs.get('num_targets', 1))

        self.gate_input = kwargs[SimpleConst.GATE_INPUT_NAME.value]
        self.gate_dim = 0

        for group in self.gate_input:
            self.gate_dim += self.input_groups[group]

        self.gate_dnn = nn.Sequential(
            nn.Linear(self.gate_dim, self.gate_hidden_units[0], bias = True),
            nn.ReLU(),
            nn.Linear(self.gate_hidden_units[0], self.input_dim, bias = True),
            nn.Sigmoid(),
        )

        self.gate_dnn.apply(init_normal)

        self.out = torch.nn.Linear(self.hidden_units[-1], self.num_targets)
        logger.info(f'self = \n {self}')


    def get_input(self, x, input_groups):
        comb = []
        emb = self._embedding(x)
        for groupo in input_groups:
            comb.append(emb[groupo])

        dnn_input = torch.cat(comb, dim = -1)

        return dnn_input


    def forward(self, x):
        dnn_input = self.get_input(x, self.input)

        gate_input = self.get_input(x, self.gate_input)
        gate_out = self.gate_dnn(gate_input)

        dnn_input = dnn_input * gate_out * 2

        out = self.dnn(dnn_input)

        out = self.out(out)
        if self.num_targets == 1:
            out = out.squeeze(-1)
        
        return out
