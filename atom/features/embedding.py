



import torch
import torch.nn as nn

from atom.utils.common import ConstTuple


class EmbeddingConst():
    NUM_EMBEDDINGS = ConstTuple("num_embeddings", None)
    EMBEDDING_DIM = ConstTuple("embedding_dim", 4)
    MAX_NORM = ConstTuple("max_norm", None)
    NORM_TYPE = ConstTuple("norm_type", 2.0)
    SCALE_GRAD_BY_FREQ = ConstTuple("scale_grad_by_freq", False)
    MODE = ConstTuple("mode", "mean")
    SPARSE = ConstTuple("sparse", False)
    _WEIGHT = ConstTuple("_weight", None)
    INCLUDE_LAST_OFFSET = ConstTuple("include_last_offset", False)
    FEATURE_SHAPE = ConstTuple("feature_shape", None)
    PADDING_IDX = ConstTuple("padding_idx", None)


class IdentityEmbedding(nn.Module):



    def __init__(self, **kwargs):
        super(IdentityEmbedding, self).__init__()
        pass

    def forwad(self, x):
        return x


class Embedding(nn.Module):
    _REQUIRED_PARAMS = [
        EmbeddingConst.NUM_EMBEDDINGS,
        EmbeddingConst.EMBEDDING_DIM]

    def __init__(self, **kwargs):
        super(Embedding, self).__init__()
        for param in self._REQUIRED_PARAMS:
            if param.name not in kwargs:
                raise ValueError(f"{param.name} is required for EmbeddingBag init")
        param_list = self._REQUIRED_PARAMS + [
            EmbeddingConst.PADDING_IDX,
            EmbeddingConst.MAX_NORM, EmbeddingConst.NORM_TYPE,
            EmbeddingConst.SCALE_GRAD_BY_FREQ,
            EmbeddingConst.SPARSE]
        self.embedding = nn.Embedding(
            **{k.name: kwargs.get(k.name, k.value) for k in param_list})

    def forward(self, x):
        return self.embedding.forward(x.int())


class EmbeddingBag(nn.Module):
    _REQUIRED_PARAMS = [
        EmbeddingConst.NUM_EMBEDDINGS,
        EmbeddingConst.EMBEDDING_DIM]

    def __init__(self, **kwargs):
        super(EmbeddingBag, self).__init__()
        for param in self._REQUIRED_PARAMS:
            if param.name not in kwargs:
                raise ValueError(f"{param.name} is required for EmbeddingBag init")
        param_list = self._REQUIRED_PARAMS + [
            EmbeddingConst.MAX_NORM, EmbeddingConst.NORM_TYPE,
            EmbeddingConst.SCALE_GRAD_BY_FREQ, EmbeddingConst.MODE,
            EmbeddingConst.SPARSE, EmbeddingConst.INCLUDE_LAST_OFFSET]
        self.embedding = nn.EmbeddingBag(
            **{k.name: kwargs.get(k.name, k.value) for k in param_list})
        self.padding_idx = kwargs.get(EmbeddingConst.PADDING_IDX.name, 0)

    def forward(self, x, offset = None):
        if offset is None:
            assert x.dim() == 2
            x = x.int()
            mask = (x != self.padding_idx)
            offset = torch.roll(mask.sum(dim = 1), shift = 1)
            offset[0] = 0
            x = x[mask]
        return self.embedding.forward(x, offset)



