



import torch

from atom.features.constant import FeatureConst
from atom.features.embedding import (
    Embedding, EmbeddingBag, IdentityEmbedding)


class FeatBase():







    __slots__ = ("__name", "__group", "__dimension")

    def __init__(self, **kwargs):
        for attr in [FeatureConst.NAME.name]:
            if attr not in kwargs:
                raise ValueError(f'attribute {attr} must include in kwargs')
        self.__name = kwargs[FeatureConst.NAME.name]
        self.__dimension = FeatureConst.DIMENSION.value
        self.__group = kwargs.get(
            FeatureConst.GROUP.name, FeatureConst.GROUP.value)
        if not isinstance(self.__group, list):
            self.__group = [self.__group]
        for group_name in self.__group:
            assert len(group_name.split()) == 1, \
                f"found invalid group name '{group_name}' in feature '{self.__name}'"

    @property
    def name(self):
        return self.__name

    @property
    def start_idx(self):
        return AttributeError

    @property
    def end_idx(self):
        return AttributeError

    @property
    def group(self):
        return self.__group

    @property
    def dimension(self):
        return self.__dimension

    @property
    def is_sparse(self):
        return False

    @property
    def is_varlen(self):
        return False

    def __hash__(self):
        raise NotImplementedError


class SparseFeat(FeatBase):

    __slots__ = ("__name", "__group", "__num_embeddings", "__start_idx",
            "__end_idx", "__embedding_dim", "__use_hash", "__dtype",
            "__dimension", "embedding")

    def __init__(self, **kwargs):
        super(SparseFeat, self).__init__(**kwargs)
        for attr in [FeatureConst.NUM_EMBEDDINGS.name]:
            if attr not in kwargs:
                raise ValueError(f'attribute {attr} must include in kwargs')
        self.__name = kwargs[FeatureConst.NAME.name]

        self.__num_embeddings = kwargs[FeatureConst.NUM_EMBEDDINGS.name]
        self.__embedding_dim = kwargs.get(
            FeatureConst.EMBEDDING_DIM.name, FeatureConst.EMBEDDING_DIM.value)
        self.__dimension = self.__embedding_dim
        self.__use_hash = kwargs.get(
            FeatureConst.USE_HASH.name, FeatureConst.USE_HASH.value)
        self.__dtype = kwargs.get(
            FeatureConst.DTYPE.name, FeatureConst.DTYPE.value)
        self.__start_idx = None
        self.__end_idx = None
        self.embedding = torch.nn.Embedding(
            embedding_dim = self.__embedding_dim,
            num_embeddings = self.__num_embeddings)

    def get_params(self):
        return [
            0,
            self.start_idx,
            self.end_idx,
            self.num_embeddings,
            self.embedding_dim
        ]


    @property
    def start_idx(self):


        if self.__start_idx is None:
            raise AttributeError("start_idx is not set")
        return self.__start_idx

    @start_idx.setter
    def start_idx(self, idx):
        self.__start_idx = idx

    @property
    def end_idx(self):


        if self.__end_idx is None:
            raise AttributeError("end_idx is not set")
        return self.__end_idx

    @end_idx.setter
    def end_idx(self, idx):
        self.__end_idx = idx

    @property
    def num_embeddings(self):
        return self.__num_embeddings

    @property
    def embedding_dim(self):
        return self.__embedding_dim

    @property
    def dimension(self):
        return self.__dimension

    @property
    def use_hash(self):
        return self.__use_hash

    @property
    def dtype(self):
        return self.__dtype

    @property
    def mode(self):
        return FeatureConst.MODE.value

    @property
    def is_sparse(self):
        return True

    def __hash__(self):
        self.__name.__hash__()


class VarLenSparseFeat(FeatBase):

    __slots__ = ("__name", "__group", "__num_embeddings", "__embedding_dim", "__start_idx",
            "__end_idx", "__use_hash", "__dtype", "__mode", "__dimension",
            "embedding")

    def __init__(self, **kwargs):
        super(VarLenSparseFeat, self).__init__(**kwargs)
        for attr in [FeatureConst.NUM_EMBEDDINGS.name]:
            if attr not in kwargs:
                raise ValueError(f'attribute {attr} must include in kwargs')
        self.__name = kwargs[FeatureConst.NAME.name]
        self.__num_embeddings = kwargs[FeatureConst.NUM_EMBEDDINGS.name.lower(
            )]
        self.__embedding_dim = kwargs.get(
            FeatureConst.EMBEDDING_DIM.name, FeatureConst.EMBEDDING_DIM.value)
        self.__dimension = self.__embedding_dim
        self.__use_hash = kwargs.get(
            FeatureConst.USE_HASH.name, FeatureConst.USE_HASH.value)
        self.__dtype = kwargs.get(
            FeatureConst.DTYPE.name, FeatureConst.DTYPE.value)
        self.__mode = kwargs.get(
            FeatureConst.MODE.name, FeatureConst.MODE.value)
        self.__start_idx = None
        self.__end_idx = None
        self.embedding = None

    @property
    def start_idx(self):


        if self.__start_idx is None:
            raise AttributeError("start_idx is not set")
        return self.__start_idx

    @start_idx.setter
    def start_idx(self, idx):
        self.__start_idx = idx

    @property
    def end_idx(self):


        if self.__end_idx is None:
            raise AttributeError("end_idx is not set")
        return self.__end_idx

    @end_idx.setter
    def end_idx(self, idx):
        self.__end_idx = idx

    @property
    def num_embeddings(self):
        return self.__num_embeddings

    @property
    def embedding_dim(self):
        return self.__embedding_dim

    @property
    def dimension(self):
        return self.__dimension

    @property
    def use_hash(self):
        return self.__use_hash

    @property
    def dtype(self):
        return self.__dtype

    @property
    def mode(self):
        return self.__mode

    @property
    def is_sparse(self):
        return True
    
    @property
    def is_varlen(self):
        return True

    def __hash__(self):
        self.__name.__hash__()


class DenseFeat(FeatBase):

    __slots__ = ("__name", "__group", "__dimension",
            "__start_idx", "__end_idx", "embedding")

    def __init__(self, **kwargs):
        super(DenseFeat, self).__init__(**kwargs)
        self.__name = kwargs[FeatureConst.NAME.name]
        self.__dimension = kwargs.get(
            FeatureConst.DIMENSION.name, FeatureConst.DIMENSION.value)
        self.__start_idx = None
        self.__end_idx = None
        self.embedding = None

    @property
    def start_idx(self):


        if self.__start_idx is None:
            raise AttributeError("start_idx is not set")
        return self.__start_idx

    @start_idx.setter
    def start_idx(self, idx):
        self.__start_idx = idx

    @property
    def end_idx(self):


        if self.__end_idx is None:
            raise AttributeError("end_idx is not set")
        return self.__end_idx

    @end_idx.setter
    def end_idx(self, idx):
        self.__end_idx = idx

    @property
    def dimension(self):
        return self.__dimension

    def __hash__(self):
        self.__name.__hash__()


