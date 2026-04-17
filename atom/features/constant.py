



from atom.utils.common import ConstValue
from atom.utils.common import ConstTuple


class FeatureConst():
    GROUP = ConstTuple("group", "default")
    DIMENSION = ConstTuple("dimension", 1)
    MODE = ConstTuple("mode", "mean")
    NAME = ConstTuple("name", None)
    TYPE = ConstTuple("type", None)
    DEVICE = ConstTuple("device", None)
    NUM_EMBEDDINGS = ConstTuple("num_embeddings", None)
    EMBEDDING_DIM = ConstTuple("embedding_dim", 4)
    FEATURE_SHAPE = ConstTuple("feature_shape", None)
    ALL_FEATURES = ConstTuple("all_features", None)
    FEATURE_DEFS = ConstTuple("feature_defs", None)
    ALL_LABELS = ConstTuple("all_labels", None)
    LABEL_DEFS = ConstTuple("label_defs", None)
    USE_HASH = ConstTuple("use_hash", None)
    DTYPE = ConstTuple("dtype", "int32")

    IDX = ConstTuple("idx", None)
    SHAPE = ConstTuple("shape", None)
    OPERATORS = ConstTuple("operators", ["to_tensor", "to_device"])

    MASK = ConstTuple(None, "mask")
    LABEL_POOLING = ConstTuple("pooling", None)
    AVERAGE = ConstTuple("average", None)
