



from atom.features.constant import FeatureConst


class LabelBase():






    __slots__ = ("__name", "__group", "__pooling")

    def __init__(self, **kwargs):
        for attr in [FeatureConst.NAME.name]:
            if attr not in kwargs:
                raise ValueError(f'attribute {attr} must include in kwargs')
        self.__name = kwargs[FeatureConst.NAME.name]
        self.__group = kwargs.get(
            FeatureConst.GROUP.name, FeatureConst.GROUP.value)
        self.__pooling = kwargs.get(FeatureConst.LABEL_POOLING.name, FeatureConst.LABEL_POOLING.value)

    @property
    def name(self):
        return self.__name

    @property
    def group(self):
        return self.__group

    @property
    def pooling(self):
        return self.__pooling

    @property
    def start_idx(self):
        return AttributeError

    @property
    def end_idx(self):
        return AttributeError

    def __hash__(self):
        raise NotImplementedError


class BinaryLabel(LabelBase):
    __slots__ = ("__name", "__group", "__start_idx",
            "__end_idx")

    def __init__(self, **kwargs):
        super(BinaryLabel, self).__init__(**kwargs)
        self.__name = kwargs[FeatureConst.NAME.name]
        self.__group = kwargs.get(
            FeatureConst.GROUP.name, FeatureConst.GROUP.value)
        self.__start_idx = None
        self.__end_idx = None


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

    def __hash__(self):
        return self.__name.__hash__()


class RegressionLabel(LabelBase):
    __slots__ = ("__name", "__group", "__start_idx",
            "__end_idx")

    def __init__(self, **kwargs):
        super(RegressionLabel, self).__init__(**kwargs)
        self.__name = kwargs[FeatureConst.NAME.name]
        self.__group = kwargs.get(
            FeatureConst.GROUP.name, FeatureConst.GROUP.value)
        self.__start_idx = None
        self.__end_idx = None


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

    def __hash__(self):
        return self.__name.__hash__()

