class BaseMetric:
    def __init__(self):
        pass

    def __call__(self, pred):
        raise NotImplementedError
