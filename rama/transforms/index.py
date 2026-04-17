from .transform import Transform

class IndexTransform(Transform):
    def __init__(self, idx):
        self.idx = idx

    def __call__(self, input):
        return input[self.idx]
