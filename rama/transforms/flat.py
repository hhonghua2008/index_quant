from .transform import Transform

class FlatTransform(Transform):
    def __call__(self, input):
        return input.view(-1)
