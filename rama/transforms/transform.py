class Transform:
    def __call__(self, input):
        raise NotImplementedError


class IdentityTransform(Transform):
    def __call__(self, input):
        return input

class SequentialTransform(Transform):
    def __init__(self, transform_list):
        self.transform_list = transform_list

    def __call__(self, input):
        for tf in self.transform_list:
            input = tf(input)
        return input
