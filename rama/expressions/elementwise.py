from .base import *
import torch


class Id(UnaryFunctor):
    def compute(self, input):
        return input


class Log1p(UnaryFunctor):
    def compute(self, input):
        return torch.log1p(input)


class Pow(UnaryFunctor):
    def __init__(self, *args, exponent: float = None, **kwargs):
        super().__init__(*args, **kwargs)
        self.exponent = FloatParameter(exponent)

    def compute(self, input):
        if self.exponent.value is not None:
            return torch.pow(input, self.exponent.value)
        else:
            return torch.pow(input, 0.0)


class Sgn(UnaryFunctor):
    def compute(self, input):
        return torch.sign(input)


class Abs(UnaryFunctor):
    def compute(self, input):
         return torch.abs(input)


class Sqr(UnaryFunctor):
    def compute(self, input):
        return torch.sqrt(input)


class Neg(UnaryFunctor):
    def compute(self, input):
        return torch.neg(input)

class Logistic(UnaryFunctor):
    def compute(self, input):
        pass

    @classmethod
    def virtual(cls):
        return True


class Add(BinaryFunctor):
    def compute(self, input, other):
        return input + other

class Sub(BinaryFunctor):
    def compute(self, input, other):
        return input - other

class Mul(BinaryFunctor):
    def compute(self, input, other):
        return input * other

class Remul(BinaryFunctor):
    def __init__(self, *args, weight: float = None, **kwargs):
        super().__init__(*args, **kwargs)
        self.weight = FloatParameter(weight)

    def compute(self, input, other):
        # return rama.remul(input, other, self.weight.value)
        if self.weight.value is not None:
            return self.weight.value * input + (1 - self.weight.value) * other
        else:
            return input
        

    @classmethod
    def virtual(cls):
        return False 



class Div(BinaryFunctor):
    def compute(self, input, other):
        return input / other


class Rdiff(BinaryFunctor):
    def compute(self, input, other):
        return (input - other) / (input + other)


class Lerp(BinaryFunctor):
    def __init__(self, *args, weight: float = None, **kwargs):
        super().__init__(*args, **kwargs)
        self.weight = FloatParameter(weight)

    def compute(self, input, other):
        if self.weight.value is not None:
            return input + (other - input) * self.weight.value
        else:
            return input


class Gerp(BinaryFunctor):
    def __init__(self, *args, weight: float = None, **kwargs):
        super().__init__(*args, **kwargs)
        self.weight = FloatParameter(weight)

    def compute(self, input, other):
        pass

    @classmethod
    def virtual(cls):
        return True


class Max(BinaryFunctor):
    def compute(self, input, other):
        return torch.max(input, other)


class Min(BinaryFunctor):
    def compute(self, input, other):
        return torch.min(input, other)


class Cmp(BinaryFunctor):
    def compute(self, input, other):
        return ((input > other).to(torch.int) - (input < other).to(torch.int)).to(torch.float)


class SubTenth(BinaryFunctor):
    def compute(self, input, other):
        pass

    @classmethod
    def virtual(cls):
        return True



class TenPercentRange(BinaryFunctor):
    def compute(self, input, other):
        pass

    @classmethod
    def virtual(cls):
        return True


class TwentyPercentRange(BinaryFunctor):
    def compute(self, input, other):
        pass

    @classmethod
    def virtual(cls):
        return True


class AbsDiv(BinaryFunctor):
    def compute(self, input, other):
        pass

    @classmethod
    def virtual(cls):
        return True

class SparsifyFunctor(Expression):
    @classmethod
    def virtual(cls):
        return True


class Gt(SparsifyFunctor, UnaryFunctor):
    def __init__(self, *args, split: float = None, **kwargs):
        super().__init__(*args, **kwargs)
        self.split = PreciseFloatParameter(split)

    def compute(self, input):
        return (input > self.split.value).float()


class Lt(SparsifyFunctor, UnaryFunctor):
    def __init__(self, *args, split: float = None, **kwargs):
        super().__init__(*args, **kwargs)
        self.split = PreciseFloatParameter(split)

    def compute(self, input):
        return (input < self.split.value).float()


class Ge(SparsifyFunctor, UnaryFunctor):
    def __init__(self, *args, split: float = None, **kwargs):
        super().__init__(*args, **kwargs)
        self.split = PreciseFloatParameter(split)

    def compute(self, input):
        return (input >= self.split.value).float()


class Le(SparsifyFunctor, UnaryFunctor):
    def __init__(self, *args, split: float = None, **kwargs):
        super().__init__(*args, **kwargs)
        self.split = PreciseFloatParameter(split)

    def compute(self, input):
        return (input <= self.split.value).float()


