from .base import *

#class Id(UnaryExpression):
#    def compute(self, input):
#        return input
#
#class Log1p(UnaryExpression):
#    def compute(self, input):
#        return torch.log1p(input)
#
#class Pow(UnaryExpression):
#    def __init__(self, *args, exponent: float = None, **kwargs):
#        super().__init__(*args, **kwargs)
#        self.exponent = FloatParameter(exponent)
#
#    def compute(self, input):
#        return torch.pow(inpupt, self.exponent.value)
#
#class Sgn(UnaryExpression):
#    def compute(self, input):
#        return torch.sign(input)
#
#class Abs(UnaryExpression):
#     def compute(self, input):
#         return torch.abs(input)
#
#class Sqr(UnaryExpression):
#    def compute(self, input):
#        return torch.sqrt(input)
#
#class Neg(UnaryExpression):
#    def compute(self, input):
#        return torch.neg(input)
#
#class Add(BinaryExpression):
#    def compute(self, input, other):
#        return input + other
#
#class Sub(BinaryExpression):
#    def compute(self, input, other):
#        return input - other
#
#class Mul(BinaryExpression):
#    def compute(self, input, other):
#        return input * other
#
#class Div(BinaryExpression):
#    def compute(self, input, other):
#        return input / other
#
#class Rdiff(BinaryExpression):
#    def compute(self, input, other):
#        return (input - other) / (input + other)
#
#class Lerp(BinaryExpression):
#    def __init__(self, *args, weight: float = None, **kwargs):
#        super().__init__(*args, **kwargs)
#        self.weight = FloatParameter(weight)
#
#    def compute(self, input, other):
#        return input + (other - input) * self.weight.value
#
#def Max(BinaryExpression):
#    def compute(self, input, other):
#        return torch.max(input, other)
#
#def Min(BinaryExpression):
#    def compute(self, input, other):
#        return torch.min(input, other)
#
#def Cmp(BinaryExpression):
#    def compute(self, input, other):
#        return (input > other) - (input < other)
#
#
#def Timestep(IntParameter):
#    @property
#    def value(self):
#        return self._value
#
#    @value.setter
#    def value(self, value):
#        if value is None:
#            self._value = None
#        else:
#            self._value = int(value)
#            if self._value <= 0:
#                raise ValueError(f'Expected non-negative timestep, got {value}')
#
#
#class TsExpression:
#    def __init__(self, *args, timestep: int = None, **kwargs):
#        super().__init__(*args, **kwargs)
#        self.Timestep = Timestep(timestep)
#
#class TsSum(TsExpression, UnaryExpression):
#    def compute(self, input):
#        return rama.rolling_sum(input, self.timestep.value)
#
#class TsMean(TsExpression, UnaryExpression):
#    def compute(self, input):
#        return rama.rolling_mean(input, self.timestep.value)
#
#class TsStd(TsExpression, UnaryExpression):
#    def compute(self, input):
#        return rama.rolling_std(input, self.timestep.value)
#
#class TsZscore(TsExpression, UnaryExpression):
#    def compute(self, input):
#        return rama.rolling_zscore(input, self.timestep.value)
#
#class TsRank(TsExpression, UnaryExpression):
#    def compute(self, input):
#        return rama.rolling_rank(input, self.timestep.value)
#
#class TsMin(TsExpression, UnaryExpression):
#    def compute(self, input):
#        return rama.rolling_min(input, self.timestep.value)
#
#class TsMax(TsExpression, UnaryExpression):
#    def compute(self, input):
#        return rama.rolling_max(input, self.timestep.value)
#
#class TsValid(TsExpression, UnaryExpression):
#    def compute(self, input):
#        return rama.rolling_valid(input, self.timestep.value)
#
#class TsCorr(TsExpression, UnaryExpression):
#    def compute(self, input):
#        return rama.rolling_corr(input, self.timestep.value)
#
#class TsDelay(TsExpression, UnaryExpression):
#    def compute(self, input):
#        return rama.rolling_delay(input, self.timestep.value)
#
#class TsDiff(TsExpression, UnaryExpression):
#    def compute(self, input):
#        return rama.rolling_diff(input, self.timestep.value)
#
#class TsReturn(TsExpression, UnaryExpression):
#    def compute(self, input):
#        return rama.rolling_return(input, self.timestep.value)
#
#
