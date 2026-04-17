from .base import *


def expr_height(expr):
    return 1 + max([0] + [expr_height(i) for i in expr.arguments()])

def expr_size(expr):
    return 1 + sum([0] + [expr_size(i) for i in expr.arguments()])

