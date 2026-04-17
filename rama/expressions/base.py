import yaml
import json
import pyparsing
import itertools
import torch
from rama.utils.common import (
    snake_to_camel,
    camel_to_snake,
    get_subclass_by_name,
    join_if_not_empty,
)


class Parameter:
    def __init__(self, value):
        self.value = value

    @property
    def value(self):
        return self._value

    @value.setter
    def value(self, value):
        if value is None or value == 'None' or value == '':
            self._value = None
        else:
            self._value = value

    def __str__(self):
        if self.value is None:
            return ''
        else:
            return str(self.value)

    def __repr__(self):
        if self.value is None:
            return ''
        else:
            return repr(self,value)

    def __bool__(self):
        return sefl._value is not None


class StrParameter(Parameter):
    @property
    def value(self):
        return self._value

    @value.setter
    def value(self, value):
        if value is None or value == 'None' or value == '':
            self._value = None
        else:
            self._value = str(value)


class FloatParameter(Parameter):
    @property
    def value(self):
        return self._value

    @value.setter
    def value(self, value):
        if value is None or value == 'None' or value == '':
            self._value = None
        else:
            self._value = round(float(value), 2)


class PreciseFloatParameter(Parameter):
    @property
    def value(self):
        return self._value

    @value.setter
    def value(self, value):
        if value is None or value == 'None' or value == '':
            self._value = None
        else:
            self._value = float(value)


class IntParameter(Parameter):
    @property
    def value(self):
        return self._value

    @value.setter
    def value(self, value):
        if value is None or value == 'None' or value == '':
            self._value = None
        else:
            self._value = int(value)


class Expression:
    def __init__(self):
        pass

    def __call__(self, input_dict):
        raise NotImplementedError

    class Grammar:
        import pyparsing as pp

        opener = pp.Literal("(").suppress()
        closer = pp.Literal(")").suppress()
        delimiter = pp.Literal(";").suppress()
        functor = pp.common.identifier.set_results_name("functor")
        terminal = (pp.common.identifier ^ pp.common.number).set_results_name(
            "terminal"
        )
        parameter = pp.Word(pp.alphanums + '_') ^ pp.common.number ^ pp.Literal('-inf') ^ pp.Empty()
        expression = pp.Forward().set_results_name("expression")
        arguments = pp.Group(
            pp.delimited_list(pp.Group(expression ^ terminal))
        ).set_results_name("arguments")
        parameters = pp.Group(pp.delimited_list(parameter, combine = True)).set_results_name(
            "parameters"
        )
        expression <<= (
            functor + opener + arguments + pp.Opt(delimiter + parameters) + closer
        )
        expression = expression ^ terminal

        def parse_string(str):
            return Expression.Grammar.expression.parse_string(str, parse_all = True)

    def named_arguments(self):
        for name, value in self.__dict__.items():
            if isinstance(value, Expression):
                yield(name, value)

    named_args = named_arguments
    
    def arguments(self):
        for name, argument in self.named_arguments():
            yield argument

    args = arguments

    def named_subarguments(self):
        yield("", self)
        for prefix, argument in self.named_arguments():
            for name, subargument in argument.named_subarguments():
                yield(join_if_not_empty(".", [prefix, name]), subargument)

    named_subargs = named_subarguments

    def subargument(self):
        for name, argument in self.named_subarguments():
            yield argument

    subargs = subargument

    def named_parameters(self):
        for name, value in self.__dict__.items():
            if isinstance(value, Parameter):
                yield(name, value)

    named_params = named_parameters

    def parameters(self):
        for name, parameter in self.named_parameters():
            yield parameter

    params = parameters
    
    def named_subparameters(self):
        for prefix, argument in self.named_subarguments():
            for name, subparameter in argument.named_parameters():
                yield(join_if_not_empty(".", [prefix, name]), subparameter)

    named_subparams = named_subparameters

    def subparameters(self):
        for name, parameter in self.named_subparameters():
            yield parameter

    subparams = subparameters

    def str(self):
        func = camel_to_snake(self.__class__.__name__)
        args = ",".join([str(arg) for arg in self.arguments()])
        params = ",".join([str(param) for param in self.parameters()])
        args_and_params = ";".join(filter(None, [args, params]))
        output = f"{func}({args_and_params})"
        return output

    def dict(self):
        return {
            "class": self.__class__.__name__,
            "arguments": [arg.dict() for arg in self.arguments()],
            "parameters": {
                name: param.value for name, param in self.named_parameters()
            },
        }

    def yaml(self):
        return yaml.dump(self.dict())

    def json(self):
        return json.dumps(self.dict())

    def __str__(self):
        return self.str()

    def __repr__(self):
        return self.str()

    def __hash__(self):
        return self.str()

    @classmethod
    def from_str(cls, expression_str):
        result = cls.Grammar.parse_string(expression_str)
        return cls.from_parse_result(result)

    @classmethod
    def from_json(cls, json_str):
        return cls.from_dict(json.loads(json_str))

    @classmethod
    def from_dict(cls, expression_dict):
        expression_class = get_subclass_by_name(cls, expression_dict["class"])
        expression_args = [
            cls.from_dict(arg) for arg in expression_dict.get("arguments", [])
        ]
        expression_params = expression_dict.get("parameters", {})
        return expression_class(*expression_args, **expression_params)

    @classmethod
    def from_parse_result(cls, parse_result):
        if parse_result.getName() == "terminal":
            return get_subclass_by_name(cls, "Terminal")(
                name = parse_result.get("terminal")
            )
        elif parse_result.getName() == "expression":
            expression_name = parse_result.get("functor")
            expression_class = get_subclass_by_name(
                cls, snake_to_camel(expression_name)
            )
            args = parse_result.get("arguments", [])
            args = [cls.from_parse_result(arg) for arg in args]
            expression = expression_class(*args)
            for new_value, param in zip(
                parse_result.get("parameters", [""])[0].split(","), expression.parameters()
            ):
                param.value = new_value
            return expression
        else:
            raise TypeError(f"Unknown type {parse_result.getName()}")

    @classmethod
    def virtual(cls):
        return cls.__call__ is Expression.__call__


class Terminal(Expression):
    def __init__(self, *args, name: str = None):
        super().__init__(*args)
        self.name = StrParameter(name)

    def __call__(self, input_dict):
        return input_dict[self.name.value]

    def str(self):
        return str(self.name)


class UnaryFunctor(Expression):
    def __init__(self, input: Expression):
        self.input = input

    def __call__(self, input_dict):
        return self.compute(self.input(input_dict))

    def compute(self, input: torch.Tensor):
        raise NotImplementedError

    @classmethod
    def virtual(cls):
        return cls.compute is UnaryFunctor.compute


class BinaryFunctor(Expression):
    def __init__(self, input: Expression, other: Expression):
        self.input = input
        self.other = other

    def __call__(self, input_dict):
        input_tensor = self.input(input_dict)
        other_tensor = self.other(input_dict)
        if input_tensor.shape != other_tensor.shape:
            broadcast_idx = input_dict["broadcast_idx"][(input_tensor.shape, other_tensor.shape)]
            other_tensor = other_tensor.flatten()[broadcast_idx].contiguous().reshape(input_tensor.shape)
        return self.compute(input_tensor, other_tensor)

    def compute(self, input: torch.Tensor, other: torch.Tensor):
        raise NotImplementedError

    @classmethod
    def virtual(cls):
        return cls.compute is BinaryFunctor.compute




