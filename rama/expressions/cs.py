from .base import *
import rama.utils.stats
import torch
import torch.nn.functional as F

class CsFunctor(Expression):
    def __init__(self, input: Expression, csgroup: str = None):
        self.input = input
        self.csgroup = StrParameter(csgroup)


    def __call__(self, input_dict):
        input_tensor = self.input(input_dict)
        if self.csgroup.value is not None:
            key_tensor = input_dict[self.csgroup.value]
            if key_tensor.shape != input_tensor.shape:
                broadcast_idx = input_dict['broadcast_idx'][(input_tensor.shape, key_tensor.shape)]
                key_tensor = key_tensor.flatten()[broadcast_idx].contiguous().reshape(input_tensor.shape)
            return self.compute(input_tensor, key_tensor)
        else:
            return input_tensor

    def compute(self, input: torch.Tensor, key: torch.Tensor):
        raise NotImplementedError

    @classmethod
    def virtual(cls):
        return cls.compute is CsFunctor.compute


class CsSum(CsFunctor):
    def compute(self, input: torch.Tensor, key: torch.Tensor):
        unique_keys, inverse_indices = torch.unique(key, return_inverse=True)
        result = torch.full_like(input, float('nan'))  # 初始化为负无穷

        for i in range(unique_keys.size(0)):
            result[inverse_indices == i] = torch.nansum(input[inverse_indices == i], dim=0)

        return result



class CsMean(CsFunctor):
    def compute(self, input, key):
        unique_keys, inverse_indices = torch.unique(key, return_inverse=True)
        result = torch.full_like(input, float('nan'))  # 初始化为负无穷

        for i in range(unique_keys.size(0)):
            result[inverse_indices == i] = torch.nanmean(input[inverse_indices == i], dim=0)

        return result


class CsStd(CsFunctor):
    def compute(self, input, key):
        unique_keys, inverse_indices = torch.unique(key, return_inverse=True)

        result = torch.full_like(input, float('nan'))  # 初始化为负无穷

        for i in range(unique_keys.size(0)):
            result[inverse_indices == i], _ = rama.utils.stats.nanstdmean(input[inverse_indices == i], dim=0)

        return result


class CsMin(CsFunctor):
    def compute(self, input, key):
        unique_keys, inverse_indices = torch.unique(key, return_inverse=True)

        # 创建一个与 input 相同形状的零张量
        result = torch.full_like(input, float('nan'))  # 初始化为负无穷
        
        for i in range(unique_keys.size(0)):
            # 计算每个唯一键对应的最大值
            values = input[inverse_indices == i]
            if values.numel() > 0:  # 确保有值
                # 使用 torch.nanmax（如果可用）
                try:
                    values = torch.nanmin(values)
                except AttributeError:
                    # 如果 torch.nanmax 不可用，则手动计算
                    mask = ~torch.isnan(values)
                    if torch.any(mask):
                        values = torch.min(values[mask])
                    else:
                        values = float('nan')

                result[inverse_indices == i] = values

        return result


class CsMax(CsFunctor):
    def compute(self, input, key):
        unique_keys, inverse_indices = torch.unique(key, return_inverse=True)

        # 创建一个与 input 相同形状的零张量
        result = torch.full_like(input, float('nan'))  # 初始化为负无穷
        
        for i in range(unique_keys.size(0)):
            # 计算每个唯一键对应的最大值
            values = input[inverse_indices == i]
            if values.numel() > 0:  # 确保有值
                # 使用 torch.nanmax（如果可用）
                try:
                    values = torch.nanmax(values)
                except AttributeError:
                    # 如果 torch.nanmax 不可用，则手动计算
                    mask = ~torch.isnan(values)
                    if torch.any(mask):
                        values = torch.max(values[mask])
                    else:
                        values = float('nan')

                result[inverse_indices == i] = values

        return result


class CsZscore(CsFunctor):
    def compute(self, input, key):
        unique_keys, inverse_indices = torch.unique(key, return_inverse=True)

        result = torch.full_like(input, float('nan'))  # 初始化为负无穷
        
        epsilon = 1e-8
        for i in range(unique_keys.size(0)):
            std, mean = rama.utils.stats.nanstdmean(input[inverse_indices == i], dim=0)
            mean = mean.squeeze(-1)
            result[inverse_indices == i] = (input[inverse_indices == i] - mean ) / (std + epsilon)
        
        return result


class CsDemean(CsFunctor):
    def compute(self, input, key):
        unique_keys, inverse_indices = torch.unique(key, return_inverse=True)

        result = torch.full_like(input, float('nan'))  # 初始化为负无穷
        
        epsilon = 1e-8
        for i in range(unique_keys.size(0)):
            result[inverse_indices == i] = input[inverse_indices == i] - torch.nanmean(input[inverse_indices == i], dim=0)
        
        return result


class CsMinmaxNorm(CsFunctor):
    def compute(self, input, key):
        unique_keys, inverse_indices = torch.unique(key, return_inverse=True)

        # 创建一个与 input 相同形状的零张量
        result = torch.full_like(input, float('nan'))  # 初始化为负无穷
        
        for i in range(unique_keys.size(0)):
            # 计算每个唯一键对应的最大值
            values = input[inverse_indices == i]
            if values.numel() > 0:  # 确保有值
                mask = ~torch.isnan(values)
                if torch.any(mask):
                    max_values, _ = torch.max(values[mask], dim = 0)
                    min_values, _ = torch.min(values[mask], dim = 0)
                    result[inverse_indices == i] = (values - min_values) / (max_values - min_values)

        return result


class CsCv(CsFunctor):
    def compute(self, input, key):
        unique_keys, inverse_indices = torch.unique(key, return_inverse=True)

        # 创建一个与 input 相同形状的零张量
        result = torch.full_like(input, float('nan'))  # 初始化为负无穷
        # 遍历每个唯一键
        epsilon = 1e-8
        for i in range(unique_keys.size(0)):
            # 找到当前键对应的所有值
            std, mean = rama.utils.stats.nanstdmean(input[inverse_indices == i], dim=0)
            mean = mean.squeeze(-1)
            cv = std / (mean + epsilon)
            # 将计算出的变异系数填充到结果张量的对应位置
            result[inverse_indices == i] = cv
        
        return result


#class CsRatio(CsFunctor):
#    def compute(self, input, key):
#        pass
#

class CsSoftmax(CsFunctor):
    def compute(self, input, key):
        unique_keys, inverse_indices = torch.unique(key, return_inverse=True)

        # 创建一个与 input 相同形状的零张量
        result = torch.full_like(input, float('nan'))  # 初始化为负无穷
 
        for i in range(unique_keys.size(0)):
            # 找到当前键对应的所有值
            values = input[inverse_indices == i]
            # 在当前分组内应用 softmax
            softmax_values = F.softmax(values, dim=0)
            # 将计算出的 softmax 值填充到结果张量的对应位置
            result[inverse_indices == i] = softmax_values
        
        return result


class CsSoftmin(CsFunctor):
    def compute(self, input, key):
        unique_keys, inverse_indices = torch.unique(key, return_inverse=True)

        # 创建一个与 input 相同形状的零张量
        result = torch.full_like(input, float('nan'))  # 初始化为负无穷
 
        for i in range(unique_keys.size(0)):
            # 找到当前键对应的所有值
            values = input[inverse_indices == i]
            # 在当前分组内应用 softmin
            softmin_values = F.softmin(values, dim=0)
            # 将计算出的 softmin 值填充到结果张量的对应位置
            result[inverse_indices == i] = softmin_values
        
        return result


#class CsLogSoftmax(CsFunctor):
#    def compute(self, input, key):
#        return torch.log()
#        pass
#
#class CsLogSoftmin(CsFunctor):
#    def compute(self, input, key):
#        return torch.log()
#        pass


