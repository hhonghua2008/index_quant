from .base import *
import rama.utils.stats


def nanmax(input, dim = -1):
    # 创建一个掩码，用于标记 NaN
    mask = torch.isnan(input)
    
    # 使用掩码将 NaN 值替换为一个很大的数，确保它不会影响最小值计算
    data = input.clone()  # 复制数据以避免修改原始数据
    data[mask] = float('-inf') 

    # 计算最小值
    max_value, indices = torch.max(data, dim=dim)
    return max_value, indices


def nanmin(input, dim=-1):
    # 创建一个掩码，用于标记 NaN
    mask = torch.isnan(input)
    
    # 使用掩码将 NaN 值替换为一个很大的数，确保它不会影响最小值计算
    data = input.clone()  # 复制数据以避免修改原始数据
    data[mask] = float('inf')  # 将 NaN 替换为正无穷

    # 计算最小值
    min_value, indices = torch.min(data, dim=dim)
    return min_value, indices


class Timestep(IntParameter):

    TYPE_NONE = 0
    TYPE_INT = 1
    TYPE_TENSOR = 2

    @property
    def value(self):
        return self._value

    @value.setter
    def value(self, value):
        if value is None or value == 'None' or value == '':
            self._value = None
            self.type = self.TYPE_NONE
        else:
            try:
                self._value = int(value)
                self.type = self.TYPE_INT
            except ValueError:
                self._value = str(value)
                self.type = self.TYPE_TENSOR


class TsFunctor(Expression):
#    def __init__(self, *args, timestep: int = None, tsgroup: str = None, **kwargs):
    def __init__(self, *args, timestep: int = None, **kwargs):
        super().__init__(*args, **kwargs)
        self.timestep = Timestep(timestep)
#        self.tsgroup = StrParameter(tsgroup)

    def sort_key(self, tsgroup, dim = -1):
        pass


class TsUnaryFunctor(TsFunctor, UnaryFunctor):
    def __call__(self, input_dict):
        input = self.input(input_dict)
        if self.timestep.type == Timestep.TYPE_INT:
#            if self.tsgroup:
#                group_key = self.tsgroup.value + '_key'
#                group_idx = self.tsgroup.value + '_idx'
#                if group_key not in input_dict:
#                    group_key_tensor, group_idx_tensor = self.sort_key(input_dict[self.tsgroup.value], dim = -1)
#                    input_dict[group_key] = group_key_tensor
#                    input_dict[group_idx] = group_idx_tensor
#                return self.compute(input, self.timestep.value, key = input_dict[group_key], idx = input_dict[group_idx])
#            else:
#                return self.compute(input, self.timestep.value)
            return self.compute(input, self.timestep.value)
        elif self.timestep.type == Timestep.TYPE_TENSOR:
            if self.tsgroup:
                raise NotImplementedError
            else:
                return self.compute(input, input_dict[self.timestep.value])
        else:
            return input
            raise ValueError(f"Unkwon timestep value({self.timestep.value})")

#    def compute(self, input: torch.Tensor, timestep, key: torch.Tensor, idx: torch.Tensor):
    def compute(self, input: torch.Tensor, timestep = None):
        raise NotImplementedError


    @classmethod
    def virtual(cls):
        return cls.compute is TsUnaryFunctor.compute


class TsBinaryFunctor(TsFunctor, BinaryFunctor):
    def __call__(self, input_dict):
        input = self.input(input_dict)
        other = self.other(input_dict)
        broadcast_idx = input_dict['broadcast_idx'][(input.shape, other.shape)]
        if self.timestep.type == Timestep.TYPE_INT:
            if self.tsgroup:
                group_key = self.tsgroup.value + '_key'
                group_idx = self.tsgroup.value + '_idx'
                if group_key not in input_dict:
                    group_key_tensor, group_idx_tensor = self.sort_key(input_dict[self.tsgroup.value], dim = -1)
                    input_dict[group_key] = group_key_tensor
                    input_dict[group_idx] = group_idx_tensor
                return self.compute(input, other, self.timestep.value, key = input_dict[group_key], idx = input_dict[group_idx])
            else:
                return self.compute(input, other, self.timestep.value)
        elif self.timestep.type == Timestep.TYPE_TENSOR:
            return self.compute(input, other, input_dict[self.timestep.value])
        else:
            raise ValueError(f"Unkwon timestep value({self.timestep.value})")

    def compute(self, input: torch.Tensor, other: torch.Tensor, timestep, key: torch.Tensor, idx: torch.Tensor):
        raise NotImplementedError

    @classmethod
    def virtual(cls):
        return cls.compute is TsBinaryFunctor.compute


class TsShiftFunctor(Expression):
    pass


class TsSlowFunctor(Expression):
    pass


class TsDelay(TsUnaryFunctor, TsShiftFunctor):
    def compute(self, input: torch.Tensor, timestep): # = None):
        result = rama.utils.stats.shift(input, timestep)
        assert result.shape == input.shape
        return result

class TsDiff(TsUnaryFunctor, TsShiftFunctor):
    def compute(self, input: torch.Tensor, timestep):
        delay_result = rama.utils.stats.shift(input, timestep)
        result = delay_result - input
        assert result.shape == input.shape
        return result

class TsCmp(TsUnaryFunctor, TsShiftFunctor):
    def compute(self, input: torch.Tensor, timestep):
        delay_result = rama.utils.stats.shift(input, timestep)
        result = (delay_result == input).float()
        assert result.shape == input.shape
        return result

class TsReturn(TsUnaryFunctor, TsShiftFunctor):
    def compute(self, input: torch.Tensor, timestep):
        delay_result = rama.utils.stats.shift(input, timestep)
        result = delay_result / input
        assert result.shape == input.shape
        return result

class TsRdiff(TsUnaryFunctor, TsShiftFunctor):
    def compute(self, input: torch.Tensor, timestep):
        delay_result = rama.utils.stats.shift(input, timestep)
        return (delay_result - input) / (delay_result + input)
        assert result.shape == input.shape
        return result

#class TsProd(TsUnaryFunctor, TsShiftFunctor):
#    def compute(self, input: torch.Tensor, timestep):
#        return result


class TsSum(TsUnaryFunctor):
    def compute(self, input: torch.Tensor, timestep):
        result = torch.full_like(input, float('nan'))
        m, n = input.shape    
        # 使用循环计算滑动窗口内的和，并填充到结果张量中
        for i in range(timestep, n):  # 循环遍历所有时间步
            result[:, i] = input[:, i - timestep:i + 1].sum(dim=1)  # 计算过去timestep和当前的数据

        return result


class TsMean(TsUnaryFunctor):
    def compute(self, input: torch.Tensor, timestep):
        result = torch.full_like(input, float('nan'))
    
        m, n = input.shape    
        # 使用循环计算滑动窗口内的和，并填充到结果张量中
        for i in range(timestep, n):  # 循环遍历所有时间步
            result[:, i] = input[:, i - timestep:i + 1].nanmean(dim=1)
 
        return result


class TsLwMean(TsUnaryFunctor):
    def compute(self, input: torch.Tensor, timestep):
        # 创建线性权重
        weights = torch.linspace(1, timestep + 1, steps=timestep + 1, dtype=input.dtype, device=input.device)
        result = torch.full_like(input, float('nan'))
        
        m, n = input.shape    
        # 使用循环计算加权滑动窗口内的平均值，并填充到结果张量中
        for i in range(timestep, n):  # 循环遍历所有时间步
            window = input[:, i - timestep:i + 1]
            weighted_sum = (window * weights).sum(dim=1)
            result[:, i] = weighted_sum

        return result


class TsDemean(TsUnaryFunctor):
    def compute(self, input: torch.Tensor, timestep):
        # 初始化结果张量，复制输入张量的数据
        result = torch.full_like(input, float('nan'))
        
        m, n = input.shape    
        # 对于每个滑动窗口，计算均值并从窗口中的每个元素中减去它
        for i in range(timestep, n):  # 循环遍历所有时间步
            # 提取当前滑动窗口的数据
            window = input[:, i - timestep:i + 1]
            # 计算滑动窗口内的均值
            window_mean = window.nanmean(dim=1, keepdim=False)
            # 从滑动窗口内的每个数据点中减去均值（利用广播机制）
            result[:, i] -= window_mean
            
        return result


class TsStd(TsUnaryFunctor):
    def compute(self, input: torch.Tensor, timestep):
        if timestep <= 1:
            return input
        result = torch.full_like(input, float('nan'))
    
        m, n = input.shape    
        # 使用循环计算滑动窗口内的和，并填充到结果张量中
        for i in range(timestep, n):  # 循环遍历所有时间步
            result[:, i], _ = rama.utils.stats.nanstdmean(input[:, i - timestep:i + 1], dim=1)
 
        return result


class TsZscore(TsUnaryFunctor):
    def compute(self, input: torch.Tensor, timestep):
        if timestep <= 1:
            return input

        mean = torch.full_like(input, float('nan'))
        std = torch.full_like(input, float('nan'))
    
        m, n = input.shape    
        # 使用循环计算滑动窗口内的和，并填充到结果张量中
        for i in range(timestep, n):  # 循环遍历所有时间步
            std_val, mean_val = rama.utils.stats.nanstdmean(input[:, i - timestep:i + 1], dim=1)
            std[:, i] = std_val
            mean[:, i] = mean_val.squeeze(-1)

        # 计算Z分数
        epsilon=1e-8
        z_score = (input - mean) / (std + epsilon)
        return z_score


class TsRank(TsUnaryFunctor):
    def compute(self, input: torch.Tensor, timestep):
        # 初始化结果张量
        result = torch.full_like(input, float('nan'))
        
        m, n = input.shape    
        # 对于每个滑动窗口的位置，计算排名
        for i in range(timestep, n):  # 循环遍历所有时间步
            # 提取当前滑动窗口的数据，形状为 (m, timestep)
            window = input[:, i - timestep:i + 1]
            
            # 对窗口内的数据进行排序，并获取排序后的索引，形状为 (m, timestep)
            sorted_indices = torch.argsort(window, dim=1)
            # 生成排名（从1开始），形状为 (1, timestep)
#            ranks = torch.arange(1, timestep + 1, device=input.device).float()
            ranks = torch.arange(1, timestep + 2, device=input.device).float().unsqueeze(0)  # 形状为 (1, timestep)
            # 利用广播机制将排名扩展到与 window 相同的形状 (m, timestep)
            ranks_expanded = ranks.expand(m, timestep + 1)
            # 使用高级索引将排名结果填充回结果张量的对应位置
            current_value_index = sorted_indices[:, -1].unsqueeze(1)  # 获取当前值的索引
            result[:, i] = ranks_expanded.gather(1, current_value_index).squeeze(1)

        return result



#class TsRankMean(TsUnaryFunctor):
#    pass
#

class TsMin(TsUnaryFunctor):
    def compute(self, input: torch.Tensor, timestep):
        # 初始化结果张量
        result = torch.full_like(input, float('nan'))
        
        m, n = input.shape    
        # 对于每个滑动窗口的结束位置
        for i in range(timestep, n):  # 循环遍历所有时间步
            # 使用切片提取当前滑动窗口的数据，并计算最小值
            window_min, _ = nanmin(input[:, i - timestep:i + 1], dim=1)
            # 将最小值填充回结果张量的对应位置（只更新滑动窗口的最后一个位置）
            result[:, i] = window_min
        
        return result

 
class TsArgmin(TsUnaryFunctor):
    def compute(self, input: torch.Tensor, timestep):
        # 初始化结果张量
        result = torch.full_like(input, float('nan'))
        
        m, n = input.shape    
        # 对于每个滑动窗口的结束位置
        for i in range(timestep, n):  # 循环遍历所有时间步
            # 使用切片提取当前滑动窗口的数据，并计算最小值的索引
            window_argmin = torch.argmin(input[:, i - timestep:i + 1], dim=1).float()
            # 将最小值的索引填充回结果张量的对应位置（只更新滑动窗口的最后一个位置）
            result[:, i] = window_argmin
    
        return result


class TsMax(TsUnaryFunctor):
    def compute(self, input: torch.Tensor, timestep):
        # 初始化结果张量
        result = torch.full_like(input, float('nan'))
        
        m, n = input.shape    
        # 对于每个滑动窗口的结束位置
        for i in range(timestep, n):  # 循环遍历所有时间步
            # 使用切片提取当前滑动窗口的数据，并计算最小值
            window_max, _ = nanmax(input[:, i - timestep:i + 1], dim=1)
            # 将最小值填充回结果张量的对应位置（只更新滑动窗口的最后一个位置）
            result[:, i] = window_max
        
        return result


class TsArgmax(TsUnaryFunctor):
    def compute(self, input: torch.Tensor, timestep):
        # 初始化结果张量
        result = torch.full_like(input, float('nan'))
        
        m, n = input.shape    
        # 对于每个滑动窗口的结束位置
        for i in range(timestep, n):  # 循环遍历所有时间步
            # 使用切片提取当前滑动窗口的数据，并计算最小值的索引
            window_argmax = torch.argmax(input[:, i - timestep:i + 1], dim=1).float()
            # 将最小值的索引填充回结果张量的对应位置（只更新滑动窗口的最后一个位置）
            result[:, i] = window_argmax
    
        return result


class TsSpread(TsUnaryFunctor):
    def compute(self, input: torch.Tensor, timestep):
        if timestep <= 1:
            return input

        # 初始化结果张量，使用NaN填充，表示没有足够的元素形成滑动窗口
        result = torch.full_like(input, float('nan'))
        
        m, n = input.shape    
        # 对于每个滑动窗口的结束位置
        for i in range(timestep, n):  # 循环遍历所有时间步
            # 使用切片提取当前滑动窗口的数据
            window = input[:, i - timestep:i + 1]
            # 计算窗口内的最大值和最小值
            window_max, _ = nanmax(window, dim=1)
            window_min, _ = nanmin(window, dim=1)
            # 计算极差并填充回结果张量的对应位置
            result[:, i] = window_max - window_min
        
        return result


class TsStdToSpread(TsUnaryFunctor):
    def compute(self, input: torch.Tensor, timestep):
        if timestep <= 1:
            return input

        # 初始化结果张量，使用NaN填充，表示没有足够的元素形成滑动窗口
        spread = torch.full_like(input, float('nan'))
        std = torch.full_like(input, float('nan'))
        
        m, n = input.shape    
        # 对于每个滑动窗口的结束位置
        for i in range(timestep, n):  # 循环遍历所有时间步
            # 使用切片提取当前滑动窗口的数据
            window = input[:, i - timestep:i + 1]
            # 计算窗口内的最大值和最小值
            window_max, _ = nanmax(window, dim=1)
            window_min, _ = nanmin(window, dim=1)
            # 计算极差并填充回结果张量的对应位置
            spread[:, i] = window_max - window_min
            std[:, i], _ = rama.utils.stats.nanstdmean(input[:, i - timestep:i + 1], dim=1)
 
        epsilon=1e-8
        return std / (spread + epsilon)


class TsMinmaxNorm(TsUnaryFunctor):
    def compute(self, input: torch.Tensor, timestep):
        result = torch.full_like(input, float('nan'))
        # 对于每个滑动窗口的结束位置
        m, n = input.shape    
        epsilon=1e-8
        for i in range(timestep, n):  # 循环遍历所有时间步
            # 使用切片提取当前滑动窗口的数据
            window = input[:, i - timestep:i + 1]
            # 计算窗口内的最小值和最大值
            window_min, _ = nanmin(window, dim=1)
            window_max, _ = nanmax(window, dim=1)
            # 避免除以零的情况
            window_range = window_max - window_min
            window_range[window_range < epsilon] = epsilon
            # 计算归一化后的数据并填充回结果张量的对应位置
            normalized_window = (window - window_min.unsqueeze(1)) / window_range.unsqueeze(1)
            result[:, i] = normalized_window[:, -1]
        
        return result


class TsLrSlop(TsUnaryFunctor):
    def compute(self, input: torch.Tensor, timestep):
        result = torch.full_like(input, float('nan'))
        # 获取序列的数量和时间步的总数
        N, T = input.size()

        # 对时间步进行迭代，计算每个滑动窗口的斜率
        for i in range(timestep, T):
            # 提取当前滑动窗口的数据
            window = input[:, i - timestep:i]

            # 计算窗口内时间步的均值（这里可以简化为直接计算中点，因为时间步是连续的）
#            mean_time = (i / 2 - 0.5).to(input.device)
            mean_time = torch.tensor(i / 2 - 0.5, device=input.device)

            # 计算窗口内输入的均值
            mean_input = window.mean(dim=1)

            # 计算协方差（利用广播机制）
            cov_input_time = torch.mean((window - mean_input.unsqueeze(1)) * (torch.arange(timestep, device=input.device).float() - mean_time), dim=1)

            # 计算时间步的方差（对于等间隔的时间步，这个值是常数）
            var_time = torch.mean((torch.arange(timestep, device=input.device).float() - mean_time) ** 2)

            # 计算斜率并存储到结果张量中
            result[:, i] = cov_input_time / var_time

        return result 


class TsLrBias(TsUnaryFunctor):
    def compute(self, input: torch.Tensor, timestep):
        result = torch.full_like(input, float('nan'))
        # 获取序列的数量和时间步的总数
        N, T = input.size()
        # 对时间步进行迭代，计算每个滑动窗口的截距
        for i in range(timestep, T):
            # 提取当前滑动窗口的数据
            window = input[:, i - timestep:i]
            
            # 计算窗口内时间步的均值（这里可以简化为直接计算中点）
#            mean_time = (i / 2 - 0.5).to(input.device)
            mean_time = torch.tensor(i / 2 - 0.5, device=input.device)
            
            # 计算窗口内输入的均值
            mean_input = window.mean(dim=1)
            
            # 计算斜率（之前已经实现，但为了完整性，这里再次计算）
            cov_input_time = torch.mean((window - mean_input.unsqueeze(1)) * (torch.arange(timestep, device=input.device).float() - mean_time), dim=1)
            var_time = torch.mean((torch.arange(timestep, device=input.device).float() - mean_time) ** 2)
            slope = cov_input_time / var_time
            
            # 计算截距
            bias = mean_input - slope * mean_time
            
            # 存储到结果张量中
            result[:, i] = bias
        
        return result 


class TsLrPred(TsUnaryFunctor):
    def _compute_slope(self, input, timestep):
        result = torch.full_like(input, float('nan'))
        N, T = input.size()
        
        for i in range(timestep, T):
            window = input[:, i - timestep:i]
#            mean_time = (i / 2 - 0.5).to(input.device)
            mean_time = torch.tensor(i / 2 - 0.5, device=input.device)
            mean_input = window.mean(dim=1)
            cov_input_time = torch.mean((window - mean_input.unsqueeze(1)) * (torch.arange(timestep, device=input.device).float() - mean_time), dim=1)
            var_time = torch.mean((torch.arange(timestep, device=input.device).float() - mean_time) ** 2)
            result[:, i] = cov_input_time / var_time
        
        return result 


    def _compute_bias(self, input, timestep, slopes):
        result = torch.full_like(input, float('nan'))
        N, T = input.size()
        
        for i in range(timestep, T):
            window = input[:, i - timestep:i]
#            mean_time = (i / 2 - 0.5).to(input.device)
            mean_time = torch.tensor(i / 2 - 0.5, device=input.device)
            mean_input = window.mean(dim=1)
            bias = mean_input - slopes[:, i] * mean_time
            result[:, i] = bias
        
        return result 
   

    def compute(self, input: torch.Tensor, timestep):
        result = torch.full_like(input, float('nan'))
        # 获取序列的数量和时间步的总数
        N, T = input.size()
        # 对时间步进行迭代，计算每个滑动窗口的截距
        slopes = self._compute_slope(input, timestep)
        biases = self._compute_bias(input, timestep, slopes)
        
        for i in range(timestep, T):
            result[:, i] = slopes[:, i] * (i + 0.5) + biases[:, i]
        
        return result 


class TsLrRes(TsUnaryFunctor):
    def _compute_slope(self, input, timestep):
        result = torch.full_like(input, float('nan'))
        N, T = input.size()
        
        for i in range(timestep, T):
            window = input[:, i - timestep:i]
#            mean_time = (i / 2 - 0.5).to(input.device)
            mean_time = torch.tensor(i / 2 - 0.5, device=input.device)
            mean_input = window.mean(dim=1)
            cov_input_time = torch.mean((window - mean_input.unsqueeze(1)) * (torch.arange(timestep, device=input.device).float() - mean_time), dim=1)
            var_time = torch.mean((torch.arange(timestep, device=input.device).float() - mean_time) ** 2)
            result[:, i] = cov_input_time / var_time
        
        return result 


    def _compute_bias(self, input, timestep, slopes):
        result = torch.full_like(input, float('nan'))
        N, T = input.size()
        
        for i in range(timestep, T):
            window = input[:, i - timestep:i]
#            mean_time = (i / 2 - 0.5).to(input.device)
            mean_time = torch.tensor(i / 2 - 0.5, device=input.device)
            mean_input = window.mean(dim=1)
            bias = mean_input - slopes[:, i] * mean_time
            result[:, i] = bias
        
        return result 


    def compute(self, input: torch.Tensor, timestep):
        result = torch.full_like(input, float('nan'))
        # 获取序列的数量和时间步的总数
        N, T = input.size()
        # 对时间步进行迭代，计算每个滑动窗口的截距
        slopes = self._compute_slope(input, timestep)
        biases = self._compute_bias(input, timestep, slopes)
        
        for i in range(timestep, T):
            result[:, i] = input[:, i] - slopes[:, i] * (i - 0.5) - biases[:, i]
        
        return result 




class TsMeanAbsDiff(TsUnaryFunctor):
    def compute(self, input: torch.Tensor, timestep: int):
        # 初始化结果张量
        result = torch.full_like(input, float('nan'))  # 保持与input相同的shape

        m, n = input.shape  # m是batch_size, n是时间步数

        # 对于每个时间步，从timestep开始，计算滑动窗口内的绝对差异的均值
        for i in range(timestep, n):
            # 提取当前时间步前timestep个时间步的数据
            window = input[:, i - timestep:i + 1]

            # 计算窗口内的绝对差异
            abs_diff = torch.abs(window - window[:, 0].unsqueeze(1))

            # 计算该窗口内绝对差异的均值
            mean_abs_diff = abs_diff.mean(dim=1)

            # 将均值结果填充到结果张量的对应位置
            result[:, i] = mean_abs_diff

        return result


class TsRmsDiff(TsUnaryFunctor):
    def compute(self, input: torch.Tensor, timestep: int):
        # 初始化结果张量，保持与input相同的shape
        result = torch.full_like(input, float('nan'))  # 初始化为 NaN

        m, n = input.shape  # m是batch_size, n是时间步数

        # 从时间步timestep开始，计算每个时间步的均方根差异
        for i in range(timestep, n):
            # 提取当前时间步前timestep个时间步的数据
            window = input[:, i - timestep:i + 1]

            # 计算每个时间步与窗口内其他时间步的平方差
            squared_diff = (window - window[:, 0].unsqueeze(1))**2

            # 计算每个时间步的均方差
            mean_squared_diff = squared_diff.mean(dim=1)

            # 对均方差取平方根得到RMSD
            rmsd = torch.sqrt(mean_squared_diff)

            # 将RMSD结果填充到结果张量的对应位置
            result[:, i] = rmsd

        return result


#class TsSkew(TsUnaryFunctor):
#    def compute(self, input: torch.Tensor, timestep: int):
#        # 初始化结果张量，保持与input相同的shape
#        result = torch.full_like(input, float('nan'))  # 初始化为 NaN
#
#        m, n = input.shape  # m是batch_size, n是时间步数
#
#        # 从时间步timestep开始，计算每个时间步的偏度
#        for i in range(timestep, n):
#            # 提取当前时间步前timestep个时间步的数据
#            window = input[:, i - timestep:i + 1]
#
#            # 计算窗口内的均值和标准差
#            mean = window.mean(dim=1, keepdim=True)
#            std = window.std(dim=1, keepdim=True)
#
#            # 计算每个时间步与均值的偏差的三次方
#            skewness = ((window - mean) ** 3).mean(dim=1) / (std ** 3)
#
#            # 将偏度结果填充到结果张量的对应位置
#            result[:, i] = skewness
#
#        return result


#class TsKurt(TsUnaryFunctor):
#    def compute(self, input: torch.Tensor, timestep: int):
#        # 初始化结果张量，保持与input相同的shape
#        result = torch.full_like(input, float('nan'))  # 初始化为 NaN
#
#        m, n = input.shape  # m是batch_size, n是时间步数
#
#        # 从时间步timestep开始，计算每个时间步的峰度
#        for i in range(timestep, n):
#            # 提取当前时间步前timestep个时间步的数据
#            window = input[:, i - timestep:i + 1]
#
#            # 计算窗口内的均值和标准差
#            mean = window.mean(dim=1, keepdim=True)
#            std = window.std(dim=1, keepdim=True)
#
#            # 计算每个时间步与均值的四次方差
#            fourth_moment = ((window - mean) ** 4).mean(dim=1)
#
#            # 计算峰度：按照公式减去3来进行标准化
#            kurtosis = (fourth_moment / (std ** 4)) - 3
#            kurtosis = kurtosis.squeeze(1)
#
#            # 将峰度结果填充到结果张量的对应位置
#            result[:, i] = kurtosis
#
#        return result


class TsC3(TsUnaryFunctor):
    def compute(self, input: torch.Tensor, timestep: int):
        # 初始化结果张量，保持与input相同的shape
        result = torch.full_like(input, float('nan'))  # 初始化为 NaN

        m, n = input.shape  # m是batch_size, n是时间步数

        # 从时间步timestep开始，计算每个时间步的第三阶中心矩
        for i in range(timestep, n):
            # 提取当前时间步前timestep个时间步的数据
            window = input[:, i - timestep:i + 1]

            # 计算窗口内的均值
            mean = window.mean(dim=1, keepdim=True)

            # 计算每个时间步与均值的三次方差
            third_moment = ((window - mean) ** 3).mean(dim=1)

            # 将第三阶中心矩结果填充到结果张量的对应位置
            result[:, i] = third_moment

        return result


class TsAsymmetry(TsUnaryFunctor):
    def compute(self, input: torch.Tensor, timestep: int):
        # 初始化结果张量，保持与input相同的shape
        result = torch.full_like(input, float('nan'))  # 初始化为 NaN

        m, n = input.shape  # m是batch_size, n是时间步数

        # 从时间步timestep开始，计算每个时间步的偏度
        for i in range(timestep, n):
            # 提取当前时间步前timestep个时间步的数据
            window = input[:, i - timestep:i + 1]

            # 计算窗口内的均值
            mean = window.mean(dim=1, keepdim=True)

            # 计算窗口内的标准差
            std = window.std(dim=1, keepdim=True)

            # 计算第三阶中心矩 (C3)
            third_moment = ((window - mean) ** 3).mean(dim=1)

            # 计算第二阶中心矩 (C2)，即标准差的平方
            second_moment = ((window - mean) ** 2).mean(dim=1)

            # 计算偏度：第三阶中心矩 / 第二阶中心矩的立方根
            skewness = third_moment / (second_moment ** 1.5)

            # 将偏度填充到结果张量的对应位置
            result[:, i] = skewness

        return result


class TsAutocorr(TsUnaryFunctor):
    def compute(self, input: torch.Tensor, timestep: int):
        # 初始化结果张量，保持与input相同的shape
        result = torch.full_like(input, float('nan'))  # 初始化为 NaN

        m, n = input.shape  # m是batch_size, n是时间步数

        # 从时间步timestep开始，计算每个时间步的自相关
        for i in range(timestep, n):
            # 提取当前时间步前timestep个时间步的数据
            window = input[:, i - timestep:i + 1]

            # 计算窗口内的均值
            mean = window.mean(dim=1, keepdim=True)

            # 计算时间序列与均值的差值
            diff = window - mean

            # 计算当前时间步与前timestep个时间步的自相关
            autocorr = torch.sum(diff[:, 1:] * diff[:, :-1], dim=1) / torch.sum(diff ** 2, dim=1)

            # 将自相关填充到结果张量的对应位置
            result[:, i] = autocorr

        return result


#class TsValid(TsUnaryFunctor):
#    pass


class TsL2Norm(TsUnaryFunctor):
    def compute(self, input: torch.Tensor, timestep: int):
        # 初始化结果张量，保持与input相同的shape
        result = torch.full_like(input, float('nan'))  # 初始化为 NaN

        m, n = input.shape  # m是batch_size, n是时间步数

        # 计算L2范数
        for i in range(timestep, n):
            # 提取当前时间步前timestep个时间步的数据，计算L2范数
            window = input[:, i - timestep:i + 1]  # 取出窗口

            # 计算L2范数：对窗口内的每个元素平方求和再开根号
            l2_norm = torch.sqrt(torch.sum(window**2, dim=1))  # 计算L2范数

            # 将L2范数填充到结果张量的对应位置
            result[:, i] = input[:, i] / l2_norm

        return result


class TsVariation(TsUnaryFunctor):
    def compute(self, input: torch.Tensor, timestep: int):
        # 初始化结果张量，保持与input相同的shape
        result = torch.full_like(input, float('nan'))  # 初始化为 NaN

        m, n = input.shape  # m是batch_size, n是时间步数

        # 计算变化量
        for i in range(timestep, n):
            # 提取当前时间步前timestep个时间步的数据
            window = input[:, i - timestep:i + 1]  # 取出窗口

            # 计算当前窗口与前一个窗口的差异
            diff = window[:, 1:] - window[:, :-1]  # 相邻时间步差异

            # 计算变化量：绝对差异
            variation = torch.abs(diff)  # 计算绝对差异

            # 将变化量的均值填充到结果张量的对应位置
            result[:, i] = torch.mean(variation, dim=1)  # 对每个样本求平均

        return result


class TsMaxVariation(TsUnaryFunctor):
    def compute(self, input: torch.Tensor, timestep: int):
        # 初始化结果张量，保持与input相同的shape
        result = torch.full_like(input, float('nan'))  # 初始化为 NaN

        m, n = input.shape  # m是batch_size, n是时间步数

        # 对于每个滑动窗口位置，计算最大变化量
        for i in range(timestep, n):
            # 提取当前时间步前timestep个时间步的数据
            window = input[:, i - timestep:i + 1]  # 取出窗口

            # 计算相邻时间点的差异（绝对值）
            diff = torch.abs(window[:, 1:] - window[:, :-1])  # 相邻时间步差异

            # 对每个样本，找出窗口内的最大差异
            max_variation, _ = nanmax(diff, dim=-1)# 在每个样本上选择最大差异

            # 将最大变化量填充到结果张量的对应位置
            result[:, i] = max_variation  # 每个时间步的最大变化量

        return result


class TsMinVariation(TsUnaryFunctor):
    def compute(self, input: torch.Tensor, timestep: int):
        # 初始化结果张量，保持与input相同的shape
        result = torch.full_like(input, float('nan'))  # 初始化为 NaN

        m, n = input.shape  # m是batch_size, n是时间步数

        # 对于每个滑动窗口位置，计算最小变化量
        for i in range(timestep, n):
            # 提取当前时间步前timestep个时间步的数据
            window = input[:, i - timestep:i + 1]  # 取出窗口

            # 计算相邻时间点的差异（绝对值）
            diff = torch.abs(window[:, 1:] - window[:, :-1])  # 相邻时间步差异

            # 对每个样本，找出窗口内的最小差异
            min_variation, _ = nanmin(diff, dim=1) # 在每个样本上选择最小差异

            # 将最小变化量填充到结果张量的对应位置
            result[:, i] = min_variation  # 每个时间步的最小变化量

        return result


class TsIsMax(TsUnaryFunctor):
    def compute(self, input: torch.Tensor, timestep: int):
        # 初始化结果张量，保持与input相同的shape
        result = torch.zeros_like(input)  # 初始化为0

        m, n = input.shape  # m是batch_size, n是时间步数

        # 对于每个滑动窗口位置，判断是否为最大值
        for i in range(timestep, n):
            # 提取当前时间步前timestep个时间步的数据
            window = input[:, i - timestep:i + 1]  # 取出窗口

            # 找到窗口中的最大值
            max_values, max_indices = nanmax(window, dim=1)  # 找出每个样本的最大值

            # 判断当前时间步是否为窗口中的最大值
            result[:, i] = (input[:, i] == max_values).float()  # 如果当前时间步是最大值则赋值为1

        return result


class TsIsMin(TsUnaryFunctor):
    def compute(self, input: torch.Tensor, timestep: int):
        # 初始化结果张量，保持与input相同的shape
        result = torch.zeros_like(input)  # 初始化为0

        m, n = input.shape  # m是batch_size, n是时间步数

        # 对于每个滑动窗口位置，判断是否为最小值
        for i in range(timestep, n):
            # 提取当前时间步前timestep个时间步的数据
            window = input[:, i - timestep:i + 1]  # 取出窗口

            # 找到窗口中的最小值
            min_values, min_indices = nanmin(window, dim=1)  # 找出每个样本的最小值

            # 判断当前时间步是否为窗口中的最小值
            result[:, i] = (input[:, i] == min_values).float()  # 如果当前时间步是最小值则赋值为1

        return result


class TsAutocosineFunc(TsUnaryFunctor):
    def compute(self, input: torch.Tensor, timestep: int):
        # 初始化结果张量，保持与input相同的shape
        result = torch.zeros_like(input)  # 初始化为0

        m, n = input.shape  # m是batch_size, n是时间步数

        # 对每个滑动窗口位置计算余弦相似度
        for i in range(timestep, n):
            # 提取当前时间步前timestep个时间步的数据
            window = input[:, i - timestep:i + 1]  # 取出当前窗口

            # 将窗口内数据与其滞后数据进行余弦相似度计算
            a = window[:, :-1]  # 当前窗口的前(timestep-1)个值
            b = window[:, 1:]   # 当前窗口的后(timestep-1)个值

            # 计算余弦相似度
            dot_product = torch.sum(a * b, dim=1)  # 点积
            norm_a = torch.norm(a, p=2, dim=1)  # a的L2范数
            norm_b = torch.norm(b, p=2, dim=1)  # b的L2范数

            # 计算余弦相似度
            cosine_similarity = dot_product / (norm_a * norm_b)

            # 将结果存入结果张量
            result[:, i] = cosine_similarity  # 填充结果

        return result


class TsRelativeCount(TsUnaryFunctor):
    def compute(self, input: torch.Tensor, timestep: int):
        # 初始化结果张量，保持与input相同的shape
        result = torch.zeros_like(input)  # 初始化为0

        m, n = input.shape  # m是batch_size, n是时间步数

        # 设定某个条件进行计数，这里假设条件是元素大于0（可以根据需求调整）
        condition = input > 0  # 计算满足条件的元素，这里假设是大于0的元素

        # 对每个滑动窗口位置计算相对计数
        for i in range(timestep, n):
            # 提取当前时间步前timestep个时间步的数据
            window = condition[:, i - timestep:i + 1]  # 取出当前窗口满足条件的元素

            # 计算当前窗口满足条件的元素个数
            count = torch.sum(window, dim=1)  # 对每个样本，计算满足条件的元素个数

            # 计算当前窗口的相对计数（满足条件的个数 / 窗口大小）
            relative_count = count / timestep

            # 将结果存入结果张量
            result[:, i] = relative_count  # 填充结果

        return result


class TsDiffToSpread(TsUnaryFunctor):
    def compute(self, input: torch.Tensor, timestep: int):
        # 初始化结果张量，保持与input相同的shape
        result = torch.zeros_like(input)  # 初始化为0

        m, n = input.shape  # m是batch_size, n是时间步数

        # 对每个滑动窗口位置计算首尾差值
        for i in range(timestep, n):
            # 提取当前时间步前timestep个时间步的数据
            window = input[:, i - timestep:i + 1]  # 取出当前窗口

            # 计算首尾差值：窗口的第一个和最后一个元素的差
            diff_to_spread = window[:, -1] - window[:, 0]

            # 将结果填充到对应位置
            result[:, i] = diff_to_spread  # 填充结果

        return result


class TsDiffToStd(TsUnaryFunctor):
    def compute(self, input: torch.Tensor, timestep: int):
        # 初始化结果张量，保持与input相同的shape
        result = torch.zeros_like(input)  # 初始化为0

        m, n = input.shape  # m是batch_size, n是时间步数

        # 对每个滑动窗口位置计算差值与标准差的比值
        for i in range(timestep, n):
            # 提取当前时间步前timestep个时间步的数据
            window = input[:, i - timestep:i + 1]  # 取出当前窗口

            # 计算首尾差值：窗口的第一个和最后一个元素的差
            diff_to_std = window[:, -1] - window[:, 0]

            # 计算窗口内元素的标准差
            std = window.std(dim=1)

            # 计算差值与标准差的比值，避免除以零
            ratio = diff_to_std / (std + 1e-6)  # 加上一个小的epsilon避免除以零

            # 将结果填充到对应位置
            result[:, i] = ratio  # 填充结果

        return result


class TsAutoLrSlope(TsUnaryFunctor):
    def compute(self, input: torch.Tensor, timestep: int):
        # 初始化结果张量，保持与input相同的shape
        result = torch.zeros_like(input)  # 初始化为0

        m, n = input.shape  # m是batch_size, n是时间步数

        # 对每个滑动窗口位置计算斜率
        for i in range(timestep, n):
            # 提取当前时间步前timestep个时间步的数据
            window = input[:, i - timestep:i]  # 取出当前窗口

            # 在每个窗口上进行线性回归计算斜率
            # 时间步作为x轴，窗口的值作为y轴
            x = torch.arange(timestep, device=input.device).float()  # 时间步 [0, 1, 2, ..., timestep-1]
            y = window  # 输入窗口内的值

            # 计算线性回归的斜率
            # 使用最小二乘法计算斜率：slope = (timestep * sum(x * y) - sum(x) * sum(y)) / (timestep * sum(x^2) - (sum(x))^2)
            x_sum = x.sum()
            y_sum = y.sum(dim=1)
            xy_sum = (x * y).sum(dim=1)
            x2_sum = (x ** 2).sum()

            # 计算斜率
            slope = (timestep * xy_sum - x_sum * y_sum) / (timestep * x2_sum - x_sum ** 2 + 1e-6)  # 加上一个小的epsilon避免除以零

            # 将结果填充到对应位置
            result[:, i] = slope  # 填充结果

        return result


class TsAutoLrPred(TsUnaryFunctor):
    def compute(self, input: torch.Tensor, timestep: int):
        # 初始化结果张量，保持与input相同的shape
        result = torch.zeros_like(input)  # 初始化为0

        m, n = input.shape  # m是batch_size, n是时间步数

        # 对每个滑动窗口位置计算斜率
        for i in range(timestep, n):
            # 提取当前时间步前timestep个时间步的数据
            window = input[:, i - timestep:i]  # 取出当前窗口

            # 在每个窗口上进行线性回归计算斜率
            x = torch.arange(timestep, device=input.device).float()  # 时间步 [0, 1, 2, ..., timestep-1]
            y = window  # 输入窗口内的值

            # 计算线性回归的斜率
            x_sum = x.sum()
            y_sum = y.sum(dim=1)
            xy_sum = (x * y).sum(dim=1)
            x2_sum = (x ** 2).sum()

            # 计算斜率
            slope = (timestep * xy_sum - x_sum * y_sum) / (timestep * x2_sum - x_sum ** 2 + 1e-6)  # 加上一个小的epsilon避免除以零

            # 使用斜率预测下一个时间步的值
            last_value = window[:, -1]  # 当前窗口最后一个值
            prediction = last_value + slope  # 预测下一个时间步的值

            # 将预测值填充到结果张量中
            result[:, i] = prediction  # 填充预测结果

        return result


class TsAutoLrRes(TsUnaryFunctor):
    def compute(self, input: torch.Tensor, timestep: int):
        # 初始化结果张量，保持与input相同的shape
        result = torch.zeros_like(input)  # 初始化为0

        m, n = input.shape  # m是batch_size, n是时间步数

        # 对每个滑动窗口位置计算斜率
        for i in range(timestep, n):
            # 提取当前时间步前timestep个时间步的数据
            window = input[:, i - timestep:i]  # 取出当前窗口

            # 在每个窗口上进行线性回归计算斜率
            x = torch.arange(timestep, device=input.device).float()  # 时间步 [0, 1, 2, ..., timestep-1]
            y = window  # 输入窗口内的值

            # 计算线性回归的斜率
            x_sum = x.sum()
            y_sum = y.sum(dim=1)
            xy_sum = (x * y).sum(dim=1)
            x2_sum = (x ** 2).sum()

            # 计算斜率
            slope = (timestep * xy_sum - x_sum * y_sum) / (timestep * x2_sum - x_sum ** 2 + 1e-6)  # 加上一个小的epsilon避免除以零

            # 使用斜率预测下一个时间步的值
            last_value = window[:, -1]  # 当前窗口最后一个值
            prediction = last_value + slope  # 预测下一个时间步的值

            # 计算残差：预测值与实际值之间的差异
            residual = input[:, i] - prediction  # 实际值与预测值之间的差异

            # 将残差填充到结果张量中
            result[:, i] = residual  # 填充残差

        return result


#class TsAutocoskew(TsUnaryFunctor):
#    def compute(self, input: torch.Tensor, timestep: int):
#        # 初始化结果张量，保持与input相同的shape
#        result = torch.zeros_like(input)  # 初始化为0
#
#        m, n = input.shape  # m是batch_size, n是时间步数
#
#        # 对每个滑动窗口位置计算自相关偏斜度
#        for i in range(timestep, n):
#            # 提取当前时间步前timestep个时间步的数据
#            window = input[:, i - timestep:i + 1]  # 取出当前窗口
#
#            # 计算自相关
#            # 计算窗口内的平均值
#            mean = window.mean(dim=1, keepdim=True)
#            # 中心化数据
#            centered_window = window - mean
#            # 计算自相关
#            autocorr = (centered_window[:, 1:] * centered_window[:, :-1]).sum(dim=1) / (timestep)
#
#            # 计算偏斜度
#            # 计算窗口内的标准差
#            std = centered_window.std(dim=1, keepdim=True)
#            # 偏斜度公式：E[(X - μ)^3] / σ^3
#            skew = ((centered_window ** 3).mean(dim=1) / (std ** 3))
#            
#            autocorr_expanded = autocorr.unsqueeze(1).expand(-1, n)  # 扩展autocorr
#            print(f'autocorr.shape = {autocorr.shape}, skew.shape = {skew.shape}, autocorr_expanded.shape = {autocorr_expanded.shape}')
#            autocorr_skew = autocorr_expanded * skew  # 扩展autocorr并与skew相乘
#            # 自相关偏斜度计算：自相关与偏斜度的乘积
#            result[:, i] = autocorr_skew[:, i]  # 计算自相关偏斜度并填充到结果张量
#
#        return result


class TsRatio(TsUnaryFunctor):
    def compute(self, input: torch.Tensor, timestep: int):
        # 初始化结果张量
        result = torch.zeros_like(input)  # 初始化为0

        m, n = input.shape  # m是batch_size, n是时间步数

        # 对每个滑动窗口位置计算比例
        for i in range(timestep, n):
            # 提取当前时间步前timestep个时间步的数据
            window = input[:, i - timestep:i + 1]  # 取出当前窗口

            # 计算窗口内的最大值和最小值
            max_val = window.max(dim=1, keepdim=True)[0]  # 获取每行的最大值
            min_val = window.min(dim=1, keepdim=True)[0]  # 获取每行的最小值

            # 计算最大值与最小值的比值
            ratio = max_val / (min_val + 1e-6)  # 防止除零错误，添加一个小的常数

            # 将比例结果填充到结果张量的对应位置
            result[:, i] = ratio.squeeze(dim=1)  # 删除多余的维度

        return result


#class TsIncreaseRatio(TsUnaryFunctor):
#    pass
#
#class TsAutocoskew21(TsUnaryFunctor):
#    pass
#
class TsMedian(TsUnaryFunctor):
    def compute(self, input: torch.Tensor, timestep: int):
        # 初始化结果张量，形状与输入相同
        result = torch.zeros_like(input)

        m, n = input.shape  # m是batch_size, n是时间步数

        # 计算滑动窗口内的中位数
        for i in range(timestep, n):  # 从timestep开始，计算窗口内的数据
            # 提取当前窗口的数据，形状为 (m, timestep)
            window = input[:, i - timestep:i + 1]

            # 计算当前窗口数据的中位数，dim=1是按列（时间步）计算中位数
            result[:, i] = torch.median(window, dim=1).values

        return result


class TsMedianSkew(TsUnaryFunctor):
    def compute(self, input: torch.Tensor, timestep: int):
        # 初始化结果张量，形状与输入相同
        result = torch.zeros_like(input)

        m, n = input.shape  # m是batch_size, n是时间步数

        # 计算滑动窗口内的中位数偏度
        for i in range(timestep, n):  # 从timestep开始，计算窗口内的数据
            # 提取当前窗口的数据，形状为 (m, timestep)
            window = input[:, i - timestep:i + 1]

            # 计算当前窗口数据的中位数
            median = torch.median(window, dim=1).values

            # 计算当前窗口数据的均值
            mean = torch.mean(window, dim=1)

            # 计算当前窗口数据的标准差
            std = torch.std(window, dim=1)

            # 计算中位数偏度：Skew = 3 * (Mean - Median) / Std
            skew = 3 * (mean - median) / (std + 1e-6)  # 加上一个小值避免除以零

            # 将偏度填充到结果张量
            result[:, i] = skew

        return result


class TsQuantileSkew(TsUnaryFunctor):
    def compute(self, input: torch.Tensor, timestep: int):
        # 初始化结果张量，形状与输入相同
        result = torch.zeros_like(input)

        m, n = input.shape  # m是batch_size, n是时间步数

        # 计算滑动窗口内的分位数偏度
        for i in range(timestep, n):  # 从timestep开始，计算窗口内的数据
            # 提取当前窗口的数据，形状为 (m, timestep)
            window = input[:, i - timestep:i + 1]

            # 计算当前窗口数据的25%分位数（Q1）
            q1 = torch.quantile(window, 0.25, dim=1)

            # 计算当前窗口数据的50%分位数（Q2），即中位数
            q2 = torch.quantile(window, 0.5, dim=1)

            # 计算当前窗口数据的75%分位数（Q3）
            q3 = torch.quantile(window, 0.75, dim=1)

            # 计算分位数偏度：Skew = (Q3 - Q1) / (Q2 - Q1)
            skew = (q3 - q1) / (q2 - q1 + 1e-6)  # 加上一个小值避免除以零

            # 将分位数偏度填充到结果张量
            result[:, i] = skew

        return result


class TsQuantileSpread(TsUnaryFunctor):
    def compute(self, input: torch.Tensor, timestep: int):
        # 初始化结果张量，形状与输入相同
        result = torch.zeros_like(input)

        m, n = input.shape  # m是batch_size, n是时间步数

        # 计算滑动窗口内的分位数跨度
        for i in range(timestep, n):  # 从timestep开始，计算窗口内的数据
            # 提取当前窗口的数据，形状为 (m, timestep)
            window = input[:, i - timestep:i + 1]

            # 计算当前窗口数据的25%分位数（Q1）
            q1 = torch.quantile(window, 0.25, dim=1)

            # 计算当前窗口数据的75%分位数（Q3）
            q3 = torch.quantile(window, 0.75, dim=1)

            # 计算分位数跨度：Spread = Q3 - Q1
            spread = q3 - q1

            # 将分位数跨度填充到结果张量
            result[:, i] = spread

        return result


#class TsAutocorrTrend(TsUnaryFunctor):
#    def compute(self, input: torch.Tensor, timestep: int):
#        # 初始化结果张量，形状与输入相同
#        result = torch.zeros_like(input)
#
#        m, n = input.shape  # m是batch_size, n是时间步数
#
#        # 计算滑动窗口内的趋势
#        for i in range(timestep, n):  # 从timestep开始，计算窗口内的数据
#            # 提取当前窗口的数据，形状为 (m, timestep)
#            window = input[:, i - timestep:i + 1]
#
#            # 生成时间步序列 (0, 1, 2, ..., timestep-1)
#            time_steps = torch.arange(timestep + 1, device=input.device).float()
#            time_steps = time_steps.unsqueeze(0).expand(m, timestep + 1)  # 扩展为 (m, timestep)
#
#            # 使用最小二乘法拟合线性回归模型
#            # X = time_steps, y = window
#            # 计算斜率a = (X.T * X)^(-1) * X.T * y
#            X = time_steps
#            Y = window
#
#            # 计算X的转置
#            X_t = X.t()
#
#            # 使用最小二乘法计算斜率a
#            a = torch.linalg.inv(X_t @ X) @ (X_t @ Y)  # a的形状为 (m, 1)
#
#            # 将斜率a填充到结果张量
#            result[:, i] = a.squeeze()  # 返回每个时间步的趋势值，形状为 (m,)
#
#        return result


class TsBollingerRelativeCount(TsUnaryFunctor):
    def compute(self, input: torch.Tensor, timestep: int):
        # 初始化结果张量，形状与输入相同
        result = torch.zeros_like(input)

        m, n = input.shape  # m是batch_size, n是时间步数

        # 定义标准差倍数k
        k = 2

        # 计算滑动窗口内的Bollinger Band相对计数
        for i in range(timestep, n):  # 从timestep开始，计算窗口内的数据
            # 提取当前窗口的数据，形状为 (m, timestep)
            window = input[:, i - timestep:i + 1]

            # 计算中轨（移动平均）
            ma = window.mean(dim=1, keepdim=True)

            # 计算标准差
            std = window.std(dim=1, keepdim=True)

            # 计算上轨和下轨
            upper_band = ma + k * std
            lower_band = ma - k * std

            # 判断当前时间步是否超出Bollinger Bands范围
            out_of_upper = input[:, i].unsqueeze(1) > upper_band
            out_of_lower = input[:, i].unsqueeze(1) < lower_band
            
            # 确保 out_of_upper 和 out_of_lower 的形状是 [m, 1]
            out_of_upper = out_of_upper.squeeze(1)  # 确保维度为 [m, 1]
            out_of_lower = out_of_lower.squeeze(1)  # 确保维度为 [m, 1]

            # 计算超出范围的计数
            result[:, i] = (out_of_upper | out_of_lower).float()  # 1为超出，0为未超出

        return result


class TsCorr(TsUnaryFunctor):
    def compute(self, input: torch.Tensor, timestep: int):
        # 初始化结果张量，形状与输入相同
        result = torch.zeros_like(input)

        m, n = input.shape  # m是batch_size, n是时间步数

        # 对每个时间步，计算与未来时间步的相关性
        for i in range(timestep, n):  # 从timestep开始，计算窗口内的数据
            # 提取当前窗口的数据，形状为 (m, timestep)
            window = input[:, i - timestep:i + 1]

            # 提取当前时间步的数据作为目标序列
            target = input[:, i].unsqueeze(1)  # 形状为 (m, 1)

            # 计算窗口数据和目标数据之间的Pearson相关系数
            # 计算均值
            mean_window = window.mean(dim=1, keepdim=True)
            mean_target = target.mean(dim=1, keepdim=True)

            # 计算协方差和标准差
            cov = ((window - mean_window) * (target - mean_target)).sum(dim=1)
            window_std = ((window - mean_window) ** 2).sum(dim=1)
            target_std = ((target - mean_target) ** 2).sum(dim=1)

            # 计算Pearson相关系数
            corr = cov / (window_std.sqrt() * target_std.sqrt())

            # 填充结果张量
            result[:, i] = corr

        return result


class TsWmean(TsUnaryFunctor):
    def compute(self, input: torch.Tensor, timestep: int):
        # 初始化结果张量，形状与输入相同
        result = torch.zeros_like(input)

        m, n = input.shape  # m是batch_size, n是时间步数

        # 定义权重，这里使用线性权重作为示例（从1到timestep）
        weights = torch.arange(1, timestep + 2, dtype=torch.float32, device=input.device)

        # 对每个时间步，计算加权均值
        for i in range(timestep, n):  # 从timestep开始，计算窗口内的数据
            # 提取当前窗口的数据，形状为 (m, timestep)
            window = input[:, i - timestep:i + 1]

            # 计算加权均值
            weighted_sum = (window * weights).sum(dim=1)  # (m,)
            weight_sum = weights.sum()  # 标量，所有权重的总和

            # 计算加权均值
            result[:, i] = weighted_sum / weight_sum

        return result


#class TsArgmaxOf(TsUnaryFunctor):
#    def compute(self, input: torch.Tensor, timestep: int):
#        # 初始化结果张量，形状与输入相同
#        result = torch.zeros_like(input, dtype=torch.long)
#
#        m, n = input.shape  # m是batch_size, n是时间步数
#
#        # 对每个时间步，找到加窗口内最大值的索引
#        for i in range(timestep, n):  # 从timestep开始，计算窗口内的数据
#            # 提取当前窗口的数据，形状为 (m, timestep)
#            window = input[:, i - timestep:i + 1]
#
#            # 计算窗口内最大值的索引
#            _, indices = nanmax(window, dim=1)  # indices是窗口内最大值的索引
#
#            # 将索引赋值到结果张量
#            result[:, i] = indices.float()
#
#        return result
#
#
#class TsArgminOf(TsUnaryFunctor):
#    def compute(self, input: torch.Tensor, timestep: int):
#        # 初始化结果张量，形状与输入相同
#        result = torch.zeros_like(input, dtype=torch.long)
#
#        m, n = input.shape  # m是batch_size, n是时间步数
#
#        # 对每个时间步，找到加窗口内最小值的索引
#        for i in range(timestep, n):  # 从timestep开始，计算窗口内的数据
#            # 提取当前窗口的数据，形状为 (m, timestep)
#            window = input[:, i - timestep:i + 1]
#
#            # 计算窗口内最小值的索引
#            _, indices = nanmin(window, dim=1)  # indices是窗口内最小值的索引
#            
#            # 将索引赋值到结果张量
#            result[:, i] = indices.float()
#
#        return result


#class TsZscoreIn(TsUnaryFunctor):
#    pass
#
#class TsRankIn(TsUnaryFunctor):
#    pass
#
#class TsLrSlopeWith(TsUnaryFunctor):
#    pass
#
#class TsLrBiasWith(TsUnaryFunctor):
#    pass
#
#class TsLrResWith(TsUnaryFunctor):
#    pass
#
class TsCmpAll(TsUnaryFunctor):
    def compute(self, input: torch.Tensor, timestep: int):
        """
        Compare all time sequences for each window across the input tensor.

        Args:
        - input (torch.Tensor): Shape (m, n) where m is the number of samples and n is the number of time steps.
        - timestep (int): The size of the sliding window.

        Returns:
        - torch.Tensor: The result of comparing the sequences (shape: m, n).
        """
        if timestep < 2:
            return input

        # 初始化结果张量，默认为0，表示比较结果
        result = torch.zeros_like(input)

        m, n = input.shape

        # 对于每个滑动窗口位置，执行比较操作
        for i in range(timestep, n):
            # 选择当前窗口
            window = input[:, i - timestep:i + 1]  # 形状为 (m, timestep)

            # 执行比较操作 - 这里假设进行对所有三个序列的比较
            # 可以使用更具体的比较逻辑，如差异、差距大于某个阈值等
            # 例如，如果3个序列的元素差值大于某个阈值则返回True
            comparison = (window[:, -1] > window[:, -2]) & (window[:, -1] > window[:, -3])

            # 赋值到结果张量
            result[:, i] = comparison.float()  # 转换为float类型，返回0或1的比较结果

        return result


#class TsCorrMax(TsUnaryFunctor):
#    pass
#
#class TsCorrMin(TsUnaryFunctor):
#    pass
#
#class TsProjectionPred(TsUnaryFunctor):
#    pass
#
#class TsMaxMinVariation(TsUnaryFunctor):
#    pass
#
#class TsContrast(TsUnaryFunctor):
#    pass
#
#class TsPositionIn(TsUnaryFunctor):
#    pass
#
#class TsDelayRdiff(TsUnaryFunctor):
#    pass
#
#class TsCorssDiff(TsUnaryFunctor):
#    pass
#
#class TsCrossout(TsUnaryFunctor):
#    pass
#
#class TsCozscore(TsUnaryFunctor):
#    pass
#
#class TsRankCorr(TsUnaryFunctor):
#    pass
#
#class TsRankLrResWith(TsUnaryFunctor):
#    pass
#
#class TsCorrTrend(TsUnaryFunctor):
#    pass
#
#class TsRateCorr(TsUnaryFunctor):
#    pass
#
#class TsCounterBalance(TsUnaryFunctor):
#    pass
#
#class TsWeightedStd(TsUnaryFunctor):
#    pass
#
#class TsAutoLrResWith(TsUnaryFunctor):
#    pass
#
#class TsCorrMedian(TsUnaryFunctor):
#    pass
#
#class TsRateCorrTrend(TsUnaryFunctor):
#    pass
#
#class TsDist(TsUnaryFunctor):
#    pass
#
#class TsCovariation(TsUnaryFunctor):
#    pass

    
