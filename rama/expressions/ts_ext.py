from .base import *
from .ts import *
import rama.utils.stats
import torch
import torch.nn.functional as F
import numpy as np

class TsExtFunctor(Expression):
    def __init__(self, input: Expression, ts_key: str = None):
        self.input = input
        self.ts_key = StrParameter(ts_key)


    def __call__(self, input_dict):
        input_tensor = self.input(input_dict)
        if self.ts_key.value is not None:
            key_tensor = input_dict[self.ts_key.value]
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
        return cls.compute is TsExtFunctor.compute


    def Delay(self, input: torch.Tensor, timestamp: torch.Tensor):
        m, n = input.shape
        result = torch.zeros_like(input)

        # For each row
        for i in range(m):
            shifts = timestamp[i, :].long()
            for j in range(n):
                if j >= shifts[j]:
                    result[i, j] = input[i, j - shifts[j]]
     
        return result



class TsExtDelay(TsExtFunctor):
    def compute(self, input: torch.Tensor, timestamp: torch.Tensor):
        return self.Delay(input, timestamp)
#        m, n = input.shape
#        result = torch.zeros_like(input)
#
#        # For each row
#        for i in range(m):
#            shifts = timestamp[i, :].long()
#            for j in range(n):
#                if j >= shifts[j]:
#                    result[i, j] = input[i, j - shifts[j]]
#     
#        return result


class TsExtDiff(TsExtFunctor):
    def compute(self, input: torch.Tensor, timestamp: torch.Tensor):
        """
        Compute the difference between input and its time-shifted version based on timestamps.
        
        Args:
            input (torch.Tensor): Input features tensor of shape {m, n}
            timestamp (torch.Tensor): Timestamps tensor of shape {m, n}
            
        Returns:
            torch.Tensor: Difference tensor of shape {m, n}
        """
        # First get the delayed version using TsExtDelay
        delay_result = self.Delay(input, timestamp)
        
        # Compute the difference
        result = delay_result - input
        assert result.shape == input.shape
        return result

class TsExtCmp(TsExtFunctor):
    def compute(self, input: torch.Tensor, timestamp: torch.Tensor):
        """
        Compare input with its time-shifted version based on timestamps.
        Returns 1.0 where values are equal, 0.0 where they differ.
        
        Args:
            input (torch.Tensor): Input features tensor of shape {m, n}
            timestamp (torch.Tensor): Timestamps tensor of shape {m, n}
            
        Returns:
            torch.Tensor: Comparison tensor of shape {m, n} with float values (1.0 for equal, 0.0 for different)
        """
        # First get the delayed version using TsExtDelay
        delay_result = self.Delay(input, timestamp)
        
        # Compare and convert to float
        result = (delay_result == input).float()
        assert result.shape == input.shape
        return result

class TsExtReturn(TsExtFunctor):
    def compute(self, input: torch.Tensor, timestamp: torch.Tensor):
        """
        Compute the return ratio between time-shifted input and original input based on timestamps.
        
        Args:
            input (torch.Tensor): Input features tensor of shape {m, n}
            timestamp (torch.Tensor): Timestamps tensor of shape {m, n}
            
        Returns:
            torch.Tensor: Return ratio tensor of shape {m, n}
        """
        # First get the delayed version using TsExtDelay
        delay_result = self.Delay(input, timestamp)
        
        # Compute the return ratio
        result = delay_result / input
        assert result.shape == input.shape
        return result


class TsExtRdiff(TsExtFunctor):
    def compute(self, input: torch.Tensor, timestamp: torch.Tensor):
        """
        Compute the relative difference between time-shifted input and original input based on timestamps.
        Formula: (delayed - input) / (delayed + input)
        
        Args:
            input (torch.Tensor): Input features tensor of shape {m, n}
            timestamp (torch.Tensor): Timestamps tensor of shape {m, n}
            
        Returns:
            torch.Tensor: Relative difference tensor of shape {m, n}
        """
        # First get the delayed version using TsExtDelay
        delay_result = self.Delay(input, timestamp)
        
        # Compute the relative difference
        result = (delay_result - input) / (delay_result + input)
        assert result.shape == input.shape
        return result


class TsExtSum(TsExtFunctor):
    def compute(self, input: torch.Tensor, timestamp: torch.Tensor):
        """
        Compute the sum of values within a window defined by timestamps.
        
        Args:
            input (torch.Tensor): Input features tensor of shape {m, n}
            timestamp (torch.Tensor): Timestamps tensor of shape {m, n}
            
        Returns:
            torch.Tensor: Sum tensor of shape {m, n}
        """
        m, n = input.shape
        result = torch.full_like(input, float('nan'))
        
        # For each row
        for i in range(m):
            # For each column
            for j in range(n):
                # Get the shift value for current position
                shift = timestamp[i, j].long().item()
                
                # Only compute sum if we have enough history
                if j >= shift:
                    # Calculate sum of values from (j-shift) to j
                    result[i, j] = input[i, j-shift:j+1].sum()
        
        return result


class TsExtMean(TsExtFunctor):
    def compute(self, input: torch.Tensor, timestamp: torch.Tensor):
        """
        Compute the mean of values within a window defined by timestamps.
        NaN values are ignored in the mean calculation.
        
        Args:
            input (torch.Tensor): Input features tensor of shape {m, n}
            timestamp (torch.Tensor): Timestamps tensor of shape {m, n}
            
        Returns:
            torch.Tensor: Mean tensor of shape {m, n}
        """
        m, n = input.shape
        result = torch.full_like(input, float('nan'))
        
        # For each row
        for i in range(m):
            # For each column
            for j in range(n):
                # Get the shift value for current position
                shift = timestamp[i, j].long().item()
                
                # Only compute mean if we have enough history
                if j >= shift:
                    # Calculate mean of values from (j-shift) to j, ignoring NaN values
                    result[i, j] = input[i, j-shift:j+1].nanmean()
        
        return result


class TsExtDemean(TsExtFunctor):
    def compute(self, input: torch.Tensor, timestamp: torch.Tensor):
        """
        Compute the demeaned values by subtracting the mean within a window defined by timestamps.
        NaN values are ignored in the mean calculation.
        
        Args:
            input (torch.Tensor): Input features tensor of shape {m, n}
            timestamp (torch.Tensor): Timestamps tensor of shape {m, n}
            
        Returns:
            torch.Tensor: Demeaned tensor of shape {m, n}
        """
        m, n = input.shape
        result = torch.full_like(input, float('nan'))
        
        # For each row
        for i in range(m):
            # For each column
            for j in range(n):
                # Get the shift value for current position
                shift = timestamp[i, j].long().item()
                
                # Only compute if we have enough history
                if j >= shift:
                    # Extract current window data
                    window = input[i, j-shift:j+1]
                    # Calculate mean of the window, ignoring NaN values
                    window_mean = window.nanmean()
                    # Subtract mean from the current value
                    result[i, j] = input[i, j] - window_mean
        
        return result


class TsExtStd(TsExtFunctor):
    def compute(self, input: torch.Tensor, timestamp: torch.Tensor):
        """
        Compute the standard deviation within a window defined by timestamps.
        NaN values are ignored in the calculation.
        
        Args:
            input (torch.Tensor): Input features tensor of shape {m, n}
            timestamp (torch.Tensor): Timestamps tensor of shape {m, n}
            
        Returns:
            torch.Tensor: Standard deviation tensor of shape {m, n}
        """
        m, n = input.shape
        result = torch.full_like(input, float('nan'))
        
        # For each row
        for i in range(m):
            # For each column
            for j in range(n):
                # Get the shift value for current position
                shift = timestamp[i, j].long().item()
                
                # Skip if shift is too small (need at least 2 points for std)
                if shift <= 1:
                    result[i, j] = input[i, j]
                    continue
                
                # Only compute if we have enough history
                if j >= shift:
                    # Calculate std of values from (j-shift) to j, ignoring NaN values
                    window = input[i, j-shift:j+1]
                    # Calculate standard deviation using nanstd
                    std, _ = rama.utils.stats.nanstdmean(window)
                    result[i, j] = std
        
        return result


class TsExtZscore(TsExtFunctor):
    def compute(self, input: torch.Tensor, timestamp: torch.Tensor):
        """
        Compute the z-score (standardized score) within a window defined by timestamps.
        NaN values are ignored in the calculation.
        
        Args:
            input (torch.Tensor): Input features tensor of shape {m, n}
            timestamp (torch.Tensor): Timestamps tensor of shape {m, n}
            
        Returns:
            torch.Tensor: Z-score tensor of shape {m, n}
        """
        m, n = input.shape
        mean = torch.full_like(input, float('nan'))
        std = torch.full_like(input, float('nan'))
        
        # For each row
        for i in range(m):
            # For each column
            for j in range(n):
                # Get the shift value for current position
                shift = timestamp[i, j].long().item()
                
                # Skip if shift is too small (need at least 2 points for std)
                if shift <= 1:
                    mean[i, j] = input[i, j]
                    std[i, j] = 0.0
                    continue
                
                # Only compute if we have enough history
                if j >= shift:
                    # Extract window data
                    window = input[i, j-shift:j+1]
                    # Calculate mean and std, ignoring NaN values
                    std[i, j], mean[i, j] = rama.utils.stats.nanstdmean(window)
        
        # Calculate Z-score
        epsilon = 1e-8
        z_score = (input - mean) / (std + epsilon)
        return z_score


class TsExtRank(TsExtFunctor):
    def compute(self, input: torch.Tensor, timestamp: torch.Tensor):
        """
        Compute the rank of current value within a window defined by timestamps.
        The rank is calculated based on the position of the current value in the sorted window.
        
        Args:
            input (torch.Tensor): Input features tensor of shape {m, n}
            timestamp (torch.Tensor): Timestamps tensor of shape {m, n}
            
        Returns:
            torch.Tensor: Rank tensor of shape {m, n}
        """
        m, n = input.shape
        result = torch.full_like(input, float('nan'))
        
        # For each row
        for i in range(m):
            # For each column
            for j in range(n):
                # Get the shift value for current position
                shift = timestamp[i, j].long().item()
                
                # Only compute if we have enough history
                if j >= shift:
                    # Extract window data
                    window = input[i, j-shift:j+1]
                    window_size = len(window)
                    
                    # Sort the window and get indices
                    sorted_indices = torch.argsort(window)
                    
                    # Generate ranks (starting from 1)
                    ranks = torch.arange(1, window_size + 1, device=input.device).float()
                    
                    # Find the rank of the current value (last value in window)
                    current_value_index = sorted_indices[-1]
                    result[i, j] = ranks[current_value_index]
        
        return result


class TsExtMin(TsExtFunctor):
    def compute(self, input: torch.Tensor, timestamp: torch.Tensor):
        """
        Compute the minimum value within a window defined by timestamps.
        NaN values are ignored in the calculation.
        
        Args:
            input (torch.Tensor): Input features tensor of shape {m, n}
            timestamp (torch.Tensor): Timestamps tensor of shape {m, n}
            
        Returns:
            torch.Tensor: Minimum value tensor of shape {m, n}
        """
        m, n = input.shape
        result = torch.full_like(input, float('nan'))
        
        # For each row
        for i in range(m):
            # For each column
            for j in range(n):
                # Get the shift value for current position
                shift = timestamp[i, j].long().item()
                
                # Only compute if we have enough history
                if j >= shift:
                    # Extract window data
                    window = input[i, j-shift:j+1]
                    # Calculate minimum value, ignoring NaN values
                    result[i, j], _ = nanmin(window)
        
        return result


class TsExtArgmin(TsExtFunctor):
    def compute(self, input: torch.Tensor, timestamp: torch.Tensor):
        """
        Compute the index of minimum value within a window defined by timestamps.
        
        Args:
            input (torch.Tensor): Input features tensor of shape {m, n}
            timestamp (torch.Tensor): Timestamps tensor of shape {m, n}
            
        Returns:
            torch.Tensor: Index of minimum value tensor of shape {m, n}
        """
        m, n = input.shape
        result = torch.full_like(input, float('nan'))
        
        # For each row
        for i in range(m):
            # For each column
            for j in range(n):
                # Get the shift value for current position
                shift = timestamp[i, j].long().item()
                
                # Only compute if we have enough history
                if j >= shift:
                    # Extract window data
                    window = input[i, j-shift:j+1]
                    # Calculate index of minimum value
                    result[i, j] = torch.argmin(window).float()
        
        return result


class TsExtMax(TsExtFunctor):
    def compute(self, input: torch.Tensor, timestamp: torch.Tensor):
        """
        Compute the maximum value within a window defined by timestamps.
        NaN values are ignored in the calculation.
        
        Args:
            input (torch.Tensor): Input features tensor of shape {m, n}
            timestamp (torch.Tensor): Timestamps tensor of shape {m, n}
            
        Returns:
            torch.Tensor: Maximum value tensor of shape {m, n}
        """
        m, n = input.shape
        result = torch.full_like(input, float('nan'))
        
        # For each row
        for i in range(m):
            # For each column
            for j in range(n):
                # Get the shift value for current position
                shift = timestamp[i, j].long().item()
                
                # Only compute if we have enough history
                if j >= shift:
                    # Extract window data
                    window = input[i, j-shift:j+1]
                    # Calculate maximum value, ignoring NaN values
                    result[i, j], _ = nanmax(window)
        
        return result


class TsExtArgmax(TsExtFunctor):
    def compute(self, input: torch.Tensor, timestamp: torch.Tensor):
        """
        Compute the index of maximum value within a window defined by timestamps.
        
        Args:
            input (torch.Tensor): Input features tensor of shape {m, n}
            timestamp (torch.Tensor): Timestamps tensor of shape {m, n}
            
        Returns:
            torch.Tensor: Index of maximum value tensor of shape {m, n}
        """
        m, n = input.shape
        result = torch.full_like(input, float('nan'))
        
        # For each row
        for i in range(m):
            # For each column
            for j in range(n):
                # Get the shift value for current position
                shift = timestamp[i, j].long().item()
                
                # Only compute if we have enough history
                if j >= shift:
                    # Extract window data
                    window = input[i, j-shift:j+1]
                    # Calculate index of maximum value
                    result[i, j] = torch.argmax(window).float()
        
        return result


class TsExtSpread(TsExtFunctor):
    def compute(self, input: torch.Tensor, timestamp: torch.Tensor):
        m, n = input.shape
        result = torch.full_like(input, float('nan'))

        # For each row
        for i in range(m):
            # For each column
            for j in range(n):
                # Get the shift value for current position
                shift = timestamp[i, j].long().item()

                # Skip if shift is too small (need at least 2 points for spread)
                if shift <= 1:
                    result[i, j] = input[i, j]
                    continue

                # Only compute if we have enough history
                if j >= shift:
                    # Extract window data
                    window = input[i, j-shift:j+1]
                    # Calculate max and min, ignoring NaN values
                    window_max, _ = nanmax(window)
                    window_min, _ = nanmin(window)
                    # Calculate spread
                    result[i, j] = window_max - window_min

        return result


class TsExtStdToSpread(TsExtFunctor):
    def compute(self, input: torch.Tensor, timestamp: torch.Tensor):
        """
        Compute the ratio of standard deviation to spread (max - min) within a window defined by timestamps.
        NaN values are ignored in the calculation.
        
        Args:
            input (torch.Tensor): Input features tensor of shape {m, n}
            timestamp (torch.Tensor): Timestamps tensor of shape {m, n}
            
        Returns:
            torch.Tensor: Ratio tensor of shape {m, n}
        """
        m, n = input.shape
        spread = torch.full_like(input, float('nan'))
        std = torch.full_like(input, float('nan'))
        
        # For each row
        for i in range(m):
            # For each column
            for j in range(n):
                # Get the shift value for current position
                shift = timestamp[i, j].long().item()
                
                # Skip if shift is too small (need at least 2 points)
                if shift <= 1:
                    spread[i, j] = input[i, j]
                    std[i, j] = 0.0
                    continue
                
                # Only compute if we have enough history
                if j >= shift:
                    # Extract window data
                    window = input[i, j-shift:j+1]
                    # Calculate max and min, ignoring NaN values
                    window_max, _ = nanmax(window)
                    window_min, _ = nanmin(window)
                    # Calculate spread
                    spread[i, j] = window_max - window_min
                    # Calculate standard deviation
                    std[i, j], _ = rama.utils.stats.nanstdmean(window)
        
        # Calculate ratio
        epsilon = 1e-8
        return std / (spread + epsilon)


class TsExtMinmaxNorm(TsExtFunctor):
    def compute(self, input: torch.Tensor, timestamp: torch.Tensor):
        """
        Compute min-max normalization within a window defined by timestamps.
        NaN values are ignored in the calculation.
        
        Args:
            input (torch.Tensor): Input features tensor of shape {m, n}
            timestamp (torch.Tensor): Timestamps tensor of shape {m, n}
            
        Returns:
            torch.Tensor: Normalized tensor of shape {m, n}
        """
        m, n = input.shape
        result = torch.full_like(input, float('nan'))
        epsilon = 1e-8
        
        # For each row
        for i in range(m):
            # For each column
            for j in range(n):
                # Get the shift value for current position
                shift = timestamp[i, j].long().item()
                
                # Only compute if we have enough history
                if j >= shift:
                    # Extract window data
                    window = input[i, j-shift:j+1]
                    # Calculate min and max, ignoring NaN values
                    window_min, _ = nanmin(window)
                    window_max, _ = nanmax(window)
                    # Calculate range and handle zero range
                    window_range = window_max - window_min
                    if window_range < epsilon:
                        window_range = epsilon
                    # Calculate normalized value for current position
                    result[i, j] = (input[i, j] - window_min) / window_range
        
        return result


class TsExtLrSlop(TsExtFunctor):
    def compute(self, input: torch.Tensor, timestamp: torch.Tensor):
        """
        Compute linear regression slope within a window defined by timestamps.
        
        Args:
            input (torch.Tensor): Input features tensor of shape {m, n}
            timestamp (torch.Tensor): Timestamps tensor of shape {m, n}
            
        Returns:
            torch.Tensor: Slope tensor of shape {m, n}
        """
        m, n = input.shape
        result = torch.full_like(input, float('nan'))
        
        # For each row
        for i in range(m):
            # For each column
            for j in range(n):
                # Get the shift value for current position
                shift = timestamp[i, j].long().item()
                
                # Only compute if we have enough history
                if j >= shift:
                    # Extract window data
                    window = input[i, j-shift:j]
                    window_size = len(window)
                    
                    # Calculate mean time (middle point of the window)
                    mean_time = (j - shift/2 - 0.5)
                    
                    # Calculate mean input
                    mean_input = window.mean()
                    
                    # Create time indices for the window
                    time_indices = torch.arange(j-shift, j, device=input.device).float()
                    
                    # Calculate covariance
                    cov_input_time = torch.mean((window - mean_input) * (time_indices - mean_time))
                    
                    # Calculate time variance
                    var_time = torch.mean((time_indices - mean_time) ** 2)
                    
                    # Calculate slope
                    result[i, j] = cov_input_time / var_time
        
        return result


class TsExtLrBias(TsExtFunctor):
    def compute(self, input: torch.Tensor, timestamp: torch.Tensor):
        """
        Compute linear regression bias (intercept) within a window defined by timestamps.

        Args:
            input (torch.Tensor): Input features tensor of shape {m, n}
            timestamp (torch.Tensor): Timestamps tensor of shape {m, n}

        Returns:
            torch.Tensor: Bias tensor of shape {m, n}
        """
        m, n = input.shape
        result = torch.full_like(input, float('nan'))

        # For each row
        for i in range(m):
            # For each column
            for j in range(n):
                # Get the shift value for current position
                shift = timestamp[i, j].long().item()

                # Only compute if we have enough history
                if j >= shift:
                    # Extract window data
                    window = input[i, j-shift:j]
                    window_size = len(window)

                    # Calculate mean time (middle point of the window)
                    mean_time = (j - shift/2 - 0.5)

                    # Calculate mean input
                    mean_input = window.mean()

                    # Create time indices for the window
                    time_indices = torch.arange(j-shift, j, device=input.device).float()

                    # Calculate covariance
                    cov_input_time = torch.mean((window - mean_input) * (time_indices - mean_time))

                    # Calculate time variance
                    var_time = torch.mean((time_indices - mean_time) ** 2)

                    # Calculate slope
                    slope = cov_input_time / var_time

                    # Calculate bias (intercept)
                    bias = mean_input - slope * mean_time

                    # Store result
                    result[i, j] = bias

        return result


class TsExtLrPred(TsExtFunctor):
    def _compute_slope(self, input: torch.Tensor, timestamp: torch.Tensor):
        """
        Compute linear regression slope for each position based on its window.
        """
        m, n = input.shape
        result = torch.full_like(input, float('nan'))

        # For each row
        for i in range(m):
            # For each column
            for j in range(n):
                # Get the shift value for current position
                shift = timestamp[i, j].long().item()

                # Only compute if we have enough history
                if j >= shift:
                    # Extract window data
                    window = input[i, j-shift:j]
                    window_size = len(window)

                    # Calculate mean time (middle point of the window)
                    mean_time = (j - shift/2 - 0.5)

                    # Calculate mean input
                    mean_input = window.mean()

                    # Create time indices for the window
                    time_indices = torch.arange(j-shift, j, device=input.device).float()

                    # Calculate covariance
                    cov_input_time = torch.mean((window - mean_input) * (time_indices - mean_time))

                    # Calculate time variance
                    var_time = torch.mean((time_indices - mean_time) ** 2)

                    # Calculate slope
                    result[i, j] = cov_input_time / var_time

        return result

    def _compute_bias(self, input: torch.Tensor, timestamp: torch.Tensor, slopes: torch.Tensor):
        """
        Compute linear regression bias for each position based on its window and slope.
        """
        m, n = input.shape
        result = torch.full_like(input, float('nan'))

        # For each row
        for i in range(m):
            # For each column
            for j in range(n):
                # Get the shift value for current position
                shift = timestamp[i, j].long().item()

                # Only compute if we have enough history
                if j >= shift:
                    # Extract window data
                    window = input[i, j-shift:j]

                    # Calculate mean time (middle point of the window)
                    mean_time = (j - shift/2 - 0.5)

                    # Calculate mean input
                    mean_input = window.mean()

                    # Calculate bias
                    result[i, j] = mean_input - slopes[i, j] * mean_time

        return result

    def compute(self, input: torch.Tensor, timestamp: torch.Tensor):
        """
        Compute linear regression prediction for each position based on its window.

        Args:
            input (torch.Tensor): Input features tensor of shape {m, n}
            timestamp (torch.Tensor): Timestamps tensor of shape {m, n}

        Returns:
            torch.Tensor: Prediction tensor of shape {m, n}
        """
        m, n = input.shape
        result = torch.full_like(input, float('nan'))

        # Compute slopes and biases
        slopes = self._compute_slope(input, timestamp)
        biases = self._compute_bias(input, timestamp, slopes)

        # For each row
        for i in range(m):
            # For each column
            for j in range(n):
                # Get the shift value for current position
                shift = timestamp[i, j].long().item()

                # Only compute if we have enough history
                if j >= shift:
                    # Calculate prediction
                    result[i, j] = slopes[i, j] * (shift + 0.5) + biases[i, j]

        return result


class TsExtLrRes(TsExtFunctor):
    def _compute_slope(self, input: torch.Tensor, timestamp: torch.Tensor):
        """
        Compute linear regression slope for each position based on its window.
        """
        m, n = input.shape
        result = torch.full_like(input, float('nan'))
        
        # For each row
        for i in range(m):
            # For each column
            for j in range(n):
                # Get the shift value for current position
                shift = timestamp[i, j].long().item()
                
                # Only compute if we have enough history
                if j >= shift:
                    # Extract window data
                    window = input[i, j-shift:j]
                    window_size = len(window)
                    
                    # Calculate mean time (middle point of the window)
                    mean_time = (j - shift/2 - 0.5)
                    
                    # Calculate mean input
                    mean_input = window.mean()
                    
                    # Create time indices for the window
                    time_indices = torch.arange(j-shift, j, device=input.device).float()
                    
                    # Calculate covariance
                    cov_input_time = torch.mean((window - mean_input) * (time_indices - mean_time))
                    
                    # Calculate time variance
                    var_time = torch.mean((time_indices - mean_time) ** 2)
                    
                    # Calculate slope
                    result[i, j] = cov_input_time / var_time
        
        return result

    def _compute_bias(self, input: torch.Tensor, timestamp: torch.Tensor, slopes: torch.Tensor):
        """
        Compute linear regression bias for each position based on its window and slope.
        """
        m, n = input.shape
        result = torch.full_like(input, float('nan'))
        
        # For each row
        for i in range(m):
            # For each column
            for j in range(n):
                # Get the shift value for current position
                shift = timestamp[i, j].long().item()
                
                # Only compute if we have enough history
                if j >= shift:
                    # Extract window data
                    window = input[i, j-shift:j]
                    
                    # Calculate mean time (middle point of the window)
                    mean_time = (j - shift/2 - 0.5)
                    
                    # Calculate mean input
                    mean_input = window.mean()
                    
                    # Calculate bias
                    result[i, j] = mean_input - slopes[i, j] * mean_time
        
        return result

    def compute(self, input: torch.Tensor, timestamp: torch.Tensor):
        """
        Compute linear regression residual for each position based on its window.
        
        Args:
            input (torch.Tensor): Input features tensor of shape {m, n}
            timestamp (torch.Tensor): Timestamps tensor of shape {m, n}
            
        Returns:
            torch.Tensor: Residual tensor of shape {m, n}
        """
        m, n = input.shape
        result = torch.full_like(input, float('nan'))
        
        # Compute slopes and biases
        slopes = self._compute_slope(input, timestamp)
        biases = self._compute_bias(input, timestamp, slopes)
        
        # For each row
        for i in range(m):
            # For each column
            for j in range(n):
                # Get the shift value for current position
                shift = timestamp[i, j].long().item()
                
                # Only compute if we have enough history
                if j >= shift:
                    # Calculate residual
                    result[i, j] = input[i, j] - slopes[i, j] * (shift - 0.5) - biases[i, j]
        
        return result


class TsExtMeanAbsDiff(TsExtFunctor):
    def compute(self, input: torch.Tensor, timestamp: torch.Tensor):
        """
        Compute mean absolute difference within a window defined by timestamps.
        For each position, calculates the mean of absolute differences between
        all values in the window and the first value in the window.
        
        Args:
            input (torch.Tensor): Input features tensor of shape {m, n}
            timestamp (torch.Tensor): Timestamps tensor of shape {m, n}
            
        Returns:
            torch.Tensor: Mean absolute difference tensor of shape {m, n}
        """
        m, n = input.shape
        result = torch.full_like(input, float('nan'))
        
        # For each row
        for i in range(m):
            # For each column
            for j in range(n):
                # Get the shift value for current position
                shift = timestamp[i, j].long().item()
                
                # Only compute if we have enough history
                if j >= shift:
                    # Extract window data
                    window = input[i, j-shift:j+1]
                    
                    # Calculate absolute differences from first value
                    abs_diff = torch.abs(window - window[0])
                    
                    # Calculate mean of absolute differences
                    result[i, j] = abs_diff.mean()
        
        return result


class TsExtRmsDiff(TsExtFunctor):
    def compute(self, input: torch.Tensor, timestamp: torch.Tensor):
        """
        Compute Root Mean Square Difference (RMSD) within a window defined by timestamps.
        For each position, calculates the RMSD between all values in the window and
        the first value in the window.
        
        Args:
            input (torch.Tensor): Input features tensor of shape {m, n}
            timestamp (torch.Tensor): Timestamps tensor of shape {m, n}
            
        Returns:
            torch.Tensor: RMSD tensor of shape {m, n}
        """
        m, n = input.shape
        result = torch.full_like(input, float('nan'))
        
        # For each row
        for i in range(m):
            # For each column
            for j in range(n):
                # Get the shift value for current position
                shift = timestamp[i, j].long().item()
                
                # Only compute if we have enough history
                if j >= shift:
                    # Extract window data
                    window = input[i, j-shift:j+1]
                    
                    # Calculate squared differences from first value
                    squared_diff = (window - window[0])**2
                    
                    # Calculate mean squared difference
                    mean_squared_diff = squared_diff.mean()
                    
                    # Calculate RMSD
                    rmsd = torch.sqrt(mean_squared_diff)
                    
                    # Store result
                    result[i, j] = rmsd
        
        return result


class TsExtAutocorr(TsExtFunctor):
    def compute(self, input: torch.Tensor, timestamp: torch.Tensor):
        """
        Compute autocorrelation within a window defined by timestamps.
        For each position, calculates the autocorrelation between consecutive values
        in the window.
        
        Args:
            input (torch.Tensor): Input features tensor of shape {m, n}
            timestamp (torch.Tensor): Timestamps tensor of shape {m, n}
            
        Returns:
            torch.Tensor: Autocorrelation tensor of shape {m, n}
        """
        m, n = input.shape
        result = torch.full_like(input, float('nan'))
        
        # For each row
        for i in range(m):
            # For each column
            for j in range(n):
                # Get the shift value for current position
                shift = timestamp[i, j].long().item()
                
                # Only compute if we have enough history
                if j >= shift:
                    # Extract window data
                    window = input[i, j-shift:j+1]
                    
                    # Calculate mean of the window
                    mean = window.mean()
                    
                    # Calculate differences from mean
                    diff = window - mean
                    
                    # Calculate autocorrelation
                    # Sum of products of consecutive differences divided by sum of squared differences
                    autocorr = torch.sum(diff[1:] * diff[:-1]) / torch.sum(diff ** 2)
                    
                    # Store result
                    result[i, j] = autocorr
        
        return result


class TsExtL2Norm(TsExtFunctor):
    def compute(self, input: torch.Tensor, timestamp: torch.Tensor):
        """
        Compute L2 norm within a window defined by timestamps.
        For each position, calculates the L2 norm (Euclidean norm) of values
        in the window.
        
        Args:
            input (torch.Tensor): Input features tensor of shape {m, n}
            timestamp (torch.Tensor): Timestamps tensor of shape {m, n}
            
        Returns:
            torch.Tensor: L2 norm tensor of shape {m, n}
        """
        m, n = input.shape
        result = torch.full_like(input, float('nan'))
        
        # For each row
        for i in range(m):
            # For each column
            for j in range(n):
                # Get the shift value for current position
                shift = timestamp[i, j].long().item()
                
                # Only compute if we have enough history
                if j >= shift:
                    # Extract window data
                    window = input[i, j-shift:j+1]
                    
                    # Calculate L2 norm: square root of sum of squares
                    l2_norm = torch.sqrt(torch.sum(window**2))
                    
                    # Store result
                    result[i, j] = input[i, j] / l2_norm
        
        return result


class TsExtVariation(TsExtFunctor):
    def compute(self, input: torch.Tensor, timestamp: torch.Tensor):
        """
        Compute variation (mean absolute difference between consecutive values)
        within a window defined by timestamps.
        
        Args:
            input (torch.Tensor): Input features tensor of shape {m, n}
            timestamp (torch.Tensor): Timestamps tensor of shape {m, n}
            
        Returns:
            torch.Tensor: Variation tensor of shape {m, n}
        """
        m, n = input.shape
        result = torch.full_like(input, float('nan'))
        
        # For each row
        for i in range(m):
            # For each column
            for j in range(n):
                # Get the shift value for current position
                shift = timestamp[i, j].long().item()
                
                # Only compute if we have enough history
                if j >= shift:
                    # Extract window data
                    window = input[i, j-shift:j+1]
                    
                    # Calculate differences between consecutive values
                    diff = window[1:] - window[:-1]
                    
                    # Calculate absolute differences
                    abs_diff = torch.abs(diff)
                    
                    # Calculate mean variation
                    variation = abs_diff.mean()
                    
                    # Store result
                    result[i, j] = variation
        
        return result


class TsExtMaxVariation(TsExtFunctor):
    def compute(self, input: torch.Tensor, timestamp: torch.Tensor):
        """
        Compute maximum variation (maximum absolute difference between consecutive values)
        within a window defined by timestamps.
        
        Args:
            input (torch.Tensor): Input features tensor of shape {m, n}
            timestamp (torch.Tensor): Timestamps tensor of shape {m, n}
            
        Returns:
            torch.Tensor: Maximum variation tensor of shape {m, n}
        """
        m, n = input.shape
        result = torch.full_like(input, float('nan'))
        
        # For each row
        for i in range(m):
            # For each column
            for j in range(n):
                # Get the shift value for current position
                shift = timestamp[i, j].long().item()
                
                # Only compute if we have enough history
                if j >= shift and shift > 0:
                    # Extract window data
                    window = input[i, j-shift:j+1]
                    
                    # Calculate differences between consecutive values
                    diff = window[1:] - window[:-1]
                    
                    # Calculate absolute differences
                    abs_diff = torch.abs(diff)
                    
                    # Calculate maximum variation
                    max_variation, _ = nanmax(abs_diff)
                    
                    # Store result
                    result[i, j] = max_variation
        
        return result


class TsExtMinVariation(TsExtFunctor):
    def compute(self, input: torch.Tensor, timestamp: torch.Tensor):
        """
        Compute minimum variation (minimum absolute difference between consecutive values)
        within a window defined by timestamps.
        
        Args:
            input (torch.Tensor): Input features tensor of shape {m, n}
            timestamp (torch.Tensor): Timestamps tensor of shape {m, n}
            
        Returns:
            torch.Tensor: Minimum variation tensor of shape {m, n}
        """
        m, n = input.shape
        result = torch.full_like(input, float('nan'))
        
        # For each row
        for i in range(m):
            # For each column
            for j in range(n):
                # Get the shift value for current position
                shift = timestamp[i, j].long().item()
                
                # Only compute if we have enough history
                if j >= shift and shift > 0:
                    # Extract window data
                    window = input[i, j-shift:j+1]
                    
                    # Calculate differences between consecutive values
                    diff = window[1:] - window[:-1]
                    
                    # Calculate absolute differences
                    abs_diff = torch.abs(diff)
                    
                    # Calculate minimum variation
                    min_variation, _ = nanmin(abs_diff)
                    
                    # Store result
                    result[i, j] = min_variation
        
        return result


class TsExtIsMax(TsExtFunctor):
    def compute(self, input: torch.Tensor, timestamp: torch.Tensor):
        """
        Check if each value is the maximum within its window defined by timestamps.
        Returns 1 if the value is the maximum in its window, 0 otherwise.
        
        Args:
            input (torch.Tensor): Input features tensor of shape {m, n}
            timestamp (torch.Tensor): Timestamps tensor of shape {m, n}
            
        Returns:
            torch.Tensor: Binary tensor of shape {m, n} indicating if each value is maximum
        """
        m, n = input.shape
        result = torch.zeros_like(input)
        
        # For each row
        for i in range(m):
            # For each column
            for j in range(n):
                # Get the shift value for current position
                shift = timestamp[i, j].long().item()
                
                # Only compute if we have enough history
                if j >= shift:
                    # Extract window data
                    window = input[i, j-shift:j+1]
                    
                    # Find maximum value in window
                    max_value, _ = nanmax(window)
                    
                    # Check if current value is maximum
                    result[i, j] = (input[i, j] == max_value).float()
        
        return result


class TsExtIsMin(TsExtFunctor):
    def compute(self, input: torch.Tensor, timestamp: torch.Tensor):
        """
        Check if each value is the minimum within its window defined by timestamps.
        Returns 1 if the value is the minimum in its window, 0 otherwise.
        
        Args:
            input (torch.Tensor): Input features tensor of shape {m, n}
            timestamp (torch.Tensor): Timestamps tensor of shape {m, n}
            
        Returns:
            torch.Tensor: Binary tensor of shape {m, n} indicating if each value is minimum
        """
        m, n = input.shape
        result = torch.zeros_like(input)
        
        # For each row
        for i in range(m):
            # For each column
            for j in range(n):
                # Get the shift value for current position
                shift = timestamp[i, j].long().item()
                
                # Only compute if we have enough history
                if j >= shift:
                    # Extract window data
                    window = input[i, j-shift:j+1]
                    
                    # Find minimum value in window
                    min_value, _ = nanmin(window)
                    
                    # Check if current value is minimum
                    result[i, j] = (input[i, j] == min_value).float()
        
        return result


class TsExtAutocosineFunc(TsExtFunctor):
    def compute(self, input: torch.Tensor, timestamp: torch.Tensor):
        """
        Compute autocosine similarity within a window defined by timestamps.
        For each position, calculates the cosine similarity between consecutive
        values in the window.
        
        Args:
            input (torch.Tensor): Input features tensor of shape {m, n}
            timestamp (torch.Tensor): Timestamps tensor of shape {m, n}
            
        Returns:
            torch.Tensor: Autocosine similarity tensor of shape {m, n}
        """
        m, n = input.shape
        result = torch.zeros_like(input)
        
        # For each row
        for i in range(m):
            # For each column
            for j in range(n):
                # Get the shift value for current position
                shift = timestamp[i, j].long().item()
                
                # Only compute if we have enough history
                if j >= shift:
                    # Extract window data
                    window = input[i, j-shift:j+1]
                    
                    # Split window into two parts for comparison
                    a = window[:-1]  # First part
                    b = window[1:]   # Second part (shifted by 1)
                    
                    # Calculate cosine similarity
                    dot_product = torch.sum(a * b)
                    norm_a = torch.norm(a, p=2)
                    norm_b = torch.norm(b, p=2)
                    
                    # Avoid division by zero
                    if norm_a > 0 and norm_b > 0:
                        cosine_similarity = dot_product / (norm_a * norm_b)
                    else:
                        cosine_similarity = 0.0
                    
                    # Store result
                    result[i, j] = cosine_similarity
        
        return result


class TsExtRelativeCount(TsExtFunctor):
    def compute(self, input: torch.Tensor, timestamp: torch.Tensor):
        """
        Compute relative count of elements satisfying a condition within a window
        defined by timestamps. The condition is that elements are greater than 0.
        
        Args:
            input (torch.Tensor): Input features tensor of shape {m, n}
            timestamp (torch.Tensor): Timestamps tensor of shape {m, n}
            
        Returns:
            torch.Tensor: Relative count tensor of shape {m, n}
        """
        m, n = input.shape
        result = torch.zeros_like(input)
        
        # Define condition (elements greater than 0)
        condition = input > 0
        
        # For each row
        for i in range(m):
            # For each column
            for j in range(n):
                # Get the shift value for current position
                shift = timestamp[i, j].long().item()
                
                # Only compute if we have enough history
                if j >= shift:
                    # Extract window data
                    window = condition[i, j-shift:j+1]
                    
                    # Count elements satisfying condition
                    count = torch.sum(window)
                    
                    # Calculate relative count
                    relative_count = count / (shift + 1)  # +1 because window includes current position
                    
                    # Store result
                    result[i, j] = relative_count
        
        return result


class TsExtDiffToSpread(TsExtFunctor):
    def compute(self, input: torch.Tensor, timestamp: torch.Tensor):
        """
        Compute the difference between the first and last elements within a window
        defined by timestamps.
        
        Args:
            input (torch.Tensor): Input features tensor of shape {m, n}
            timestamp (torch.Tensor): Timestamps tensor of shape {m, n}
            
        Returns:
            torch.Tensor: Difference tensor of shape {m, n}
        """
        m, n = input.shape
        result = torch.zeros_like(input)
        
        # For each row
        for i in range(m):
            # For each column
            for j in range(n):
                # Get the shift value for current position
                shift = timestamp[i, j].long().item()
                
                # Only compute if we have enough history
                if j >= shift:
                    # Extract window data
                    window = input[i, j-shift:j+1]
                    
                    # Calculate difference between first and last elements
                    diff_to_spread = window[-1] - window[0]
                    
                    # Store result
                    result[i, j] = diff_to_spread
        
        return result


class TsExtDiffToStd(TsExtFunctor):
    def compute(self, input: torch.Tensor, timestamp: torch.Tensor):
        """
        Compute the ratio of the difference between first and last elements to the
        standard deviation within a window defined by timestamps.
        
        Args:
            input (torch.Tensor): Input features tensor of shape {m, n}
            timestamp (torch.Tensor): Timestamps tensor of shape {m, n}
            
        Returns:
            torch.Tensor: Ratio tensor of shape {m, n}
        """
        m, n = input.shape
        result = torch.zeros_like(input)
        
        # For each row
        for i in range(m):
            # For each column
            for j in range(n):
                # Get the shift value for current position
                shift = timestamp[i, j].long().item()
                
                # Only compute if we have enough history
                if j >= shift:
                    # Extract window data
                    window = input[i, j-shift:j+1]
                    
                    # Calculate difference between first and last elements
                    diff_to_std = window[-1] - window[0]
                    
                    # Calculate standard deviation of window
                    std = window.std()
                    
                    # Calculate ratio, avoiding division by zero
                    ratio = diff_to_std / (std + 1e-6)
                    
                    # Store result
                    result[i, j] = ratio
        
        return result


class TsExtAutoLrSlope(TsExtFunctor):
    def compute(self, input: torch.Tensor, timestamp: torch.Tensor):
        """
        Compute linear regression slope within a window defined by timestamps.
        For each position, calculates the slope of linear regression using
        least squares method.
        
        Args:
            input (torch.Tensor): Input features tensor of shape {m, n}
            timestamp (torch.Tensor): Timestamps tensor of shape {m, n}
            
        Returns:
            torch.Tensor: Slope tensor of shape {m, n}
        """
        m, n = input.shape
        result = torch.zeros_like(input)
        
        # For each row
        for i in range(m):
            # For each column
            for j in range(n):
                # Get the shift value for current position
                shift = timestamp[i, j].long().item()
                
                # Only compute if we have enough history
                if j >= shift:
                    # Extract window data
                    window = input[i, j-shift:j]
                    
                    # Create time indices for x-axis
                    x = torch.arange(shift, device=input.device).float()
                    
                    # Calculate sums for least squares method
                    x_sum = x.sum()
                    y_sum = window.sum()
                    xy_sum = (x * window).sum()
                    x2_sum = (x ** 2).sum()
                    
                    # Calculate slope using least squares method
                    # slope = (n * sum(xy) - sum(x) * sum(y)) / (n * sum(x^2) - (sum(x))^2)
                    slope = (shift * xy_sum - x_sum * y_sum) / (shift * x2_sum - x_sum ** 2 + 1e-6)
                    
                    # Store result
                    result[i, j] = slope
        
        return result


class TsExtAutoLrPred(TsExtFunctor):
    def compute(self, input: torch.Tensor, timestamp: torch.Tensor):
        """
        Compute linear regression prediction for the next time step within a window
        defined by timestamps. Uses the slope from linear regression to predict
        the next value.

        Args:
            input (torch.Tensor): Input features tensor of shape {m, n}
            timestamp (torch.Tensor): Timestamps tensor of shape {m, n}

        Returns:
            torch.Tensor: Prediction tensor of shape {m, n}
        """
        m, n = input.shape
        result = torch.zeros_like(input)

        # For each row
        for i in range(m):
            # For each column
            for j in range(n):
                # Get the shift value for current position
                shift = timestamp[i, j].long().item()

                # Only compute if we have enough history
                if j >= shift and shift > 0:
                    # Extract window data
                    window = input[i, j-shift:j]

                    # Create time indices for x-axis
                    x = torch.arange(shift, device=input.device).float()

                    # Calculate sums for least squares method
                    x_sum = x.sum()
                    y_sum = window.sum()
                    xy_sum = (x * window).sum()
                    x2_sum = (x ** 2).sum()

                    # Calculate slope using least squares method
                    slope = (shift * xy_sum - x_sum * y_sum) / (shift * x2_sum - x_sum ** 2 + 1e-6)

                    # Get last value in window
                    last_value = window[-1]

                    # Predict next value using slope
                    prediction = last_value + slope

                    # Store result
                    result[i, j] = prediction

        return result


class TsExtAutoLrRes(TsExtFunctor):
    def compute(self, input: torch.Tensor, timestamp: torch.Tensor):
        """
        Compute linear regression residual (difference between actual and predicted values)
        within a window defined by timestamps.

        Args:
            input (torch.Tensor): Input features tensor of shape {m, n}
            timestamp (torch.Tensor): Timestamps tensor of shape {m, n}

        Returns:
            torch.Tensor: Residual tensor of shape {m, n}
        """
        m, n = input.shape
        result = torch.zeros_like(input)

        # For each row
        for i in range(m):
            # For each column
            for j in range(n):
                # Get the shift value for current position
                shift = timestamp[i, j].long().item()

                # Only compute if we have enough history
                if j >= shift and shift > 0:
                    # Extract window data
                    window = input[i, j-shift:j]

                    # Create time indices for x-axis
                    x = torch.arange(shift, device=input.device).float()

                    # Calculate sums for least squares method
                    x_sum = x.sum()
                    y_sum = window.sum()
                    xy_sum = (x * window).sum()
                    x2_sum = (x ** 2).sum()

                    # Calculate slope using least squares method
                    slope = (shift * xy_sum - x_sum * y_sum) / (shift * x2_sum - x_sum ** 2 + 1e-6)

                    # Get last value in window
                    last_value = window[-1]

                    # Predict next value using slope
                    prediction = last_value + slope

                    # Calculate residual (difference between actual and predicted values)
                    residual = input[i, j] - prediction

                    # Store result
                    result[i, j] = residual

        return result


class TsExtRatio(TsExtFunctor):
    def compute(self, input: torch.Tensor, timestamp: torch.Tensor):
        """
        Compute ratio of maximum to minimum values within a window defined by timestamps.
        
        Args:
            input (torch.Tensor): Input features tensor of shape {m, n}
            timestamp (torch.Tensor): Timestamps tensor of shape {m, n}
            
        Returns:
            torch.Tensor: Ratio tensor of shape {m, n}
        """
        m, n = input.shape
        result = torch.zeros_like(input)
        
        # For each row
        for i in range(m):
            # For each column
            for j in range(n):
                # Get the shift value for current position
                shift = timestamp[i, j].long().item()
                
                # Only compute if we have enough history
                if j >= shift:
                    # Extract window data
                    window = input[i, j-shift:j+1]
                    
                    # Calculate maximum and minimum values
                    max_val = window.max()
                    min_val = window.min()
                    
                    # Calculate ratio, avoiding division by zero
                    ratio = max_val / (min_val + 1e-6)
                    
                    # Store result
                    result[i, j] = ratio
        
        return result


class TsExtMedian(TsExtFunctor):
    def compute(self, input: torch.Tensor, timestamp: torch.Tensor):
        """
        Compute median value within a window defined by timestamps.
        
        Args:
            input (torch.Tensor): Input features tensor of shape {m, n}
            timestamp (torch.Tensor): Timestamps tensor of shape {m, n}
            
        Returns:
            torch.Tensor: Median tensor of shape {m, n}
        """
        m, n = input.shape
        result = torch.zeros_like(input)
        
        # For each row
        for i in range(m):
            # For each column
            for j in range(n):
                # Get the shift value for current position
                shift = timestamp[i, j].long().item()
                
                # Only compute if we have enough history
                if j >= shift:
                    # Extract window data
                    window = input[i, j-shift:j+1]
                    
                    # Calculate median value
                    median_val = torch.median(window)
                    
                    # Store result
                    result[i, j] = median_val
        
        return result


class TsExtMedianSkew(TsExtFunctor):
    def compute(self, input: torch.Tensor, timestamp: torch.Tensor):
        """
        Compute median skewness within a window defined by timestamps.
        Skewness is calculated as: 3 * (Mean - Median) / Std
        
        Args:
            input (torch.Tensor): Input features tensor of shape {m, n}
            timestamp (torch.Tensor): Timestamps tensor of shape {m, n}
            
        Returns:
            torch.Tensor: Skewness tensor of shape {m, n}
        """
        m, n = input.shape
        result = torch.zeros_like(input)
        
        # For each row
        for i in range(m):
            # For each column
            for j in range(n):
                # Get the shift value for current position
                shift = timestamp[i, j].long().item()
                
                # Only compute if we have enough history
                if j >= shift:
                    # Extract window data
                    window = input[i, j-shift:j+1]
                    
                    # Calculate median
                    median = torch.median(window)
                    
                    # Calculate mean
                    mean = window.mean()
                    
                    # Calculate standard deviation
                    std = window.std()
                    
                    # Calculate skewness
                    skew = 3 * (mean - median) / (std + 1e-6)
                    
                    # Store result
                    result[i, j] = skew
        
        return result


class TsExtQuantileSkew(TsExtFunctor):
    def compute(self, input: torch.Tensor, timestamp: torch.Tensor):
        """
        Compute quantile skewness within a window defined by timestamps.
        Skewness is calculated as: (Q3 - Q1) / (Q2 - Q1)
        where Q1, Q2, Q3 are the 25th, 50th, and 75th percentiles respectively.

        Args:
            input (torch.Tensor): Input features tensor of shape {m, n}
            timestamp (torch.Tensor): Timestamps tensor of shape {m, n}

        Returns:
            torch.Tensor: Skewness tensor of shape {m, n}
        """
        m, n = input.shape
        result = torch.zeros_like(input)

        # For each row
        for i in range(m):
            # For each column
            for j in range(n):
                # Get the shift value for current position
                shift = timestamp[i, j].long().item()

                # Only compute if we have enough history
                if j >= shift:
                    # Extract window data
                    window = input[i, j-shift:j+1]

                    # Calculate quartiles
                    q1 = torch.quantile(window, 0.25)  # 25th percentile
                    q2 = torch.quantile(window, 0.5)   # 50th percentile (median)
                    q3 = torch.quantile(window, 0.75)  # 75th percentile

                    # Calculate skewness
                    skew = (q3 - q1) / (q2 - q1 + 1e-6)

                    # Store result
                    result[i, j] = skew

        return result


class TsExtQuantileSpread(TsExtFunctor):
    def compute(self, input: torch.Tensor, timestamp: torch.Tensor):
        """
        Compute quantile spread (interquartile range) within a window defined by timestamps.
        Spread is calculated as: Q3 - Q1, where Q1 and Q3 are the 25th and 75th percentiles.
        
        Args:
            input (torch.Tensor): Input features tensor of shape {m, n}
            timestamp (torch.Tensor): Timestamps tensor of shape {m, n}
            
        Returns:
            torch.Tensor: Spread tensor of shape {m, n}
        """
        m, n = input.shape
        result = torch.zeros_like(input)
        
        # For each row
        for i in range(m):
            # For each column
            for j in range(n):
                # Get the shift value for current position
                shift = timestamp[i, j].long().item()
                
                # Only compute if we have enough history
                if j >= shift:
                    # Extract window data
                    window = input[i, j-shift:j+1]
                    
                    # Calculate quartiles
                    q1 = torch.quantile(window, 0.25)  # 25th percentile
                    q3 = torch.quantile(window, 0.75)  # 75th percentile
                    
                    # Calculate spread (interquartile range)
                    spread = q3 - q1
                    
                    # Store result
                    result[i, j] = spread
        
        return result


class TsExtBollingerRelativeCount(TsExtFunctor):
    def compute(self, input: torch.Tensor, timestamp: torch.Tensor):
        """
        Compute whether values are outside Bollinger Bands within a window defined by timestamps.
        Uses k=2 standard deviations for the bands.

        Args:
            input (torch.Tensor): Input features tensor of shape {m, n}
            timestamp (torch.Tensor): Timestamps tensor of shape {m, n}

        Returns:
            torch.Tensor: Binary tensor of shape {m, n} where 1 indicates value is outside bands
        """
        m, n = input.shape
        result = torch.zeros_like(input)

        # Define standard deviation multiplier k
        k = 2

        # For each row
        for i in range(m):
            # For each column
            for j in range(n):
                # Get the shift value for current position
                shift = timestamp[i, j].long().item()

                # Only compute if we have enough history
                if j >= shift:
                    # Extract window data
                    window = input[i, j-shift:j+1]

                    # Calculate middle band (moving average)
                    ma = window.mean()

                    # Calculate standard deviation
                    std = window.std()

                    # Calculate upper and lower bands
                    upper_band = ma + k * std
                    lower_band = ma - k * std

                    # Check if current value is outside bands
                    current_value = input[i, j]
                    out_of_bands = (current_value > upper_band) or (current_value < lower_band)

                    # Store result (1 if outside bands, 0 if inside)
                    result[i, j] = float(out_of_bands)

        return result


class TsExtCorr(TsExtFunctor):
    def compute(self, input: torch.Tensor, timestamp: torch.Tensor):
        """
        Compute Pearson correlation coefficient between current value and historical window
        defined by timestamps.

        Args:
            input (torch.Tensor): Input features tensor of shape {m, n}
            timestamp (torch.Tensor): Timestamps tensor of shape {m, n}

        Returns:
            torch.Tensor: Correlation coefficients tensor of shape {m, n}
        """
        m, n = input.shape
        result = torch.zeros_like(input)

        # For each row
        for i in range(m):
            # For each column
            for j in range(n):
                # Get the shift value for current position
                shift = timestamp[i, j].long().item()

                # Only compute if we have enough history
                if j >= shift:
                    # Extract window data
                    window = input[i, j-shift:j+1]

                    # Get current value as target
                    target = input[i, j]

                    # Calculate means
                    mean_window = window.mean()
                    mean_target = target

                    # Calculate covariance and standard deviations
                    cov = ((window - mean_window) * (target - mean_target)).sum()
                    window_std = ((window - mean_window) ** 2).sum().sqrt()
                    target_std = ((target - mean_target) ** 2).sum().sqrt()

                    # Calculate Pearson correlation coefficient
                    # Avoid division by zero
                    if window_std > 0 and target_std > 0:
                        corr = cov / (window_std * target_std)
                    else:
                        corr = 0.0

                    # Store result
                    result[i, j] = corr

        return result


class TsExtWmean(TsExtFunctor):
    def compute(self, input: torch.Tensor, timestamp: torch.Tensor):
        """
        Compute weighted mean within a window defined by timestamps.
        Uses linear weights from 1 to window_size.

        Args:
            input (torch.Tensor): Input features tensor of shape {m, n}
            timestamp (torch.Tensor): Timestamps tensor of shape {m, n}

        Returns:
            torch.Tensor: Weighted mean tensor of shape {m, n}
        """
        m, n = input.shape
        result = torch.zeros_like(input)

        # For each row
        for i in range(m):
            # For each column
            for j in range(n):
                # Get the shift value for current position
                shift = timestamp[i, j].long().item()

                # Only compute if we have enough history
                if j >= shift:
                    # Extract window data
                    window = input[i, j-shift:j+1]

                    # Create weights (linear weights from 1 to window_size)
                    weights = torch.arange(1, len(window) + 1, dtype=torch.float32, device=input.device)

                    # Calculate weighted sum
                    weighted_sum = (window * weights).sum()

                    # Calculate sum of weights
                    weight_sum = weights.sum()

                    # Calculate weighted mean
                    result[i, j] = weighted_sum / weight_sum

        return result


class TsExtCmpAll(TsExtFunctor):
    def compute(self, input: torch.Tensor, timestamp: torch.Tensor):
        """
        Compare all time sequences for each window defined by timestamps.
        Compares if the current value is greater than the previous two values.

        Args:
            input (torch.Tensor): Input features tensor of shape {m, n}
            timestamp (torch.Tensor): Timestamps tensor of shape {m, n}

        Returns:
            torch.Tensor: Binary tensor of shape {m, n} where 1 indicates current value is greater
                         than previous two values
        """
        m, n = input.shape
        result = torch.zeros_like(input)

        # For each row
        for i in range(m):
            # For each column
            for j in range(n):
                # Get the shift value for current position
                shift = timestamp[i, j].long().item()

                # Only compute if we have enough history (at least 2 previous values)
                if j >= shift and shift >= 3:
                    # Extract window data
                    window = input[i, j-shift:j+1]

                    # Get current and previous two values
                    current = window[-1]
                    prev1 = window[-2]
                    prev2 = window[-3]

                    # Compare if current value is greater than both previous values
                    comparison = (current > prev1) and (current > prev2)

                    # Store result (1 if comparison is true, 0 otherwise)
                    result[i, j] = float(comparison)

        return result
