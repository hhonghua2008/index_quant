



import torch
from atom.utils.common import ConstTuple


class MetricConst():
    BETA = ConstTuple("beta", 1.0)
    AVERAGE = ConstTuple("average", "macro")
    WEIGHTED = ConstTuple("weighted", False)
    BIASED = ConstTuple("biased", False)
    NUM_CLASSES = ConstTuple("num_classes", 2)
    MAX_FPR = ConstTuple("max_fpr", None)
    THRESHOLD = ConstTuple("threshold", None)
    GPU_MEM_LIMIT = ConstTuple(None, 1e9)
    MIN_PRECISION = ConstTuple(None, 200)
    MAX_PRECISION = ConstTuple(None, 1000000)

    TO_STRING = ConstTuple("to_string", False)
    POS_LABEL = ConstTuple("pos_label", 1)
    LONG_ONLY = ConstTuple("long_only", False)
    SHORT_ONLY = ConstTuple("short_only", False)
    LONGWEIGHT = ConstTuple("long_weight", 1.0)
    RESCALE = ConstTuple("rescale", False)
    TOP_K = ConstTuple("top_k", 0.1)  # top k% (e.g. 0.1 = top 10%), used by TopkICPlus
    AVGLEN = ConstTuple("avg_len", 1)
    ANNUALIZE = ConstTuple("annualize", False)
    TRADING_DAYS = ConstTuple("trading_days", 252)

    SQUARED = ConstTuple("squared", True)
    RAW_DATA = ConstTuple(None, "raw_data")
    UNIFORM_AVERAGE = ConstTuple(None, "uniform_average")
    RAW_VALUES = ConstTuple(None, "raw_values")
    MULTIOUTPUT = ConstTuple("multioutput", UNIFORM_AVERAGE.value)

    NUM_TARGETS = ConstTuple("num_targets", 1)
    OUTPUT_TARGET = ConstTuple("output_target", 0)


class MetricBase:










    def __init__(self, **kwargs):
            self.threshold = kwargs.get(*MetricConst.THRESHOLD)
            self.num_targets = kwargs.get(*MetricConst.NUM_TARGETS)
            if self.num_targets > 1:
                self.output_target = int(kwargs.get(*MetricConst.OUTPUT_TARGET))

    def reset(self, epoch):

        pass

    
    def update(self, data):


        pass

    def check_input(self, *input_tensors):
        output = []
        for i , input_tensor in enumerate(input_tensors):
            input_tensor = input_tensor.squeeze()
            output.append(input_tensor)
            if not isinstance(input_tensor,
                    torch.Tensor) or input_tensor.dim() != 1:
                raise TypeError(
                    "Metric(): argument at position %d must be 1d Tensor not %s" %
                    (i, type(input)))
        return output

    def multi_to_binary(self, input, target):
        if self.threshold is not None:
            input = input >= self.threshold
            target = target != 0
        return input, target

    def result_to_string(self, result, to_string):
        if not to_string:
            return result
        if result.dim() == 0:
            return f"{self.__class__.__name__}:{result:.6f}"
        else:
            return f"{self.__class__.__name__}:{result.tolist()}"

    def calculate(self, pred, target, **kwargs):
        if self.num_targets == 1 or len(target.shape) <= 1:
            return self.__call__(pred, target, **kwargs).tolist()
        if pred.shape[1] != self.num_targets:
            raise AssertionError("%d predictions expected while only %d is provided" % (self.num_targets, pred.shape[1]))



        metric_result = [self.__call__(pred[:, i, :], target[:, i, :], **kwargs).tolist() for i in range(self.num_targets)]
        if self.output_target is not None:
            return metric_result[self.output_target]
        else:
            return metric_result



class PearsonCorrelation(MetricBase):
    class OpConst():
        DIM = ConstTuple("dim", -1)
        KEEPDIM = ConstTuple("keepdim", True)

    _OP_KWARGS = {k.name: k.value for k in [OpConst.DIM, OpConst.KEEPDIM]}

    def __init__(self, **kwargs):
        super(PearsonCorrelation, self).__init__(**kwargs)
        self.long_only = kwargs.get(*MetricConst.LONG_ONLY)
        self.short_only = kwargs.get(*MetricConst.SHORT_ONLY)
        self.weighted = kwargs.get(*MetricConst.WEIGHTED)
        self.biased = kwargs.get(*MetricConst.BIASED)
        self.avg_len = kwargs.get(*MetricConst.AVGLEN)
        if self.long_only and self.short_only:
            raise TypeError("PearsonCorrelation(): cannot have long_only and short_only at the same time")

    def __call__(
        self, input:torch.Tensor, target:torch.Tensor,
        sample_weight = None, to_string = MetricConst.TO_STRING.value):
        device = input.device
        if not isinstance(input, torch.Tensor):
            raise TypeError(
                    "Metric(): argument at posion 0 must be a Tensor, not %s" %
                    type(input))
        if not isinstance(target, torch.Tensor):
            raise TypeError(
                    "Metric(): argument at posion 1 must be a Tensor, not %s" %
                    type(input))
        assert input.shape == target.shape, "input shape ({}) must match " \
                "with target shape ({})".format(input.shape, target.shape)
        if sample_weight is None:
            sample_weight = torch.ones_like(input)
        if len(input.shape) > 1:
            sample_weight = sample_weight.reshape(-1, self.avg_len * sample_weight.shape[-1])
            input = input.reshape(-1, self.avg_len * input.shape[-1])
            target = target.reshape(-1, self.avg_len * target.shape[-1])
        nonzero_mask = (sample_weight != 0.0).float()

        if self.biased:
            zscore_weight = sample_weight.clone()
        else:
            zscore_weight = nonzero_mask.clone()
        zscore_weight_sum = zscore_weight.sum(**self._OP_KWARGS)
        input_mean = (input * zscore_weight).sum(**self._OP_KWARGS) / zscore_weight_sum
        target_mean = (target * zscore_weight).sum(**self._OP_KWARGS) / zscore_weight_sum
        input_std = ((((input - input_mean) ** 2.0) * zscore_weight).sum(**self._OP_KWARGS)
                    / zscore_weight_sum) ** 0.5
        target_std = ((((target - target_mean) ** 2.0) * zscore_weight).sum(**self._OP_KWARGS)
                    / zscore_weight_sum) ** 0.5
        input_zscore = (input - input_mean) / (input_std + 1e-8)
        target_zscore = (target - target_mean) / (target_std + 1e-8)

        if self.weighted:
            corr_weight = sample_weight.clone()
        else:
            corr_weight = nonzero_mask.clone()
        if self.long_only:
            corr_weight[~(input_zscore > 0.)] = 0
        if self.short_only:
            corr_weight[~(input_zscore < 0.)] = 0
        corr_weight_sum = corr_weight.sum(**self._OP_KWARGS)
        if corr_weight_sum.sum() == 0:
            IC = torch.tensor(0.0, device=input.device)
        else:
            IC = (input_zscore * target_zscore * corr_weight).sum(**self._OP_KWARGS) / (corr_weight_sum + 1e-8)
            valid_IC = torch.isfinite(IC)
            if valid_IC.sum() > 0:
                IC = IC[valid_IC].sum() / valid_IC.sum().float()
            else:
                IC = torch.tensor(0.0, device=input.device)
        return self.result_to_string(IC, to_string)


class TopkICPlus(MetricBase):
    """
    Top-k% IC_Plus: Pearson correlation computed only on the top k% of predictions (by value).
    Similar to PearsonCorrelation(long_only=True) but more restrictive - only uses the
    highest k% of predicted stocks instead of all positive predictions.
    """
    class OpConst():
        DIM = ConstTuple("dim", -1)
        KEEPDIM = ConstTuple("keepdim", True)

    _OP_KWARGS = {k.name: k.value for k in [OpConst.DIM, OpConst.KEEPDIM]}

    def __init__(self, **kwargs):
        super(TopkICPlus, self).__init__(**kwargs)
        self.top_k = kwargs.get(*MetricConst.TOP_K)
        self.weighted = kwargs.get(*MetricConst.WEIGHTED)
        self.biased = kwargs.get(*MetricConst.BIASED)
        self.avg_len = kwargs.get(*MetricConst.AVGLEN)
        if not (0 < self.top_k <= 1):
            raise ValueError("TopkICPlus(): top_k must be in (0, 1], e.g. 0.1 for top 10%%")

    def __call__(
        self, input: torch.Tensor, target: torch.Tensor,
        sample_weight=None, to_string=MetricConst.TO_STRING.value):
        if not isinstance(input, torch.Tensor):
            raise TypeError(
                "Metric(): argument at position 0 must be a Tensor, not %s" %
                type(input))
        if not isinstance(target, torch.Tensor):
            raise TypeError(
                "Metric(): argument at position 1 must be a Tensor, not %s" %
                type(target))
        assert input.shape == target.shape, "input shape ({}) must match " \
            "with target shape ({})".format(input.shape, target.shape)
        if sample_weight is None:
            sample_weight = torch.ones_like(input)
        if len(input.shape) > 1:
            sample_weight = sample_weight.reshape(-1, self.avg_len * sample_weight.shape[-1])
            input = input.reshape(-1, self.avg_len * input.shape[-1])
            target = target.reshape(-1, self.avg_len * target.shape[-1])
        nonzero_mask = (sample_weight != 0.0).float()

        if self.biased:
            zscore_weight = sample_weight.clone()
        else:
            zscore_weight = nonzero_mask.clone()
        zscore_weight_sum = zscore_weight.sum(**self._OP_KWARGS)
        input_mean = (input * zscore_weight).sum(**self._OP_KWARGS) / zscore_weight_sum
        target_mean = (target * zscore_weight).sum(**self._OP_KWARGS) / zscore_weight_sum
        input_std = ((((input - input_mean) ** 2.0) * zscore_weight).sum(**self._OP_KWARGS)
                     / zscore_weight_sum) ** 0.5
        target_std = ((((target - target_mean) ** 2.0) * zscore_weight).sum(**self._OP_KWARGS)
                     / zscore_weight_sum) ** 0.5
        input_zscore = (input - input_mean) / (input_std + 1e-8)
        target_zscore = (target - target_mean) / (target_std + 1e-8)

        if self.weighted:
            corr_weight = sample_weight.clone()
        else:
            corr_weight = nonzero_mask.clone()

        # Top k%: keep only samples where input is in the top k% by value (global across valid samples)
        input_flat = input.reshape(-1)
        valid_flat = (nonzero_mask != 0).reshape(-1)
        valid_input = input_flat[valid_flat]
        if valid_input.numel() == 0:
            IC = torch.tensor(0.0, device=input.device)
            return self.result_to_string(IC, to_string)
        quantile_val = 1.0 - self.top_k
        threshold = torch.quantile(valid_input.float(), quantile_val)
        topk_mask = (input >= threshold) & (nonzero_mask != 0)
        corr_weight[~topk_mask] = 0

        corr_weight_sum = corr_weight.sum(**self._OP_KWARGS)
        if corr_weight_sum.sum() == 0:
            IC = torch.tensor(0.0, device=input.device)
        else:
            IC = (input_zscore * target_zscore * corr_weight).sum(**self._OP_KWARGS) / (corr_weight_sum + 1e-8)
            valid_IC = torch.isfinite(IC)
            if valid_IC.sum() > 0:
                IC = IC[valid_IC].sum() / valid_IC.sum().float()
            else:
                IC = torch.tensor(0.0, device=input.device)
        return self.result_to_string(IC, to_string)


class PearsonCorrelationAll(MetricBase):
    class OpConst():
        DIM = ConstTuple("dim", -1)
        KEEPDIM = ConstTuple("keepdim", True)

    _OP_KWARGS = {k.name: k.value for k in [OpConst.DIM, OpConst.KEEPDIM]}

    def __init__(self, **kwargs):
        super(PearsonCorrelationAll, self).__init__(**kwargs)
        self.weighted = kwargs.get(*MetricConst.WEIGHTED)
        self.biased = kwargs.get(*MetricConst.BIASED)
        self.avg_len = kwargs.get(*MetricConst.AVGLEN)

    def __call__(
        self, input:torch.Tensor, target:torch.Tensor,
        sample_weight = None, to_string = MetricConst.TO_STRING.value):
        device = input.device
        if not isinstance(input, torch.Tensor):
            raise TypeError(
                    "Metric(): argument at posion 0 must be a Tensor, not %s" %
                    type(input))
        if not isinstance(target, torch.Tensor):
            raise TypeError(
                    "Metric(): argument at posion 1 must be a Tensor, not %s" %
                    type(input))
        assert input.shape == target.shape, "input shape ({}) must match " \
                "with target shape ({})".format(input.shape, target.shape)
        if sample_weight is None:
            sample_weight = torch.ones_like(input)
        
        if len(input.shape) > 1:
            sample_weight = sample_weight.reshape(-1, self.avg_len * sample_weight.shape[-1])
            input = input.reshape(-1, self.avg_len * input.shape[-1])
            target = target.reshape(-1, self.avg_len * target.shape[-1])
        nonzero_mask = (sample_weight != 0.0).float()

        if self.biased:
            zscore_weight = sample_weight.clone()
        else:
            zscore_weight = nonzero_mask.clone()
        zscore_weight_sum = zscore_weight.sum(**self._OP_KWARGS)
        input_mean = (input * zscore_weight).sum(**self._OP_KWARGS) / zscore_weight_sum
        target_mean = (target * zscore_weight).sum(**self._OP_KWARGS) / zscore_weight_sum
        input_std = ((((input - input_mean) ** 2.0) * zscore_weight).sum(**self._OP_KWARGS)
                    / zscore_weight_sum) ** 0.5
        target_std = ((((target - target_mean) ** 2.0) * zscore_weight).sum(**self._OP_KWARGS)
                    / zscore_weight_sum) ** 0.5
        input_zscore = (input - input_mean) / (input_std + 1e-8)
        target_zscore = (target - target_mean) / (target_std + 1e-8)

        if self.weighted:
            corr_weight = sample_weight.clone()
        else:
            corr_weight = nonzero_mask.clone()
        corr_weight_sum = corr_weight.sum(**self._OP_KWARGS)
        if corr_weight_sum.sum() == 0:
            IC = torch.tensor(0.0, device=input.device)
        else:
            IC = (input_zscore * target_zscore * corr_weight).sum(**self._OP_KWARGS) / (corr_weight_sum + 1e-8)
            valid_IC = torch.isfinite(IC)
            if valid_IC.sum() > 0:
                IC = IC[valid_IC].sum() / valid_IC.sum().float()
            else:
                IC = torch.tensor(0.0, device=input.device)
        return self.result_to_string(IC, to_string)


class LongICPlusIC(MetricBase):
    class OpConst():
        DIM = ConstTuple("dim", -1)
        KEEPDIM = ConstTuple("keepdim", True)

    _OP_KWARGS = {k.name: k.value for k in [OpConst.DIM, OpConst.KEEPDIM]}

    def __init__(self, **kwargs):
        super(LongICPlusIC, self).__init__(**kwargs)
        self.long_weight = kwargs.get(*MetricConst.LONGWEIGHT)
        self.weighted = kwargs.get(*MetricConst.WEIGHTED)
        self.biased = kwargs.get(*MetricConst.BIASED)
        self.avg_len = kwargs.get(*MetricConst.AVGLEN)
        self.rescale = kwargs.get(*MetricConst.RESCALE)

    def __call__(
        self, input:torch.Tensor, target:torch.Tensor,
        sample_weight = None, to_string = MetricConst.TO_STRING.value):
        device = input.device
        if not isinstance(input, torch.Tensor):
            raise TypeError(
                    "Metric(): argument at posion 0 must be a Tensor, not %s" %
                    type(input))
        if not isinstance(target, torch.Tensor):
            raise TypeError(
                    "Metric(): argument at posion 1 must be a Tensor, not %s" %
                    type(input))
        assert input.shape == target.shape, "input shape ({}) must match " \
                "with target shape ({})".format(input.shape, target.shape)
        if sample_weight is None:
            sample_weight = torch.ones_like(input)
        if len(input.shape) > 1:
            sample_weight = sample_weight.reshape(-1, self.avg_len * sample_weight.shape[-1])
            input = input.reshape(-1, self.avg_len * input.shape[-1])
            target = target.reshape(-1, self.avg_len * target.shape[-1])
        nonzero_mask = (sample_weight != 0.0).float()

        if self.biased:
            zscore_weight = sample_weight.clone()
        else:
            zscore_weight = nonzero_mask.clone()
        zscore_weight_sum = zscore_weight.sum(**self._OP_KWARGS)
        input_mean = (input * zscore_weight).sum(**self._OP_KWARGS) / zscore_weight_sum
        target_mean = (target * zscore_weight).sum(**self._OP_KWARGS) / zscore_weight_sum
        input_std = ((((input - input_mean) ** 2.0) * zscore_weight).sum(**self._OP_KWARGS)
                    / zscore_weight_sum) ** 0.5
        target_std = ((((target - target_mean) ** 2.0) * zscore_weight).sum(**self._OP_KWARGS)
                    / zscore_weight_sum) ** 0.5
        input_zscore = (input - input_mean) / (input_std + 1e-8)
        target_zscore = (target - target_mean) / (target_std + 1e-8)

        if self.weighted:
            corr_weight = sample_weight.clone()
        else:
            corr_weight = nonzero_mask.clone()

        corr_weight_sum = corr_weight.sum(**self._OP_KWARGS)
        if corr_weight_sum.sum() == 0:
            IC = torch.tensor(0.0, device=input.device)
        else:
            IC = (input_zscore * target_zscore * corr_weight).sum(**self._OP_KWARGS) / (corr_weight_sum + 1e-8)
            valid_IC = torch.isfinite(IC)
            if valid_IC.sum() > 0:
                IC = IC[valid_IC].sum() / valid_IC.sum().float()
            else:
                IC = torch.tensor(0.0, device=input.device)

        corr_weight[~(input_zscore > 0.)] = 0.
        if not self.rescale:
            corr_weight_sum = corr_weight.sum(**self._OP_KWARGS)
        if corr_weight_sum.sum() == 0:
            LongIC = torch.tensor(0.0, device=input.device)
        else:
            LongIC = (input_zscore * target_zscore * corr_weight).sum(**self._OP_KWARGS) / (corr_weight_sum + 1e-8)
            valid_LongIC = torch.isfinite(LongIC)
            if valid_LongIC.sum() > 0:
                LongIC = LongIC[valid_LongIC].sum() / valid_LongIC.sum().float()
            else:
                LongIC = torch.tensor(0.0, device=input.device)
        totalIC = IC + LongIC * self.long_weight
        return self.result_to_string(totalIC, to_string)


class IR(MetricBase):
    class OpConst():
        DIM = ConstTuple("dim", -1)
        KEEPDIM = ConstTuple("keepdim", True)

    _OP_KWARGS = {k.name: k.value for k in [OpConst.DIM, OpConst.KEEPDIM]}

    def __init__(self, **kwargs):
        super(IR, self).__init__(**kwargs)
        self.avg_len = kwargs.get(*MetricConst.AVGLEN)
        self.annualize = kwargs.get(*MetricConst.ANNUALIZE)
        self.trading_days = kwargs.get(*MetricConst.TRADING_DAYS)

    def __call__(
        self, input:torch.Tensor, target:torch.Tensor,
        sample_weight = None, to_string = MetricConst.TO_STRING.value):
        device = input.device
        if not isinstance(input, torch.Tensor):
            raise TypeError(
                    "Metric(): argument at posion 0 must be a Tensor, not %s" %
                    type(input))
        if not isinstance(target, torch.Tensor):
            raise TypeError(
                    "Metric(): argument at posion 1 must be a Tensor, not %s" %
                    type(input))
        assert input.shape == target.shape, "input shape ({}) must match " \
                "with target shape ({})".format(input.shape, target.shape)
        if sample_weight is not None:
            y_mask = sample_weight
        else:
            y_mask = torch.ones_like(input)
        
        # Store original shape for debugging
        original_shape = input.shape
        
        # Handle 1D input: data has been flattened in tracer before reaching IR
        # For IR calculation, we need 2D input [Days, Stocks] to compute daily returns
        # If input is 1D [Total_Samples], we need to reshape it appropriately
        # The challenge: we don't know the original Days and Stocks structure
        if len(input.shape) == 1:
            # Input is 1D: [Total_Samples] where Total_Samples = Days * Stocks
            # We need to infer Days and Stocks from the data
            # Strategy: Try to use avg_len as stocks_per_day, then calculate days
            total_samples = input.shape[0]
            
            # If avg_len is set and divides evenly, use it as stocks_per_day
            if self.avg_len > 1 and total_samples % self.avg_len == 0:
                stocks_per_day = self.avg_len
                days = total_samples // stocks_per_day
                if days > 1:  # Need at least 2 days for IR calculation
                    input = input.reshape(days, stocks_per_day)
                    target = target.reshape(days, stocks_per_day)
                    y_mask = y_mask.reshape(days, stocks_per_day)
                    # print(f"IR: Reshaped 1D input {total_samples} -> [{days}, {stocks_per_day}] using avg_len={self.avg_len}")
                else:
                    # Can't reshape meaningfully (only 1 day), IR cannot be calculated
                    return self.result_to_string(torch.tensor(0.0, device=input.device), to_string)
            elif self.avg_len == 1:
                # avg_len=1 (default) doesn't help us infer structure
                # We need to know stocks_per_day to reshape properly
                # For now, return 0 and suggest setting avg_len to stocks_per_day
                # print(f"IR warning: 1D input with avg_len=1. Cannot infer structure. Set avg_len to stocks_per_day in config.")
                return self.result_to_string(torch.tensor(0.0, device=input.device), to_string)
            else:
                # avg_len doesn't divide evenly, cannot reshape
                # print(f"IR warning: 1D input {total_samples} cannot be divided by avg_len={self.avg_len}")
                return self.result_to_string(torch.tensor(0.0, device=input.device), to_string)
        
        # Handle multi-dimensional input for IR calculation
        # CRITICAL: For IR, we need to preserve the time dimension (first dimension)
        # If input is [Days, Stocks], we should NOT reshape to [1, Days*Stocks]
        # Instead, we should keep it as [Days, Stocks] so sum(dim=-1) gives [Days] daily returns
        if len(input.shape) > 1:
            # For IR calculation, we want to preserve the first dimension as time dimension
            # Only reshape if we have 3+ dimensions or if avg_len > 1 and it makes sense
            if len(input.shape) == 2:
                # Input is [Days, Stocks] or [Batch, Features]
                # For IR, we assume first dim is time/batch, second dim is stocks/features
                # Don't reshape aggressively - keep the time dimension intact
                if self.avg_len > 1 and input.shape[-1] % self.avg_len == 0:
                    # Only reshape if avg_len divides evenly and we have multiple days
                    if input.shape[0] > 1:  # Multiple days/batches
                        # Reshape: [Days, Stocks] -> [Days, avg_len, Stocks//avg_len]
                        # But this changes structure, so let's be conservative
                        # Actually, for IR we want daily returns, so let's keep days separate
                        # Only do minimal reshape if absolutely necessary
                        pass  # Skip reshape for 2D input to preserve time dimension
            else:
                # For 3+ dimensions, reshape but preserve first dimension (time dimension)
                # Don't use reshape(-1, ...) as it collapses all dimensions into one
                # Instead, reshape while keeping first dimension intact
                if input.shape[0] > 1:  # Multiple samples in first dimension
                    # Reshape: [Batch, ..., Stocks] -> [Batch, ..., avg_len * Stocks]
                    # Flatten middle dimensions but keep first dimension
                    remaining_dims = input.shape[1:-1] if len(input.shape) > 2 else ()
                    new_last_dim = self.avg_len * input.shape[-1]
                    y_mask = y_mask.reshape(input.shape[0], *remaining_dims, new_last_dim)
                    input = input.reshape(input.shape[0], *remaining_dims, new_last_dim)
                    target = target.reshape(target.shape[0], *remaining_dims, new_last_dim)
                    # If still 3+ dimensions, flatten middle dimensions
                    if len(input.shape) > 2:
                        middle_size = 1
                        for d in input.shape[1:-1]:
                            middle_size *= d
                        y_mask = y_mask.reshape(input.shape[0], middle_size, new_last_dim)
                        input = input.reshape(input.shape[0], middle_size, new_last_dim)
                        target = target.reshape(target.shape[0], middle_size, new_last_dim)
                else:
                    # Only one sample in first dimension, use original reshape
                    y_mask = y_mask.reshape(-1, self.avg_len * y_mask.shape[-1])
                    input = input.reshape(-1, self.avg_len * input.shape[-1])
                    target = target.reshape(-1, self.avg_len * target.shape[-1])
        
        # Debug: Check dimensions after reshape (uncomment for debugging)
        # print(f"IR debug: original_shape={original_shape}, after_reshape={input.shape}, avg_len={self.avg_len}")
        
        y_mask_sum = y_mask.sum(**self._OP_KWARGS)
        if y_mask_sum.sum() == 0:
            y_mask = torch.zeros_like(y_mask)
        else:
            y_mask = y_mask / (y_mask_sum + 1e-8)
        input_wmean = (input * y_mask).sum(**self._OP_KWARGS)
        input_wstd = torch.sqrt((torch.square(input - input_wmean) * y_mask).sum(**self._OP_KWARGS))
        input_zscore = (input - input_wmean) / (input_wstd + 1e-8)
        y_mask = torch.where(input_zscore > 0, y_mask, torch.zeros_like(y_mask))
        input_zscore[y_mask == 0] = 0
        input_zscore_sum = input_zscore.sum(**self._OP_KWARGS)
        # Handle both scalar and tensor cases
        input_zscore_sum_val = input_zscore_sum.sum() if isinstance(input_zscore_sum, torch.Tensor) else input_zscore_sum
        if input_zscore_sum_val == 0:
            ir = torch.tensor(0.0, device=input.device)
        else:
            input_zscore = input_zscore / (input_zscore_sum + 1e-8)
            input_zscore[~torch.isfinite(input_zscore)] = 0
            # Calculate Portfolio IR (Information Ratio):
            # Step 1: Calculate daily portfolio returns R_t = sum(w_{i,t} * r_{i,t}) for each day
            #   This aggregates cross-sectional returns into portfolio-level daily returns
            # Step 2: Calculate mean and std of the daily return series
            #   This measures time-series stability of portfolio performance
            # This approach avoids the "flatten trap" where we incorrectly mix 
            # cross-sectional volatility with time-series volatility
            weighted_returns = input_zscore * target
            
            # Sum over the last dimension (stocks/features dimension) to get daily portfolio returns
            # Critical: We need to ensure we have multiple days for IR calculation
            # If input shape is [Days, Stocks], sum(dim=-1) gives [Days] daily returns ✓
            # If input shape is [1, Stocks*Days] after reshape, sum(dim=-1) gives [1] total return ✗
            daily_returns = weighted_returns.sum(dim=-1)
            
            # Flatten to get all daily returns (across batch dimension if any)
            # This preserves the time-series structure: each element is one day's portfolio return
            daily_returns = daily_returns.flatten()
            
            # Filter out days with no valid positions (all zeros)
            # This avoids zero values artificially reducing mean and distorting std
            daily_returns = daily_returns[daily_returns != 0]
            
            if daily_returns.numel() == 0:
                # No valid days with long positions
                # This can happen if all predictions are <= 0 (no long positions)
                ir = torch.tensor(0.0, device=input.device)
            elif daily_returns.numel() == 1:
                # If only one day, IR is undefined (std=0), return 0
                # This happens when:
                #   1. Reshape collapsed all days into one sample (dimension issue)
                #   2. Only one day had valid long positions (data issue)
                # print(f"IR warning: Only 1 daily return, cannot calculate IR. Shape={daily_returns.shape}, original_shape={original_shape}")
                ir = torch.tensor(0.0, device=input.device)
            else:
                ret_mean = daily_returns.mean()
                ret_std = daily_returns.std(unbiased=True)  # Use unbiased estimator (n-1)
                if ret_std == 0 or not torch.isfinite(ret_std) or ret_std < 1e-8:
                    ir = torch.tensor(0.0, device=input.device)
                else:
                    # Calculate daily IR: mean return / std of returns
                    ir = ret_mean / ret_std
                    # Optionally annualize: IR_annual = IR_daily * sqrt(trading_days)
                    # This is common in industry for easier comparison across strategies
                    if self.annualize:
                        ir = ir * torch.sqrt(torch.tensor(self.trading_days, dtype=ir.dtype, device=ir.device))
        return self.result_to_string(ir, to_string)


class FlattenIC(MetricBase):

    def __call__(
        self, input:torch.Tensor, target:torch.Tensor,
        sample_weight = None, to_string = MetricConst.TO_STRING.value):
        device = input.device
        if not isinstance(input, torch.Tensor):
            raise TypeError(
                    "Metric(): argument at posion 0 must be a Tensor, not %s" %
                    type(input))
        if not isinstance(target, torch.Tensor):
            raise TypeError(
                    "Metric(): argument at posion 1 must be a Tensor, not %s" %
                    type(input))
        assert input.shape == target.shape, "input shape ({}) must match " \
                "with target shape ({})".format(input.shape, target.shape)

        def zscore(input, dim = None):
            if dim is None:
                s, m = torch.std_mean(input, unbiased = False)
            else:
                s, m = torch.std_mean(input, dim = dim, keepdim = True, unbiased = False)
            return (input - m) / (s + 1e-8)
        
        sample_weight = torch.where(sample_weight > 0, 1, 0)
#        sample_weight = torch.ones_like(input, dtype = int)

        input = input[sample_weight.bool()].view(-1)
        input = torch.nan_to_num(input, nan = 0, posinf = 0, neginf = 0)
#        print(f'input shape = {input.shape}, {torch.any(torch.isnan(input))}, {torch.sum(input)}')
        
        target = target[sample_weight.bool()].view(-1)
        target = torch.nan_to_num(target, nan = 0, posinf = 0, neginf = 0)
#        print(f'target shape = {target.shape}, {torch.any(torch.isnan(target))}, {torch.sum(target)}')
        
        input = zscore(input)
        target = zscore(target)
        score = torch.mean(input * target)
         
#        print(f'input sum: {torch.sum(input)}, target sum: {torch.sum(target)}, score: {score}')
        IC = abs(score)
        return self.result_to_string(IC, to_string)


