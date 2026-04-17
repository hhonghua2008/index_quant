



import math
import torch
import torch.nn as nn

from atom.utils.common import ConstValue
from atom.utils.common import ConstTuple
from atom.utils.common import get_subclass_by_name


class LossConst():

    WEIGHT = ConstTuple("weight", None)
    REDUCTION = ConstTuple("reduction", "mean")
    class Reductions():
        NONE = ConstValue("none")
        MEAN = ConstValue("mean")
        SUM = ConstValue("sum")

    LOG_INPUT = ConstTuple("log_input", True)
    FULL = ConstTuple('full', False)
    EPS = ConstTuple("eps", float(1e-8))


    LENGTH = ConstTuple("length", -1)


    NUM_TARGETS = ConstTuple("num_targets", None)
    SUBTYPE = ConstTuple("subtype", None)

    # MSEPlusRankLoss
    ALPHA = ConstTuple("alpha", 0.5)
    WEIGHT_TYPE = ConstTuple("weight_type", "linear")  # linear, log, exp
    MAX_PAIRS = ConstTuple("max_pairs", None)  # None = use all pairs, int = sample

    # WeightedMSELoss: 正样本加权
    POS_WEIGHT = ConstTuple("pos_weight", 2.0)  # 正样本权重，1.0 表示不加权
    POS_WEIGHT_TYPE = ConstTuple("pos_weight_type", "binary")  # binary | quantile | continuous
    QUANTILE_THRESHOLD = ConstTuple("quantile_threshold", 0.5)  # pos_weight_type=quantile 时有效


class _LossPlaceHolder(nn.Module):



    def __init__(self, **kwargs):
        pass

    def forward(self, input, target):
        raise NotImplementedError


class LossBase():





    def __init__(self, **kwargs):
        super(LossBase, self).__init__()
        self.loss_func = _LossPlaceHolder(**kwargs)

        self.length = kwargs.get(LossConst.LENGTH.name, LossConst.LENGTH.value)
        if not isinstance(self.length, int):
            raise AssertionError("Length of sequence to be used in loss function should be int32!")
        if self.length < -1 or self.length == 0:
            raise AssertionError("Length of sequence to be used in loss function \
                    should be -1 (all) or greater than 0!")

    def __call__(self, logits, labels, mask = None):
        if self.length == -1:
            return self.loss_func(logits, labels)
        if len(logits.shape) < 2 or len(labels.shape) < 2:
            raise AssertionError("Dim of output or labels should be \
                    larger than 1 when length is specified!")
        if logits.shape[-1] < self.length or labels.shape[-1] < self.length:
            raise AssertionError("sequence length of labels or output \
                    should greater than specified length!")
        logits = logits[..., -self.length:]
        labels = labels[..., -self.length:]
        if mask is not None:
            mask = mask[..., -self.length:]
            logits = logits[mask != 0.0]
            labels = labels[mask != 0.0]
        return self.loss_func(logits, labels)

























































class MSELoss(LossBase):

    _MSELOSS_PARAMS = [LossConst.REDUCTION]

    def __init__(self, **kwargs):
        super(MSELoss, self).__init__(**kwargs)
        param = {k.name: kwargs.get(k.name, k.value) for k in MSELoss._MSELOSS_PARAMS}
        self.loss_func = nn.MSELoss(**param)


class ScaledMSELoss(LossBase):

    _SCALEDMSELOSS_PARAMS = [LossConst.REDUCTION]

    def __init__(self, **kwargs):
        super(ScaledMSELoss, self).__init__(**kwargs)
        param = {k.name: kwargs.get(k.name, k.value) for k in ScaledMSELoss._SCALEDMSELOSS_PARAMS}
        self.loss_func = nn.MSELoss(**param)

    def __call__(self, logits, labels, mask = None):
        if self.length == -1:
            return self.loss_func(logits, labels)
        if len(logits.shape) < 2 or len(labels.shape) < 2:
            raise AssertionError("Dim of output or labels should be \
                    larger than 1 when length is specified!")
        if logits.shape[-1] < self.length or labels.shape[-1] < self.length:
            raise AssertionError("sequence length of labels or output \
                    should greater than specified length!")
        logits = logits[..., -self.length:]
        labels = labels[..., -self.length:]
        if mask is None:
            mask = torch.ones_like(labels)
        else:
            mask = mask[..., -self.length:]
        
        nonzero_mask = (mask != 0.0)
        labels = labels * mask
        logits = logits[nonzero_mask]
        labels = labels[nonzero_mask]
        return self.loss_func(logits, labels)


class WeightedMSELoss(LossBase):
    """
    正样本加权 MSE Loss。A 股做多，对 label > 0 的样本提高权重，强化选股能力。
    weight_type: binary (label>0 加权) | quantile (前分位数加权) | continuous (按收益连续加权)
    """

    _PARAMS = [
        LossConst.REDUCTION,
        LossConst.POS_WEIGHT,
        LossConst.POS_WEIGHT_TYPE,
        LossConst.QUANTILE_THRESHOLD,
    ]

    def __init__(self, **kwargs):
        super(WeightedMSELoss, self).__init__(**kwargs)
        self.pos_weight = float(kwargs.get(LossConst.POS_WEIGHT.name, LossConst.POS_WEIGHT.value))
        self.pos_weight_type = kwargs.get(
            LossConst.POS_WEIGHT_TYPE.name, LossConst.POS_WEIGHT_TYPE.value
        )
        self.quantile_threshold = float(kwargs.get(
            LossConst.QUANTILE_THRESHOLD.name, LossConst.QUANTILE_THRESHOLD.value
        ))
        self.eps = LossConst.EPS.value
        self.mse_none = nn.MSELoss(reduction="none")

    def _compute_sample_weight(self, labels):
        """根据 labels 计算样本权重，与 labels 同 shape。"""
        if self.pos_weight <= 1.0:
            return torch.ones_like(labels, dtype=torch.float32, device=labels.device)

        if self.pos_weight_type == "binary":
            # label > 0 则 weight = pos_weight，否则 1.0
            w = torch.where(labels > 0, labels.new_tensor(self.pos_weight), labels.new_tensor(1.0))
        elif self.pos_weight_type == "quantile":
            # 前 quantile_threshold 分位数为正样本
            n = labels.numel()
            if n < 2:
                return torch.ones_like(labels, dtype=torch.float32, device=labels.device)
            k = max(1, int(n * (1 - self.quantile_threshold)))
            thresh = torch.kthvalue(labels.flatten(), k).values
            w = torch.where(labels > thresh, labels.new_tensor(self.pos_weight), labels.new_tensor(1.0))
        elif self.pos_weight_type == "continuous":
            # 连续加权：收益越高权重越大，sigmoid 平滑
            scale = labels.std().clamp(min=self.eps)
            sig = torch.sigmoid(labels / scale)
            w = 1.0 + (self.pos_weight - 1.0) * sig
        else:
            w = torch.ones_like(labels, dtype=torch.float32, device=labels.device)
        return w.float()

    def __call__(self, logits, labels, mask=None):
        if self.length == -1:
            logits_cut = logits
            labels_cut = labels
            mask_cut = mask
        else:
            if len(logits.shape) < 2 or len(labels.shape) < 2:
                raise AssertionError(
                    "Dim of output or labels should be larger than 1 when length is specified!"
                )
            if logits.shape[-1] < self.length or labels.shape[-1] < self.length:
                raise AssertionError(
                    "sequence length of labels or output should greater than specified length!"
                )
            logits_cut = logits[..., -self.length :]
            labels_cut = labels[..., -self.length :]
            mask_cut = mask[..., -self.length :] if mask is not None else None

        if mask_cut is None:
            mask_cut = torch.ones_like(labels_cut)
        nonzero_mask = mask_cut != 0.0
        labels_masked = labels_cut * mask_cut
        logits_flat = logits_cut[nonzero_mask]
        labels_flat = labels_masked[nonzero_mask]

        per_sample_loss = self.mse_none(logits_flat, labels_flat)
        sample_weight = self._compute_sample_weight(labels_flat)
        weight_sum = sample_weight.sum().clamp(min=self.eps)
        return (per_sample_loss * sample_weight).sum() / weight_sum


class MSEPlusRankLoss(LossBase):
    """
    Hybrid loss: L = alpha * L_MSE + (1 - alpha) * L_rank
    L_rank: pairwise RankNet-style loss with custom rank weights (方案C).
    Higher-ranked (by target) pairs get larger weights.
    """

    _PARAMS = [LossConst.REDUCTION, LossConst.ALPHA, LossConst.WEIGHT_TYPE, LossConst.MAX_PAIRS]

    def __init__(self, **kwargs):
        super(MSEPlusRankLoss, self).__init__(**kwargs)
        param = {k.name: kwargs.get(k.name, k.value) for k in MSELoss._MSELOSS_PARAMS}
        self.mse_loss = nn.MSELoss(**param)
        self.alpha = kwargs.get(LossConst.ALPHA.name, LossConst.ALPHA.value)
        self.weight_type = kwargs.get(LossConst.WEIGHT_TYPE.name, LossConst.WEIGHT_TYPE.value)
        self.max_pairs = kwargs.get(LossConst.MAX_PAIRS.name, LossConst.MAX_PAIRS.value)
        self.eps = LossConst.EPS.value

    def _rank_weight(self, r):
        """r: 1-based rank (tensor), higher target = smaller r = larger weight."""
        if self.weight_type == "linear":
            return 1.0 / (r.float() + 1)
        if self.weight_type == "log":
            return 1.0 / (torch.log2(r.float() + 2) + self.eps)
        if self.weight_type == "exp":
            return 1.0 / (2.0 ** r.float())
        return 1.0 / (r.float() + 1)

    def _rank_loss_per_query(self, pred, target):
        """Pairwise loss with rank weights. pred/target: (N,) valid only."""
        n = pred.numel()
        if n < 2:
            return pred.new_tensor(0.0)

        # ideal rank by target desc: rank 1 = highest target
        _, rank_idx = torch.sort(target, descending=True)
        rank = torch.zeros_like(target, dtype=torch.float32, device=pred.device)
        rank[rank_idx] = torch.arange(1, n + 1, dtype=torch.float32, device=pred.device)

        # pairs: (i, j) where target_i > target_j
        diff = target.unsqueeze(1) - target.unsqueeze(0)
        pos_mask = diff > 0

        if not pos_mask.any():
            return pred.new_tensor(0.0)

        i_idx, j_idx = torch.where(pos_mask)
        pred_diff = pred[i_idx] - pred[j_idx]
        rank_i = rank[i_idx]
        rank_j = rank[j_idx]

        w_i = self._rank_weight(rank_i)
        w_j = self._rank_weight(rank_j)
        w_ij = w_i + w_j

        # RankNet: -log(sigmoid(pred_i - pred_j))
        log_loss = torch.nn.functional.logsigmoid(pred_diff)
        pair_loss = -w_ij * log_loss

        if self.max_pairs is not None and len(i_idx) > self.max_pairs:
            perm = torch.randperm(len(i_idx), device=pred.device)[: self.max_pairs]
            pair_loss = pair_loss[perm]

        return pair_loss.mean()

    def __call__(self, logits, labels, mask=None):
        if logits.dim() == 1:
            logits = logits.unsqueeze(0)
        if labels.dim() == 1:
            labels = labels.unsqueeze(0)
        if mask is not None and mask.dim() == 1:
            mask = mask.unsqueeze(0)

        if self.length == -1:
            logits_cut = logits
            labels_cut = labels
            mask_cut = mask
        else:
            if logits.shape[-1] < self.length or labels.shape[-1] < self.length:
                raise AssertionError(
                    "sequence length of labels or output should greater than specified length!"
                )
            logits_cut = logits[..., -self.length :]
            labels_cut = labels[..., -self.length :]
            mask_cut = mask[..., -self.length :] if mask is not None else None

        # L_MSE: same as ScaledMSELoss
        if mask_cut is None:
            mask_cut = torch.ones_like(labels_cut)
        nonzero_mask = mask_cut != 0.0
        labels_masked = labels_cut * mask_cut
        logits_flat = logits_cut[nonzero_mask]
        labels_flat = labels_masked[nonzero_mask]
        l_mse = self.mse_loss(logits_flat, labels_flat)

        # L_rank: per-query pairwise with rank weights
        shape = logits_cut.shape
        num_stocks = shape[-1]
        num_queries = math.prod(shape[:-1]) if shape[:-1] else 1
        logits_2d = logits_cut.reshape(num_queries, num_stocks)
        labels_2d = labels_cut.reshape(num_queries, num_stocks)
        mask_2d = mask_cut.reshape(num_queries, num_stocks)

        l_rank_list = []
        for q in range(num_queries):
            valid = mask_2d[q] != 0.0
            if valid.sum() < 2:
                continue
            pred_q = logits_2d[q][valid]
            target_q = labels_2d[q][valid]
            l_q = self._rank_loss_per_query(pred_q, target_q)
            l_rank_list.append(l_q)

        if len(l_rank_list) == 0:
            l_rank = logits.new_tensor(0.0)
        else:
            l_rank = torch.stack(l_rank_list).mean()

        return self.alpha * l_mse + (1.0 - self.alpha) * l_rank


class PairwiseRankLoss(MSEPlusRankLoss):
    """
    Pure pairwise ranking loss on each query/list.
    """

    def __init__(self, **kwargs):
        kwargs = dict(kwargs)
        kwargs[LossConst.ALPHA.name] = 0.0
        super(PairwiseRankLoss, self).__init__(**kwargs)


class ListNetLoss(LossBase):
    """
    ListNet top-1 probability loss. Each row is treated as one ranked list/query.
    """

    _PARAMS = [LossConst.EPS]

    def __init__(self, **kwargs):
        super(ListNetLoss, self).__init__(**kwargs)
        self.eps = float(kwargs.get(LossConst.EPS.name, LossConst.EPS.value))

    def __call__(self, logits, labels, mask=None):
        if logits.dim() == 1:
            logits = logits.unsqueeze(0)
        if labels.dim() == 1:
            labels = labels.unsqueeze(0)
        if mask is not None and mask.dim() == 1:
            mask = mask.unsqueeze(0)

        if self.length == -1:
            logits_cut = logits
            labels_cut = labels
            mask_cut = mask
        else:
            if logits.shape[-1] < self.length or labels.shape[-1] < self.length:
                raise AssertionError(
                    "sequence length of labels or output should greater than specified length!"
                )
            logits_cut = logits[..., -self.length :]
            labels_cut = labels[..., -self.length :]
            mask_cut = mask[..., -self.length :] if mask is not None else None

        list_size = logits_cut.shape[-1]
        num_queries = math.prod(logits_cut.shape[:-1]) if logits_cut.dim() > 1 else 1
        logits_2d = logits_cut.reshape(num_queries, list_size)
        labels_2d = labels_cut.reshape(num_queries, list_size)
        mask_2d = torch.ones_like(labels_2d) if mask_cut is None else mask_cut.reshape(num_queries, list_size)

        losses = []
        for q in range(num_queries):
            valid = mask_2d[q] != 0.0
            if valid.sum() < 2:
                continue
            pred_q = logits_2d[q][valid]
            label_q = labels_2d[q][valid]
            p_true = torch.softmax(label_q, dim=-1)
            log_p_pred = torch.log_softmax(pred_q, dim=-1)
            losses.append(-(p_true * log_p_pred).sum())

        if len(losses) == 0:
            return logits.new_tensor(0.0)
        return torch.stack(losses).mean()


class MultiTargetLoss(LossBase):

    _MTL_REQUIRED_PARAM = [LossConst.NUM_TARGETS.name, LossConst.SUBTYPE.name]
    def __init__(self, **kwargs):
        super(MultiTargetLoss, self).__init__(**kwargs)
        for param in self._MTL_REQUIRED_PARAM:
            if param not in kwargs:
                raise ValueError(
                    f"{param} param if required multi-target loss init")
        self.num_targets = kwargs[LossConst.NUM_TARGETS.name]
        loss_type = kwargs[LossConst.SUBTYPE.name]
        self.loss = get_subclass_by_name(LossBase, loss_type)(**kwargs)
        self.weight = kwargs.get(LossConst.WEIGHT.name, LossConst.WEIGHT.value)
        if self.weight is None:
            self.weight = [1 / self.num_targets for _ in range(self.num_targets)]

    def __call__(self, logit_list, label_list, mask = None):
        for i in range(self.num_targets):
            if i == 0:
                final_loss = self.weight[i] * \
                        self.loss(logit_list[:, i], label_list[:, i], mask = mask)
            else:
                final_loss = final_loss + self.weight[i] * \
                        self.loss(logit_list[:, i], label_list[:, i], mask = mask)
        return final_loss





