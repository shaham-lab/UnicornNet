"""Training losses: the OT loss of UnicornNet and the losses of the baselines."""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions.normal import Normal


class OTLoss(nn.Module):
    """UnicornNet: expected optimal transport cost between the output and the one-hot label.

    The cost of predicting class j for true class i is |i - j| / k ('linear', used in the paper)
    or its square ('quadratic').
    """

    def __init__(self, n_classes, cost='linear'):
        super().__init__()
        assert cost in ('linear', 'quadratic')
        self.num_classes = n_classes
        C0 = np.expand_dims(np.arange(n_classes), 0).repeat(n_classes, axis=0) / self.num_classes
        C1 = np.expand_dims(np.arange(n_classes), 1).repeat(n_classes, axis=1) / self.num_classes
        self.C = np.abs(C0 - C1)
        if cost == 'quadratic':
            self.C = self.C ** 2

    def forward(self, output_probs, target_class):
        C = torch.tensor(self.C, device=output_probs.device).float()
        costs = C[target_class.long()]
        transport_costs = torch.sum(costs * output_probs, dim=1)
        return torch.mean(transport_costs)


class UnimodalUniformOTLoss(nn.Module):
    """Liu et al. (2019), https://arxiv.org/abs/1911.02475"""

    def __init__(self, n_classes):
        super().__init__()
        self.num_classes = n_classes
        self.csi = 0.15
        self.e = 0.05
        self.tau = 1.

    def forward(self, output, target):
        output = torch.softmax(output, -1)
        ranks = torch.arange(0, self.num_classes, dtype=output.dtype, device=output.device).repeat(output.size(0), 1)
        target_repeated = target.unsqueeze(1).repeat(1, self.num_classes)
        p = torch.softmax(torch.exp(-torch.abs(ranks - target_repeated) / self.tau), dim=-1)
        target_onehot = F.one_hot(target.unsqueeze(0).long(), self.num_classes).squeeze()
        uniform_term = 1. / self.num_classes
        soft_target = (1 - self.csi - self.e) * target_onehot + self.csi * p + self.e * uniform_term
        return nn.L1Loss()(torch.cumsum(output, dim=1), torch.cumsum(soft_target, dim=1))


class DLDLLoss(nn.Module):
    """DLDL, Gao et al. (2017), https://arxiv.org/abs/1611.01731"""

    def __init__(self, n_classes):
        super().__init__()
        self.num_classes = n_classes

    def forward(self, output, target):
        output = torch.nn.LogSoftmax(dim=-1)(output)
        normal_dist = Normal(torch.arange(0, self.num_classes, device=output.device),
                             torch.ones(self.num_classes, device=output.device))
        soft_target = torch.softmax(normal_dist.log_prob(target.unsqueeze(1)).exp(), -1)
        return nn.KLDivLoss()(output, soft_target)


class SORDLoss(nn.Module):
    """SORD, Diaz & Marathe (2019), soft ordinal labels."""

    def __init__(self, n_classes):
        super().__init__()
        self.num_classes = n_classes

    def forward(self, output, target):
        output = torch.nn.LogSoftmax(dim=-1)(output)
        ranks = torch.arange(0, self.num_classes, dtype=output.dtype, device=output.device,
                             requires_grad=False).repeat(output.size(0), 1)
        target = target.unsqueeze(1).repeat(1, self.num_classes)
        soft_target = -nn.L1Loss(reduction='none')(target, ranks)
        soft_target = torch.softmax(soft_target, dim=-1)
        return nn.KLDivLoss(reduction='mean')(output, soft_target)


class ORCULoss(nn.Module):
    """ORCU: soft ordinal cross-entropy plus an order-aware regularizer on the logits."""

    def __init__(self, num_classes, t=10.0, distance_metric='squared'):
        super().__init__()
        self.C = num_classes
        self.t = t
        self.distance_metric = distance_metric

    def forward(self, logits, targets):
        soft_targets = self.soft_ordinal_encoding(targets)
        probs = F.softmax(logits, dim=1)
        lsce_loss = -torch.sum(soft_targets * torch.log(probs + 1e-8), dim=1).mean()
        lreg_loss = self.order_aware_regularization(logits, targets)
        return lsce_loss + lreg_loss

    def soft_ordinal_encoding(self, targets):
        B = targets.size(0)
        device = targets.device
        targets_exp = targets.unsqueeze(1).repeat(1, self.C).float()
        class_indices = torch.arange(self.C, device=device).unsqueeze(0).repeat(B, 1).float()
        if self.distance_metric == 'squared':
            dist = (targets_exp - class_indices) ** 2
        elif self.distance_metric == 'absolute':
            dist = torch.abs(targets_exp - class_indices)
        else:
            raise ValueError("Unsupported distance metric")
        soft_labels = torch.exp(-dist)
        return soft_labels / soft_labels.sum(dim=1, keepdim=True)

    def order_aware_regularization(self, logits, targets):
        B, C = logits.size()
        reg = 0.0
        for k in range(C - 1):
            z_k = logits[:, k]
            z_k1 = logits[:, k + 1]
            mask_lt = (targets > k)
            mask_ge = (targets <= k)
            r_lt = z_k[mask_lt] - z_k1[mask_lt]
            r_ge = z_k1[mask_ge] - z_k[mask_ge]
            reg += self.smooth_penalty(r_lt, self.t).sum() + self.smooth_penalty(r_ge, self.t).sum()
        return reg / B

    def smooth_penalty(self, r, t):
        threshold = -1 / (t ** 2)
        log_term = -1 / t * torch.log(torch.clamp(-r, min=1e-6))
        linear_term = t * r - (1 / t) * torch.log(torch.tensor(1 / (t ** 2))) + 1 / t
        return torch.where(r <= threshold, log_term, linear_term)

    def to_proba(self, logits):
        return F.softmax(logits, dim=1)


class CornLoss(nn.Module):
    """CORN, Shi et al. (2023): conditional binary tasks P(Y > j | Y > j-1).
    Adapted from coral-pytorch (MIT License, see THIRD_PARTY_LICENSES.md)."""

    def __init__(self, num_classes):
        super().__init__()
        self.num_classes = num_classes

    def forward(self, logits, y_train):
        sets = []
        for i in range(self.num_classes - 1):
            label_mask = y_train > i - 1
            label_tensor = (y_train[label_mask] > i).to(torch.int64)
            sets.append((label_mask, label_tensor))

        num_examples = 0
        losses = 0.
        for task_index, (train_examples, train_labels) in enumerate(sets):
            if len(train_labels) < 1:
                continue
            num_examples += len(train_labels)
            pred = logits[train_examples, task_index]
            losses += -torch.sum(F.logsigmoid(pred) * train_labels
                                 + (F.logsigmoid(pred) - pred) * (1 - train_labels))
        return losses / num_examples

    def to_classes(self, logits):
        """CORN prediction: threshold the cumulative probabilities P(Y > j) at 0.5."""
        probas = torch.cumprod(torch.sigmoid(logits), dim=1)
        return torch.sum(probas > 0.5, dim=1)


class POMLoss(nn.Module):
    """Proportional odds model (POM) with learned thresholds.
    Adapted from unimodal-ordinal-regression (MIT License, see THIRD_PARTY_LICENSES.md)."""

    def __init__(self, K):
        super().__init__()
        self.K = K
        self.biases = torch.nn.parameter.Parameter(torch.zeros(self.K - 1))

    def forward(self, ypred, ytrue):
        ypred = self.biases - ypred
        KK = torch.arange(self.K - 1, device=ytrue.device).expand(len(ytrue), -1)
        yytrue = (ytrue[:, None] <= KK).float()
        return F.binary_cross_entropy_with_logits(ypred, yytrue)

    def to_proba(self, ypred):
        # P(Y = k) = P(Y <= k) - P(Y <= k-1)
        ypred = self.biases - ypred
        probs = torch.sigmoid(ypred)
        last_probs = 1 - probs[:, [-1]]
        probs[:, 1:] = probs[:, 1:] - probs[:, 0:-1]
        probs = torch.cat((probs, last_probs), 1)
        probs = torch.clamp(probs, 0, 1)
        return probs / probs.sum(1, keepdim=True)


class UnimodalNetLoss(nn.Module):
    """UnimodalNet: cross-entropy on logits constrained to be unimodal.
    Adapted from unimodal-ordinal-regression (MIT License, see THIRD_PARTY_LICENSES.md)."""

    def __init__(self, K):
        super().__init__()
        self.K = K

    def forward(self, ypred, ytrue):
        return torch.nn.CrossEntropyLoss()(self.activation(ypred), ytrue.long())

    def to_proba(self, ypred):
        return F.softmax(self.activation(ypred), 1)

    def activation(self, ypred):
        # Softplus makes every output positive. For outputs [X, Y, Z], the increasing slope is
        # [X, X+Y, X+Y+Z] and the decreasing slope is [X+Y+Z, Y+Z, Z]; their minimum is unimodal.
        ypred = F.softplus(ypred)
        pos_slope = torch.cumsum(ypred, 1)
        neg_slope = torch.flip(torch.cumsum(torch.flip(ypred, [1]), 1), [1])
        return torch.minimum(pos_slope, neg_slope)
