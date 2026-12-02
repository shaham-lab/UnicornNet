"""Output heads. Each head maps the backbone features to the outputs its loss expects."""
import torch
import torch.nn as nn
import torch.distributions
from torch.distributions.binomial import Binomial


class UnimodalNormal(nn.Module):
    """UnicornNet head: unimodal class probabilities from a truncated normal distribution.

    Two heads predict a location mu in [-1, 1] (Tanh) and a scale sigma > 0 (Softplus).
    [-bins_limit, bins_limit] is split into num_classes equal bins, and the probability of
    each class is the mass of N(mu, sigma) in its bin, renormalized to sum to one.
    The output is therefore unimodal for every input, with its peak at the bin of mu.
    """

    def __init__(self, num_classes, input_dim, dist_func='Normal', min_sigma=0.1, bins_limit=1.):
        super().__init__()
        self.num_classes = num_classes
        self.dist_func = dist_func
        self.min_sigma = min_sigma
        self.bins_limit = bins_limit
        self.mu_output = nn.Sequential(
            nn.Linear(input_dim, 1),
            nn.Tanh()
        )
        # Phase 2 (sigma_scaling.py) replaces this scale head with a new one fitted for calibration.
        self.sigma = nn.Sequential(
            nn.Linear(input_dim, 1),
            nn.Softplus()
        )

    def calc_normal_output_probs(self, mu, sig):
        thresholds = torch.arange(0, self.num_classes + 1, device=mu.device) / self.num_classes \
            * (2 * self.bins_limit) - self.bins_limit
        dist = getattr(torch.distributions, self.dist_func)(mu, sig)
        probs = torch.zeros(mu.size(0), self.num_classes, device=mu.device).float()
        for i in range(self.num_classes):
            probs[:, i] = (dist.cdf(thresholds[i + 1]) - dist.cdf(thresholds[i])).squeeze()
        norm_matrix = torch.diag(1. / torch.sum(probs, dim=1))
        return torch.matmul(norm_matrix, probs)

    def get_outputs(self, x):
        mu = self.mu_output(x)
        sig = self.sigma(x).clamp(min=self.min_sigma, max=1e2)
        output_probs = self.calc_normal_output_probs(mu=mu, sig=sig)
        return output_probs, mu, sig

    def forward(self, x, get_outputs=False):
        """Class probabilities, or (probabilities, mu, sigma) if get_outputs is True."""
        outputs = self.get_outputs(x)
        return outputs if get_outputs else outputs[0]


class UnimodalBinomial(nn.Module):
    """Beckham & Pal (2017): unimodal probabilities from a binomial distribution."""

    def __init__(self, num_classes, input_channels):
        super().__init__()
        self.num_classes = num_classes
        self.input_channels = input_channels
        self.tau = 1.0
        self.prob_output = nn.Sequential(
            nn.Linear(input_channels, 1),
            nn.Sigmoid()
        )

    def forward(self, x):
        success_values = torch.arange(0, self.num_classes, dtype=x.dtype, device=x.device,
                                      requires_grad=False).repeat(x.size(0), 1)
        succes_prob = self.prob_output(x).repeat(1, self.num_classes)
        scores = Binomial(total_count=self.num_classes - 1, probs=succes_prob).log_prob(success_values)
        scores = torch.softmax(scores / self.tau, dim=-1)
        return scores


class LinearHead(nn.Module):
    """A single linear layer, used by the ORCU, POM, CORN and UnimodalNet baselines."""

    def __init__(self, num_outputs, input_dim):
        super().__init__()
        self.model = nn.Sequential(
            nn.Linear(input_dim, num_outputs)
        )

    def forward(self, x):
        return self.model(x)
