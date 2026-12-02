"""Methods: each one sets the output head and the training loss on top of a dataset module.

UNIORD is UnicornNet. The other entries are the ablations and baselines of the paper.
"""
import torch
import torch.nn as nn

from unicornnet.layers import UnimodalNormal, UnimodalBinomial, LinearHead
from unicornnet.lightning_modules import BaseModule
from unicornnet.losses import (OTLoss, UnimodalUniformOTLoss, DLDLLoss, SORDLoss, ORCULoss, CornLoss, POMLoss,
                               UnimodalNetLoss)
from unicornnet.metrics import MAE


def unimodal_normal_head(config):
    return UnimodalNormal(config.num_classes, config.ordinal_input_dim, config.dist_func, config.min_sigma,
                          config.bins_limit)


class UNIORD(BaseModule):
    """UnicornNet: unimodal truncated-normal head trained with the OT loss (Phase 1).
    Phase 2 (sigma_scaling.py) then calibrates the scale head."""

    def __init__(self, config):
        super().__init__(config)
        self.transition_layer = nn.ReLU(True)
        self.output_layers = unimodal_normal_head(config)
        self.loss_func = OTLoss(config.num_classes, getattr(config, 'ot_cost', 'linear'))


class UNIORDTempScale(UNIORD):
    """Ablation: UnicornNet calibrated with temperature scaling instead of the scale head."""

    def __init__(self, config):
        super().__init__(config)
        self.temperature = None
        self.softmax = nn.Softmax(dim=1)

    def set_temperature(self, temperature):
        self.temperature = temperature

    def get_logits(self, x):
        x = super().forward(x)
        x = torch.log(torch.clip(x, min=1e-8))
        if self.temperature is not None:
            temperature = self.temperature.unsqueeze(1).expand(x.size(0), x.size(1))
            x = x / temperature
        return x

    def forward(self, x, get_outputs=False):
        if self.temperature is not None:
            return self.softmax(self.get_logits(x))
        return super().forward(x)


class UNIORDCE(BaseModule):
    """Ablation: UnicornNet head trained with cross-entropy instead of the OT loss."""

    def __init__(self, config):
        super().__init__(config)
        self.transition_layer = nn.ReLU(True)
        self.output_layers = unimodal_normal_head(config)
        self.loss_func = torch.nn.CrossEntropyLoss()


class BeckhamBinomial(BaseModule):
    """Beckham & Pal (2017), http://proceedings.mlr.press/v70/beckham17a/beckham17a.pdf
    Binomial head, the best variant in their paper."""

    def __init__(self, config):
        super().__init__(config)
        self.transition_layer = nn.ReLU(True)
        self.output_layers = UnimodalBinomial(config.num_classes, config.ordinal_input_dim)
        self.loss_func = OTLoss(config.num_classes)


class Liu(BaseModule):
    """Liu et al. (2019), Unimodal-uniform constrained Wasserstein training, https://arxiv.org/abs/1911.02475"""

    def __init__(self, config):
        config.output_logits = True
        super().__init__(config)
        self.transition_layer = nn.ReLU(True)
        self.output_layers = nn.Linear(config.ordinal_input_dim, config.num_classes)
        self.loss_func = UnimodalUniformOTLoss(config.num_classes)


class DLDL(BaseModule):
    """DLDL, Gao et al. (2017), https://arxiv.org/abs/1611.01731"""

    def __init__(self, config):
        config.output_logits = True
        super().__init__(config)
        self.transition_layer = nn.ReLU(True)
        self.output_layers = nn.Linear(config.ordinal_input_dim, config.num_classes)
        self.loss_func = DLDLLoss(config.num_classes)


class SORD(BaseModule):
    """SORD, Diaz & Marathe (2019),
    https://openaccess.thecvf.com/content_CVPR_2019/papers/Diaz_Soft_Labels_for_Ordinal_Regression_CVPR_2019_paper.pdf"""

    def __init__(self, config):
        config.output_logits = True
        super().__init__(config)
        self.transition_layer = nn.ReLU(True)
        self.output_layers = nn.Linear(config.ordinal_input_dim, config.num_classes)
        self.loss_func = SORDLoss(config.num_classes)


class POM(BaseModule):
    """Proportional odds model (POM), McCullagh (1980)."""

    def __init__(self, config):
        super().__init__(config)
        self.transition_layer = nn.ReLU(True)
        self.output_layers = LinearHead(config.num_classes - 1, config.ordinal_input_dim)
        self.loss_func = POMLoss(K=config.num_classes)


class UnimodalNetModel(BaseModule):
    """UnimodalNet, Cardoso et al. (2023), Unimodal distributions for ordinal regression."""

    def __init__(self, config):
        super().__init__(config)
        self.transition_layer = nn.ReLU(True)
        self.output_layers = LinearHead(config.num_classes, config.ordinal_input_dim)
        self.loss_func = UnimodalNetLoss(K=config.num_classes)


class ORCUModel(BaseModule):
    """ORCU, Kim et al. (2025), Calibration of ordinal regression networks."""

    def __init__(self, config):
        super().__init__(config)
        self.transition_layer = nn.ReLU(True)
        self.output_layers = LinearHead(config.num_classes, config.ordinal_input_dim)
        self.loss_func = ORCULoss(config.num_classes)


class CornModel(BaseModule):
    """CORN, Shi et al. (2023). CORN predicts a class by thresholding its cumulative probabilities, so
    only the MAE of these predictions is reported, following its original evaluation."""

    def __init__(self, config):
        super().__init__(config)
        self.transition_layer = nn.ReLU(True)
        self.output_layers = LinearHead(config.num_classes - 1, config.ordinal_input_dim)
        self.loss_func = CornLoss(config.num_classes)
        self.test_mae = MAE(use_argmax=False)

    def validation_step(self, batch, batch_idx):
        x, y = batch['image'], batch['label'].float()
        logits = self(x)
        y_classes = self.loss_func.to_classes(logits)
        self.log_dict({
            'val_loss': self.loss_func(logits, y),
            'val_mae': MAE(use_argmax=False)(y_classes, y)
        }, on_step=False, on_epoch=True, logger=True)

    def validation_epoch_end(self, results):
        pass

    def test_step(self, batch, batch_idx):
        x, y = batch['image'], batch['label'].float()
        self.test_mae(self.loss_func.to_classes(self(x)), y)

    def test_epoch_end(self, results):
        self.test_metrics = {'test_mae': self.test_mae.compute()}
        self.log_dict(self.test_metrics, on_step=False, on_epoch=True)


METHODS = {m.__name__: m for m in [
    UNIORD, UNIORDTempScale, UNIORDCE,
    BeckhamBinomial, Liu, DLDL, SORD, POM, UnimodalNetModel, ORCUModel, CornModel,
]}
