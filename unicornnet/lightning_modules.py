"""Training harness (BaseModule) and one module per dataset (backbone, transforms and splits).

A runnable model combines a method from models.py (output head + loss) with a dataset module from
this file, see train.py. The forward pass is backbone_model -> transition_layer -> output_layers.
"""
import os
import random
from collections import defaultdict

import medmnist
import numpy as np
import pytorch_lightning as pl
import torch
import torchvision.transforms as transforms
from torch.utils.data import DataLoader
from torchmetrics import CohenKappa, SpearmanCorrCoef
from torchvision.models import resnet18, resnet101

from unicornnet import datasets
from unicornnet.metrics import ExactAccuracy, MAE, OneOffAccuracy, EntropyRatio, Unimodality, ECE


class BalancedSampler(torch.utils.data.sampler.Sampler):
    """Repeats random samples of the smaller classes until every class has as many samples as the
    largest one, then yields one sample of each class in turn (used for Fireman)."""

    def __init__(self, labels):
        by_class = defaultdict(list)
        for idx, label in enumerate(labels):
            by_class[int(label)].append(idx)
        self.size = max(len(indices) for indices in by_class.values())
        self.by_class = [indices + random.choices(indices, k=self.size - len(indices))
                         for indices in by_class.values()]

    def __iter__(self):
        for i in range(self.size):
            for indices in self.by_class:
                yield indices[i]

    def __len__(self):
        return self.size * len(self.by_class)


class BaseModule(pl.LightningModule):
    """Train/validation/test loops, data loaders, optimizer and metrics shared by all models."""

    def __init__(self, config):
        super().__init__()
        self.config = config
        self.backbone_model = None
        self.transition_layer = None
        self.output_layers = None
        self.loss_func = None
        self.data_splits = None

        for k, v in vars(config).items():
            if not k.startswith('_'):
                self.hparams.__setattr__(k, v)
        self.save_hyperparameters()
        # True for heads whose outputs are logits rather than probabilities (SORD, Liu, DLDL)
        self.output_logits = getattr(config, 'output_logits', False)

        self.val_ece = ECE()
        self.val_entropy_ratio = EntropyRatio(output_logits=self.output_logits)

        self.test_mae = MAE()
        self.test_ece = ECE()
        self.test_accuracy = ExactAccuracy()
        self.test_one_off_accuracy = OneOffAccuracy()
        self.test_entropy_ratio = EntropyRatio(output_logits=self.output_logits)
        self.test_unimodality = Unimodality(output_logits=self.output_logits)
        self.test_kappa = CohenKappa(task="multiclass", num_classes=config.num_classes, weights='quadratic')
        self.test_spearman = SpearmanCorrCoef()
        self.test_metrics = {}

    def forward(self, x, get_outputs=False):
        x = self.backbone_model(x)
        x = self.transition_layer(x)
        # get_outputs=True returns (probabilities, mu, sigma) from the UnicornNet head (used in Phase 2)
        return self.output_layers(x, get_outputs=True) if get_outputs else self.output_layers(x)

    def build_data_loader(self, task):
        batch_size = getattr(self.config, f'{task}_batch_size')
        workers = getattr(self.config, f'{task}_workers')
        transformed_dataset = self.dataset_class(self.config, transforms.Compose(self.transforms_list[task]), task,
                                                 self.data_splits)
        sampler = None
        shuffle = task == 'train'
        if task == 'train' and getattr(self.config, 'use_balanced_sampler', False):
            sampler = BalancedSampler(transformed_dataset.get_labels())
            shuffle = False
        return DataLoader(transformed_dataset, batch_size=batch_size, shuffle=shuffle, sampler=sampler,
                          num_workers=workers, drop_last=True, generator=torch.Generator(device='cuda'))

    def train_dataloader(self):
        return self.build_data_loader('train')

    def val_dataloader(self):
        return self.build_data_loader('val')

    def test_dataloader(self):
        return self.build_data_loader('test')

    def to_probs(self, y_hat):
        """Turns the head outputs into class probabilities when the loss defines how."""
        if hasattr(self.loss_func, 'to_proba'):
            y_hat = self.loss_func.to_proba(y_hat)
        if isinstance(y_hat, tuple):
            y_hat = y_hat[0]
        return y_hat

    def training_step(self, batch, batch_idx):
        x, y = batch['image'], batch['label'].float()
        loss = self.loss_func(self(x), y.long())
        self.log_dict({'train_loss': loss}, on_step=True, on_epoch=True, prog_bar=True, logger=True)
        return loss

    def validation_step(self, batch, batch_idx):
        x, y = batch['image'], batch['label'].float()
        y_hat = self(x)
        y_probs = self.to_probs(y_hat)
        self.val_entropy_ratio(y_probs, y)
        self.val_ece(y_probs, y)
        self.log_dict({
            'val_loss': self.loss_func(y_hat, y.long()),
            'val_mae': MAE()(y_probs, y),
            'val_accuracy': ExactAccuracy()(y_probs, y),
            'val_oneoff_accuracy': OneOffAccuracy()(y_probs, y),
            'val_unimodality': Unimodality(output_logits=self.output_logits)(y_probs),
            'val_kappa': CohenKappa(task="multiclass", num_classes=self.config.num_classes,
                                    weights='quadratic').to(y_probs.device)(y_probs, y.int()),
            'val_spearman': SpearmanCorrCoef().to(y_probs.device)(y_probs.argmax(dim=1).float(), y.float()),
        }, on_step=False, on_epoch=True, logger=True)

    def validation_epoch_end(self, results):
        self.log_dict({
            'val_ece': self.val_ece.compute(),
            'val_entropy_ratio': self.val_entropy_ratio.compute(),
        }, on_step=False, on_epoch=True)
        self.val_ece = ECE()

    def test_step(self, batch, batch_idx):
        x, y = batch['image'], batch['label'].float()
        y_hat = self.to_probs(self(x))
        self.test_entropy_ratio(y_hat, y)
        self.test_mae(y_hat, y)
        self.test_accuracy(y_hat, y)
        self.test_one_off_accuracy(y_hat, y)
        self.test_unimodality(y_hat)
        self.test_ece(y_hat, y)
        self.test_kappa.to(y_hat.device)(y_hat, y.int())
        self.test_spearman.to(y_hat.device)(y_hat.argmax(dim=1).float(), y.float())

    def test_epoch_end(self, results):
        self.test_metrics = {
            'test_mae': self.test_mae.compute(),
            'test_accuracy': self.test_accuracy.compute(),
            'test_oneoff_accuracy': self.test_one_off_accuracy.compute(),
            'test_unimodality': self.test_unimodality.compute(),
            'test_entropy_ratio': self.test_entropy_ratio.compute(),
            'test_ece': self.test_ece.compute(),
            'test_kappa': self.test_kappa.compute(),
            'test_spearman': self.test_spearman.compute(),
        }
        self.log_dict(self.test_metrics, on_step=False, on_epoch=True)

    def configure_optimizers(self):
        optimizer = torch.optim.Adam(self.parameters(), lr=self.config.lr, weight_decay=self.config.wd)
        scheduler = {
            'scheduler': torch.optim.lr_scheduler.MultiStepLR(
                optimizer, gamma=self.config.gamma, milestones=[int(v) for v in str(self.config.lr_sched).split(',')]),
            'interval': 'epoch',
            'frequency': 1}
        return [optimizer], [scheduler]


def image_transforms():
    """Augmentations of Adience, FG-NET, AAF, SCUT-FBP5500 and EVA."""
    return {
        'train': [transforms.Resize(256), transforms.RandomCrop(224), transforms.RandomHorizontalFlip(),
                  transforms.ToTensor()],
        'val': [transforms.Resize(256), transforms.RandomCrop(224), transforms.ToTensor()],
        'test': [transforms.Resize(256), transforms.CenterCrop(224), transforms.ToTensor()],
    }


class ImageModule(BaseModule):
    """ImageNet-pretrained ResNet-18 on a dataset that is split at random per trial."""

    def __init__(self, config):
        super().__init__(config)
        self.backbone_model = resnet18(weights='IMAGENET1K_V1')
        self.transforms_list = image_transforms()
        self.data_splits = self.dataset_class.split_dataset(config.data_root, config.split)


class FGNETModule(ImageModule):
    dataset_class = datasets.FGNETDataset


class AAFModule(ImageModule):
    dataset_class = datasets.AAFDataset


class SCUTFBPModule(ImageModule):
    dataset_class = datasets.SCUTFBPDataset


class EVAModule(ImageModule):
    dataset_class = datasets.EVADataset


class AdienceModule(BaseModule):
    """ImageNet-pretrained ResNet-101 on the official Adience folds (config.fold)."""
    dataset_class = datasets.AdienceDataset

    def __init__(self, config):
        super().__init__(config)
        self.backbone_model = resnet101(weights='IMAGENET1K_V1')
        self.transforms_list = image_transforms()


class MedMNISTModule(BaseModule):
    """ImageNet-pretrained ResNet-18 on a MedMNIST dataset (config.medmnist_type), downloaded automatically."""
    dataset_class = datasets.MedMNISTOrdinal

    def __init__(self, config):
        super().__init__(config)
        self.backbone_model = resnet18(weights='IMAGENET1K_V1')
        normalize = transforms.Normalize(mean=[0.5], std=[0.5])
        self.transforms_list = {
            'train': [
                transforms.RandomHorizontalFlip(),
                transforms.RandomVerticalFlip(),
                transforms.RandomAffine(degrees=180, translate=(0.05, 0.05), scale=(0.98, 1.02),
                                        fill=(128, 128, 128)),
                transforms.ToTensor(),
                normalize,
            ],
            'val': [transforms.ToTensor(), normalize],
            'test': [transforms.ToTensor(), normalize],
        }
        os.makedirs(config.data_root, exist_ok=True)
        medmnist_class = getattr(medmnist, config.medmnist_type)
        self.data_splits = {
            task: medmnist_class(split=task, transform=transforms.Compose(self.transforms_list[task]),
                                 download=True, as_rgb=True, root=config.data_root)
            for task in ['train', 'val', 'test']
        }


class FiremanTabularModule(BaseModule):
    """Two-layer MLP (hidden size 300) on the Fireman tabular data."""
    dataset_class = datasets.FiremanTabularDataset

    class MultilayerPerceptron(torch.nn.Module):
        def __init__(self, num_features, num_hidden_1, num_hidden_2):
            super().__init__()
            self.layers = torch.nn.Sequential(
                torch.nn.Linear(num_features, num_hidden_1, bias=False),
                torch.nn.LeakyReLU(),
                torch.nn.Dropout(0.2),
                torch.nn.BatchNorm1d(num_hidden_1),
                torch.nn.Linear(num_hidden_1, num_hidden_2, bias=False),
                torch.nn.LeakyReLU(),
                torch.nn.Dropout(0.2),
                torch.nn.BatchNorm1d(num_hidden_2),
            )

        def forward(self, x):
            return self.layers(x)

    def __init__(self, config):
        super().__init__(config)
        self.transforms_list = {'train': [], 'val': [], 'test': []}
        self.data_splits = datasets.FiremanTabularDataset.split_dataset(config.data_root)
        self.backbone_model = FiremanTabularModule.MultilayerPerceptron(self.data_splits['train'][0].shape[1], 300, 300)


DATASETS = {
    'Adience': AdienceModule,
    'FGNET': FGNETModule,
    'AAF': AAFModule,
    'SCUTFBP': SCUTFBPModule,
    'EVA': EVAModule,
    'MedMNISTOrdinal': MedMNISTModule,
    'Fireman': FiremanTabularModule,
}
