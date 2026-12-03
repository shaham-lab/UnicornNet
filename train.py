"""Train and test UnicornNet (or a baseline) on one dataset, for every trial of the config.

  python train.py --config configs/retinamnist.yaml
  python train.py --config configs/retinamnist.yaml method=SORD sigma_scaling=false

Phase 1 trains the backbone and the output head (for UnicornNet, with the OT loss).
Phase 2 calibrates the outputs: sigma_scaling refits the scale head of UnicornNet (the paper's method),
temperature_scaling fits a temperature instead (UNIORDTempScale ablation).
The test metrics of all trials are written to <output_dir>/<method><dataset>/test_results_<time>.txt.
"""
import argparse
import os
import time

import torch
import torch.multiprocessing as mp
from omegaconf import OmegaConf
from pytorch_lightning import Trainer, seed_everything
from pytorch_lightning.callbacks import LearningRateMonitor, ModelCheckpoint
from pytorch_lightning.loggers import TensorBoardLogger

from unicornnet.layers import UnimodalNormal
from unicornnet.lightning_modules import DATASETS
from unicornnet.logger import MetricsLogger
from unicornnet.models import METHODS
from unicornnet.sigma_scaling import sigma_scaling
from unicornnet.temperature_scaling import ModelWithTemperature


class Config:
    """The config as attributes. Lightning checkpoints keep a reference to this class."""

    def __init__(self, cfg):
        self.__dict__.update(cfg)


def build_model_class(dataset, method):
    """A runnable model combines a method (output head + loss) with a dataset module (backbone + data)."""
    return type(method + dataset, (METHODS[method], DATASETS[dataset]), {})


def run(config):
    mp.set_start_method('spawn')
    torch.set_default_tensor_type('torch.cuda.FloatTensor')
    model_class = build_model_class(config.dataset, config.method)
    metrics_logger = MetricsLogger(config.output_dir, model_class.__name__)
    for split in range(config.data_splits):
        for fold in range(config.data_folds):
            config.fold = fold
            config.split = split
            seed_everything(split)
            os.makedirs(config.output_dir, exist_ok=True)
            config.logger = TensorBoardLogger(config.output_dir, name=model_class.__name__, log_graph=False)
            trainer = Trainer.from_argparse_args(config)
            trainer.callbacks.append(LearningRateMonitor(logging_interval='epoch'))
            trainer.callbacks.append(ModelCheckpoint(monitor=config.checkpoint_on, save_top_k=1, mode="min",
                                                     save_weights_only=True, verbose=True))
            model = model_class(config).cuda()

            # Phase 1: training
            start_time = time.time()
            trainer.fit(model)
            print(f"Phase 1 took {(time.time() - start_time) / 60:.1f} minutes")

            # Lightning leaves the model in training mode, on the CPU, after fit. Phase 2 runs in eval mode, so
            # the BatchNorm statistics of the backbone stay fixed and the predicted classes do not change.
            model.cuda().eval()

            # Phase 2: post-hoc calibration
            if config.temperature_scaling:
                if not hasattr(model, 'set_temperature'):
                    raise ValueError("temperature_scaling is implemented for method=UNIORDTempScale only.")
                scaled_model = ModelWithTemperature(model, num_classes=config.num_classes)
                scaled_model.set_temperature(model.val_dataloader())
                model.set_temperature(scaled_model.temperature)
            elif config.sigma_scaling:
                if not isinstance(model.output_layers, UnimodalNormal):
                    raise ValueError(f"sigma_scaling needs the UnicornNet head, which {config.method} does not "
                                     f"have. Run it with sigma_scaling=false.")
                start_time = time.time()
                sigma_scaling(model, model.output_layers, model.train_dataloader(), model.val_dataloader(),
                              hidden_dim=config.sigma_scaling_dim, epochs=config.scaling_epochs, lr=config.lr,
                              weight_decay=config.sigma_scaling_wd)
                print(f"Phase 2 took {(time.time() - start_time) / 60:.1f} minutes")

            # The test uses the weights at the end of training (and calibration)
            trainer.test(model)
            metrics_logger.update(model.test_metrics)
            metrics_logger.write_intermediate(
                f'{config.logger.save_dir}/{config.logger.name}/version_{config.logger.version}', model.test_metrics)
    metrics_logger.write()


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", required=True, help="a YAML file from configs/")
    parser.add_argument("overrides", nargs="*", help="config changes as key=value, e.g. method=SORD")
    args = parser.parse_args()
    cfg = OmegaConf.merge(OmegaConf.load(args.config), OmegaConf.from_dotlist(args.overrides))
    run(Config(OmegaConf.to_container(cfg)))


if __name__ == "__main__":
    main()
