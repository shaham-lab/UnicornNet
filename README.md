# UnicornNet: Unimodal, Calibrated, and Order-Aware Ordinal Regression

Official code for the paper

**Unimodal, Calibrated, and Order-Aware: A Deep Architecture for Reliable Ordinal Regression**<br>
Guy Ben Razon, Daniel Bazar, Jonathan Svirsky, Uri Shaham<br>
*Transactions on Machine Learning Research (TMLR), 2026*<br>
[OpenReview](https://openreview.net/forum?id=jtCnSIJ3r5)

In ordinal regression the classes have a natural order, as in age groups, disease grades or ratings.
UnicornNet outputs a unimodal distribution over the classes by construction, is trained with an
optimal transport (OT) loss that accounts for the order of the classes, and is then calibrated
without changing its predictions.

<p align="center"><img src="assets/unimodal_head.png" width="480"></p>

The network maps an input to a location μ and a scale σ of a truncated normal distribution on [-1, 1].
The interval is divided into k equal bins, one per class, and the probability of each class is the
mass of the distribution in its bin. The predicted class is the bin that contains μ.

Training has two phases:

1. **OT training.** The backbone and both heads are trained with the OT loss, the expected cost
   |i - j| / k between the predicted class j and the true class i.
2. **Calibration.** A new scale head σ is trained with the Brier score, while the backbone and μ are
   kept fixed. Since the predicted class depends only on μ, the accuracy and the MAE stay the same.

## Installation

```bash
git clone https://github.com/shaham-lab/UnicornNet.git
cd UnicornNet
pip install -r requirements.txt
```

The code needs a CUDA GPU. It was tested with Python 3.9, PyTorch 2.1.2 and PyTorch Lightning 1.8.4.

## Data

Download each dataset and place it under `data/` as listed below, or set `data_root` in its config.
RetinaMNIST is downloaded automatically.

| Dataset | Config | Source | Contents of `data_root` |
|---|---|---|---|
| Adience | `adience.yaml` | [Adience](https://talhassner.github.io/home/projects/Adience/Adience-data.html) | the `aligned` folder |
| FG-NET | `fgnet.yaml` | [FG-NET](https://yanweifu.github.io/FG_NET_data/) | `images/*.JPG` |
| AAF | `aaf.yaml` | [All-Age-Faces](https://github.com/JingchunCheng/All-Age-Faces-Dataset) | the images of the `aligned faces` folder |
| SCUT-FBP5500 | `scutfbp.yaml` | [SCUT-FBP5500](https://github.com/HCIILAB/SCUT-FBP5500-Database-Release) | `Images/`, `train_test_files/All_labels.txt` |
| EVA | `eva.yaml` | [EVA](https://github.com/kang-gnak/eva-dataset) | `data/votes.csv`, `images/EVA_together/` |
| RetinaMNIST | `retinamnist.yaml` | [MedMNIST](https://medmnist.com/) | downloaded automatically |
| Fireman | `fireman.yaml` | [CORN repository](https://github.com/Raschka-research-group/corn-ordinal-neuralnet/tree/main/datasets/firemen) | `fireman_example_balanced_{train,valid,test}.csv` |

Adience is evaluated on its five official folds, which are included in `splits/adience`.
RetinaMNIST and Fireman have fixed splits. The other datasets are split at random, with a
different split in each of the five trials.

## Training and evaluation

```bash
python train.py --config configs/retinamnist.yaml
```

This runs the five trials of the paper, each with OT training, calibration and a test. The test
metrics of every trial, with their mean and standard deviation, are written to
`results/retinamnist/UNIORDMedMNISTOrdinal/test_results_<time>.txt`, next to the TensorBoard logs
and the checkpoints of each trial.

Any config value can be changed on the command line as `key=value`, for example
`data_root=/path/to/data` or `data_splits=1`.

### Baselines and ablations

Each method of the paper is selected with `method`. Only UnicornNet has a scale head to calibrate,
so all other methods are run with `sigma_scaling=false`:

```bash
python train.py --config configs/adience.yaml method=SORD sigma_scaling=false
```

| Method | Options |
|---|---|
| UnicornNet | `method=UNIORD` (default) |
| UnicornNet with temperature scaling | `method=UNIORDTempScale sigma_scaling=false temperature_scaling=true` |
| UnicornNet trained with cross-entropy | `method=UNIORDCE sigma_scaling=false` |
| Beckham & Pal (2017) | `method=BeckhamBinomial sigma_scaling=false` |
| Liu et al. (2019) | `method=Liu sigma_scaling=false` |
| DLDL (Gao et al., 2017) | `method=DLDL sigma_scaling=false` |
| SORD (Diaz & Marathe, 2019) | `method=SORD sigma_scaling=false` |
| POM (McCullagh, 1980) | `method=POM sigma_scaling=false` |
| UnimodalNet (Cardoso et al., 2023) | `method=UnimodalNetModel sigma_scaling=false` |
| CORN (Shi et al., 2023) | `method=CornModel sigma_scaling=false` |
| ORCU (Kim et al., 2025) | `method=ORCUModel sigma_scaling=false` |

## Results

UnicornNet on the six image benchmarks (mean ± std over five trials, from Table 2 of the paper):

| Dataset | MAE ↓ | QWK ↑ | % Unimodal ↑ | ECE ↓ |
|---|---|---|---|---|
| Adience | 0.46 ± 0.05 | 0.91 ± 0.02 | 100 | 0.07 ± 0.03 |
| RetinaMNIST | 0.67 ± 0.01 | 0.59 ± 0.01 | 100 | 0.06 ± 0.01 |
| FG-NET | 0.31 ± 0.08 | 0.88 ± 0.01 | 100 | 0.07 ± 0.02 |
| AAF | 0.42 ± 0.01 | 0.85 ± 0.005 | 100 | 0.03 ± 0.01 |
| SCUT-FBP5500 | 0.47 ± 0.02 | 0.85 ± 0.01 | 100 | 0.06 ± 0.02 |
| EVA | 0.57 ± 0.01 | 0.58 ± 0.01 | 100 | 0.08 ± 0.02 |

## Code structure

```
train.py                  OT training, calibration and test for every trial of a config
configs/                  one config per dataset, with the settings of the paper
unicornnet/
  layers.py               output heads (UnimodalNormal is the UnicornNet head)
  losses.py               the OT loss and the losses of the baselines
  models.py               methods, each an output head with a loss (UNIORD is UnicornNet)
  lightning_modules.py    training loop and metrics, and one module per dataset (backbone, augmentations, splits)
  datasets.py             dataset readers
  sigma_scaling.py        calibration of the scale head
  temperature_scaling.py  temperature scaling, for the ablation
  metrics.py              MAE, accuracy, unimodality, ECE and the other metrics
splits/adience/           the official Adience folds
```

A model combines a method from `models.py` with a dataset module from `lightning_modules.py`, so a
new method or dataset only needs a new class in one of the two files.

## Citation

```bibtex
@article{benrazon2026unicornnet,
  title   = {Unimodal, Calibrated, and Order-Aware: A Deep Architecture for Reliable Ordinal Regression},
  author  = {Ben Razon, Guy and Bazar, Daniel and Svirsky, Jonathan and Shaham, Uri},
  journal = {Transactions on Machine Learning Research},
  issn    = {2835-8856},
  year    = {2026},
  url     = {https://openreview.net/forum?id=jtCnSIJ3r5}
}
```

## License

MIT, see [LICENSE](LICENSE). Code adapted from other projects is listed in
[THIRD_PARTY_LICENSES.md](THIRD_PARTY_LICENSES.md).
