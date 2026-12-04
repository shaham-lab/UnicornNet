<h1 align="center">🦄 UnicornNet</h1>

<p align="center">
  <b>Unimodal, Calibrated, and Order-Aware: A Deep Architecture for Reliable Ordinal Regression</b><br>
  Guy Ben Razon, Daniel Bazar, Jonathan Svirsky, Uri Shaham<br>
  <i>Transactions on Machine Learning Research (TMLR), 2026</i>
</p>

<p align="center">
  <a href="https://openreview.net/forum?id=jtCnSIJ3r5"><img src="https://img.shields.io/badge/paper-TMLR%202026-blue" alt="Paper on OpenReview"></a>
  <a href="https://arxiv.org/abs/2612.05653"><img src="https://img.shields.io/badge/arXiv-2612.05653-b31b1b" alt="arXiv"></a>
</p>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/overview_dark.png">
  <img src="assets/overview_light.png" width="100%" alt="UnicornNet overview. An input image goes through a backbone to a location mu and a scale sigma, which define a truncated normal distribution with one bin per class. The bin masses are the class probabilities. Phase 1 trains the model with an optimal transport loss. Phase 2 refits only sigma with the Brier score, which calibrates the probabilities without changing the predictions.">
</picture>

UnicornNet is a deep ordinal regression method with all three properties needed for reliable predictions:

- **Unimodal by construction.** The class probabilities are the bin masses of a truncated normal
  distribution with predicted location μ and scale σ, so they always have a single peak.
- **Order-aware.** The model is trained with an optimal transport loss, so a mistake costs more the
  farther it is from the true class.
- **Calibrated without changing its predictions.** After training, only σ is refitted, with the Brier
  score. μ does not change, so the predictions, the accuracy and the MAE stay the same.

## Results

Averaged over six image datasets (Table 1 of the paper), UnicornNet has the lowest MAE and the lowest ECE,
and all of its outputs are unimodal:

| Method | MAE ↓ | Unimodal (%) ↑ | ECE ↓ |
|---|:---:|:---:|:---:|
| Beckham & Pal (2017) | 0.597 | 100.0 | 0.170 |
| Liu et al. (2019) | 0.515 | 46.7 | 0.227 |
| DLDL (Gao et al., 2017) | 0.582 | 75.2 | 0.317 |
| SORD (Diaz & Marathe, 2019) | 0.532 | 97.5 | 0.102 |
| POM (McCullagh, 1980) | 0.548 | 55.0 | 0.293 |
| UnimodalNet (Cardoso et al., 2023) | 0.553 | 100.0 | 0.305 |
| CORN (Shi et al., 2023) | 0.565 | – | – |
| ORCU (Kim et al., 2025) | 0.508 | 100.0 | 0.095 |
| **UnicornNet** | **0.483** | **100.0** | **0.073** |

## Installation

```bash
git clone https://github.com/shaham-lab/UnicornNet.git
cd UnicornNet
pip install -r requirements.txt
```

Tested with Python 3.9 and PyTorch 2.1.2. Training with `train.py` needs a CUDA GPU.

## Use UnicornNet in your own model

UnicornNet works with any backbone. Add its head, train with the OT loss, then calibrate in one call:

```python
from torch import nn
from unicornnet.layers import UnimodalNormal
from unicornnet.losses import OTLoss
from unicornnet.sigma_scaling import sigma_scaling

head = UnimodalNormal(num_classes=5, input_dim=512)  # 512 = output size of your backbone
model = nn.Sequential(backbone, head)                # outputs the class probabilities

# Phase 1: order-aware training
loss_fn = OTLoss(5)
for x, y in train_loader:                            # y is a class index, 0 to 4
    loss = loss_fn(model(x), y)
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

# Phase 2: calibration. Only the scale head is refitted, so the predictions do not change.
sigma_scaling(model, head, train_loader, val_loader)
```

## Reproducing the paper

Each dataset has a config with the settings of the paper. The quickest start is RetinaMNIST, which
downloads automatically:

```bash
python train.py --config configs/retinamnist.yaml
```

This runs the five trials of the paper. Each trial trains, calibrates and tests the model, and the mean
and std of the metrics are saved in `results/`. Any config value can be changed as `key=value`, for
example `data_root=/path/to/data`.

<details>
<summary><b>Datasets</b></summary>
<br>

Set `data_root` in each config to the folder below. RetinaMNIST is downloaded automatically.

| Dataset | Config | Source | `data_root` |
|---|---|---|---|
| Adience | `adience.yaml` | [Adience](https://talhassner.github.io/home/projects/Adience/Adience-data.html) | the `aligned` folder |
| FG-NET | `fgnet.yaml` | [FG-NET](https://yanweifu.github.io/FG_NET_data/) | a folder with `images/*.JPG` |
| AAF | `aaf.yaml` | [All-Age-Faces](https://github.com/JingchunCheng/All-Age-Faces-Dataset) | the `aligned faces` folder |
| SCUT-FBP5500 | `scutfbp.yaml` | [SCUT-FBP5500](https://github.com/HCIILAB/SCUT-FBP5500-Database-Release) | a folder with `Images/` and `train_test_files/All_labels.txt` |
| EVA | `eva.yaml` | [EVA](https://github.com/kang-gnak/eva-dataset) | a folder with `data/votes.csv` and `images/EVA_together/` |
| RetinaMNIST | `retinamnist.yaml` | [MedMNIST](https://medmnist.com/) | downloaded automatically |
| Fireman | `fireman.yaml` | [CORN repository](https://github.com/Raschka-research-group/corn-ordinal-neuralnet/tree/main/datasets/firemen) | a folder with `fireman_example_balanced_{train,valid,test}.csv` |

Adience uses its five official folds, included in `splits/adience`.

</details>

<details>
<summary><b>Baselines and ablations</b></summary>
<br>

Choose a method with `method`. Every method other than `UNIORD` is run with `sigma_scaling=false`:

```bash
python train.py --config configs/adience.yaml method=SORD sigma_scaling=false
```

| Method | `method` |
|---|---|
| UnicornNet | `UNIORD` (default) |
| UnicornNet with temperature scaling | `UNIORDTempScale`, with `temperature_scaling=true` |
| UnicornNet trained with cross-entropy | `UNIORDCE` |
| Beckham & Pal (2017) | `BeckhamBinomial` |
| Liu et al. (2019) | `Liu` |
| DLDL (Gao et al., 2017) | `DLDL` |
| SORD (Diaz & Marathe, 2019) | `SORD` |
| POM (McCullagh, 1980) | `POM` |
| UnimodalNet (Cardoso et al., 2023) | `UnimodalNetModel` |
| CORN (Shi et al., 2023) | `CornModel` |
| ORCU (Kim et al., 2025) | `ORCUModel` |

</details>

<details>
<summary><b>Results on each dataset</b></summary>
<br>

UnicornNet, mean ± std over five trials, from Table 2 of the paper:

| Dataset | MAE ↓ | QWK ↑ | Unimodal (%) ↑ | ECE ↓ |
|---|:---:|:---:|:---:|:---:|
| Adience | 0.46 ± 0.05 | 0.91 ± 0.02 | 100 | 0.07 ± 0.03 |
| RetinaMNIST | 0.67 ± 0.01 | 0.59 ± 0.01 | 100 | 0.06 ± 0.01 |
| FG-NET | 0.31 ± 0.08 | 0.88 ± 0.01 | 100 | 0.07 ± 0.02 |
| AAF | 0.42 ± 0.01 | 0.85 ± 0.005 | 100 | 0.03 ± 0.01 |
| SCUT-FBP5500 | 0.47 ± 0.02 | 0.85 ± 0.01 | 100 | 0.06 ± 0.02 |
| EVA | 0.57 ± 0.01 | 0.58 ± 0.01 | 100 | 0.08 ± 0.02 |

</details>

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
