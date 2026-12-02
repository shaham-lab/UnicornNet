"""Phase 2 of UnicornNet: calibration by refitting only the scale head (Algorithm 2 of the paper).

A new scale head replaces the one from Phase 1 and is trained with the Brier score
(criterion 'mse', mean squared error to the one-hot label) or with cross-entropy (criterion 'ce').
The backbone and the location head mu are not updated, and the model is in eval mode (set in train.py),
so the BatchNorm statistics are fixed too. The predicted class (the bin of mu), and therefore the
accuracy and the MAE, do not change. The head with the lowest validation ECE is kept.

The new head is Linear(ordinal_input_dim, sigma_scaling_dim) -> Linear(sigma_scaling_dim, 1) -> Softplus.
Only the second Linear layer is trained, and the first one keeps its random initialization, as in
the experiments of the paper. Its sigma_scaling_dim + 1 weights are the "learned parameters" of
the calibration table in the appendix.
"""
import copy

import torch
from torch import nn, optim
from torch.nn import functional as F
from tqdm import trange

from unicornnet.metrics import ECE


def to_cuda(x):
    return x.cuda() if hasattr(x, 'cuda') else tuple(t.cuda() for t in x)


def sigma_scaling(model, config):
    criterion = nn.MSELoss().cuda() if config.criterion == 'mse' else nn.CrossEntropyLoss().cuda()

    def targets(labels):
        if config.criterion == 'mse':
            return F.one_hot(labels.to(torch.int64), num_classes=config.num_classes).cuda().float()
        return labels.type(torch.LongTensor).cuda()

    model.output_layers.sigma = nn.Sequential(
        nn.Linear(config.ordinal_input_dim, config.sigma_scaling_dim),
        nn.Linear(config.sigma_scaling_dim, 1),
        nn.Softplus()
    )
    model = model.cuda()
    params_to_optimize = list(model.output_layers.sigma[1].parameters()) + \
        list(model.output_layers.sigma[2].parameters())
    optimizer = optim.Adam(params_to_optimize, lr=config.lr, weight_decay=config.sigma_scaling_wd)
    train_loader = model.train_dataloader()
    val_loader = model.val_dataloader()

    best_ece = float('inf')
    best_sigma_nn = None
    print('Starting sigma scaling')
    t = trange(config.scaling_epochs, leave=True)
    for _ in t:
        sum_train_losses, num_train_batches = 0.0, 0
        for batch in train_loader:
            input, labels = to_cuda(batch["image"]), batch["label"].cuda()
            target = targets(labels)

            def closure():
                optimizer.zero_grad()
                preds, _, _ = model(input, get_outputs=True)
                loss = criterion(preds, target)
                loss.backward()
                return loss

            loss = optimizer.step(closure)
            sum_train_losses += loss.item()
            num_train_batches += 1

        sum_val_losses, num_val_batches, ece = 0.0, 0, ECE()
        with torch.no_grad():
            for batch in val_loader:
                input, labels = to_cuda(batch["image"]), batch["label"].cuda()
                preds = model(input)
                sum_val_losses += criterion(preds, targets(labels)).item()
                num_val_batches += 1
                ece.update(preds, labels)

        val_ece = ece.compute()
        if val_ece < best_ece:
            best_ece = val_ece
            best_sigma_nn = copy.deepcopy(model.output_layers.sigma)
        t.set_description("Train Loss: {:.4f}, Valid Loss: {:.4f}, Valid ECE: {:.4f}".format(
            sum_train_losses / num_train_batches, sum_val_losses / num_val_batches, val_ece))

    print(f'Best validation ECE: {best_ece:.4f}')
    model.output_layers.sigma = best_sigma_nn
    print('Finished sigma scaling')
