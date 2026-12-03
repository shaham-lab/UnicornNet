"""Phase 2 of UnicornNet: calibration by refitting only the scale head (Algorithm 2 of the paper).

A new scale head replaces the one from Phase 1 and is trained with the Brier score, the mean squared
error between the predicted probabilities and the one-hot label. Nothing else is updated, and the model
is put in eval mode, so the BatchNorm statistics of the backbone are fixed too. The location mu, and with
it the predicted class, the accuracy and the MAE, do not change. The head with the lowest validation ECE
is kept.

The new head is Linear(input_dim, hidden_dim) -> Linear(hidden_dim, 1) -> Softplus. Only the second
Linear layer is trained, and the first one keeps its random initialization, as in the experiments of the
paper. Its hidden_dim + 1 weights are the "learned parameters" of the calibration table in the appendix.
"""
import copy

import torch
from torch import nn, optim
from torch.nn import functional as F
from tqdm import trange

from unicornnet.metrics import ECE


def to_device(batch, device):
    """Splits a batch into input and label. A batch is an (input, label) pair, or a dict with the keys
    'image' and 'label' as in this repository."""
    x, y = (batch['image'], batch['label']) if isinstance(batch, dict) else batch
    x = x.to(device) if torch.is_tensor(x) else tuple(t.to(device) for t in x)
    return x, y.to(device)


def sigma_scaling(model, head, train_loader, val_loader, hidden_dim=250, epochs=100, lr=1e-4, weight_decay=1e-3):
    """Calibrates a trained UnicornNet in place and returns the best validation ECE.

    model: the trained network, which maps an input to the class probabilities of its UnicornNet head.
    head: the UnimodalNormal head of the model, whose scale head is replaced.
    train_loader: the data the new scale head is trained on (the training set in the paper).
    val_loader: the data on which the head with the lowest ECE is chosen.
    The values used for each dataset of the paper are in configs/ (sigma_scaling_dim, scaling_epochs, lr
    and sigma_scaling_wd).
    """
    device = next(model.parameters()).device
    model.eval()
    head.sigma = nn.Sequential(
        nn.Linear(head.mu_output[0].in_features, hidden_dim),
        nn.Linear(hidden_dim, 1),
        nn.Softplus()
    ).to(device)
    optimizer = optim.Adam(head.sigma[1].parameters(), lr=lr, weight_decay=weight_decay)

    def brier_score(probs, y):
        return F.mse_loss(probs, F.one_hot(y.long(), num_classes=head.num_classes).float())

    best_ece, best_sigma = float('inf'), None
    progress = trange(epochs, leave=True)
    for _ in progress:
        train_loss, num_train_batches = 0.0, 0
        for batch in train_loader:
            x, y = to_device(batch, device)

            def closure():
                optimizer.zero_grad()
                loss = brier_score(model(x), y)
                loss.backward()
                return loss

            train_loss += optimizer.step(closure).item()
            num_train_batches += 1

        val_loss, num_val_batches, ece = 0.0, 0, ECE()
        with torch.no_grad():
            for batch in val_loader:
                x, y = to_device(batch, device)
                probs = model(x)
                val_loss += brier_score(probs, y).item()
                num_val_batches += 1
                ece.update(probs, y)
        val_ece = ece.compute().item()
        if val_ece < best_ece:
            best_ece, best_sigma = val_ece, copy.deepcopy(head.sigma)
        progress.set_description(f'Train loss: {train_loss / num_train_batches:.4f}, '
                                 f'valid loss: {val_loss / num_val_batches:.4f}, valid ECE: {val_ece:.4f}')

    head.sigma = best_sigma
    print(f'Best validation ECE: {best_ece:.4f}')
    return best_ece
