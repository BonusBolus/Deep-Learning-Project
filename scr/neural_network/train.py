"""Trainer for the GNN, used at the bottom of neural.py.

Does not import neural.py: neural.py imports this file, so the model and data are passed in.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader


### Function to split by system: steps (and perturbed runs) of one system are too alike to be in two sets
def split_systems(data: pd.DataFrame, seed: int, train_fraction: float, val_fraction: float) -> list[pd.DataFrame]:
    """Returns the train, validation and test part. The test set is what the two fractions leave over."""
    systems = np.random.default_rng(seed).permutation(data["system"].unique()) #random order/shuffle
    n_train = int(train_fraction * len(systems)) #size of train set
    n_val = int(val_fraction * len(systems)) #size of validation set
    parts = np.split(systems, [n_train, n_train + n_val]) #split the set
    assert all(len(part) for part in parts), "too few systems for a train, validation and test set" #check not empty
    return [data[data["system"].isin(part)] for part in parts] #[train, validation, test].


### --- class to train and test a model on one-step pairs --- ###
class Trainer:

    def __init__(self, model, train, val, test, collate, batch_size: int, learning_rate: float):
        
        self.model = model #GNN
        
        self.optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)

        self.train_loader = DataLoader(train, batch_size, shuffle=True, collate_fn=collate)
        self.val_loader = DataLoader(val, batch_size, collate_fn=collate)
        self.test_loader = DataLoader(test, batch_size, collate_fn=collate)

        # typical change per step, from the training set only, std to 1
        self.scale = torch.cat([y - x[:, :4] for x, y in train.pairs]).std(dim=0)

    def fit(self, epochs: int, save_path: Path):
        
        """Train the model. The weights of the best epoch are saved to save_path and loaded at the end."""
        best_val = float("inf")
        
        for epoch in range(epochs):
            train_loss = self._run_epoch(self.train_loader, update=True)
            val_loss = self._run_epoch(self.val_loader)
            print(f"Epoch {epoch + 1:>3} | train {train_loss:.4f} | validation {val_loss:.4f}")
            if val_loss < best_val:
                best_val = val_loss
                torch.save(self.model.state_dict(), save_path)

        self.model.load_state_dict(torch.load(save_path))

    def test(self) -> float:
        """Loss on the test set, about 1 = as bad as predicting no change. Only use this once, after fit."""
        return self._run_epoch(self.test_loader)

    # Go through a set once, returns the mean loss
    def _run_epoch(self, loader, update: bool = False) -> float:
        total, count = 0.0, 0
        with torch.set_grad_enabled(update):
            for x, y, edge_index in loader:
                # divide by the typical change per step, otherwise the velocities dominate the loss
                loss = (((self.model(x, edge_index)[:, :4] - y) / self.scale) ** 2).mean()
                if update:
                    self.optimizer.zero_grad()
                    loss.backward()
                    self.optimizer.step()
                total += loss.item() * len(x)
                count += len(x)
        return total / count
