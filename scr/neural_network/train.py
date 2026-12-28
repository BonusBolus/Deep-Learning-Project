"""Trainer for the GNN, used at the bottom of neural.py.

Does not import neural.py: neural.py imports this file, so the model and data are passed in.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm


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

    def fit(self, epochs: int, save_path: Path, live_plot: bool):
        """Train the model. The weights of the best epoch are saved to save_path and loaded at the end.

        The loss plot is saved next to it as <name>_loss.png. With live_plot it is also shown during training.
        """
        save_path.parent.mkdir(parents=True, exist_ok=True)
        train_losses, val_losses = [], []
        best_val, best_epoch = float("inf"), 0

        self.fig, ax = plt.subplots(layout="constrained")
        train_line, = ax.plot([], [], label="train")
        val_line, = ax.plot([], [], label="validation")
        best_marker, = ax.plot([], [], "k*", markersize=10, label="best epoch (saved)")
        ax.set(xlabel="epoch", ylabel="loss (about 1 = predicting no change)", yscale="log", title=save_path.stem)
        ax.xaxis.get_major_locator().set_params(integer=True)
        ax.legend()
        if live_plot:
            plt.show(block=False)

        progress = tqdm(range(1, epochs + 1), desc="Training", unit="epoch", position=0)
        for epoch in progress:
            train_losses.append(self._run_epoch(self.train_loader, update=True, name=f"Epoch {epoch}"))
            val_losses.append(self._run_epoch(self.val_loader))

            if val_losses[-1] < best_val:
                best_val, best_epoch = val_losses[-1], epoch
                torch.save(self.model.state_dict(), save_path)
            progress.set_postfix_str(
                f"train={train_losses[-1]:.4f}, val={val_losses[-1]:.4f}, best={best_val:.4f} (epoch {best_epoch})"
            )

            train_line.set_data(range(1, epoch + 1), train_losses)
            val_line.set_data(range(1, epoch + 1), val_losses)
            best_marker.set_data([best_epoch], [best_val])
            ax.relim()
            ax.autoscale_view()
            if live_plot:
                self.fig.canvas.draw_idle()
                self._refresh_window()

        self.fig.savefig(save_path.with_name(f"{save_path.stem}_loss.png"), dpi=200)
        if not live_plot:
            plt.close(self.fig)

        self.model.load_state_dict(torch.load(save_path))

    def test(self) -> float:
        """Loss on the test set, about 1 = as bad as predicting no change. Only use this once, after fit."""
        return self._run_epoch(self.test_loader)

    # Keep the plot window responsive, does nothing if it was closed
    def _refresh_window(self):
        if plt.fignum_exists(self.fig.number):
            self.fig.canvas.flush_events()

    # Go through a set once, returns the mean loss. Only shows a progress bar if it gets a name
    def _run_epoch(self, loader, update: bool = False, name: str | None = None) -> float:
        total, count = 0.0, 0
        batches = tqdm(loader, desc=name, unit="batch", position=1, leave=False, disable=name is None)
        with torch.set_grad_enabled(update):
            for x, y, edge_index in batches:
                # divide by the typical change per step, otherwise the velocities dominate the loss
                loss = (((self.model(x, edge_index)[:, :4] - y) / self.scale) ** 2).mean()
                if update:
                    self.optimizer.zero_grad()
                    loss.backward()
                    self.optimizer.step()
                total += loss.item() * len(x)
                count += len(x)
                batches.set_postfix_str(f"loss={total / count:.4f}", refresh=False)  # mean so far
                if update:
                    self._refresh_window()
        return total / count
