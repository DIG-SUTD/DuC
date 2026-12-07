
"""Model-carrying random walkers for decentralized learning."""

import copy
import random

import torch
from torch import nn


def model_forward(model, x):
    """Perform a forward pass through the model."""

    if isinstance(model, nn.Module):
        return model(x)

    return torch.matmul(x, model).reshape(-1)


def model_optim(dataloader, model, optimizer, loss_func):
    """Perform one pass over the local training dataset."""

    if isinstance(model, nn.Module):
        model.train()
        device = next(model.parameters()).device
    else:
        device = model.device

    for x, y in dataloader:

        x = x.to(device)
        y = y.to(device)

        optimizer.zero_grad(set_to_none=True)

        prediction = model_forward(model, x)

        loss = loss_func(prediction, y)

        loss.backward()

        optimizer.step()

        optimizer.zero_grad(set_to_none=True)


@torch.no_grad()
def model_eval(dataloader, model, loss_func):
    """Evaluate the average loss across data batches."""

    if isinstance(model, nn.Module):
        device = next(model.parameters()).device
        was_training = model.training
        model.eval()
    else:
        device = model.device

    total_loss = 0.0
    num_batches = 0

    try:
        for x, y in dataloader:

            x = x.to(device)
            y = y.to(device)

            prediction = model_forward(model, x)

            total_loss += loss_func(
                prediction, y
            ).item()

            num_batches += 1

    finally:
        if isinstance(model, nn.Module):
            model.train(was_training)

    if num_batches == 0:
        raise ValueError("The dataloader is empty.")

    return total_loss / num_batches


class Walker:
    """A model-carrying random walker.

    Parameters
    ----------
    ID : str
        Unique identifier of the walker.
    starting_node : int
        Initial node of the walker.
    model : torch.Tensor or torch.nn.Module
        Learning model carried by the walker.
    optimizer : torch.optim.Optimizer
        Optimizer associated with the model.
    loss_func : callable
        Loss function for local learning.
    """

    def __init__(
        self,
        ID,
        starting_node,
        model,
        optimizer,
        loss_func
    ):

        self.ID = ID
        self.current = starting_node

        self.model = model
        self.optimizer = optimizer
        self.loss_func = loss_func

        self.loss = []
        self.num_updates = 0

    def optimize(self, G):
        """Update the model using local data."""

        node = G.nodes[self.current]

        local_dataloader = node["dataloader"]

        model_optim(
            local_dataloader,
            self.model,
            self.optimizer,
            self.loss_func
        )

        # Preserve the original synthetic experiment's
        # local model and loss tracking.
        if not isinstance(self.model, nn.Module):

            node["model"] = copy.deepcopy(self.model)

            local_loss = model_eval(
                local_dataloader,
                self.model,
                self.loss_func
            )

            node.setdefault("loss", []).append(
                local_loss
            )

        self.num_updates += 1

    def move(self, G, P=None):
        """Move to a neighboring node."""

        node = G.nodes[self.current]

        neighbors = node["neighbors"]
        weights = node["weights"]

        self.current = random.choices(
            neighbors,
            weights=weights,
            k=1
        )[0]

    def fork(self, ID):
        """Create an independent copy of the walker."""

        model_copy, optimizer_copy = copy.deepcopy(
            (self.model, self.optimizer)
        )

        walker = Walker(
            ID=ID,
            starting_node=self.current,
            model=model_copy,
            optimizer=optimizer_copy,
            loss_func=self.loss_func
        )

        walker.loss = self.loss.copy()

        walker.num_updates = self.num_updates

        return walker

    def update_loss(self, global_dataloader):
        """Record the global model loss."""

        global_loss = model_eval(
            global_dataloader,
            self.model,
            self.loss_func
        )

        self.loss.append(global_loss)

    def update_node_cache(self, G, t):
        """Store a copy of the walker at its current node."""

        node = G.nodes[self.current]

        cached_ID = self.ID + " " + str(t)

        node["RW_cache"] = self.fork(cached_ID)

        node["model"] = node["RW_cache"].model

    def poison(self, G=None):
        """Reset model parameters to zero."""

        with torch.no_grad():

            if isinstance(self.model, nn.Module):

                for param in self.model.parameters():
                    param.zero_()

            else:
                self.model.zero_()

        # Preserve local loss tracking for synthetic models.
        if G is not None and not isinstance(
            self.model, nn.Module
        ):

            node = G.nodes[self.current]

            node["model"] = copy.deepcopy(self.model)

            local_loss = model_eval(
                node["dataloader"],
                self.model,
                self.loss_func
            )

            node.setdefault("loss", []).append(
                local_loss
            )
