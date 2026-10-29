"""Refresh carried GRU state from a bounded history after optimizer updates.

Only already-consumed inputs are retained. Replaying them changes the state for
the next supervised chunk, without changing loss rows or adding optimizer steps.
"""
from collections import deque

import torch


def validate_state_replay(config, chunks):
    if not isinstance(chunks, int) or isinstance(chunks, bool) or chunks < 0:
        raise ValueError("state replay needs a nonnegative integer chunk count")
    if chunks and (config.rnn != "gru" or any(config.extra.values())):
        raise ValueError("state replay supports plain GRUs without extra branches or dropout")


def _copy_state(state):
    if state is None:
        return None
    features, hidden = state
    return (tuple(value.detach().clone() for value in features),
            [value.detach().clone() for value in hidden])


class ChunkReplay:
    """Retain past chunks and their historical entry states for a plain GRU.

    Call reset at each new sequence batch, remember before its ordinary forward
    pass, and refresh after an optimizer step. Short replay preserves the older
    entry-state approximation; replay from the sequence start is exact for the
    current weights. This is a training operation, never an inference feature.
    """

    def __init__(self, model, chunks):
        validate_state_replay(model.cfg, chunks)
        if not chunks:
            raise ValueError("ChunkReplay needs a positive chunk count")
        self.model = model
        self.history = deque(maxlen=chunks)

    def reset(self):
        self.history.clear()

    def remember(self, inputs, entry_state):
        if inputs.ndim != 3 or not inputs.shape[0] or not inputs.shape[1] or inputs.shape[2] != 112:
            raise ValueError("state replay expects nonempty (batch, time, 112) inputs")
        if self.history and inputs.shape[0] != self.history[-1][0].shape[0]:
            raise ValueError("reset state replay before changing the sequence batch")
        # Copies avoid retaining a full batch through views or observing later buffer reuse.
        self.history.append((inputs.detach().clone(), _copy_state(entry_state)))

    @torch.no_grad()
    def refresh(self):
        if not self.history:
            raise ValueError("state replay has no consumed input history")
        modes = [(module, module.training) for module in self.model.modules()]
        try:
            self.model.eval()
            state = self.history[0][1]
            for inputs, _ in self.history:
                _, state = self.model(inputs, state)
            return _copy_state(state)
        finally:
            for module, mode in modes:
                module.training = mode
