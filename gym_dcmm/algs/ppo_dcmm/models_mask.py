import torch
import torch.nn as nn


class StateMaskNet(nn.Module):
    """Predicts one keep logit for every normalized state dimension."""

    def __init__(self, input_dim=30, hidden_units=(128, 64), initial_keep_bias=4.0):
        super().__init__()
        layers = []
        in_dim = input_dim
        for out_dim in hidden_units:
            layers.extend((nn.Linear(in_dim, out_dim), nn.ELU()))
            in_dim = out_dim
        output = nn.Linear(in_dim, input_dim)
        nn.init.orthogonal_(output.weight, gain=0.01)
        nn.init.constant_(output.bias, initial_keep_bias)
        layers.append(output)
        self.net = nn.Sequential(*layers)

    def forward(self, state):
        return self.net(state)

    def make_mask(self, state, temperature=1.0, threshold=0.5, hard=True,
                  top_k=None):
        logits = self(state)
        soft_mask = torch.sigmoid(logits / temperature)
        if not hard:
            return soft_mask, soft_mask
        if top_k is None:
            hard_mask = (soft_mask >= threshold).to(soft_mask.dtype)
        else:
            top_k = max(1, min(int(top_k), state.shape[-1]))
            indices = logits.topk(top_k, dim=-1).indices
            hard_mask = torch.zeros_like(soft_mask).scatter_(1, indices, 1.0)
        # Hard in the forward pass, sigmoid gradient in the backward pass.
        ste_mask = hard_mask.detach() - soft_mask.detach() + soft_mask
        return ste_mask, soft_mask
