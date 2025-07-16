import torch
import torch.nn as nn


class TokenDropoutLayer(nn.Module):
    """
    Drops entire tokens by replacing them with a pad_token_id with probability dropout_prob.
    """
    def __init__(self, dropout_prob: float, pad_token_id: int):
        """
        Args:
            dropout_prob (float): Probability of dropping each token.
            pad_token_id (int): ID used to replace dropped tokens.
        """
        super().__init__()
        self.dropout_prob = dropout_prob
        self.pad_token_id = pad_token_id

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        """
        Args:
            input_ids (torch.Tensor): Tensor of shape (batch_size, seq_len),
                                      containing token IDs.

        Returns:
            torch.Tensor: Tensor of the same shape as `input_ids` with 
                          some tokens replaced with `pad_token_id`.
        """
        # If we're not in training mode or dropout probability is 0, do nothing.
        if (not self.training) or self.dropout_prob == 0.0:
            return input_ids

        # Create a dropout mask using Bernoulli distribution
        # mask[i, j] is True if the token i,j is to be dropped.
        mask = torch.rand(input_ids.shape, device=input_ids.device) < self.dropout_prob

        # Replace dropped tokens with the pad_token_id
        dropped_input_ids = input_ids.masked_fill(mask, self.pad_token_id)
        return dropped_input_ids
