"""PyTorch Hub entry points: torch.hub.load("prs-eth/ForPT", "forpt"). Needs the LitePT environment."""

from forpt.hub import forpt

dependencies = ["torch", "numpy", "huggingface_hub"]
