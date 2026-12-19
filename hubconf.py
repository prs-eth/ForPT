"""PyTorch Hub entry points: torch.hub.load("prs-eth/ForPT", "forpt"). Needs the LitePT environment."""

from forpt.hub import forpt, forpt_age, forpt_insseg, forpt_semseg, forpt_species

dependencies = ["torch", "numpy", "huggingface_hub"]
