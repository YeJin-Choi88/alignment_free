# losses/alignment.py
import torch

def alignment_l1(restored: torch.Tensor, clean: torch.Tensor) -> torch.Tensor:
    return (restored - clean).abs().mean()