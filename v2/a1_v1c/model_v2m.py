"""V2M v1 model: small causal CNN with frame pitch + voicing + onset + offset heads.

Causal (sees only the past), so the algorithmic lookahead is 0 frames: latency is one 10 ms
frame plus the 32 ms analysis window. Catalog target: <= 30 ms latency, 2-15M params.
Input  : log-mel (B, 96, T) at 100 fps, per-utterance normalised.
Outputs: pitch logits (B, T, 193) over 50-cent bins from 65 Hz, voicing/onset/offset logits (B, T).
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

FMIN = 65.0            # C2
BINS_PER_OCT = 48      # 50-cent bins
NBINS = 193            # 65 Hz .. ~1060 Hz


def bin_to_hz(idx):
    return FMIN * (2.0 ** (idx / BINS_PER_OCT))


def hz_to_bin(hz):
    return BINS_PER_OCT * math.log2(hz / FMIN)


class CausalConv1d(nn.Module):
    """Conv1d that only sees the past (left padding)."""

    def __init__(self, cin, cout, k=5, dilation=1):
        super().__init__()
        self.pad = (k - 1) * dilation
        self.conv = nn.Conv1d(cin, cout, k, dilation=dilation)

    def forward(self, x):
        if self.pad:
            x = F.pad(x, (self.pad, 0))
        return self.conv(x)


class ChanLN(nn.Module):
    """Normalise over channels per frame (causal-safe, unlike GroupNorm over time)."""

    def __init__(self, c):
        super().__init__()
        self.ln = nn.LayerNorm(c)

    def forward(self, x):                       # (B, C, T)
        return self.ln(x.transpose(1, 2)).transpose(1, 2)


class Block(nn.Module):
    def __init__(self, ch, k, dil):
        super().__init__()
        self.c1 = CausalConv1d(ch, ch, k, dil)
        self.n1 = ChanLN(ch)
        self.c2 = CausalConv1d(ch, ch, 3, 1)
        self.n2 = ChanLN(ch)

    def forward(self, x):
        y = F.gelu(self.n1(self.c1(x)))
        y = self.n2(self.c2(y))
        return F.gelu(x + y)


class V2MModel(nn.Module):
    def __init__(self, n_mels=96, ch=256, n_blocks=4, n_bins=NBINS):
        super().__init__()
        self.stem = CausalConv1d(n_mels, ch, 5)
        self.sn = ChanLN(ch)
        self.blocks = nn.ModuleList(
            [Block(ch, 5 if i % 2 == 0 else 3, 2 ** i) for i in range(n_blocks)])
        self.pitch = nn.Sequential(CausalConv1d(ch, ch, 1), nn.GELU(), nn.Conv1d(ch, n_bins, 1))
        self.voice = nn.Conv1d(ch, 1, 1)
        self.onset = nn.Conv1d(ch, 1, 1)
        self.offset = nn.Conv1d(ch, 1, 1)
        self.n_bins = n_bins

    def forward(self, mel):                     # mel (B, n_mels, T)
        x = F.gelu(self.sn(self.stem(mel)))
        for b in self.blocks:
            x = b(x)
        p = self.pitch(x).transpose(1, 2)        # (B, T, n_bins)
        v = self.voice(x).squeeze(1)             # (B, T)
        on = self.onset(x).squeeze(1)
        off = self.offset(x).squeeze(1)
        return p, v, on, off


def count_params(model):
    return sum(p.numel() for p in model.parameters())
