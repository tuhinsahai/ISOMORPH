"""Channel-independent PatchTST (Nie et al., 2023).
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class PatchTSTConfig:
    L: int = 512
    H: int = 30
    patch_len: int = 16
    stride: int = 8
    d_model: int = 128
    n_heads: int = 4
    n_layers: int = 3
    d_ff: int = 256
    dropout: float = 0.2
    revin: bool = True
    revin_eps: float = 1e-5

    @property
    def num_patches(self) -> int:
        return math.floor((self.L - self.patch_len) / self.stride) + 1


class _RevIN(nn.Module):
    def __init__(self, eps: float = 1e-5):
        super().__init__()
        self.eps = eps
        self._mean = None
        self._std = None

    def normalize(self, x: torch.Tensor) -> torch.Tensor:
        self._mean = x.mean(dim=-1, keepdim=True)
        self._std = x.std(dim=-1, keepdim=True).clamp_min(self.eps)
        return (x - self._mean) / self._std

    def denormalize(self, y: torch.Tensor) -> torch.Tensor:
        return y * self._std + self._mean


class _PatchEmbed(nn.Module):
    def __init__(self, patch_len: int, stride: int, d_model: int):
        super().__init__()
        self.patch_len = patch_len
        self.stride = stride
        self.proj = nn.Linear(patch_len, d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        patches = x.unfold(dimension=-1,
                           size=self.patch_len,
                           step=self.stride)
        return self.proj(patches)


class PatchTST(nn.Module):
    def __init__(self, cfg: PatchTSTConfig):
        super().__init__()
        self.cfg = cfg
        self.revin = _RevIN(eps=cfg.revin_eps) if cfg.revin else None
        self.embed = _PatchEmbed(cfg.patch_len, cfg.stride, cfg.d_model)
        self.pos = nn.Parameter(torch.zeros(1, cfg.num_patches, cfg.d_model))
        nn.init.trunc_normal_(self.pos, std=0.02)

        enc_layer = nn.TransformerEncoderLayer(
            d_model=cfg.d_model, nhead=cfg.n_heads,
            dim_feedforward=cfg.d_ff, dropout=cfg.dropout,
            activation="gelu", batch_first=True, norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=cfg.n_layers)
        self.norm = nn.LayerNorm(cfg.d_model)
        self.head = nn.Linear(cfg.num_patches * cfg.d_model, cfg.H)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.revin is not None:
            x = self.revin.normalize(x)
        h = self.embed(x)
        h = h + self.pos
        h = self.encoder(h)
        h = self.norm(h)
        h = h.flatten(1)
        y = self.head(h)
        if self.revin is not None:
            y = self.revin.denormalize(y)
        return y


def build_train_pairs(
    D_train: np.ndarray,
    L: int, H: int,
    stride: int = 1,
) -> tuple[np.ndarray, np.ndarray]:
    T, C = D_train.shape
    starts = list(range(0, T - L - H + 1, stride))
    n_W = len(starts)
    X = np.empty((n_W * C, L), dtype=np.float32)
    Y = np.empty((n_W * C, H), dtype=np.float32)
    for wi, t in enumerate(starts):
        ctx = D_train[t:t + L, :]
        tgt = D_train[t + L:t + L + H, :]
        for j in range(C):
            X[wi * C + j] = ctx[:, j]
            Y[wi * C + j] = tgt[:, j]
    return X, Y


def train_patchtst(
    model: PatchTST,
    D_train: np.ndarray,
    D_val: np.ndarray,
    *,
    device: torch.device,
    epochs: int = 50,
    batch_size: int = 128,
    lr: float = 1e-3,
    weight_decay: float = 1e-4,
    train_stride: int = 8,
    val_stride: int = 30,
    patience: int = 8,
    log_every: int = 50,
) -> dict:
    import time as _time
    L, H = model.cfg.L, model.cfg.H
    X_tr, Y_tr = build_train_pairs(D_train, L, H, stride=train_stride)
    X_va, Y_va = build_train_pairs(D_val,   L, H, stride=val_stride)
    print(f"  train pairs: {X_tr.shape[0]:,}  val pairs: {X_va.shape[0]:,}",
          flush=True)

    X_tr_t = torch.from_numpy(X_tr)
    Y_tr_t = torch.from_numpy(Y_tr)
    X_va_t = torch.from_numpy(X_va).to(device)
    Y_va_t = torch.from_numpy(Y_va).to(device)

    model.to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr,
                            weight_decay=weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt, T_max=epochs, eta_min=lr * 0.01)

    best_val = float("inf")
    best_state = None
    best_epoch = -1
    bad = 0
    history = []

    for epoch in range(epochs):
        model.train()
        perm = torch.randperm(X_tr_t.shape[0])
        t0 = _time.time()
        running = 0.0
        n_seen = 0
        for b0 in range(0, X_tr_t.shape[0], batch_size):
            idx = perm[b0:b0 + batch_size]
            xb = X_tr_t[idx].to(device, non_blocking=True)
            yb = Y_tr_t[idx].to(device, non_blocking=True)
            y_hat = model(xb)
            loss = F.mse_loss(y_hat, yb)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            running += loss.item() * xb.shape[0]
            n_seen += xb.shape[0]
        sched.step()
        train_mse = running / max(n_seen, 1)

        model.eval()
        with torch.no_grad():
            preds = []
            for b0 in range(0, X_va_t.shape[0], batch_size):
                preds.append(model(X_va_t[b0:b0 + batch_size]))
            val_pred = torch.cat(preds, dim=0)
            val_mae = (val_pred - Y_va_t).abs().mean().item()

        dt = _time.time() - t0
        history.append({"epoch": epoch, "train_mse": train_mse,
                        "val_mae": val_mae, "sec": dt})
        print(f"  epoch {epoch:3d}  train_mse={train_mse:.4f}  "
              f"val_mae={val_mae:.4f}  lr={sched.get_last_lr()[0]:.2e}  "
              f"[{dt:.1f}s]", flush=True)

        if val_mae < best_val - 1e-4:
            best_val = val_mae
            best_state = {k: v.detach().cpu().clone()
                          for k, v in model.state_dict().items()}
            best_epoch = epoch
            bad = 0
        else:
            bad += 1
            if bad >= patience:
                print(f"  early stop at epoch {epoch} "
                      f"(best@{best_epoch}, val_mae={best_val:.4f})",
                      flush=True)
                break

    if best_state is not None:
        model.load_state_dict(best_state)
    return {"best_val_mae": best_val, "best_epoch": best_epoch,
            "history": history}


@torch.no_grad()
def predict_rolling_origin(
    model: PatchTST,
    D: np.ndarray,
    window_starts: list[int],
    L: int, H: int,
    device: torch.device,
    batch_size: int = 256,
) -> np.ndarray:
    model.eval().to(device)
    n_W = len(window_starts)
    C = D.shape[1]
    y_pred = np.zeros((n_W, H, C), dtype=np.float32)

    X = np.empty((n_W * C, L), dtype=np.float32)
    for wi, t in enumerate(window_starts):
        ctx = D[t - L:t, :]
        for j in range(C):
            X[wi * C + j] = ctx[:, j]
    Xt = torch.from_numpy(X)

    preds = []
    for b0 in range(0, Xt.shape[0], batch_size):
        xb = Xt[b0:b0 + batch_size].to(device)
        preds.append(model(xb).cpu().numpy())
    P = np.concatenate(preds, axis=0)
    for wi in range(n_W):
        y_pred[wi] = P[wi * C:(wi + 1) * C].T
    return y_pred


def collect_y_true(D: np.ndarray, window_starts: list[int],
                   H: int) -> np.ndarray:
    n_W, C = len(window_starts), D.shape[1]
    y = np.zeros((n_W, H, C), dtype=np.float32)
    for wi, t in enumerate(window_starts):
        y[wi] = D[t:t + H]
    return y
