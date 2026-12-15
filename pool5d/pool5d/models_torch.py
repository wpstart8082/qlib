"""PyTorch 模型：MLP（全部特征）、ALSTM / GRU（20 个精选特征的 20 日窗口）。

网络结构与默认超参照 qlib examples/benchmarks 里 MLP / ALSTM / GRU 的 Alpha158 配置：
  MLP    Dropout(0.05) → [Linear → BatchNorm → LeakyReLU] × 隐层(256) → Dropout(0.05) → Linear；
         Adam lr 2e-3、weight_decay 2e-4、批 8192，最多 1300 轮（约等于 qlib 的 8000 步），
         每 3 轮评估一次，连续 50 次评估不提升即停
  ALSTM  Linear → Tanh → GRU(64×2)，注意力加权求和与末步隐状态拼接后 → Linear
  GRU    GRU(64×2)，取末步隐状态 → Linear
         两者都是 Adam lr 1e-3、批 800、最多 200 轮、每轮评估、10 轮不提升即停、梯度按值截断到 ±3

与 qlib 的差别：特征标准化用"训练集逐特征 z-score、截断到 ±3、缺失填 0"（qlib 用 RobustZScoreNorm 或截面 z-score）。
统计量在每个训练窗口内重新拟合并随模型保存，推理时直接用，不需要回填历史。只在 CPU 上训练，线程数取 n_jobs。

本模块按需导入（models.make_model 遇到 mlp / alstm / gru 时才加载），不用深度模型的项目不需要装 torch。
"""

from __future__ import annotations

import copy
from typing import Optional

import numpy as np
import torch
import torch.nn as nn

from .dataset import is_binary_target
from .models import REGISTRY, BaseModel

PRED_BATCH = 8192


# ---------------------------------------------------------------- 网络（模块级定义，模型文件才能被 pickle 保存）


class MLPNet(nn.Module):
    """与 qlib.contrib.model.pytorch_nn.Net 相同的结构。"""

    def __init__(self, input_dim: int, hidden=(256,), dropout: float = 0.05):
        super().__init__()
        layers: list[nn.Module] = [nn.Dropout(dropout)]
        width = input_dim
        for h in hidden:
            layers += [nn.Linear(width, h), nn.BatchNorm1d(h), nn.LeakyReLU(negative_slope=0.1)]
            width = h
        layers += [nn.Dropout(dropout), nn.Linear(width, 1)]
        self.net = nn.Sequential(*layers)
        for m in self.net.modules():
            if isinstance(m, nn.Linear):
                nn.init.kaiming_normal_(m.weight, a=0.1, mode="fan_in", nonlinearity="leaky_relu")

    def forward(self, x):                       # [N, F]
        return self.net(x)[..., 0]


class ALSTMNet(nn.Module):
    """与 qlib.contrib.model.pytorch_alstm_ts.ALSTMModel 相同的结构。"""

    def __init__(self, d_feat: int, hidden_size: int = 64, num_layers: int = 2, dropout: float = 0.0, rnn_type: str = "GRU"):
        super().__init__()
        self.fc_in = nn.Linear(d_feat, hidden_size)
        self.rnn = getattr(nn, rnn_type.upper())(hidden_size, hidden_size, num_layers, batch_first=True, dropout=dropout)
        self.fc_out = nn.Linear(hidden_size * 2, 1)
        self.att = nn.Sequential(
            nn.Linear(hidden_size, hidden_size // 2), nn.Dropout(dropout), nn.Tanh(),
            nn.Linear(hidden_size // 2, 1, bias=False), nn.Softmax(dim=1),
        )

    def forward(self, x):                       # [N, T, F]
        out, _ = self.rnn(torch.tanh(self.fc_in(x)))
        att = self.att(out)                     # [N, T, 1]
        return self.fc_out(torch.cat([out[:, -1, :], (out * att).sum(dim=1)], dim=1))[..., 0]


class GRUNet(nn.Module):
    """与 qlib.contrib.model.pytorch_gru_ts.GRUModel 相同的结构。"""

    def __init__(self, d_feat: int, hidden_size: int = 64, num_layers: int = 2, dropout: float = 0.0):
        super().__init__()
        self.rnn = nn.GRU(d_feat, hidden_size, num_layers, batch_first=True, dropout=dropout)
        self.fc_out = nn.Linear(hidden_size, 1)

    def forward(self, x):                       # [N, T, F]
        out, _ = self.rnn(x)
        return self.fc_out(out[:, -1, :])[..., 0]


# ---------------------------------------------------------------- 训练框架


class TorchBase(BaseModel):
    """PyTorch 模型的公共部分：标准化、训练循环（按早停集损失早停）、预测。"""

    default_window = 0        # 序列模型的窗口长度；>0 时 X 是 [样本数, 窗口, 特征数]

    def __init__(self, seed=0, n_jobs=4, target="rank", lr=1e-3, weight_decay=0.0, batch_size=800, max_epochs=200,
                 eval_every=1, early_stop=10, grad_clip: Optional[float] = 3.0, clip_std: float = 3.0, **params):
        super().__init__(seed=seed, n_jobs=n_jobs, **params)
        self.target = target
        self.lr = float(lr)
        self.weight_decay = float(weight_decay)
        self.batch_size = int(batch_size)
        self.max_epochs = int(max_epochs)
        self.eval_every = int(eval_every)
        self.early_stop = int(early_stop)
        self.grad_clip = None if grad_clip is None else float(grad_clip)
        self.clip_std = float(clip_std)
        self.center = self.scale = None
        self.net: Optional[nn.Module] = None

    # ---- 标准化：统计量只在训练集上拟合
    def _standardize(self, X: np.ndarray, fit: bool = False) -> np.ndarray:
        x = np.asarray(X, dtype=np.float32)
        flat = x.reshape(-1, x.shape[-1])
        if fit:
            finite = np.isfinite(flat)
            cnt = finite.sum(axis=0)
            mean = np.where(finite, flat, 0.0).sum(axis=0) / np.maximum(cnt, 1)
            diff = np.where(finite, flat - mean, 0.0)
            std = np.sqrt((diff ** 2).sum(axis=0) / np.maximum(cnt - 1, 1))
            self.center = mean.astype(np.float32)
            self.scale = np.where((cnt > 1) & (std > 1e-8), std, 1.0).astype(np.float32)
        z = (flat - self.center) / self.scale
        z = np.clip(np.nan_to_num(z, nan=0.0, posinf=0.0, neginf=0.0), -self.clip_std, self.clip_std)
        return z.reshape(x.shape)

    def _build(self, shape: tuple) -> nn.Module:
        raise NotImplementedError

    @staticmethod
    def _loss(pred, y, w, binary: bool):
        if binary:
            return nn.functional.binary_cross_entropy_with_logits(pred, y, weight=w)
        loss = (pred - y) ** 2
        return loss.mean() if w is None else (loss * w).mean()

    def _eval_loss(self, tx, ty, binary: bool) -> float:
        self.net.eval()
        total, n = 0.0, 0
        with torch.no_grad():
            for i in range(0, len(ty), PRED_BATCH):
                bs = min(PRED_BATCH, len(ty) - i)
                total += float(self._loss(self.net(tx[i : i + bs]).reshape(-1), ty[i : i + bs], None, binary)) * bs
                n += bs
        return total / max(n, 1)

    def _fit(self, X, y, X_valid, y_valid, sample_weight) -> dict:
        torch.manual_seed(self.seed)
        z, zv = self._standardize(X, fit=True), self._standardize(X_valid)
        tx, ty = torch.from_numpy(z), torch.from_numpy(np.asarray(y, dtype=np.float32))
        txv, tyv = torch.from_numpy(zv), torch.from_numpy(np.asarray(y_valid, dtype=np.float32))
        tw = torch.from_numpy(np.asarray(sample_weight, dtype=np.float32)) if sample_weight is not None else None
        self.net = self._build(z.shape)
        opt = torch.optim.Adam(self.net.parameters(), lr=self.lr, weight_decay=self.weight_decay)
        binary = is_binary_target(self.target)
        best, best_state, bad, best_epoch = float("inf"), None, 0, 0
        rng = np.random.default_rng(self.seed)
        n = len(ty)
        for epoch in range(self.max_epochs):
            self.net.train()
            order = torch.from_numpy(rng.permutation(n))
            for i in range(0, n, self.batch_size):
                idx = order[i : i + self.batch_size]
                if len(idx) < 2:          # BatchNorm 至少需要 2 个样本
                    continue
                loss = self._loss(self.net(tx[idx]).reshape(-1), ty[idx], None if tw is None else tw[idx], binary)
                opt.zero_grad()
                loss.backward()
                if self.grad_clip:
                    torch.nn.utils.clip_grad_value_(self.net.parameters(), self.grad_clip)
                opt.step()
            if (epoch + 1) % self.eval_every == 0 or epoch == self.max_epochs - 1:
                valid_loss = self._eval_loss(txv, tyv, binary)
                if valid_loss < best - 1e-7:
                    best, best_epoch, bad = valid_loss, epoch + 1, 0
                    best_state = copy.deepcopy(self.net.state_dict())
                else:
                    bad += 1
                    if bad >= self.early_stop:
                        break
        if best_state is not None:
            self.net.load_state_dict(best_state)
        return {"best_epoch": int(best_epoch), "valid_loss": float(best)}

    def _predict(self, X) -> np.ndarray:
        z = torch.from_numpy(self._standardize(X))
        self.net.eval()
        out = []
        with torch.no_grad():
            for i in range(0, len(z), PRED_BATCH):
                out.append(self.net(z[i : i + PRED_BATCH]).reshape(-1).numpy())
        return np.concatenate(out) if out else np.zeros(0)


# ---------------------------------------------------------------- 具体模型


class MLP(TorchBase):
    """全特征的前馈网络，输入与树模型相同的二维特征矩阵。"""

    def __init__(self, seed=0, n_jobs=4, target="rank", hidden=(256,), dropout=0.05, lr=2e-3, weight_decay=2e-4,
                 batch_size=8192, max_epochs=1300, eval_every=3, early_stop=50, grad_clip=None, clip_std=3.0, **params):
        super().__init__(seed=seed, n_jobs=n_jobs, target=target, lr=lr, weight_decay=weight_decay, batch_size=batch_size,
                         max_epochs=max_epochs, eval_every=eval_every, early_stop=early_stop, grad_clip=grad_clip,
                         clip_std=clip_std, **params)
        self.hidden = tuple(int(h) for h in np.atleast_1d(hidden))
        self.dropout = float(dropout)

    def _build(self, shape: tuple) -> nn.Module:
        if len(shape) != 2:
            raise ValueError(f"MLP 需要 [样本数, 特征数] 的输入，收到形状 {shape}")
        return MLPNet(shape[-1], self.hidden, self.dropout)


class _SeqModel(TorchBase):
    default_window = 20

    def __init__(self, seed=0, n_jobs=4, target="rank", hidden_size=64, num_layers=2, dropout=0.0, lr=1e-3,
                 weight_decay=0.0, batch_size=800, max_epochs=200, eval_every=1, early_stop=10, grad_clip=3.0,
                 clip_std=3.0, **params):
        super().__init__(seed=seed, n_jobs=n_jobs, target=target, lr=lr, weight_decay=weight_decay, batch_size=batch_size,
                         max_epochs=max_epochs, eval_every=eval_every, early_stop=early_stop, grad_clip=grad_clip,
                         clip_std=clip_std, **params)
        self.hidden_size = int(hidden_size)
        self.num_layers = int(num_layers)
        self.dropout = float(dropout)


class ALSTM(_SeqModel):
    def _build(self, shape: tuple) -> nn.Module:
        if len(shape) != 3:
            raise ValueError(f"ALSTM 需要 [样本数, 窗口, 特征数] 的输入，收到形状 {shape}")
        return ALSTMNet(shape[-1], self.hidden_size, self.num_layers, self.dropout)


class GRU(_SeqModel):
    def _build(self, shape: tuple) -> nn.Module:
        if len(shape) != 3:
            raise ValueError(f"GRU 需要 [样本数, 窗口, 特征数] 的输入，收到形状 {shape}")
        return GRUNet(shape[-1], self.hidden_size, self.num_layers, self.dropout)


REGISTRY.update({"mlp": MLP, "alstm": ALSTM, "gru": GRU})
