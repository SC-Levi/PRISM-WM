import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List, Optional
from hydra.utils import instantiate
from torch.nn.utils import parametrizations
from .model_utils import InputLayer, ParallelLayer, OrthogonalLayer1D
from typing import List, Optional, Union, Dict, Any


class NormedLinear(nn.Linear):
    """
    Linear layer with LayerNorm, activation, and optionally dropout.
    """

    def __init__(self, *args, dropout=0.0, act=nn.Mish(inplace=True), **kwargs):
        super().__init__(*args, **kwargs)
        self.ln = nn.LayerNorm(self.out_features)
        self.act = act
        self.dropout = nn.Dropout(dropout, inplace=True) if dropout else None

    def forward(self, x):
        x = super().forward(x)
        if self.dropout:
            x = self.dropout(x)
        x = self.ln(x)
        if self.act:
            x = self.act(x)
        return x

    def __repr__(self):
        repr_dropout = f", dropout={self.dropout.p}" if self.dropout else ""
        return (
            f"NormedLinear(in_features={self.in_features}, "
            f"out_features={self.out_features}, "
            f"bias={self.bias is not None}{repr_dropout}, "
            f"act={self.act.__class__.__name__})"
        )


class SimNorm(nn.Module):
    """
    Simplicial normalization.
    Adapted from https://arxiv.org/abs/2204.00616.
    """

    def __init__(self, simnorm_dim):
        super().__init__()
        self.dim = simnorm_dim

    def forward(self, x):
        shp = x.shape
        x = x.view(*shp[:-1], -1, self.dim)
        x = F.softmax(x, dim=-1)
        return x.view(*shp)

    def __repr__(self):
        return f"SimNorm(dim={self.dim})"


class MLP(nn.Module):
    def __init__(
        self,
        input_dim: int,
        output_dim: int,
        units: List[int],
        activation_cfg: dict = {"_target_": "torch.nn.Mish", "inplace": True},
        activation_cfg_last: Optional[dict] = None,
        spectral: bool = False,
    ):
        super(MLP, self).__init__()
        self.layer_dims = [input_dim] + units + [output_dim]

        modules = []
        for i in range(len(self.layer_dims) - 1):
            modules.append(nn.Linear(self.layer_dims[i], self.layer_dims[i + 1]))
            if i < len(self.layer_dims) - 2:
                modules.append(nn.LayerNorm(self.layer_dims[i + 1]))
                modules.append(instantiate(activation_cfg))

        if spectral:
            modules[-1] = spectral_norm(modules[-1])

        if activation_cfg_last:
            modules.append(activation_cfg_last)

        self.model = nn.Sequential(*modules)

    def forward(self, x):
        return self.model(x)


class SpectralNormLinear(nn.Module):
    """
    Linear layer with LayerNorm, activation, and optionally dropout.
    """

    def __init__(
        self, in_features, out_features, dropout=0.0, act=None, layer_norm=True
    ):
        super(SpectralNormLinear, self).__init__()
        self.in_features = in_features
        self.out_features = out_features
        linear_layer = nn.Linear(in_features, out_features)
        if layer_norm:
            self.layer_norm = True
            self.ln = nn.LayerNorm(self.out_features)
        else:
            self.layer_norm = False
        # Apply spectral normalization
        self.linear = parametrizations.spectral_norm(linear_layer)
        self.act = act
        self.dropout = nn.Dropout(dropout, inplace=True) if dropout else None

    def forward(self, x):
        x = self.linear(x)
        if self.dropout:
            x = self.dropout(x)
        if self.layer_norm:
            x = self.ln(x)
        if self.act:
            x = self.act(x)
        return x

    def __repr__(self):
        repr_dropout = f", dropout={self.dropout.p}" if self.dropout else ""
        repr_act = f"{self.act.__class__.__name__}" if self.act else ""
        return (
            f"SpectralNormLinear(in_features={self.in_features}, "
            f"out_features={self.out_features}, "
            f"bias={self.bias is not None}{repr_dropout}, "
            f"act={repr_act})"
        )


LAYERS = {
    "linear": nn.Linear,
    "normedlinear": NormedLinear,
    "spectralnormlinear": SpectralNormLinear,
}


def mlp(in_dim, mlp_dims, out_dim, last_layer, last_layer_kwargs, dropout=0.0):
    """
    Basic building block of TD-MPC2.
    MLP with LayerNorm, Mish activations, and optionally dropout.
    """
    if isinstance(mlp_dims, int):
        mlp_dims = [mlp_dims]
    dims = [in_dim] + mlp_dims + [out_dim]
    mlp = nn.ModuleList()
    for i in range(len(dims) - 2):
        mlp.append(NormedLinear(dims[i], dims[i + 1], dropout=dropout * (i == 0)))

    # TODO this is hot-bodged. come up with a better way
    layer_cls = LAYERS[last_layer.lower()]
    mlp.append(layer_cls(dims[-2], dims[-1], **last_layer_kwargs))
    return nn.Sequential(*mlp)


class MoEBlock(nn.Module):
    def __init__(
        self,
        in_dim: int,
        gate_dim: int,
        units: Union[int, List[int]],
        out_dim: int,
        *,
        n_experts: int = 4,
        head_last_layer: str = "normedlinear",
        head_last_layer_kwargs: Optional[Dict[str, Any]] = None,
        use_orthogonal: bool = False,
        tau_init: float = 1.0,          # softmax 初始温度
        tau_decay: float = 0.99995,     # 每次 forward 乘的衰减系数
    ):
        super().__init__()
        self.n_experts = n_experts
        self.tau         = tau_init          # ← ① 记录当前温度
        self.tau_decay   = tau_decay

        # ---------------- Gate ----------------
        self.gate = nn.Linear(gate_dim, n_experts, bias=False)
        # 打破完全对称
        with torch.no_grad():
            self.gate.weight += 1e-3 * torch.randn_like(self.gate.weight)

        # ---------------- Expert MLP ----------------
        if isinstance(units, int):
            units = [units]
        expert_layers: List[nn.Module] = []
        last = in_dim
        for h in units:
            expert_layers.append(NormedLinear(last, h))
            last = h
        self.unit_mlp = nn.Sequential(*expert_layers)

        self.trunk = nn.Sequential(
            InputLayer(n_models=n_experts),   # 复制 inputs → [K,N,D]
            ParallelLayer(self.unit_mlp)      # 并行推理        [K,N,H]
        )
        if use_orthogonal:
            self.trunk = nn.Sequential(self.trunk, OrthogonalLayer1D())

        # ---------------- Head ----------------
        if head_last_layer_kwargs is None:
            head_last_layer_kwargs = {}
        layer_cls = LAYERS[head_last_layer.lower()]
        head_layers: List[nn.Module] = [
            layer_cls(units[-1], out_dim, **head_last_layer_kwargs)
        ]
        self.head = nn.Sequential(*head_layers)


    def forward(self, z, a=None, task_emb=None):
        if a is not None:
            x = torch.cat([z, a], dim=-1)
        else:
            x = z
        if task_emb is not None:
            # broadcast task_emb 到与 x 对齐
            if task_emb.ndim == 2 and x.ndim == 3:
                task_emb = task_emb.unsqueeze(0).expand(x.shape[0], -1, -1)
            elif task_emb.ndim == 2 and x.ndim == 2 and task_emb.shape[0] == 1:
                task_emb = task_emb.repeat(x.shape[0], 1)
            x = torch.cat([x, task_emb], dim=-1)

        # -------- 扁平序列 -------------------------------------------
        is_seq = (x.ndim == 3)
        if is_seq:
            T, B, D = x.shape
            x = x.view(T * B, D)

        # -------- Expert 并行 & Gate ---------------------------------
        feats = self.trunk(x)              # [K,N,H]
        feats = feats.permute(1, 0, 2)     # [N,K,H]

        gate_in = task_emb if task_emb is not None else x
        logits  = self.gate(gate_in) / self.tau          # ← ② 加温度
        w       = F.softmax(logits, dim=-1)

        if self.training:
            # 每个 batch 求一次熵，存到一个 buffer 里
            entropy = (-w * w.clamp_min(1e-8).log()).sum(-1).mean()  # 标量
            # 把它挂到模块上，外面就能访问到
            self._last_entropy = entropy.detach()
        self.tau = max(self.tau * self.tau_decay, 0.5)  # ← ③ 退火到下限 0.05

        # -------- 聚合 & Head ----------------------------------------
        out = (w.unsqueeze(-1) * feats).sum(dim=1)  # [N,H]
        out = self.head(out)

        if is_seq:
            out = out.view(T, B, -1)
        return out


# class MoEBlock(nn.Module):
#     """
#     Mixture-of-Experts 全连接块  
#     --------------------------------------------------
#     输入  : z, a[, task_emb]       # [T,B,D] 或 [B,D]
#     输出  : out                    # 与 head out_dim 一致
#     功能  :
#       1) 用 gate(z,a | task_emb) 生成 soft 权重 w ∈ Δ^{K-1}
#       2) K 路专家并行处理 features
#       3) 聚合  ∑_k w_k · feat_k  →  head
#     关键增强 :
#       • soft-sparse 门控 (τ退火 + Top-k 可选)
#       • gate smooth 正则  L_smooth = λ‖w_t − SG[w_{t−1}]‖²
#       • 可选 OrthogonalLayer1D 强制专家特征正交
#       • 支持 DropPath / SimNorm-per-expert
#     """


#     # --------------------------------------------------------

#     def _smooth_reg(self, w):
#         # ‖w_t − SG[w_{t−1}]‖²
#         return self.smooth_coef * F.mse_loss(w, self.w_prev.detach())

#     def forward(self, z, a, task_emb=None):
#         is_seq = (z.ndim == 3)
#         if is_seq:
#             T, B, _ = z.shape
#             if task_emb is not None and task_emb.ndim == 2:
#                 task_emb = task_emb.unsqueeze(0).expand(T, B, -1)
#             z = z.reshape(T * B, -1)
#             a = a.reshape(T * B, -1)
#             if task_emb is not None:
#                 task_emb = task_emb.reshape(T * B, -1)
#         else:
#             if task_emb is not None and task_emb.ndim == 2 and task_emb.shape[0] == 1:
#                 task_emb = task_emb.repeat(z.shape[0], 1)

#         x_in = torch.cat([z, a] + ([task_emb] if task_emb is not None else []), dim=-1)

#         # -------- trunk 并行 K 路输出 --------
#         feats = self.trunk(x_in)           # [K,N,H]
#         feats = feats.permute(1, 0, 2)     # [N,K,H]

#         # -------- gate --------
#         gate_in = task_emb if task_emb is not None else torch.cat([z, a], dim=-1)
#         logits   = self.gate(gate_in) / max(self.tau, self.tau_min)
#         w        = F.softmax(logits, dim=-1)          # [N,K]

#         # 软 Top-k（把非 topk 位置权重置零后重新归一化）
#         if self.topk is not None and self.topk < self.n_experts:
#             topk_val, topk_idx = torch.topk(w, self.topk, dim=-1)  # [N,topk]
#             mask = torch.zeros_like(w).scatter_(1, topk_idx, 1.0)
#             w = w * mask
#             w = w / (w.sum(dim=-1, keepdim=True) + 1e-8)

#         # -------- 记录 & 温度退火 --------
#         with torch.no_grad():
#             self.w_prev.copy_(w.mean(dim=0, keepdim=True))
#             self.tau = max(self.tau * self.tau_decay, self.tau_min)

#         # -------- 聚合 --------
#         agg = (w.unsqueeze(-1) * feats).sum(dim=1)     # [N,H]
#         out = self.head(agg)

#         # -------- smooth regularizer --------
#         loss_reg = self._smooth_reg(w)
#         if self.training:
#             # 将正则项存到 tensor 上下文里，外侧 loss 可以把它加进去
#             if hasattr(out, "loss_extra"):
#                 out.loss_extra = out.loss_extra + loss_reg
#             else:
#                 out.loss_extra = loss_reg

#         if is_seq:
#             out = out.view(T, B, -1)

#         return out
