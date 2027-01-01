"""
Part of this code stems from rwightman's MaxVit implementation:
https://github.com/huggingface/pytorch-image-models/blob/1885bdc4318cc3be459981ea1a26cd862220864d/timm/models/maxxvit.py
that is:
- LayerScale
- PartitionAttentionCl
- window*
- grid*
- SelfAttentionCl
"""

from enum import Enum, auto
from functools import partial
from typing import Optional, Union, Tuple, List, Type
import time

import math
import torch
from omegaconf import DictConfig
from torch import nn

from .layers import DropPath, LayerNorm
from .layers import get_act_layer, get_norm_layer
from .layers import to_2tuple, _assert

# when set to a list, every grouped-K selection appends its counts (tokens, pairs, K levels) to it.
GK_STATS = None


class PartitionType(Enum):
    WINDOW = auto()
    GRID = auto()


def nChw_2_nhwC(x: torch.Tensor):
    """N C H W -> N H W C
    """
    assert x.ndim == 4
    return x.permute(0, 2, 3, 1)


def nhwC_2_nChw(x: torch.Tensor):
    """N H W C -> N C H W
    """
    assert x.ndim == 4
    return x.permute(0, 3, 1, 2)


class LayerScale(nn.Module):
    def __init__(self, dim: int, init_values: float=1e-5, inplace: bool=False):
        super().__init__()
        self.inplace = inplace
        self.gamma = nn.Parameter(init_values * torch.ones(dim))

    def forward(self, x):
        gamma = self.gamma
        return x.mul_(gamma) if self.inplace else x * gamma


class GLU(nn.Module):
    def __init__(self,
                 dim_in: int,
                 dim_out: int,
                 channel_last: bool,
                 act_layer: Type[nn.Module],
                 bias: bool = True):
        super().__init__()
        # Different activation functions / versions of the gated linear unit:
        # - ReGLU:  Relu
        # - SwiGLU: Swish/SiLU
        # - GeGLU:  GELU
        # - GLU:    Sigmoid
        # seem to be the most promising once.
        # Extensive quantitative eval in table 1: https://arxiv.org/abs/2102.11972
        # Section 2 for explanation and implementation details: https://arxiv.org/abs/2002.05202
        # NOTE: Pytorch has a native GLU implementation: https://pytorch.org/docs/stable/generated/torch.nn.GLU.html?highlight=glu#torch.nn.GLU
        proj_out_dim = dim_out*2
        self.proj = nn.Linear(dim_in, proj_out_dim, bias=bias) if channel_last else \
            nn.Conv2d(dim_in, proj_out_dim, kernel_size=1, stride=1, bias=bias)
        self.channel_dim = -1 if channel_last else 1

        self.act_layer = act_layer()

    def forward(self, x: torch.Tensor):
        x, gate = torch.tensor_split(self.proj(x), 2, dim=self.channel_dim)
        return x * self.act_layer(gate)


class MLP(nn.Module):
    def __init__(self,
                 dim: int,
                 channel_last: bool,
                 expansion_ratio: int,
                 act_layer: Type[nn.Module],
                 gated: bool = True,
                 bias: bool = True,
                 drop_prob: float = 0.):
        super().__init__()
        inner_dim = int(dim * expansion_ratio)
        if gated:
            # To keep the number of parameters (approx) constant regardless of whether glu == True
            # Section 2 for explanation: https://arxiv.org/abs/2002.05202
            #inner_dim = round(inner_dim * 2 / 3)
            #inner_dim = math.ceil(inner_dim * 2 / 3 / 32) * 32 # multiple of 32
            #inner_dim = round(inner_dim * 2 / 3 / 32) * 32 # multiple of 32
            inner_dim = math.floor(inner_dim * 2 / 3 / 32) * 32 # multiple of 32
            proj_in = GLU(dim_in=dim, dim_out=inner_dim, channel_last=channel_last, act_layer=act_layer, bias=bias)
        else:
            proj_in = nn.Sequential(
                nn.Linear(in_features=dim, out_features=inner_dim, bias=bias) if channel_last else \
                    nn.Conv2d(in_channels=dim, out_channels=inner_dim, kernel_size=1, stride=1, bias=bias),
                act_layer(),
            )
        self.net = nn.Sequential(
            proj_in,
            nn.Dropout(p=drop_prob),
            nn.Linear(in_features=inner_dim, out_features=dim, bias=bias) if channel_last else \
                nn.Conv2d(in_channels=inner_dim, out_channels=dim, kernel_size=1, stride=1, bias=bias)
        )

    def forward(self, x):
        return self.net(x)


class DownsampleBase(nn.Module):
    def __init__(self):
        super().__init__()

    @staticmethod
    def output_is_normed():
        raise NotImplementedError


def get_downsample_layer_Cf2Cl(dim_in: int,
                               dim_out: int,
                               downsample_factor: int,
                               downsample_cfg: DictConfig) -> DownsampleBase:
    type = downsample_cfg.type
    if type == 'patch':
        return ConvDownsampling_Cf2Cl(dim_in=dim_in,
                                      dim_out=dim_out,
                                      downsample_factor=downsample_factor,
                                      downsample_cfg=downsample_cfg)
    raise NotImplementedError


class ConvDownsampling_Cf2Cl(DownsampleBase):
    """Downsample with input in NCHW [channel-first] format.
    Output in NHWC [channel-last] format.
    """
    def __init__(self,
                 dim_in: int,
                 dim_out: int,
                 downsample_factor: int,
                 downsample_cfg: DictConfig):
        super().__init__()
        assert isinstance(dim_out, int)
        assert isinstance(dim_in, int)
        assert downsample_factor in (2, 4, 8)

        norm_affine = downsample_cfg.get('norm_affine', True)
        overlap = downsample_cfg.get('overlap', True)

        if overlap:
            kernel_size = (downsample_factor - 1)*2 + 1
            padding = kernel_size//2
        else:
            kernel_size = downsample_factor
            padding = 0
        self.conv = nn.Conv2d(in_channels=dim_in,
                              out_channels=dim_out,
                              kernel_size=kernel_size,
                              padding=padding,
                              stride=downsample_factor,
                              bias=False)
        self.norm = LayerNorm(num_channels=dim_out, eps=1e-5, affine=norm_affine)

    def forward(self, x: torch.Tensor):
        x = self.conv(x)
        x = nChw_2_nhwC(x)
        x = self.norm(x)
        return x

    @staticmethod
    def output_is_normed():
        return True


class PartitionAttentionCl(nn.Module):
    """ Grid or Block partition + Attn + FFN.
    NxC 'channels last' tensor layout.

    According to RW, NHWC attention is a few percent faster on GPUs (but slower on TPUs)
    https://github.com/rwightman/pytorch-image-models/blob/4f72bae43be26d9764a08d83b88f8bd4ec3dbe43/timm/models/maxxvit.py#L1258
    """

    def __init__(
            self,
            dim: int,
            partition_type: PartitionType,
            attention_cfg: DictConfig,
            skip_first_norm: bool=False,
    ):
        super().__init__()
        norm_eps = attention_cfg.get('norm_eps', 1e-5)
        partition_size = attention_cfg.partition_size
        use_torch_mha = attention_cfg.use_torch_mha
        dim_head = attention_cfg.get('dim_head', 32)
        attention_bias = attention_cfg.get('attention_bias', True)
        mlp_act_string = attention_cfg.mlp_activation
        mlp_gated = attention_cfg.mlp_gated
        mlp_bias = attention_cfg.get('mlp_bias', True)
        mlp_expand_ratio = attention_cfg.get('mlp_ratio', 4)

        drop_path = attention_cfg.get('drop_path', 0.0)
        drop_mlp = attention_cfg.get('drop_mlp', 0.0)
        ls_init_value = attention_cfg.get('ls_init_value', 1e-5)

        assert isinstance(use_torch_mha, bool)
        assert isinstance(mlp_gated, bool)
        assert_activation_string(activation_string=mlp_act_string)
        mlp_act_layer = get_act_layer(mlp_act_string)

        self_attn_module = TorchMHSAWrapperCl if use_torch_mha else SelfAttentionCl

        if isinstance(partition_size, int):
            partition_size = to_2tuple(partition_size)
        else:
            partition_size = tuple(partition_size)
            assert len(partition_size) == 2
        self.partition_size = partition_size

        norm_layer = partial(get_norm_layer('layernorm'), eps=norm_eps)  # NOTE this block is channels-last

        assert isinstance(partition_type, PartitionType)
        self.partition_window = partition_type == PartitionType.WINDOW

        self.norm1 = nn.Identity() if skip_first_norm else norm_layer(dim)
        self.self_attn = self_attn_module(dim,
                                          dim_head=dim_head,
                                          bias=attention_bias)
        self.ls1 = LayerScale(dim=dim, init_values=ls_init_value) if ls_init_value > 0 else nn.Identity()
        self.drop_path1 = DropPath(drop_prob=drop_path) if drop_path > 0 else nn.Identity()

        self.norm2 = norm_layer(dim)
        self.mlp = MLP(dim = dim,
                       channel_last=True,
                       expansion_ratio = mlp_expand_ratio,
                       act_layer = mlp_act_layer,
                       gated = mlp_gated,
                       bias = mlp_bias,
                       drop_prob = drop_mlp)
        self.ls2 = LayerScale(dim=dim, init_values=ls_init_value) if ls_init_value > 0 else nn.Identity()
        self.drop_path2 = DropPath(drop_prob=drop_path) if drop_path > 0 else nn.Identity()

        # M4 diagnostic: optionally execute the MLP only on active tokens.
        # Disabled by default so all previous benchmark behaviour is preserved.
        self.sparse_mlp = False
        # run the per-partition Top-K on the CPU (the Raspberry Pi's tie order) during GPU training.
        self.topk_on_cpu = False
        # name of this block in the grouped-K statistics (set by set_grouped_k); plain attribute, so the
        # state dict is unchanged. The position table is a cache, not a buffer, for the same reason.
        self.gk_tag = ''
        self._gk_pos_cache = {}
        # keep this block's token mask (stage H x W layout) for the sparse LSTM of the stage.
        # Off by default; set by RNNDetectorStage when its sparse LSTM is on.
        self.record_attention_mask = False
        self.last_attention_mask = None

    def _partition_attn(self, x):
        img_size = x.shape[1:3]
        if self.partition_window:
            partitioned = window_partition(x, self.partition_size)
        else:
            partitioned = grid_partition(x, self.partition_size)

        partitioned = self.self_attn(partitioned)

        if self.partition_window:
            x = window_reverse(partitioned, self.partition_size, (img_size[0], img_size[1]))
        else:
            x = grid_reverse(partitioned, self.partition_size, (img_size[0], img_size[1]))
        return x

    def _partition_attn_sparse(self, x, active_mask):
        """Partition features and mask identically, apply sparse attention, then reverse."""
        img_size = x.shape[1:3]

        # Add a channel dimension so the existing partition helpers can
        # rearrange the mask exactly like the feature tensor.
        mask = active_mask.unsqueeze(-1)

        if self.partition_window:
            partitioned = window_partition(x, self.partition_size)
            partitioned_mask = window_partition(mask, self.partition_size).squeeze(-1)
        else:
            partitioned = grid_partition(x, self.partition_size)
            partitioned_mask = grid_partition(mask, self.partition_size).squeeze(-1)

        partitioned = self.self_attn.forward_sparse(
            partitioned, partitioned_mask
        )

        if self.partition_window:
            x = window_reverse(
                partitioned, self.partition_size, (img_size[0], img_size[1])
            )
        else:
            x = grid_reverse(
                partitioned, self.partition_size, (img_size[0], img_size[1])
            )

        return x

    def _make_per_partition_topk_mask(self, activity_scores, retention):
        """Build an independent activity Top-K mask for each attention partition.

        Window-SA and Grid-SA call this independently, so each partition keeps
        approximately the requested fraction of its own tokens rather than
        inheriting an uneven stage-global Top-K distribution.
        """
        if activity_scores is None or retention is None:
            raise ValueError(
                "Per-partition Top-K requires activity_scores and retention"
            )

        retention = float(retention)
        if not (0.0 < retention <= 1.0):
            raise ValueError(f"Invalid retention: {retention}")

        # Partition the scalar activity map exactly like the feature tensor.
        scores = activity_scores.unsqueeze(-1)

        if self.partition_window:
            partitioned_scores = window_partition(
                scores, self.partition_size
            ).squeeze(-1)
        else:
            partitioned_scores = grid_partition(
                scores, self.partition_size
            ).squeeze(-1)

        shape = partitioned_scores.shape
        flat_scores = partitioned_scores.reshape(shape[0], -1)
        n_tokens = flat_scores.shape[1]

        k = max(1, min(n_tokens, round(n_tokens * retention)))

        if self.topk_on_cpu:  # CPU tie order (= Pi) for tied scores
            selected_idx = torch.topk(
                flat_scores.detach().float().cpu(), k=k, dim=1
            ).indices.to(flat_scores.device)
        else:
            selected_idx = torch.topk(
                flat_scores, k=k, dim=1
            ).indices

        local_mask = torch.zeros(
            flat_scores.shape,
            dtype=torch.bool,
            device=flat_scores.device
        )
        local_mask.scatter_(1, selected_idx, True)
        local_mask = local_mask.reshape(shape)

        # Convert the partition-local mask back to the stage HxW layout so
        # _partition_attn_sparse() can use its existing partition machinery.
        img_size = activity_scores.shape[1:3]

        if self.partition_window:
            local_mask = window_reverse(
                local_mask.unsqueeze(-1),
                self.partition_size,
                (img_size[0], img_size[1])
            ).squeeze(-1)
        else:
            local_mask = grid_reverse(
                local_mask.unsqueeze(-1),
                self.partition_size,
                (img_size[0], img_size[1])
            ).squeeze(-1)

        return local_mask

    # ---------------------------------------------------------------------------------------------------------------
    # grouped per-partition K. Every partition keeps its own number of tokens K (its active tokens, at
    # most K_cap, rounded up to a multiple of the level step); partitions with K = 0 are skipped (their tokens keep
    # their values). Execution either pads all partitions to the largest K with a mask (path "padded", the existing
    # forward_sparse; needed for training) or processes the partitions of each K level together without padding
    # (paths "grouped" and "grouped_naive"; inference only).
    # ---------------------------------------------------------------------------------------------------------------
    def _gk_partition_map(self, m):
        """(B, H, W) map -> (P, N) in the partition layout of this block (P = B * partitions, N = tokens each)."""
        m = m.unsqueeze(-1)
        if self.partition_window:
            p = window_partition(m, self.partition_size)
        else:
            p = grid_partition(m, self.partition_size)
        return p.reshape(p.shape[0], -1)

    def _gk_groups(self, gk_sel, keep_cpu=False):
        """Selection. Returns (groups, P, N); groups = list of (level, partition rows (n,), token idx (n, level)).

        Rule per partition: n_act = number of active tokens; K = min(n_act, cap), rounded up to the next multiple
        of `level` (at most cap); the K tokens are the Top-K of the key, exactly like the per-partition Top-K
        (torch.topk with k = K, on the CPU if topk_on_cpu). Active tokens have the highest keys, so they are
        kept first; when K > n_act the rest are fill tokens chosen by the Top-K's tie order. A partition's choice
        depends only on its own keys and its own K (CPU Top-K works row by row), not on the batch.
        """
        key = gk_sel['key']
        active = gk_sel['active']
        cap = int(gk_sel['cap'])
        level = int(gk_sel['level'])
        pk = self._gk_partition_map(key)
        P, N = pk.shape
        cap = min(cap, N)
        on_cpu = self.topk_on_cpu and pk.device.type != 'cpu'
        if on_cpu:
            pk = pk.detach().float().cpu()
        if active is None:
            n_act = torch.full((P,), N, dtype=torch.long, device=pk.device)
        elif gk_sel.get('thr') is not None:
            # active = key >= thr (stage 1): count on the partitioned key itself (same values, no second transfer)
            n_act = (pk >= float(gk_sel['thr'])).sum(dim=1)
        else:
            pa = self._gk_partition_map(active)
            if on_cpu:
                pa = pa.cpu()
            n_act = pa.sum(dim=1)
        k = n_act.clamp(max=cap)
        L = torch.div(k + (level - 1), level, rounding_mode='floor') * level
        L = L.clamp(max=cap)
        groups = []
        for lv in torch.unique(L).tolist():
            if lv == 0:
                continue
            rows = (L == lv).nonzero(as_tuple=False).squeeze(1)
            idx = torch.topk(pk.index_select(0, rows), k=lv, dim=1).indices
            groups.append((lv, rows, idx))
        if on_cpu and not keep_cpu:
            dev = key.device
            groups = [(lv, rows.to(dev), idx.to(dev)) for lv, rows, idx in groups]
        if GK_STATS is not None:
            Lc = L.detach().cpu()
            GK_STATS.append(dict(tag=self.gk_tag, P=P, N=N, n_act=int(n_act.sum()), kept=int(Lc.sum()),
                                 kept_active=int(torch.minimum(n_act.detach().cpu(), Lc).sum()),
                                 pairs=int((Lc * Lc).sum()), kmax=int(Lc.max()), skipped=int((Lc == 0).sum()),
                                 levels=len(groups), hist=torch.bincount(Lc, minlength=N + 1).tolist()))
        return groups, P, N

    def _gk_mask(self, groups, P, N, like):
        """Selection as a Boolean (B, H, W) map, for the padded path and the sparse MLP of that path. The map is
        built where the groups are (on the CPU when the Top-K ran there) and moved to `like`'s device once."""
        dev = groups[0][1].device if groups else like.device
        mask = torch.zeros((P, N), dtype=torch.bool, device=dev)
        for lv, rows, idx in groups:
            mask[rows.unsqueeze(1).expand(-1, lv), idx] = True
        img_size = like.shape[1:3]
        if self.partition_window:
            mask = window_reverse(mask.view(P, *self.partition_size, 1), self.partition_size, img_size)
        else:
            mask = grid_reverse(mask.view(P, *self.partition_size, 1), self.partition_size, img_size)
        return mask.squeeze(-1).to(like.device)

    def _gk_positions(self, H, W, device):
        """(partitions per sample, N): flat index h * W + w of every token of every partition of one sample."""
        ck = (H, W, str(device))
        pos = self._gk_pos_cache.get(ck)
        if pos is None:
            ar = torch.arange(H * W, dtype=torch.long, device=device).view(1, H, W, 1)
            if self.partition_window:
                p = window_partition(ar, self.partition_size)
            else:
                p = grid_partition(ar, self.partition_size)
            pos = p.reshape(p.shape[0], -1).contiguous()
            self._gk_pos_cache[ck] = pos
        return pos

    def _gk_forward_grouped(self, x, groups, naive=False):
        """Partitions with the same K run as one attention call each (no padding, no mask); qkv, proj and the
        sparse MLP are per token and run once over all kept tokens (naive=True: once per level instead)."""
        B, H, W, C = x.shape
        pos = self._gk_positions(H, W, x.device)
        n_part = pos.shape[0]
        xf = x.reshape(B * H * W, C)
        if torch.is_grad_enabled() or xf.data_ptr() == x.data_ptr():
            xf = xf.clone()  # never write into the caller's tensor
        att = self.self_attn
        nh, dh = att.num_heads, att.dim_head
        flat = []
        for lv, rows, idx in groups:
            b = torch.div(rows, n_part, rounding_mode='floor')
            q = rows - b * n_part
            flat.append((pos.index_select(0, q).gather(1, idx) + (b * (H * W)).unsqueeze(1)).reshape(-1))
        if naive:
            for (lv, rows, idx), fl in zip(groups, flat):
                t = xf.index_select(0, fl)
                n = rows.numel()
                q, k, v = att.qkv(self.norm1(t)).view(n, lv, nh, dh * 3).transpose(1, 2).chunk(3, dim=3)
                a = torch.nn.functional.scaled_dot_product_attention(q, k, v, dropout_p=0.0, is_causal=False)
                a = att.proj(a.transpose(1, 2).reshape(n * lv, C))
                t = t + self.drop_path1(self.ls1(a))
                if self.sparse_mlp:
                    t = t + self.drop_path2(self.ls2(self.mlp(self.norm2(t))))
                xf.index_copy_(0, fl, t)
        elif groups:
            fl = torch.cat(flat) if len(flat) > 1 else flat[0]
            t = xf.index_select(0, fl)
            qkv = att.qkv(self.norm1(t))
            outs, off = [], 0
            for lv, rows, idx in groups:
                n = rows.numel()
                q, k, v = qkv[off:off + n * lv].view(n, lv, nh, dh * 3).transpose(1, 2).chunk(3, dim=3)
                a = torch.nn.functional.scaled_dot_product_attention(q, k, v, dropout_p=0.0, is_causal=False)
                outs.append(a.transpose(1, 2).reshape(n * lv, C))
                off += n * lv
            a = att.proj(torch.cat(outs) if len(outs) > 1 else outs[0])
            t = t + self.drop_path1(self.ls1(a))
            if self.sparse_mlp:
                t = t + self.drop_path2(self.ls2(self.mlp(self.norm2(t))))
            xf.index_copy_(0, fl, t)
        x = xf.view(B, H, W, C)
        if not self.sparse_mlp:
            x = x + self.drop_path2(self.ls2(self.mlp(self.norm2(x))))
        return x

    def forward(self, x, active_mask=None, activity_scores=None,
                activity_retention=None, per_partition_topk=False, gk_sel=None):
        if gk_sel is not None:  # grouped per-partition K (None = original code below, unchanged)
            mode = gk_sel['exec']
            groups, P, N = self._gk_groups(gk_sel, keep_cpu=mode == 'padded')
            if mode in ('grouped', 'grouped_naive'):
                return self._gk_forward_grouped(x, groups, naive=mode == 'grouped_naive')
            assert mode == 'padded', mode
            active_mask = self._gk_mask(groups, P, N, x)
            per_partition_topk = False
        # Preserve the original dense RVT path when no sparsity information
        # is supplied.
        if active_mask is None and not per_partition_topk:
            attn_out = self._partition_attn(self.norm1(x))
            attention_mask = None
        else:
            # Global baseline: use the existing stage-global Boolean mask.
            # Experimental path: independently select activity Top-K inside
            # every Window-SA or Grid-SA partition.
            if per_partition_topk:
                attention_mask = self._make_per_partition_topk_mask(
                    activity_scores,
                    activity_retention
                )
            else:
                attention_mask = active_mask

            attn_out = self._partition_attn_sparse(
                self.norm1(x), attention_mask
            )

        if self.record_attention_mask:
            self.last_attention_mask = attention_mask

        x = x + self.drop_path1(self.ls1(attn_out))

        if attention_mask is not None and self.sparse_mlp:
            # Execute the token-wise MLP on the same tokens selected for this
            # attention block. In global mode, attention_mask is the existing
            # stage-global mask. In per-partition mode, it is this block's
            # independently selected Window or Grid mask.
            x_norm = self.norm2(x)
            mlp_mask = attention_mask.bool()

            active_tokens = x_norm[mlp_mask]
            active_mlp = self.mlp(active_tokens)

            # allocate in the MLP output dtype (half precision under AMP, as in forward_sparse).
            # zeros_like(x) is float32 there and the index put below raised a dtype error. FP32: unchanged.
            mlp_out = torch.zeros_like(x, dtype=active_mlp.dtype)
            mlp_out[mlp_mask] = active_mlp

            x = x + self.drop_path2(self.ls2(mlp_out))
        else:
            x = x + self.drop_path2(self.ls2(self.mlp(self.norm2(x))))

        return x


def window_partition(x, window_size: Tuple[int, int]):
    B, H, W, C = x.shape
    _assert(H % window_size[0] == 0, f'height ({H}) must be divisible by window ({window_size[0]})')
    _assert(W % window_size[1] == 0, f'width ({W}) must be divisible by window ({window_size[1]})')
    x = x.view(B, H // window_size[0], window_size[0], W // window_size[1], window_size[1], C)
    windows = x.permute(0, 1, 3, 2, 4, 5).contiguous().view(-1, window_size[0], window_size[1], C)
    return windows


def window_reverse(windows, window_size: Tuple[int, int], img_size: Tuple[int, int]):
    H, W = img_size
    C = windows.shape[-1]
    x = windows.view(-1, H // window_size[0], W // window_size[1], window_size[0], window_size[1], C)
    x = x.permute(0, 1, 3, 2, 4, 5).contiguous().view(-1, H, W, C)
    return x


def grid_partition(x, grid_size: Tuple[int, int]):
    B, H, W, C = x.shape
    _assert(H % grid_size[0] == 0, f'height {H} must be divisible by grid {grid_size[0]}')
    _assert(W % grid_size[1] == 0, f'width {W} must be divisible by grid {grid_size[1]}')
    x = x.view(B, grid_size[0], H // grid_size[0], grid_size[1], W // grid_size[1], C)
    windows = x.permute(0, 2, 4, 1, 3, 5).contiguous().view(-1, grid_size[0], grid_size[1], C)
    return windows


def grid_reverse(windows, grid_size: Tuple[int, int], img_size: Tuple[int, int]):
    H, W = img_size
    C = windows.shape[-1]
    x = windows.view(-1, H // grid_size[0], W // grid_size[1], grid_size[0], grid_size[1], C)
    x = x.permute(0, 3, 1, 4, 2, 5).contiguous().view(-1, H, W, C)
    return x


class TorchMHSAWrapperCl(nn.Module):
    """ Channels-last multi-head self-attention (B, ..., C) """
    def __init__(
            self,
            dim: int,
            dim_head: int = 32,
            bias: bool = True):
        super().__init__()
        assert dim % dim_head == 0
        num_heads = dim // dim_head
        self.mha = nn.MultiheadAttention(embed_dim=dim, num_heads=num_heads, bias=bias, batch_first=True)

    def forward(self, x: torch.Tensor):
        restore_shape = x.shape
        B, C = restore_shape[0], restore_shape[-1]
        x = x.view(B, -1, C)
        attn_output, attn_output_weights =  self.mha(query=x, key=x, value=x)
        attn_output = attn_output.reshape(restore_shape)
        return attn_output


class SelfAttentionCl(nn.Module):
    """ Channels-last multi-head self-attention (B, ..., C) """
    def __init__(
            self,
            dim: int,
            dim_head: int = 32,
            bias: bool = True):
        super().__init__()
        self.num_heads = dim // dim_head
        self.dim_head = dim_head
        self.scale = dim_head ** -0.5

        self.qkv = nn.Linear(dim, dim * 3, bias=bias)
        self.proj = nn.Linear(dim, dim, bias=bias)
        # M3 diagnostic counters (disabled by default)
        self.m3_profile = False
        self.m3_records = []
        self.m3_timing_records = []

    def forward(self, x: torch.Tensor):
        B = x.shape[0]
        restore_shape = x.shape[:-1]

        q, k, v = self.qkv(x).view(B, -1, self.num_heads, self.dim_head * 3).transpose(1, 2).chunk(3, dim=3)

        attn = (q @ k.transpose(-2, -1)) * self.scale
        attn = attn.softmax(dim=-1)

        x = (attn @ v).transpose(1, 2).reshape(restore_shape + (-1,))
        x = self.proj(x)
        return x


    def forward_sparse(self, x: torch.Tensor, active_mask: torch.Tensor):
        """Variable-K sparse attention using one padded batched operation.

        Only active input tokens are gathered before QKV projection.
        Variable numbers of active tokens are padded to the largest K in
        the current batch of partitions. Padding is masked during attention
        and padded query outputs are not scattered back.
        """
        B = x.shape[0]
        shape = x.shape
        C = x.shape[-1]

        tokens = x.reshape(B, -1, C)
        mask = active_mask.reshape(B, -1).bool()
        N = tokens.shape[1]


        k_per_partition = mask.sum(dim=1)
        kmax = int(k_per_partition.max().item())
        if self.m3_profile:
            # Exact quadratic token work for variable-length partitions:
            #     sum_p K_p^2
            # This can be compared with the padded batched work:
            #     B * Kmax^2
            quadratic_work = int(
                (k_per_partition.to(torch.int64) ** 2).sum().item()
            )

            self.m3_records.append((
                B,
                N,
                float(k_per_partition.float().mean().item()),
                kmax,
                int(k_per_partition.min().item()),
                quadratic_work,
            ))

        # No active tokens anywhere.
        if kmax == 0:
            return torch.zeros_like(x)

        # Place active-token indices first in every partition.
        if self.m3_profile:
            _m3_t0 = time.perf_counter()
        order = torch.argsort(
            mask.to(torch.int8), dim=1, descending=True
        )
        token_idx = order[:, :kmax]

        # Gather only selected token positions before QKV.
        gather_idx = token_idx.unsqueeze(-1).expand(-1, -1, C)
        sparse = torch.gather(tokens, 1, gather_idx)

        # Marks real selected tokens versus padding positions.
        valid = (
            torch.arange(kmax, device=x.device).unsqueeze(0)
            < k_per_partition.unsqueeze(1)
        )

        if self.m3_profile:
            _m3_t1 = time.perf_counter()

        q, k, v = self.qkv(sparse).view(
            B, kmax, self.num_heads, self.dim_head * 3
        ).transpose(1, 2).chunk(3, dim=3)

        # Padded key positions cannot contribute to attention.
        # a partition with no selected token (possible with global Top-K) had all keys masked, so
        # SDPA returned NaN rows. They are discarded below (inference unchanged), but in training the NaN reached
        # the qkv gradients. Such partitions now attend over their padding slots; the outputs are still discarded.
        attn_mask = (valid | (k_per_partition == 0).unsqueeze(1))[:, None, None, :]

        sparse = torch.nn.functional.scaled_dot_product_attention(
            q,
            k,
            v,
            attn_mask=attn_mask,
            dropout_p=0.0,
            is_causal=False
        )

        sparse = sparse.transpose(1, 2).reshape(B, kmax, C)
        sparse = self.proj(sparse)

        if self.m3_profile:
            _m3_t2 = time.perf_counter()

        # Allocate in the actual computation dtype (important under AMP).
        dense = torch.zeros(
            (B, N, C),
            dtype=sparse.dtype,
            device=tokens.device
        )

        # Scatter only real active-token outputs; padding is discarded.
        rows = torch.arange(
            B, device=tokens.device
        ).unsqueeze(1).expand(B, kmax)

        dense[rows[valid], token_idx[valid]] = sparse[valid]

        if self.m3_profile:
            _m3_t3 = time.perf_counter()
            self.m3_timing_records.append((
                (_m3_t1 - _m3_t0) * 1000.0,
                (_m3_t2 - _m3_t1) * 1000.0,
                (_m3_t3 - _m3_t2) * 1000.0,
            ))

        return dense.reshape(shape)


def assert_activation_string(activation_string: Optional[Union[str, Tuple[str, ...], List[str]]]) -> None:
    # Serves as a hacky documentation and sanity check.
    # List of possible activation layer strings that are reasonable:
    # https://github.com/rwightman/pytorch-image-models/blob/a520da9b495422bc773fb5dfe10819acb8bd7c5c/timm/models/layers/create_act.py#L62
    if activation_string is None:
        return
    if isinstance(activation_string, str):
        assert activation_string in ('silu', 'swish', 'mish', 'relu', 'relu6', 'leaky_relu', 'elu', 'prelu', 'celu', 'selu',
                             'gelu', 'sigmoid', 'tanh', 'hard_sigmoid', 'hard_swish', 'hard_mish')
    elif isinstance(activation_string, (tuple, list)):
        for entry in activation_string:
            assert_activation_string(activation_string=entry)
    else:
        raise NotImplementedError


def assert_norm2d_layer_string(norm_layer: Optional[Union[str, Tuple[str, ...], List[str]]]) -> None:
    # Serves as a hacky documentation and sanity check.
    # List of possible norm layer strings that are reasonable:
    # https://github.com/rwightman/pytorch-image-models/blob/4f72bae43be26d9764a08d83b88f8bd4ec3dbe43/timm/models/layers/create_norm.py#L14
    if norm_layer is None:
        return
    if isinstance(norm_layer, str):
        assert norm_layer in ('batchnorm', 'batchnorm2d', 'groupnorm', 'layernorm2d')
    elif isinstance(norm_layer, (tuple, list)):
        for entry in norm_layer:
            assert_norm2d_layer_string(norm_layer=entry)
    else:
        raise NotImplementedError