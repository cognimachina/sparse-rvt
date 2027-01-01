"""The custom operators of csrc/rvt_ops.cpp (domain "rvt") on the PyTorch side.

Each operator is a torch.autograd.Function with
  forward  = the same arithmetic in plain PyTorch (used while the ONNX exporter traces the model, and as a twin for
             checks; slow, inference only), and
  symbolic = the custom node that goes into the ONNX graph (legacy TorchScript-based exporter of torch 2.6.0).
The ONNX Runtime side loads build/<machine>/librvt_ops.so (lib_path()).

Forms of one attention block with the "active only" rule (PartitionAttentionCl.rt_form):
  'fused' one rvt.RaggedBlock node: LayerNorm, QKV, attention of every partition over its own kept tokens, output
          projection, residual and (sparse MLP) the MLP of the kept tokens, all in the operator. With the dense MLP
          the operator does the attention half (mode 3) and the MLP of all tokens stays in ordinary ONNX operators.
  'split' rvt.RaggedIndex (kept positions, partition after partition) and rvt.RaggedAttention (the attention core);
          gather, LayerNorm, the matrix products (the runtime's own matrix library), GELU, residuals and the scatter
          back are ordinary ONNX operators on the gathered tokens (dynamic number of tokens).
"""
import os
import platform
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

_ROOT = Path(__file__).resolve().parents[1]
OPSET_RVT = 1


def lib_path():
    return os.environ.get('RVT_OPS_LIB', str(_ROOT / 'csrc' / 'build' / platform.machine() / 'librvt_ops.so'))


# ------------------------------------------------------------------------------------------------ eager twins ---

_PERM = {}


def partition_perm(H, W, ph, pw, window):
    """(nP, T) flat positions (h * W + w) of the tokens of every partition, as csrc build_lists."""
    key = (H, W, ph, pw, bool(window))
    if key not in _PERM:
        nPh, nPw = H // ph, W // pw
        pi = torch.arange(nPh).view(nPh, 1, 1, 1)
        pj = torch.arange(nPw).view(1, nPw, 1, 1)
        ti = torch.arange(ph).view(1, 1, ph, 1)
        tj = torch.arange(pw).view(1, 1, 1, pw)
        if window:
            h, w = pi * ph + ti, pj * pw + tj
        else:
            h, w = ti * nPh + pi, tj * nPw + pj
        _PERM[key] = (h * W + w).reshape(nPh * nPw, ph * pw)
    return _PERM[key]


def masks_eager(x, f=4, thr=1.0, levels=4, all_active=False):
    b, c, h, w = x.shape
    if all_active:
        m = torch.ones((b, h // f, w // f), dtype=torch.uint8)
    else:
        s = x.abs().sum(dim=1).reshape(b, h // f, f, w // f, f).sum(dim=(2, 4))
        m = (s >= thr).to(torch.uint8)
    out = [m]
    for _ in range(1, levels):
        p = out[-1]
        hh, ww = p.shape[1], p.shape[2]
        out.append((p.reshape(b, hh // 2, 2, ww // 2, 2).amax(dim=(2, 4)) > 0).to(torch.uint8))
    return out


def index_eager(mask, window, ph, pw):
    B, H, W = mask.shape
    perm = partition_perm(H, W, ph, pw, window)
    poss, counts = [], []
    for b in range(B):
        mf = mask[b].reshape(-1)
        keep = mf[perm] != 0                           # (nP, T)
        poss.append(perm[keep] + b * H * W)            # row-major over (partition, token): partition order
        counts.append(keep.sum(dim=1))
    pos = torch.cat(poss).to(torch.int64)
    cnt = torch.cat(counts).to(torch.int64)
    off = torch.cat([torch.zeros(1, dtype=torch.int64), torch.cumsum(cnt, 0)])
    return pos, off


def attention_eager(qkv, off, heads):
    n, C3 = qkv.shape
    C = C3 // 3
    dh = C // heads
    out = torch.zeros((n, C), dtype=qkv.dtype)
    o = off.tolist()
    for p in range(len(o) - 1):
        a, b = o[p], o[p + 1]
        if b <= a:
            continue
        t = qkv[a:b].reshape(b - a, heads, 3 * dh).transpose(0, 1)       # (heads, kp, 3 dh)
        q, k, v = t.chunk(3, dim=2)
        att = ((q @ k.transpose(-2, -1)) * dh ** -0.5).softmax(dim=-1) @ v  # (heads, kp, dh)
        out[a:b] = att.transpose(0, 1).reshape(b - a, C)
    return out


def stats_from_off(off):
    cnt = off[1:] - off[:-1]
    return torch.stack([off[-1], (cnt * cnt).sum(), cnt.max(), (cnt > 0).sum()]).to(torch.int64)


def block_eager(x, mask, w, window, ph, pw, heads, mode, has_ln1, eps1, eps2):
    (ln1_w, ln1_b, wqkv_t, bqkv, wproj_t, bproj, g1, ln2_w, ln2_b, w1_t, b1, w2_t, b2, g2) = w
    B, H, W, C = x.shape
    pos, off = index_eager(mask, window, ph, pw)
    xf = x.reshape(-1, C)
    xg = xf[pos]
    n1 = F.layer_norm(xg, (C,), ln1_w, ln1_b, eps1) if has_ln1 else xg
    qkv = n1 @ wqkv_t + bqkv
    att = attention_eager(qkv, off, heads)
    x1 = xg + g1 * (att @ wproj_t + bproj)

    def mlp(t):
        return F.gelu(F.layer_norm(t, (C,), ln2_w, ln2_b, eps2) @ w1_t + b1) @ w2_t + b2

    out = xf.clone()
    if mode == 1:
        out[pos] = x1 + g2 * mlp(x1)
    else:
        out[pos] = x1
        if mode == 2:
            out = out + g2 * mlp(out)
    return out.reshape(B, H, W, C), stats_from_off(off)


# ------------------------------------------------------------------------------------------------ Functions -----

def _set_type(v, like, dtype=None, sizes=None):
    try:
        t = like.type()
        if dtype is not None:
            t = t.with_dtype(dtype)
        if sizes is not None:
            t = t.with_sizes(sizes)
        v.setType(t)
    except Exception:  # type information is optional for the runtime
        pass
    return v


class ActiveMasksFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, f, thr, all_active):
        return tuple(masks_eager(x, f, thr, 4, all_active))

    @staticmethod
    def symbolic(g, x, f, thr, all_active):
        outs = g.op('rvt::ActiveMasks', x, f_i=int(f), thr_f=float(thr), levels_i=4, all_active_i=int(all_active),
                    outputs=4)
        try:
            b, _, h, w = x.type().sizes()
            sizes = [[b, h // f // 2 ** l, w // f // 2 ** l] for l in range(4)]
        except Exception:
            sizes = [None] * 4
        return tuple(_set_type(o, x, torch.uint8, s) for o, s in zip(outs, sizes))


class RaggedIndexFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, mask, window, ph, pw):
        return index_eager(mask, window, ph, pw)

    @staticmethod
    def symbolic(g, mask, window, ph, pw):
        pos, off = g.op('rvt::RaggedIndex', mask, window_i=int(window), ph_i=int(ph), pw_i=int(pw), outputs=2)
        return _set_type(pos, mask, torch.int64, [None]), _set_type(off, mask, torch.int64, [None])


class RaggedAttentionFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, qkv, off, heads, T):
        return attention_eager(qkv, off, heads)

    @staticmethod
    def symbolic(g, qkv, off, heads, T):
        return g.op('rvt::RaggedAttention', qkv, off, heads_i=int(heads), T_i=int(T))


class RaggedBlockFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, mask, ln1_w, ln1_b, wqkv_t, bqkv, wproj_t, bproj, g1, ln2_w, ln2_b, w1_t, b1, w2_t, b2, g2,
                window, ph, pw, heads, mode, has_ln1, eps1, eps2, debug):
        w = (ln1_w, ln1_b, wqkv_t, bqkv, wproj_t, bproj, g1, ln2_w, ln2_b, w1_t, b1, w2_t, b2, g2)
        y, st = block_eager(x, mask, w, window, ph, pw, heads, mode, has_ln1, eps1, eps2)
        return (y, st) if debug else y

    @staticmethod
    def symbolic(g, x, mask, ln1_w, ln1_b, wqkv_t, bqkv, wproj_t, bproj, g1, ln2_w, ln2_b, w1_t, b1, w2_t, b2, g2,
                 window, ph, pw, heads, mode, has_ln1, eps1, eps2, debug):
        outs = g.op('rvt::RaggedBlock', x, mask, ln1_w, ln1_b, wqkv_t, bqkv, wproj_t, bproj, g1, ln2_w, ln2_b, w1_t,
                    b1, w2_t, b2, g2, window_i=int(window), ph_i=int(ph), pw_i=int(pw), heads_i=int(heads),
                    mode_i=int(mode), has_ln1_i=int(has_ln1), has_g1_i=1, has_g2_i=1, eps1_f=float(eps1),
                    eps2_f=float(eps2), outputs=2 if debug else 1)
        if debug:
            y, st = outs
            return _set_type(y, x), _set_type(st, x, torch.int64, [4])
        return _set_type(outs, x)


# ------------------------------------------------------------------------------------------------ the forms -----

def block_weights(m):
    """The 14 weight tensors of a PartitionAttentionCl in the operator's layout, and its attributes."""
    sa = m.self_attn
    C = sa.qkv.in_features
    n1 = None if isinstance(m.norm1, nn.Identity) else m.norm1
    fc1, act, fc2 = m.mlp.net[0][0], m.mlp.net[0][1], m.mlp.net[2]
    assert type(act).__name__ == 'GELU' and getattr(act, 'approximate', 'none') == 'none', act
    assert not isinstance(m.ls1, nn.Identity) and not isinstance(m.ls2, nn.Identity)
    ones, zeros = torch.ones(C), torch.zeros(C)
    w = [n1.weight if n1 is not None else ones, n1.bias if n1 is not None else zeros,
         sa.qkv.weight.t(), sa.qkv.bias, sa.proj.weight.t(), sa.proj.bias, m.ls1.gamma,
         m.norm2.weight, m.norm2.bias, fc1.weight.t(), fc1.bias, fc2.weight.t(), fc2.bias, m.ls2.gamma]
    attrs = dict(window=int(m.partition_window), ph=m.partition_size[0], pw=m.partition_size[1], heads=sa.num_heads,
                 has_ln1=int(n1 is not None), eps1=float(n1.eps) if n1 is not None else 1e-5,
                 eps2=float(m.norm2.eps))
    return w, attrs


def block_fused(m, x, mask, debug=False):
    """Rt_form 'fused'. Sparse MLP: mode 1 (all in the operator). Dense MLP: mode 3 (attention half in the operator)
    and the MLP of all tokens in ordinary operators; m.rt_dense_mlp_in_op = True puts it in the operator (mode 2)."""
    w, a = block_weights(m)
    if m.sparse_mlp:
        mode = 1
    else:
        mode = 2 if getattr(m, 'rt_dense_mlp_in_op', False) else 3
    res = RaggedBlockFn.apply(x, mask, *w, a['window'], a['ph'], a['pw'], a['heads'], mode, a['has_ln1'],
                              a['eps1'], a['eps2'], bool(debug))
    y, st = res if debug else (res, None)
    if mode == 3:
        y = y + m.drop_path2(m.ls2(m.mlp(m.norm2(y))))
    return y, st


def block_split(m, x, mask, debug=False):
    """Rt_form 'split': index and attention core in operators, the rest in ordinary operators on gathered rows."""
    B, H, W, C = x.shape
    ph, pw = m.partition_size
    pos, off = RaggedIndexFn.apply(mask, int(m.partition_window), ph, pw)
    xf = x.reshape(-1, C)
    xg = torch.index_select(xf, 0, pos)
    qkv = m.self_attn.qkv(m.norm1(xg))
    att = RaggedAttentionFn.apply(qkv, off, m.self_attn.num_heads, ph * pw)
    x1 = xg + m.drop_path1(m.ls1(m.self_attn.proj(att)))
    if m.sparse_mlp:
        x2 = x1 + m.drop_path2(m.ls2(m.mlp(m.norm2(x1))))
        y = xf.index_put((pos,), x2).reshape(B, H, W, C)
    else:
        y = xf.index_put((pos,), x1).reshape(B, H, W, C)
        y = y + m.drop_path2(m.ls2(m.mlp(m.norm2(y))))
    return y, (stats_from_off(off) if debug else None)


def block_forward(m, x, mask):
    """Called by PartitionAttentionCl.forward when m.rt_form is set."""
    debug = bool(getattr(m, 'rt_debug', False))
    if m.rt_form == 'fused':
        y, st = block_fused(m, x, mask, debug)
    elif m.rt_form == 'split':
        y, st = block_split(m, x, mask, debug)
    else:
        raise ValueError(f'unknown rt_form {m.rt_form!r}')
    m.rt_last_stats = st
    return y


# ------------------------------------------------------------------------------------------------ sparse LSTM ---

def lstm_weights(lstm):
    assert isinstance(lstm.conv3x3_dws, nn.Identity), 'sparse LSTM needs the per-token LSTM (dws_conv=False)'
    w = lstm.conv1x1.weight
    return w.reshape(w.shape[0], -1), lstm.conv1x1.bias    # (4C, 2C), (4C)


def lstm_eager(x, h, c, mask, w_t, b):
    """X (B, H, W, C), h, c (B, C, H, W), mask (B, H, W): the LSTM of the active tokens, the others hold."""
    B, H, W, C = x.shape
    xt = x.reshape(-1, C)
    ht = h.permute(0, 2, 3, 1).reshape(-1, C)
    ct = c.permute(0, 2, 3, 1).reshape(-1, C)
    idx = mask.reshape(-1).nonzero().squeeze(1)
    mix = torch.cat([xt[idx], ht[idx]], 1) @ w_t + b
    gates = torch.sigmoid(mix[:, :3 * C])
    f, i, o = gates[:, :C], gates[:, C:2 * C], gates[:, 2 * C:]
    cn = f * ct[idx] + i * torch.tanh(mix[:, 3 * C:])
    hn = o * torch.tanh(cn)
    ho, co = ht.clone(), ct.clone()
    ho[idx] = hn
    co[idx] = cn
    return (ho.reshape(B, H, W, C).permute(0, 3, 1, 2).contiguous(),
            co.reshape(B, H, W, C).permute(0, 3, 1, 2).contiguous())


class SparseLSTMFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, h, c, mask, w_t, b):
        return lstm_eager(x, h, c, mask, w_t, b)

    @staticmethod
    def symbolic(g, x, h, c, mask, w_t, b):
        ho, co = g.op('rvt::SparseLSTM', x, h, c, mask, w_t, b, outputs=2)
        return _set_type(ho, h), _set_type(co, h)


def lstm_split(lstm, x, h, c, mask):
    """The sparse LSTM in ordinary operators on the gathered active tokens (positions from rvt.RaggedIndex with
    one partition = the whole map, i.e. row-major order)."""
    B, H, W, C = (int(v) for v in x.shape)
    wm, b = lstm_weights(lstm)
    pos, off = RaggedIndexFn.apply(mask, 1, H, W)
    del off
    xt = x.reshape(-1, C)
    ht = h.permute(0, 2, 3, 1).reshape(-1, C)
    ct = c.permute(0, 2, 3, 1).reshape(-1, C)
    mix = F.linear(torch.cat([torch.index_select(xt, 0, pos), torch.index_select(ht, 0, pos)], 1), wm, b)
    gates = torch.sigmoid(mix[:, :3 * C])
    f, i, o = gates[:, :C], gates[:, C:2 * C], gates[:, 2 * C:]
    cn = f * torch.index_select(ct, 0, pos) + i * torch.tanh(mix[:, 3 * C:])
    hn = o * torch.tanh(cn)
    ho = ht.index_put((pos,), hn).reshape(B, H, W, C).permute(0, 3, 1, 2)
    co = ct.index_put((pos,), cn).reshape(B, H, W, C).permute(0, 3, 1, 2)
    return ho, co


def lstm_forward(stage, x, h_and_c_previous, mask):
    """Called by RNNDetectorStage.forward when stage.rt_lstm is set; x is the stage output (B, H, W, C)."""
    B, H, W, C = x.shape
    if h_and_c_previous is None:
        z = torch.zeros((B, C, H, W), dtype=x.dtype)
        h_and_c_previous = (z, z)
    h, c = h_and_c_previous
    if stage.rt_lstm == 'fused':
        wm, b = lstm_weights(stage.lstm)
        return SparseLSTMFn.apply(x, h, c, mask, wm.t(), b)
    if stage.rt_lstm == 'fused_all':  # the fused operator on every token (the live LSTM)
        wm, b = lstm_weights(stage.lstm)
        return SparseLSTMFn.apply(x, h, c, torch.ones_like(mask), wm.t(), b)
    if stage.rt_lstm == 'split':
        return lstm_split(stage.lstm, x, h, c, mask)
    raise ValueError(f'unknown rt_lstm {stage.rt_lstm!r}')


# ------------------------------------------------------------------------------------------------ sparse down ---

def down_eager(x, mask, w, lnw, lnb, k, stride, pad, eps, fill_bias=0):
    """The downsampling convolution and its LayerNorm (channels last), set to 0 at the inactive output tokens
    (fill_bias = 1 sets them to the LayerNorm bias instead)."""
    y = F.conv2d(x, w, None, stride=stride, padding=pad).permute(0, 2, 3, 1)
    y = F.layer_norm(y, (y.shape[-1],), lnw, lnb, eps)
    if fill_bias:
        return torch.where((mask != 0).unsqueeze(-1), y, lnb.view(1, 1, 1, -1).expand_as(y))
    return y * (mask != 0).unsqueeze(-1).to(y.dtype)


class SparseDownFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, mask, w_t, lnw, lnb, w, k, stride, pad, eps, fill_bias=0):
        return down_eager(x, mask, w, lnw, lnb, k, stride, pad, eps, fill_bias)

    @staticmethod
    def symbolic(g, x, mask, w_t, lnw, lnb, w, k, stride, pad, eps, fill_bias=0):
        if fill_bias:
            y = g.op('rvt::SparseDown', x, mask, w_t, lnw, lnb, k_i=int(k), stride_i=int(stride), pad_i=int(pad),
                     eps_f=float(eps), fill_bias_i=1)
        else:
            y = g.op('rvt::SparseDown', x, mask, w_t, lnw, lnb, k_i=int(k), stride_i=int(stride), pad_i=int(pad),
                     eps_f=float(eps))
        try:
            b, _, h, wd = x.type().sizes()
            co = w.type().sizes()[0]
            ho, wo = (h + 2 * pad - k) // stride + 1, (wd + 2 * pad - k) // stride + 1
            return _set_type(y, x, None, [b, ho, wo, co])
        except Exception:
            return y


def down_forward(down, x, mask, fill_bias=0):
    """Called by RNNDetectorStage.forward when stage.rt_down is set: down is the ConvDownsampling_Cf2Cl module.
    fill_bias = 1 gives the LayerNorm bias (not 0) at the tokens that are not computed."""
    conv, norm = down.conv, down.norm
    assert conv.bias is None and conv.kernel_size[0] == conv.kernel_size[1] and conv.stride[0] == conv.stride[1]
    w = conv.weight
    w_t = w.reshape(w.shape[0], -1).t()
    return SparseDownFn.apply(x, mask, w_t, norm.weight, norm.bias, w, conv.kernel_size[0], conv.stride[0],
                              conv.padding[0], float(norm.eps), int(fill_bias))


# ----------------------------------------------------------------------------------------------------------------
# The stage convolution in the "gather" form: rvt.PatchGather collects the k x k input patches of the
# active output tokens (one row per token, row-major order, columns (channel, kernel row, kernel column) as
# w.reshape(Cout, -1)); the matrix product, the LayerNorm and the scatter back into a map of zeros are ordinary ONNX
# operators, so the product runs in the runtime's own matrix library. Same values as rvt.SparseDown (fill 0).

def patch_gather_eager(x, mask, k, stride, pad):
    B, C, H, W = x.shape
    pos = mask.reshape(-1).nonzero().squeeze(1).to(torch.int64)
    cols = F.unfold(x, k, padding=pad, stride=stride)            # (B, C k k, Ho Wo), channel outermost
    rows = cols.transpose(1, 2).reshape(-1, C * k * k)           # (B Ho Wo, C k k), row = b Ho Wo + y Wo + x
    return torch.index_select(rows, 0, pos), pos


class PatchGatherFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, mask, k, stride, pad):
        return patch_gather_eager(x, mask, k, stride, pad)

    @staticmethod
    def symbolic(g, x, mask, k, stride, pad):
        rows, pos = g.op('rvt::PatchGather', x, mask, k_i=int(k), stride_i=int(stride), pad_i=int(pad), outputs=2)
        try:
            kk = x.type().sizes()[1] * k * k
        except Exception:
            kk = None
        return _set_type(rows, x, None, [None, kk]), _set_type(pos, x, torch.int64, [None])


def down_gather_forward(down, x, mask):
    """Called by RNNDetectorStage.forward when stage.rt_down and stage.rt_down_gather are set (stages 2 to 4):
    the convolution and its LayerNorm at the active tokens only, 0 elsewhere (as rvt.SparseDown with fill_bias 0)."""
    conv, norm = down.conv, down.norm
    assert conv.bias is None and conv.kernel_size[0] == conv.kernel_size[1] and conv.stride[0] == conv.stride[1]
    k, stride, pad = conv.kernel_size[0], conv.stride[0], conv.padding[0]
    B, _, H, W = (int(v) for v in x.shape)
    Ho, Wo = (H + 2 * pad - k) // stride + 1, (W + 2 * pad - k) // stride + 1
    w = conv.weight
    Cout = int(w.shape[0])
    rows, pos = PatchGatherFn.apply(x, mask, k, stride, pad)
    y = norm(F.linear(rows, w.reshape(Cout, -1)))               # MatMul + LayerNormalization on the gathered rows
    out = torch.zeros((B * Ho * Wo, Cout), dtype=x.dtype).index_put((pos,), y)
    return out.reshape(B, Ho, Wo, Cout)


def active_masks(x, f=4, thr=1.0, all_active=False):
    return list(ActiveMasksFn.apply(x, f, thr, bool(all_active)))


# ----------------------------------------------------------------------------------------------------------------
# The stage-1 rule and the rules of stages 2 to 4: rvt.StageMasks, rvt.RestLSTM, rvt.EventConv and the
# bias fill of rvt.SparseDown (csrc/rvt_ops.cpp). Rule codes of the operators: (rule, num, den).
RULE_CODES = {'any': (0, 1, 1), 'frac25': (1, 1, 4), 'top50': (2, 1, 2)}


def s1_window_eager(x, thr=1.0):
    """Flag W of every stage-1 token: sum of |x| over the 20 channels and the 7 x 7 window (kernel 7, stride 4,
    padding 3; the padded area counts 0) >= thr. (B, H/4, W/4) bool."""
    pix = x.abs().sum(dim=1, keepdim=True)
    win = F.avg_pool2d(pix, 7, stride=4, padding=3, count_include_pad=True, divisor_override=1)
    return win[:, 0] >= thr


def stage_masks_eager(x, rule, num, den, thr=1.0, all_active=False):
    """Masks m1 .. m4 and w1 (uint8) of rvt.StageMasks (see compute_masks in csrc/rvt_ops.cpp)."""
    import math
    b, c, h, w = x.shape
    s1 = x.abs().sum(dim=1).reshape(b, h // 4, 4, w // 4, 4).sum(dim=(2, 4))
    H1, W1 = s1.shape[1], s1.shape[2]
    if all_active:
        out = [torch.ones((b, H1 >> l, W1 >> l), dtype=torch.uint8) for l in range(4)]
        return out + [torch.ones((b, H1, W1), dtype=torch.uint8)]
    out = []
    if rule == 2:
        for l in range(4):
            bs = 1 << l
            cnt = s1.reshape(b, H1 // bs, bs, W1 // bs, bs).sum(dim=(2, 4))
            n = cnt.shape[1] * cnt.shape[2]
            k = math.ceil(num * n / den)
            kth = torch.topk(cnt.reshape(b, -1), k, dim=1).values[:, k - 1]
            out.append(cnt >= kth.clamp(min=thr).view(b, 1, 1))
    else:
        m1 = s1 >= thr
        out.append(m1)
        for l in range(1, 4):
            bs = 1 << l
            cnt = m1.to(torch.int32).reshape(b, H1 // bs, bs, W1 // bs, bs).sum(dim=(2, 4))
            need = 1 if rule == 0 else -(-num * bs * bs // den)
            out.append(cnt >= need)
    return [m.to(torch.uint8) for m in out] + [s1_window_eager(x, thr).to(torch.uint8)]


class StageMasksFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, rule, num, den, thr, all_active):
        return tuple(stage_masks_eager(x, rule, num, den, thr, all_active))

    @staticmethod
    def symbolic(g, x, rule, num, den, thr, all_active):
        outs = g.op('rvt::StageMasks', x, rule_i=int(rule), num_i=int(num), den_i=int(den), thr_f=float(thr),
                    all_active_i=int(all_active), outputs=5)
        try:
            b, _, h, w = x.type().sizes()
            sizes = [[b, h // 4 // 2 ** l, w // 4 // 2 ** l] for l in range(4)] + [[b, h // 4, w // 4]]
        except Exception:
            sizes = [None] * 5
        return tuple(_set_type(o, x, torch.uint8, s) for o, s in zip(outs, sizes))


def stage_masks(x, rule_name, thr=1.0, all_active=False):
    rule, num, den = RULE_CODES[rule_name]
    return list(StageMasksFn.apply(x, rule, num, den, float(thr), bool(all_active)))


def rest_lstm_eager(x, h, c, e, w, hr, cr, w_t, b, eps):
    """The stage-1 LSTM under the stage-1 rule (rvt.RestLSTM). x (B, H, W, C), h, c (B, C, H, W), e, w (B, H, W)."""
    B, H, W, C = x.shape
    dist = (h - hr.view(1, C, 1, 1)).abs().mean(1)
    upd = (e != 0) | (w != 0) | (dist > eps)
    xt = x.reshape(-1, C)
    ht = h.permute(0, 2, 3, 1).reshape(-1, C)
    ct = c.permute(0, 2, 3, 1).reshape(-1, C)
    idx = upd.reshape(-1).nonzero().squeeze(1)
    mix = torch.cat([xt[idx], ht[idx]], 1) @ w_t + b
    gates = torch.sigmoid(mix[:, :3 * C])
    f, i, o = gates[:, :C], gates[:, C:2 * C], gates[:, 2 * C:]
    cn = f * ct[idx] + i * torch.tanh(mix[:, 3 * C:])
    hn = o * torch.tanh(cn)
    ho = hr.view(1, C).expand(B * H * W, C).clone()
    co = cr.view(1, C).expand(B * H * W, C).clone()
    ho[idx] = hn
    co[idx] = cn
    return (ho.reshape(B, H, W, C).permute(0, 3, 1, 2).contiguous(),
            co.reshape(B, H, W, C).permute(0, 3, 1, 2).contiguous(), upd.to(torch.uint8), dist)


class RestLSTMFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, h, c, e, w, hr, cr, w_t, b, eps, debug):
        ho, co, upd, dist = rest_lstm_eager(x, h, c, e, w, hr, cr, w_t, b, eps)
        return (ho, co, upd, dist) if debug else (ho, co)

    @staticmethod
    def symbolic(g, x, h, c, e, w, hr, cr, w_t, b, eps, debug):
        outs = g.op('rvt::RestLSTM', x, h, c, e, w, hr, cr, w_t, b, eps_f=float(eps), outputs=4 if debug else 2)
        if debug:
            ho, co, upd, dist = outs
            return (_set_type(ho, h), _set_type(co, h), _set_type(upd, e, torch.uint8), _set_type(dist, e, torch.float32))
        ho, co = outs
        return _set_type(ho, h), _set_type(co, h)


def rest_lstm_forward(stage, x, h_and_c_previous, e, w):
    """Called by RNNDetectorStage.forward when stage.rt_lstm == 'rest' (stage 1 with the stage-1 rule)."""
    B, H, W, C = x.shape
    if h_and_c_previous is None:
        z = torch.zeros((B, C, H, W), dtype=x.dtype)
        h_and_c_previous = (z, z)
    h, c = h_and_c_previous
    wm, b = lstm_weights(stage.lstm)
    r = stage.rt_s1
    debug = bool(getattr(stage, 'rt_s1_debug', False))
    res = RestLSTMFn.apply(x, h, c, e, w, r['h_rest'].reshape(C), r['c_rest'].reshape(C), wm.t(), b, float(r['eps']),
                           debug)
    if debug:
        stage.rt_last_upd, stage.rt_last_dist = res[2], res[3]
    return res[0], res[1]


def event_conv_eager(x, w, lnw, lnb, eps, rule, num, den, thr=1.0):
    """Rvt.EventConv in plain PyTorch (dense convolution, LayerNorm, the bias at the tokens without W; the masks)."""
    masks = stage_masks_eager(x, rule, num, den, thr)
    y = F.conv2d(x, w, None, stride=4, padding=3).permute(0, 2, 3, 1)
    y = F.layer_norm(y, (y.shape[-1],), lnw, lnb, eps)
    wm = (masks[4] != 0).unsqueeze(-1)
    y = torch.where(wm, y, lnb.view(1, 1, 1, -1).expand_as(y))
    return [y] + masks


class EventConvFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, w_t, lnw, lnb, w, eps, rule, num, den, thr):
        return tuple(event_conv_eager(x, w, lnw, lnb, eps, rule, num, den, thr))

    @staticmethod
    def symbolic(g, x, w_t, lnw, lnb, w, eps, rule, num, den, thr):
        outs = g.op('rvt::EventConv', x, w_t, lnw, lnb, eps_f=float(eps), rule_i=int(rule), num_i=int(num),
                    den_i=int(den), thr_f=float(thr), k_i=7, stride_i=4, pad_i=3, outputs=6)
        try:
            b, _, h, wd = x.type().sizes()
            co = w.type().sizes()[0]
            sizes = [[b, h // 4, wd // 4, co]] + [[b, h // 4 // 2 ** l, wd // 4 // 2 ** l] for l in range(4)] + \
                [[b, h // 4, wd // 4]]
        except Exception:
            sizes = [None] * 6
        return tuple(_set_type(o, x, None if i == 0 else torch.uint8, s) for i, (o, s) in enumerate(zip(outs, sizes)))


def event_conv(x, down, rule_name, thr=1.0):
    """The stage-1 convolution and LayerNorm (down = ConvDownsampling_Cf2Cl of stage 1) driven by the events, and the
    masks: returns y (B, H/4, W/4, C), m1 .. m4, w1."""
    conv, norm = down.conv, down.norm
    assert conv.bias is None and conv.kernel_size == (7, 7) and conv.stride == (4, 4) and conv.padding == (3, 3)
    w = conv.weight
    w_t = w.reshape(w.shape[0], -1).t()
    rule, num, den = RULE_CODES[rule_name]
    return list(EventConvFn.apply(x, w_t, norm.weight, norm.bias, w, float(norm.eps), rule, num, den, float(thr)))
