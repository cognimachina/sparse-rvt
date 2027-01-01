from typing import Optional, Tuple

import torch as th
import torch.nn as nn


class DWSConvLSTM2d(nn.Module):
    """LSTM with (depthwise-separable) Conv option in NCHW [channel-first] format.
    """

    def __init__(self,
                 dim: int,
                 dws_conv: bool = True,
                 dws_conv_only_hidden: bool = True,
                 dws_conv_kernel_size: int = 3,
                 cell_update_dropout: float = 0.):
        super().__init__()
        assert isinstance(dws_conv, bool)
        assert isinstance(dws_conv_only_hidden, bool)
        self.dim = dim

        xh_dim = dim * 2
        gates_dim = dim * 4
        conv3x3_dws_dim = dim if dws_conv_only_hidden else xh_dim
        self.conv3x3_dws = nn.Conv2d(in_channels=conv3x3_dws_dim,
                                     out_channels=conv3x3_dws_dim,
                                     kernel_size=dws_conv_kernel_size,
                                     padding=dws_conv_kernel_size // 2,
                                     groups=conv3x3_dws_dim) if dws_conv else nn.Identity()
        self.conv1x1 = nn.Conv2d(in_channels=xh_dim,
                                 out_channels=gates_dim,
                                 kernel_size=1)
        self.conv_only_hidden = dws_conv_only_hidden
        self.cell_update_dropout = nn.Dropout(p=cell_update_dropout)

    def forward(self, x: th.Tensor, h_and_c_previous: Optional[Tuple[th.Tensor, th.Tensor]] = None) \
            -> Tuple[th.Tensor, th.Tensor]:
        """
        :param x: (N C H W)
        :param h_and_c_previous: ((N C H W), (N C H W))
        :return: ((N C H W), (N C H W))
        """
        if h_and_c_previous is None:
            # generate zero states
            hidden = th.zeros_like(x)
            cell = th.zeros_like(x)
            h_and_c_previous = (hidden, cell)
        h_tm1, c_tm1 = h_and_c_previous

        if self.conv_only_hidden:
            h_tm1 = self.conv3x3_dws(h_tm1)
        xh = th.cat((x, h_tm1), dim=1)
        if not self.conv_only_hidden:
            xh = self.conv3x3_dws(xh)
        mix = self.conv1x1(xh)

        gates, cell_input = th.tensor_split(mix, [self.dim * 3], dim=1)
        assert gates.shape[1] == cell_input.shape[1] * 3

        gates = th.sigmoid(gates)
        forget_gate, input_gate, output_gate = th.tensor_split(gates, 3, dim=1)
        assert forget_gate.shape == input_gate.shape == output_gate.shape

        cell_input = self.cell_update_dropout(th.tanh(cell_input))

        c_t = forget_gate * c_tm1 + input_gate * cell_input
        h_t = output_gate * th.tanh(c_t)

        return h_t, c_t

    def forward_sparse(self, x: th.Tensor, h_and_c_previous: Optional[Tuple[th.Tensor, th.Tensor]],
                       keep_mask: th.Tensor, skip: str = 'hold', inplace_state: bool = False,
                       gemm: str = 'linear') -> Tuple[th.Tensor, th.Tensor]:
        """Run the LSTM only on the kept tokens (gather, compute, scatter back).

        Only for the per-token LSTM (dws_conv False: the gates of a token depend only on its own x, h and c), so the
        kept tokens get exactly the values of the dense LSTM (up to float rounding of a different GEMM).
        :param x: (N C H W)
        :param keep_mask: (N H W) bool, True = token is computed
        :param skip: what a skipped token gets. 'hold': h and c unchanged (its output is its old h);
                     'zero': h and c set to 0.
        :param inplace_state: only for inference (ignored while gradients are recorded): write the kept tokens
                     into the previous state tensors instead of into copies. Same values; saves two full copies per
                     call. The previous state tensors (= the previous frame's stage output) are then overwritten, so
                     only a caller that does not keep them may use it (the Pi benchmark loop).
        :param gemm: 'linear' (default): one matrix product on the (K, 2C) kept tokens; 'conv': the same 1x1
                     convolution kernel as the dense path, on the kept tokens laid out as a (1, 2C, K, 1)
                     channels-last tensor (a timing option; same values up to float rounding).
        :return: ((N C H W), (N C H W)), channels-last in memory like the dense path
        """
        assert isinstance(self.conv3x3_dws, nn.Identity), 'sparse LSTM needs the per-token LSTM (dws_conv=False)'
        assert skip in ('hold', 'zero'), skip
        N, C, H, W = x.shape
        x_tok = x.permute(0, 2, 3, 1).reshape(N * H * W, C)  # a view if x is channels-last in memory
        if h_and_c_previous is None:
            h_tok = th.zeros_like(x_tok)
            c_tok = th.zeros_like(x_tok)
        else:
            h_tm1, c_tm1 = h_and_c_previous
            h_tok = h_tm1.permute(0, 2, 3, 1).reshape(N * H * W, C)
            c_tok = c_tm1.permute(0, 2, 3, 1).reshape(N * H * W, C)
        idx = keep_mask.reshape(N * H * W).nonzero().squeeze(1)

        xh = th.cat((x_tok.index_select(0, idx), h_tok.index_select(0, idx)), dim=1)  # (K, 2C), same order as dense
        if gemm == 'conv':
            K = xh.shape[0]
            mix = self.conv1x1(xh.view(1, K, 1, 2 * C).permute(0, 3, 1, 2))  # (1, 4C, K, 1)
            mix = mix.permute(0, 2, 3, 1).reshape(K, 4 * C)
        else:
            mix = nn.functional.linear(xh, self.conv1x1.weight.reshape(self.conv1x1.weight.shape[0], -1),
                                       self.conv1x1.bias)  # (K, 4C)
        gates, cell_input = th.tensor_split(mix, [self.dim * 3], dim=1)
        gates = th.sigmoid(gates)
        forget_gate, input_gate, output_gate = th.tensor_split(gates, 3, dim=1)
        cell_input = self.cell_update_dropout(th.tanh(cell_input))
        c_new = forget_gate * c_tok.index_select(0, idx) + input_gate * cell_input
        h_new = output_gate * th.tanh(c_new)

        if skip == 'hold':
            base_h, base_c = h_tok, c_tok
        else:
            base_h = base_c = th.zeros_like(x_tok)
        if inplace_state and not th.is_grad_enabled():
            if skip == 'zero':
                base_c = th.zeros_like(x_tok)
            h_out = base_h.index_copy_(0, idx, h_new.to(base_h.dtype))
            c_out = base_c.index_copy_(0, idx, c_new.to(base_c.dtype))
        else:
            h_out = base_h.index_copy(0, idx, h_new.to(base_h.dtype))
            c_out = base_c.index_copy(0, idx, c_new.to(base_c.dtype))
        h_out = h_out.view(N, H, W, C).permute(0, 3, 1, 2)
        c_out = c_out.view(N, H, W, C).permute(0, 3, 1, 2)
        return h_out, c_out
