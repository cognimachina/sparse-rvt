"""Custom symbolic for the legacy (TorchScript-based) ONNX exporter of torch 2.6.0.

The FPN upsamples with interpolate(scale_factor=2, mode='nearest-exact'). The exporter has no symbolic for
aten::_upsample_nearest_exact2d. PyTorch's nearest-exact takes src = floor((dst + 0.5) / scale), which is ONNX
Resize with mode 'nearest', coordinate_transformation_mode 'half_pixel' and nearest_mode 'round_prefer_ceil'
(round_prefer_ceil(y) = floor(y + 0.5) with y = (dst + 0.5) / scale - 0.5).
"""
import torch
from torch.onnx import register_custom_op_symbolic
from torch.onnx import symbolic_helper as sh


def _upsample_nearest_exact2d(g, input, output_size, scale_factors):
    roi = g.op('Constant', value_t=torch.tensor([], dtype=torch.float32))
    if not sh._is_none(scale_factors):
        sf = sh._maybe_get_const(scale_factors, 'fs')
        assert isinstance(sf, (list, tuple)) and len(sf) == 2, sf
        scales = g.op('Constant', value_t=torch.tensor([1.0, 1.0, float(sf[0]), float(sf[1])], dtype=torch.float32))
        return g.op('Resize', input, roi, scales, coordinate_transformation_mode_s='half_pixel',
                    mode_s='nearest', nearest_mode_s='round_prefer_ceil')
    sizes_hw = sh._maybe_get_const(output_size, 'is')
    assert isinstance(sizes_hw, (list, tuple)) and len(sizes_hw) == 2, sizes_hw
    shape = g.op('Shape', input)
    nc = g.op('Slice', shape, g.op('Constant', value_t=torch.tensor([0])), g.op('Constant', value_t=torch.tensor([2])))
    sizes = g.op('Concat', nc, g.op('Constant', value_t=torch.tensor(list(sizes_hw), dtype=torch.int64)), axis_i=0)
    return g.op('Resize', input, roi, g.op('Constant', value_t=torch.tensor([], dtype=torch.float32)), sizes,
                coordinate_transformation_mode_s='half_pixel', mode_s='nearest', nearest_mode_s='round_prefer_ceil')


def register(opset):
    register_custom_op_symbolic('aten::_upsample_nearest_exact2d', _upsample_nearest_exact2d, opset)
