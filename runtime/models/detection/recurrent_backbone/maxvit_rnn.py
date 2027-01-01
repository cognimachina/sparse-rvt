from typing import Dict, Optional, Tuple

import torch as th
import torch.nn as nn
from omegaconf import DictConfig, OmegaConf

try:
    from torch import compile as th_compile
except ImportError:
    th_compile = None

from data.utils.types import FeatureMap, BackboneFeatures, LstmState, LstmStates
from models.layers.rnn import DWSConvLSTM2d
from models.layers.maxvit.maxvit import (
    PartitionAttentionCl,
    nhwC_2_nChw,
    get_downsample_layer_Cf2Cl,
    PartitionType,
    topk_indices)

from .base import BaseDetector


class RNNDetector(BaseDetector):
    def __init__(self, mdl_config: DictConfig):
        super().__init__()

        ###### Config ######
        in_channels = mdl_config.input_channels
        embed_dim = mdl_config.embed_dim

        # Activity-driven dynamic sparsity configuration.
        # Disabled by default so the original RVT-T path is preserved.
        self.activity_sparsity_enable = mdl_config.activity_sparsity.enable
        self.activity_sparsity_retention = mdl_config.activity_sparsity.retention
        self.activity_sparsity_selection = str(
            mdl_config.activity_sparsity.selection
        )
        self.activity_sparsity_stages = tuple(
            int(x) for x in mdl_config.activity_sparsity.get('stages', [1])
        )
        assert self.activity_sparsity_selection in ('activity', 'random')
        assert all(stage in (1, 2, 3, 4)
                   for stage in self.activity_sparsity_stages)
        # run the global Top-K on the CPU (the Raspberry Pi's tie order) during GPU training.
        self.topk_on_cpu = False
        # switches (default off). export_friendly: the sparse path in a form the ONNX exporter can
        # trace (maxvit.py, PartitionAttentionCl._forward_export); the stage's Top-K indices are passed down for
        # the sparse MLP. topk_tie_rule: 'torch' = torch.topk (original); 'lowest_index' = lower index first
        # among equal scores (the ONNX TopK rule), for the control run of the correctness gate.
        self.export_friendly = False
        self.topk_tie_rule = 'torch'
        # switches (default off). activity_rule: 'topk' = the existing Top-K rules; 'active' = a
        # stage-1 token is kept if its 4 x 4 pixels hold at least 1 event (sum of |x| over the pixels and the 20
        # input channels >= 1; no Top-K, no ties), in stages 2 to 4 a token is kept if one of the 2 x 2 tokens of the
        # previous stage that it covers is kept (the rule "active"). rt_ops: the masks are made
        # by the custom operator rvt.ActiveMasks (runtime/rt_ops.py) for the ONNX export. rt_all_active: every token
        # counts as kept (control: all tokens through the same operators).
        self.activity_rule = 'topk'
        self.rt_ops = False
        self.rt_all_active = False
        # switches (default off). rt_stage_rule: the rule of the stage masks with rt_ops ('any' = the
        # rule above; 'frac25', 'top50' = the fraction rule and Top-K on event counts, made by rvt.StageMasks).
        # rt_s1_conv: the stage-1 convolution, 'dense' (ordinary operators), 'sparse' (rvt.SparseDown at the tokens
        # with W, the LayerNorm bias elsewhere) or 'event' (rvt.EventConv, which also makes the masks).
        self.rt_stage_rule = 'any'
        self.rt_s1_conv = 'dense'
        dim_multiplier_per_stage = tuple(mdl_config.dim_multiplier)
        num_blocks_per_stage = tuple(mdl_config.num_blocks)
        T_max_chrono_init_per_stage = tuple(mdl_config.T_max_chrono_init)
        enable_masking = mdl_config.enable_masking

        num_stages = len(num_blocks_per_stage)
        assert num_stages == 4

        assert isinstance(embed_dim, int)
        assert num_stages == len(dim_multiplier_per_stage)
        assert num_stages == len(num_blocks_per_stage)
        assert num_stages == len(T_max_chrono_init_per_stage)

        ###### Compile if requested ######
        compile_cfg = mdl_config.get('compile', None)
        if compile_cfg is not None:
            compile_mdl = compile_cfg.enable
            if compile_mdl and th_compile is not None:
                compile_args = OmegaConf.to_container(compile_cfg.args, resolve=True, throw_on_missing=True)
                self.forward = th_compile(self.forward, **compile_args)
            elif compile_mdl:
                print('Could not compile backbone because torch.compile is not available')
        ##################################

        input_dim = in_channels
        patch_size = mdl_config.stem.patch_size
        stride = 1
        self.stage_dims = [embed_dim * x for x in dim_multiplier_per_stage]

        self.stages = nn.ModuleList()
        self.strides = []
        self.stage_downsample_factors = []
        for stage_idx, (num_blocks, T_max_chrono_init_stage) in \
                enumerate(zip(num_blocks_per_stage, T_max_chrono_init_per_stage)):
            spatial_downsample_factor = patch_size if stage_idx == 0 else 2
            self.stage_downsample_factors.append(spatial_downsample_factor)
            stage_dim = self.stage_dims[stage_idx]
            enable_masking_in_stage = enable_masking and stage_idx == 0
            stage = RNNDetectorStage(dim_in=input_dim,
                                     stage_dim=stage_dim,
                                     spatial_downsample_factor=spatial_downsample_factor,
                                     num_blocks=num_blocks,
                                     enable_token_masking=enable_masking_in_stage,
                                     T_max_chrono_init=T_max_chrono_init_stage,
                                     stage_cfg=mdl_config.stage)
            stride = stride * spatial_downsample_factor
            self.strides.append(stride)

            input_dim = stage_dim
            self.stages.append(stage)

        self.num_stages = num_stages

    def get_stage_dims(self, stages: Tuple[int, ...]) -> Tuple[int, ...]:
        stage_indices = [x - 1 for x in stages]
        assert min(stage_indices) >= 0, stage_indices
        assert max(stage_indices) < len(self.stages), stage_indices
        return tuple(self.stage_dims[stage_idx] for stage_idx in stage_indices)

    def get_strides(self, stages: Tuple[int, ...]) -> Tuple[int, ...]:
        stage_indices = [x - 1 for x in stages]
        assert min(stage_indices) >= 0, stage_indices
        assert max(stage_indices) < len(self.stages), stage_indices
        return tuple(self.strides[stage_idx] for stage_idx in stage_indices)

    def forward(self, x: th.Tensor, prev_states: Optional[LstmStates] = None, token_mask: Optional[th.Tensor] = None) \
            -> Tuple[BackboneFeatures, LstmStates]:
        if prev_states is None:
            prev_states = [None] * self.num_stages
        assert len(prev_states) == self.num_stages
        states: LstmStates = list()
        output: Dict[int, FeatureMap] = {}

        # Build an independent activity-driven Top-K mask for each selected
        # stage from the dense feature map entering that stage. Activity is
        # aggregated over the same spatial region used by that stage's
        # downsampling operation, so the mask matches the stage output HxW.
        active_masks = None  # masks of the 'active' rule, one per stage
        for stage_idx, stage in enumerate(self.stages):
            stage_number = stage_idx + 1
            activity_sparse_mask = None
            selected_idx = None
            # Raw stage-resolution activity scores retained for the
            # per-partition Top-K diagnostic. Existing global Top-K behaviour
            # remains unchanged.
            activity_scores = None

            if (self.activity_rule == 'active' and self.activity_sparsity_enable and
                    stage_number in self.activity_sparsity_stages):
                if active_masks is None:
                    assert stage_idx == 0, "the 'active' rule needs stage 1 in activity_sparsity.stages"
                    active_masks = self._active_masks(x)
                activity_sparse_mask = active_masks[stage_idx]
            elif (self.activity_sparsity_enable and
                    stage_number in self.activity_sparsity_stages):
                b, c, h, w = x.shape
                factor = self.stage_downsample_factors[stage_idx]
                assert h % factor == 0 and w % factor == 0

                activity = x.abs().reshape(
                    b, c,
                    h // factor, factor,
                    w // factor, factor
                ).sum(dim=(1, 3, 5))

                # Preserve the continuous activity values before global Top-K
                # converts them into a Boolean mask. These scores will be used
                # later for independent Top-K selection inside each attention
                # partition.
                activity_scores = activity

                num_tokens = activity.shape[1] * activity.shape[2]
                if self.export_friendly:
                    # a plain int (the ONNX tracer gives shapes as tensors), so k is a constant
                    num_tokens = int(num_tokens)
                retention = float(self.activity_sparsity_retention)
                assert 0.0 < retention <= 1.0
                k = max(
                    1,
                    min(num_tokens, round(num_tokens * retention))
                )

                if self.activity_sparsity_selection == 'activity' and self.topk_on_cpu:
                    # CPU tie order (= Pi) for tied scores
                    selected_idx = th.topk(
                        activity.flatten(1).detach().float().cpu(), k=k, dim=1
                    ).indices.to(x.device)
                elif self.activity_sparsity_selection == 'activity' and self.topk_tie_rule != 'torch':
                    # other tie rule (control run of the runtime gate)
                    selected_idx = topk_indices(activity.flatten(1), k, self.topk_tie_rule)
                elif self.activity_sparsity_selection == 'activity':
                    selected_idx = th.topk(
                        activity.flatten(1), k=k, dim=1
                    ).indices
                else:
                    random_scores = th.rand(
                        (b, num_tokens),
                        device=x.device
                    )
                    selected_idx = th.topk(
                        random_scores, k=k, dim=1
                    ).indices

                activity_sparse_mask = th.zeros(
                    (b, num_tokens),
                    dtype=th.bool,
                    device=x.device
                )
                if self.export_friendly:
                    # scatter with a tensor source (the tracer rejects scatter_ with a bool scalar)
                    activity_sparse_mask = activity_sparse_mask.scatter(
                        1, selected_idx, th.ones_like(selected_idx, dtype=th.bool))
                else:
                    activity_sparse_mask.scatter_(1, selected_idx, True)
                activity_sparse_mask = activity_sparse_mask.view(
                    b, activity.shape[1], activity.shape[2]
                )

            x, state = stage(
                x,
                prev_states[stage_idx],
                token_mask if stage_idx == 0 else None,
                activity_sparse_mask,
                activity_scores,
                float(self.activity_sparsity_retention),
                active_idx=selected_idx if self.export_friendly else None
            )
            states.append(state)
            output[stage_number] = x

        return output, states

    def _active_masks(self, x: th.Tensor):
        """Masks of the 'active' rule for the 4 stages from the network input (B, C, H, W).
        with rt_stage_rule other than 'any', the stage-1 rule (stage 1 rt_lstm 'rest') or another
        stage-1 convolution, the masks and the flag W come from rvt.StageMasks or rvt.EventConv."""
        f = self.stage_downsample_factors[0]
        assert all(d == 2 for d in self.stage_downsample_factors[1:])
        st1 = self.stages[0]
        if self.rt_ops and (self.rt_stage_rule != 'any' or st1.rt_lstm == 'rest' or self.rt_s1_conv != 'dense'):
            from runtime import rt_ops
            assert f == 4
            if self.rt_s1_conv == 'event':
                assert not self.rt_all_active
                y1, m1, m2, m3, m4, w1 = rt_ops.event_conv(x, st1.downsample_cf2cl, self.rt_stage_rule)
                st1.rt_pre_down = y1
            else:
                m1, m2, m3, m4, w1 = rt_ops.stage_masks(x, self.rt_stage_rule, 1.0, self.rt_all_active)
            masks = [m1, m2, m3, m4]
            st1.rt_w_mask = w1
            self.rt_last_masks = masks
            self.rt_last_w = w1
            return masks
        self.rt_last_w = None  # no flag W on this path
        if self.rt_ops:
            from runtime import rt_ops
            masks = rt_ops.active_masks(x, f, 1.0, self.rt_all_active)
            self.rt_last_masks = masks
            return masks
        b, c, h, w = x.shape
        if self.rt_all_active:
            m = th.ones((b, h // f, w // f), dtype=th.bool, device=x.device)
        else:
            m = x.abs().sum(dim=1).reshape(b, h // f, f, w // f, f).sum(dim=(2, 4)) >= 1.0
        masks = [m]
        for factor in self.stage_downsample_factors[1:]:
            pm = masks[-1]
            hh, ww = pm.shape[1], pm.shape[2]
            masks.append(pm.reshape(b, hh // factor, factor, ww // factor, factor).any(dim=4).any(dim=2))
        self.rt_last_masks = masks
        return masks


class MaxVitAttentionPairCl(nn.Module):
    def __init__(self,
                 dim: int,
                 skip_first_norm: bool,
                 attention_cfg: DictConfig):
        super().__init__()

        self.att_window = PartitionAttentionCl(dim=dim,
                                               partition_type=PartitionType.WINDOW,
                                               attention_cfg=attention_cfg,
                                               skip_first_norm=skip_first_norm)
        self.att_grid = PartitionAttentionCl(dim=dim,
                                             partition_type=PartitionType.GRID,
                                             attention_cfg=attention_cfg,
                                             skip_first_norm=False)

        # Experimental diagnostic switch. False preserves the validated
        # stage-global Top-K baseline exactly.
        self.per_partition_topk = False

    def forward(self, x, activity_sparse_mask=None, activity_scores=None,
                activity_retention=None, active_idx=None):
        # The same global activity mask is rearranged according to the
        # Window-SA and Grid-SA partition layouts inside each attention layer.
        # activity_scores is carried separately for the per-partition Top-K
        # diagnostic; the existing global sparse path remains unchanged.
        # active_idx (the stage's global Top-K indices) is only given with export_friendly on.
        x = self.att_window(
            x,
            active_mask=activity_sparse_mask,
            activity_scores=activity_scores,
            activity_retention=activity_retention,
            per_partition_topk=self.per_partition_topk,
            active_idx=active_idx
        )
        x = self.att_grid(
            x,
            active_mask=activity_sparse_mask,
            activity_scores=activity_scores,
            activity_retention=activity_retention,
            per_partition_topk=self.per_partition_topk,
            active_idx=active_idx
        )
        return x


class RNNDetectorStage(nn.Module):
    """Operates with NCHW [channel-first] format as input and output.
    """

    def __init__(self,
                 dim_in: int,
                 stage_dim: int,
                 spatial_downsample_factor: int,
                 num_blocks: int,
                 enable_token_masking: bool,
                 T_max_chrono_init: Optional[int],
                 stage_cfg: DictConfig):
        super().__init__()
        assert isinstance(num_blocks, int) and num_blocks > 0
        downsample_cfg = stage_cfg.downsample
        lstm_cfg = stage_cfg.lstm
        attention_cfg = stage_cfg.attention

        self.downsample_cf2cl = get_downsample_layer_Cf2Cl(dim_in=dim_in,
                                                           dim_out=stage_dim,
                                                           downsample_factor=spatial_downsample_factor,
                                                           downsample_cfg=downsample_cfg)
        blocks = [MaxVitAttentionPairCl(dim=stage_dim,
                                        skip_first_norm=i == 0 and self.downsample_cf2cl.output_is_normed(),
                                        attention_cfg=attention_cfg) for i in range(num_blocks)]
        self.att_blocks = nn.ModuleList(blocks)
        self.lstm = DWSConvLSTM2d(dim=stage_dim,
                                  dws_conv=lstm_cfg.dws_conv,
                                  dws_conv_only_hidden=lstm_cfg.dws_conv_only_hidden,
                                  dws_conv_kernel_size=lstm_cfg.dws_conv_kernel_size,
                                  cell_update_dropout=lstm_cfg.get('drop_cell_update', 0))

        ###### Mask Token ################
        self.mask_token = nn.Parameter(th.zeros(1, 1, 1, stage_dim),
                                       requires_grad=True) if enable_token_masking else None
        if self.mask_token is not None:
            th.nn.init.normal_(self.mask_token, std=.02)
        ##################################
        # switch (default None). 'fused' or 'split': the LSTM of the stage computes only the tokens of
        # the stage mask (the active tokens) as custom operators (runtime/rt_ops.py); the other tokens hold h and c.
        self.rt_lstm = None
        # switch (default False). True: the downsampling convolution and its LayerNorm only at the
        # active tokens (rvt.SparseDown), 0 elsewhere. Exact only with the sparse LSTM in this stage (nothing then reads
        # the features of the inactive tokens), so it needs rt_lstm.
        self.rt_down = False
        # switch (default False). With rt_down: the gather form (rvt.PatchGather + the matrix product,
        # LayerNorm and scatter as ordinary operators) instead of rvt.SparseDown. Stages 2 to 4 only (not with 'rest').
        self.rt_down_gather = False
        # rt_lstm 'rest' (stage 1): the stage-1 rule (rvt.RestLSTM), rest state and eps in rt_s1
        # (dict h_rest, c_rest, eps); 'fused_all': the fused LSTM operator on every token. rt_w_mask (the flag W) and
        # rt_pre_down (the output of rvt.EventConv) are set by the backbone for the frame being computed.
        self.rt_s1 = None
        self.rt_s1_debug = False
        self.rt_w_mask = None
        self.rt_pre_down = None

    def forward(self, x: th.Tensor,
                h_and_c_previous: Optional[LstmState] = None,
                token_mask: Optional[th.Tensor] = None,
                activity_sparse_mask: Optional[th.Tensor] = None,
                activity_scores: Optional[th.Tensor] = None,
                activity_retention: Optional[float] = None,
                active_idx: Optional[th.Tensor] = None) \
            -> Tuple[FeatureMap, LstmState]:
        if self.rt_pre_down is not None:
            # the stage-1 convolution was computed by rvt.EventConv (with the masks)
            assert self.rt_lstm == 'rest', 'the event-driven convolution needs the stage-1 rule'
            x = self.rt_pre_down
            self.rt_pre_down = None
        elif self.rt_down and activity_sparse_mask is not None:
            # sparse downsampling (needs the sparse LSTM of this stage)
            assert self.rt_lstm is not None, 'rt_down needs the sparse LSTM in the same stage'
            assert all(b.att_window.sparse_mlp and b.att_grid.sparse_mlp and b.att_window.rt_form and b.att_grid.rt_form
                       for b in self.att_blocks), 'rt_down needs the sparse MLP and the operators in the same stage'
            from runtime import rt_ops
            if self.rt_down_gather:
                # the gather form (same values as rvt.SparseDown with fill 0)
                assert self.rt_lstm != 'rest', 'the gather form is for stages 2 to 4'
                x = self.downsample_cf2cl(x, rt_gather_mask=activity_sparse_mask)
            elif self.rt_lstm == 'rest':
                # stage 1 with the stage-1 rule: the convolution at the tokens with W, the LayerNorm
                # bias elsewhere (the value of a token without events in its window)
                x = rt_ops.down_forward(self.downsample_cf2cl, x, self.rt_w_mask, fill_bias=1)
            else:
                x = rt_ops.down_forward(self.downsample_cf2cl, x, activity_sparse_mask)
        else:
            x = self.downsample_cf2cl(x)  # N C H W -> N H W C
        if token_mask is not None:
            assert self.mask_token is not None, 'No mask token present in this stage'
            x[token_mask] = self.mask_token
        for blk in self.att_blocks:
            x = blk(
                x,
                activity_sparse_mask=activity_sparse_mask,
                activity_scores=activity_scores,
                activity_retention=activity_retention,
                active_idx=active_idx
            )
        if self.rt_lstm == 'rest' and activity_sparse_mask is not None:
            # the stage-1 rule (E = the stage mask, W = rt_w_mask)
            from runtime import rt_ops
            h_c_tuple = rt_ops.rest_lstm_forward(self, x, h_and_c_previous, activity_sparse_mask, self.rt_w_mask)
            return h_c_tuple[0], h_c_tuple
        if self.rt_lstm is not None and activity_sparse_mask is not None:
            # sparse LSTM of the active tokens (hold), from the channels-last stage output
            from runtime import rt_ops
            h_c_tuple = rt_ops.lstm_forward(self, x, h_and_c_previous, activity_sparse_mask)
            return h_c_tuple[0], h_c_tuple
        x = nhwC_2_nChw(x)  # N H W C -> N C H W
        h_c_tuple = self.lstm(x, h_and_c_previous)
        x = h_c_tuple[0]
        return x, h_c_tuple
