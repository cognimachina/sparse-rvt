import math
import re
from fractions import Fraction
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
    PartitionType)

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
        # grouped per-partition K (None = off). Set it with set_grouped_k(); see gk_stage_selection().
        self.gk = None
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
        gk_cache = {}  # stage-1 counts and activity, for the rule of stages 2 to 4

        # Build an independent activity-driven Top-K mask for each selected
        # stage from the dense feature map entering that stage. Activity is
        # aggregated over the same spatial region used by that stage's
        # downsampling operation, so the mask matches the stage output HxW.
        for stage_idx, stage in enumerate(self.stages):
            stage_number = stage_idx + 1
            activity_sparse_mask = None
            # Raw stage-resolution activity scores retained for the
            # per-partition Top-K diagnostic. Existing global Top-K behaviour
            # remains unchanged.
            activity_scores = None

            if (self.activity_sparsity_enable and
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
                activity_sparse_mask.scatter_(1, selected_idx, True)
                activity_sparse_mask = activity_sparse_mask.view(
                    b, activity.shape[1], activity.shape[2]
                )

            if self.gk is not None and activity_scores is not None:
                x, state = stage(
                    x,
                    prev_states[stage_idx],
                    token_mask if stage_idx == 0 else None,
                    activity_sparse_mask,
                    activity_scores,
                    float(self.activity_sparsity_retention),
                    gk_sel=self.gk_stage_selection(stage_number, activity_scores, gk_cache)
                )
            else:
                x, state = stage(
                    x,
                    prev_states[stage_idx],
                    token_mask if stage_idx == 0 else None,
                    activity_sparse_mask,
                    activity_scores,
                    float(self.activity_sparsity_retention)
                )
            states.append(state)
            output[stage_number] = x

        return output, states

    # ----------
    GK_OFFSET = float(2 ** 23)  # added to the pooled event count of active tokens: integers stay exact in float32

    def gk_stage_selection(self, stage_number: int, scores: th.Tensor, cache: dict) -> dict:
        """Selection input of one stage for the grouped per-partition K: a key map (higher = kept first) and an
        activity map (None = every token counts as active), plus cap, level step and execution path.

        Stage 1: key = the stage-1 activity score (events in the 4 x 4 pixels of the token, summed over the 20
        channels), active = score >= thr (thr None: all tokens active, i.e. per-partition Top-K with K = cap).
        Stages 2 to 4 (gk['lower']):
          'propagate'      a token is active if any stage-1 token it covers is active; key = events in the area it
                           covers (sum of the stage-1 scores), + 2^23 if active. Exact integers on every device.
          'propagate_feat' same activity; key = the feature score of the stage, active tokens first.
          'topk40'         per-partition Top-K: every token active, cap 40 (one level of 40).
          'frac12', 'frac25', 'frac50' (the fraction rule, see FRAC_RULES): a token that covers b x b
                           stage-1 tokens (b = 2, 4, 8 in stages 2, 3, 4) is active if at least ceil(f * b * b) of
                           them are active, counted on the stage-1 map directly (not stage by stage); f = 1/8, 1/4,
                           1/2. Key as in 'propagate': events in the area it covers, + 2^23 if active.
        gk['lower'] = 'top<P>' (e.g. 'top50', 'top25'; P = share in % of the tokens of a stage) is the
        rule of ALL FOUR stages, stage 1 included ("Top-K on event counts"). Each stage on its own (no propagation):
          count = events in the pixel area of the token (4 x 4, 8 x 8, 16 x 16, 32 x 32 pixels in stages 1 to 4; the
                  sum of the stage-1 scores it covers; padded pixels count 0). Exact integers on every device.
          active = count >= max(thr, the K-th largest count of the stage in this sample), K = ceil(P / 100 * N),
                  N = tokens of the stage. thr = the eligibility threshold (1 = a token without events is never
                  kept). All tokens tied at the cut are kept (no tie rule), so more than K tokens may be kept;
                  if at most K tokens reach thr, exactly these are kept. Per sample of the batch.
          key   = count + 2^23 if active (the kept tokens first, as in 'propagate').
        The stage's own map 'active' is also the mask of the sparse LSTM 'active'.
        """
        gk = self.gk
        cap, level, mode = int(gk['cap']), int(gk['level']), gk['exec']
        top = topk_event_share(gk.get('lower', 'propagate'))
        if top is not None:  # Top-K on event counts, every stage on its own
            if stage_number == 1:
                counts = scores  # events in the 4 x 4 pixels of each token, summed over the 20 channels
                cache['s1'] = scores
            else:
                s1 = cache['s1']
                b, h, w = scores.shape
                f = s1.shape[1] // h
                assert s1.shape[1] == h * f and s1.shape[2] == w * f
                counts = s1.reshape(b, h, f, w, f).sum(dim=(2, 4))  # events in the token's f x f stage-1 tokens
            thr = gk.get('thr', 1.0)
            assert thr is not None, "Top-K on event counts needs the eligibility threshold thr (1 = at least 1 event)"
            active = topk_event_keep(counts, top, float(thr))
            key = counts + active.to(counts.dtype) * self.GK_OFFSET
            return dict(key=key, active=active, cap=cap, level=level, exec=mode)
        if stage_number == 1:
            thr = gk.get('thr', 1.0)
            active = None if thr is None else scores >= float(thr)
            cache['s1'] = scores
            cache['a1'] = active
            return dict(key=scores, active=active, thr=None if thr is None else float(thr), cap=cap, level=level,
                        exec=mode)
        rule = gk.get('lower', 'propagate')
        if rule == 'topk40':
            return dict(key=scores, active=None, cap=40, level=level, exec=mode)
        a1 = cache['a1']
        b, h, w = scores.shape
        f = cache['s1'].shape[1] // h
        assert cache['s1'].shape[1] == h * f and cache['s1'].shape[2] == w * f
        if rule in FRAC_RULES:  # the fraction rule (f is the block size b here)
            need = frac_min_count(rule, f * f)
            active = None if a1 is None else a1.to(th.int32).reshape(b, h, f, w, f).sum(dim=(2, 4)) >= need
            key = cache['s1'].reshape(b, h, f, w, f).sum(dim=(2, 4))
            if active is not None:
                key = key + active.to(key.dtype) * self.GK_OFFSET
            return dict(key=key, active=active, cap=cap, level=level, exec=mode)
        if a1 is None:
            active = None
        else:
            active = a1.to(th.uint8).reshape(b, h, f, w, f).amax(dim=(2, 4)) > 0
        if rule == 'propagate':
            key = cache['s1'].reshape(b, h, f, w, f).sum(dim=(2, 4))
            if active is not None:
                key = key + active.to(key.dtype) * self.GK_OFFSET
        elif rule == 'propagate_feat':
            key = scores
            if active is not None:
                key = th.where(active, scores, scores - (scores.max() + 1))
        else:
            raise ValueError(f'unknown grouped-K rule for stages 2-4: {rule!r}')
        return dict(key=key, active=active, cap=cap, level=level, exec=mode)


_TOPK_EVENT_RULE = re.compile(r'top(\d+(?:\.\d+)?)')


def topk_event_share(rule) -> Optional[Fraction]:
    """The share of the rule 'top<P>' as an exact fraction (P in %, 0 < P <= 100; 'top50' -> 1/2,
    'top25' -> 1/4, 'top12.5' -> 1/8); None for every other rule ('propagate', 'propagate_feat', 'topk40')."""
    m = _TOPK_EVENT_RULE.fullmatch(str(rule))
    if m is None:
        return None
    share = Fraction(m.group(1)) / 100
    assert 0 < share <= 1, f'Top-K on event counts: share {rule!r} must be above 0 and at most 100 %'
    return share


def topk_event_k(share: Fraction, n: int) -> int:
    """K = ceil(share * N), exact (no floating-point rounding); 1 <= K <= N for 0 < share <= 1."""
    return math.ceil(share * n)


def topk_event_keep(counts: th.Tensor, share: Fraction, thr: float) -> th.Tensor:
    """Tokens kept by Top-K on event counts in one stage, each sample of the batch on its own.
    counts (B, H, W) = events in the pixel area of each token. N = H * W, K = ceil(share * N). A token is kept if
    count >= max(thr, the K-th largest count of its sample). Only the VALUE of the K-th largest count is used, so all
    tokens tied at the cut are kept and the result does not depend on any sort or tie order (more than K tokens may
    be kept); tokens below thr (thr 1: tokens without events) are never kept, so at most K tokens reaching thr are
    all kept. Returns a bool (B, H, W) map on the device of counts."""
    b = counts.shape[0]
    flat = counts.reshape(b, -1)
    k = topk_event_k(share, flat.shape[1])
    kth = th.topk(flat, k, dim=1, sorted=True).values[:, k - 1]  # K-th largest count of each sample
    cut = kth.clamp(min=float(thr))
    return counts >= cut.view(b, *([1] * (counts.dim() - 1)))


# the fraction rule for stages 2-4 (gk 'lower' value -> fraction f). A token of stage 2, 3 or 4 covers
# b x b stage-1 tokens (b = 2, 4, 8); it is active if the number of active stage-1 tokens among them is at least
# ceil(f * b * b): f = 1/4 needs 1 of 4, 4 of 16, 16 of 64; f = 1/8 needs 1, 2, 8; f = 1/2 needs 2, 8, 32.
# The names are fixed in this table (exact fractions), so 'frac12' means 1/8 and never 0.12.
FRAC_RULES = {'frac12': Fraction(1, 8), 'frac25': Fraction(1, 4), 'frac50': Fraction(1, 2)}


def frac_min_count(rule: str, n: int) -> int:
    """Smallest number of active stage-1 tokens out of n that makes a token active, ceil(f * n),
    computed with exact fractions."""
    q = FRAC_RULES[rule] * int(n)
    return -(-q.numerator // q.denominator)


def set_grouped_k(module: nn.Module, gk: Optional[dict]) -> int:
    """Switch the grouped per-partition K on (dict) or off (None) in every RNNDetector inside `module`,
    and name the attention blocks for the statistics (s1w = stage 1 window layer, s1g = stage 1 grid layer, ...).
    gk keys: cap (80 = no cap, 56, 40), level (8 or 16), thr (stage-1 threshold, default 1.0; None = all active),
    lower ('propagate', 'propagate_feat' or 'topk40'), exec ('padded', 'grouped' or 'grouped_naive').
    lower 'top<P>' (e.g. 'top50') = Top-K on event counts in all four stages (stage 1 included; thr is
    then the eligibility threshold of every stage and must be given); see gk_stage_selection().
    The rule needs activity sparsity enabled in all 4 stages (the scores are made there). Returns the number of
    backbones changed."""
    n = 0
    for mod in module.modules():
        if isinstance(mod, RNNDetector):
            if gk is not None:
                gk = dict(gk)
                assert gk.get('exec', 'padded') in ('padded', 'grouped', 'grouped_naive'), gk
                assert gk.get('lower', 'propagate') in ('propagate', 'propagate_feat', 'topk40') + tuple(FRAC_RULES) \
                    or topk_event_share(gk.get('lower')) is not None, gk
                if topk_event_share(gk.get('lower', 'propagate')) is not None:
                    # every partition must process exactly the kept tokens of the rule (no per-partition
                    # cap, no rounding), so that attention, sparse MLP and sparse LSTM use the same token set.
                    assert gk.get('thr', 1.0) is not None, \
                        'Top-K on event counts needs thr (the eligibility threshold; 1 = at least 1 event)'
                    assert int(gk.get('level', 8)) == 1 and int(gk['cap']) >= 80, \
                        f'Top-K on event counts needs cap 80 (every token of a Gen1 partition) and level 1: {gk}'
                gk.setdefault('exec', 'padded')
                gk.setdefault('lower', 'propagate')
                gk.setdefault('thr', 1.0)
                gk.setdefault('level', 8)
                assert int(gk['cap']) >= 1 and int(gk['level']) >= 1
                assert mod.activity_sparsity_enable and tuple(mod.activity_sparsity_stages) == (1, 2, 3, 4), \
                    'grouped K needs activity sparsity in stages 1-4'
            mod.gk = gk
            for si, stage in enumerate(mod.stages):
                for bi, blk in enumerate(stage.att_blocks):
                    blk.att_window.gk_tag = f's{si + 1}w' + (str(bi) if bi else '')
                    blk.att_grid.gk_tag = f's{si + 1}g' + (str(bi) if bi else '')
            n += 1
    return n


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
                activity_retention=None, gk_sel=None):
        if gk_sel is not None:  # grouped per-partition K, each layer selects in its own partitions
            x = self.att_window(x, gk_sel=gk_sel)
            x = self.att_grid(x, gk_sel=gk_sel)
            return x
        # The same global activity mask is rearranged according to the
        # Window-SA and Grid-SA partition layouts inside each attention layer.
        # activity_scores is carried separately for the per-partition Top-K
        # diagnostic; the existing global sparse path remains unchanged.
        x = self.att_window(
            x,
            active_mask=activity_sparse_mask,
            activity_scores=activity_scores,
            activity_retention=activity_retention,
            per_partition_topk=self.per_partition_topk
        )
        x = self.att_grid(
            x,
            active_mask=activity_sparse_mask,
            activity_scores=activity_scores,
            activity_retention=activity_retention,
            per_partition_topk=self.per_partition_topk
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

        # token sparsity in the LSTM. None (default) = dense LSTM, the original path.
        # Otherwise the mask that defines the computed tokens (see SPARSE_LSTM_MASKS); the other tokens are skipped
        # as given by sparse_lstm_skip ('hold' or 'zero', see DWSConvLSTM2d.forward_sparse).
        self.sparse_lstm_mask = None
        self.sparse_lstm_skip = 'hold'
        self.sparse_lstm_inplace = False  # inference only: update the state tensors in place (see forward_sparse)
        self.sparse_lstm_gemm = 'linear'  # 'linear' or 'conv' (timing option, see forward_sparse)
        # the stage-1 rule (None = off, the default). Set with set_stage1_rule(); see _s1_rule_lstm().
        self.s1_rule = None

    def _s1_window_events(self, x: th.Tensor) -> th.Tensor:
        """Flag W of every output token of the downsampling convolution, from the stage input x (N C H W,
        the event frame in stage 1): the sum of |x| over the 20 channels and the k x k pixel window of the token
        (pixels s*i - p .. s*i - p + k - 1 per axis; stage 1: 4i-3 .. 4i+3; the padded area counts 0) is at least 1,
        i.e. at least 1 event in the window. Exact for the integer event counts. Returns (N H W) bool."""
        conv = self.downsample_cf2cl.conv
        k, s, p = conv.kernel_size[0], conv.stride[0], conv.padding[0]
        pix = x.abs().sum(dim=1, keepdim=True)
        win = nn.functional.avg_pool2d(pix, k, stride=s, padding=p, count_include_pad=True, divisor_override=1)
        return win[:, 0] >= 1.0

    def _s1_rule_lstm(self, x: th.Tensor, h_and_c_previous: Optional[LstmState], events: th.Tensor,
                      w_pix: Optional[th.Tensor]) -> LstmState:
        """The stage-1 LSTM under the stage-1 rule. Per token three flags:
          E = events: the stage's own kept map (at least 1 event in its 4 x 4 pixels; Top-K kept map with top<P>);
          W = at least 1 event in the 7 x 7 pixel window of the convolution (w_def 'pixel', from the event frame);
              w_def 'float' tests the LSTM input instead: mean |x - beta| > w_eps (same result);
          R = the previous hidden state is not at rest: mean over the channels of |h_prev - h*| > eps_h.
        The LSTM updates the tokens with E or W or R, each from its own previous state and its own input (the
        forward_sparse of the LSTM with 'hold'); every other token GETS the rest state (h*, c*) (written, not held). (h*, c*) is the
        fixed point of the LSTM under the constant input beta (the bias of the LayerNorm after the convolution, which
        has no bias: the convolution output of a token without events in its window); see stage1_rest_state()."""
        rule = self.s1_rule
        hr = rule['h_rest'].to(device=x.device, dtype=x.dtype)
        cr = rule['c_rest'].to(device=x.device, dtype=x.dtype)
        if h_and_c_previous is None:
            h_prev = th.zeros_like(x)
            c_prev = th.zeros_like(x)
        else:
            h_prev, c_prev = h_and_c_previous
        keep_mask = events
        w_float = None
        if rule['w_def'] == 'float' or rule.get('debug') or rule.get('stats') is not None:
            b = rule['beta'].to(device=x.device)
            w_float = (x.float() - b).abs().mean(1) > rule['w_eps']
        if rule['w_def'] == 'pixel':
            assert w_pix is not None
            w = w_pix
        else:
            w = w_float
        keep_mask = keep_mask | w
        dist = (h_prev.float() - hr.float()).abs().mean(1)
        r = dist > rule['eps_h']
        keep_mask = keep_mask | r
        st = rule.get('stats')
        if st is not None:
            st['calls'] += 1
            st['tok'] += keep_mask.numel()
            st['E'] += int(events.sum())
            st['kept'] += int(keep_mask.sum())
            st['R_only'] += int((r & ~(events | w)).sum())
            st['EorW'] += int((events | w).sum())
            if w_pix is not None:
                st['W_pixel'] += int(w_pix.sum())
                st['EorW_pixel'] += int((events | w_pix).sum())
            st['W_float'] += int(w_float.sum())
            st['EorW_float'] += int((events | w_float).sum())
            if w_pix is not None:
                st['W_pixel_ne_float'] += int((w_pix != w_float).sum())
                st['EorW_pixel_ne_float'] += int(((events | w_pix) != (events | w_float)).sum())
        h, c = self.lstm.forward_sparse(x, (h_prev, c_prev), keep_mask, skip='hold', inplace_state=False,
                                        gemm=self.sparse_lstm_gemm)
        m = keep_mask.unsqueeze(1)
        if rule.get('debug'):
            self.s1_last = dict(E=events.detach().clone(), W=None if w_pix is None else w_pix.detach().clone(),
                                W_float=w_float.detach().clone(), R=r.detach().clone(), dist=dist.detach().clone(),
                                upd=keep_mask.detach().clone())
        return th.where(m, h, hr.to(h.dtype).expand_as(h)), th.where(m, c, cr.to(c.dtype).expand_as(c))

    def forward(self, x: th.Tensor,
                h_and_c_previous: Optional[LstmState] = None,
                token_mask: Optional[th.Tensor] = None,
                activity_sparse_mask: Optional[th.Tensor] = None,
                activity_scores: Optional[th.Tensor] = None,
                activity_retention: Optional[float] = None,
                gk_sel: Optional[dict] = None) \
            -> Tuple[FeatureMap, LstmState]:
        w_pix = None
        if self.s1_rule is not None and self.sparse_lstm_mask is not None and activity_sparse_mask is not None:
            w_pix = self._s1_window_events(x)  # flag W from the event frame (before the convolution)
        x = self.downsample_cf2cl(x)  # N C H W -> N H W C
        if token_mask is not None:
            assert self.mask_token is not None, 'No mask token present in this stage'
            x[token_mask] = self.mask_token
        sparse_lstm = self.sparse_lstm_mask is not None and activity_sparse_mask is not None
        if sparse_lstm:
            for blk in self.att_blocks:
                blk.att_window.record_attention_mask = True
                blk.att_grid.record_attention_mask = True
        for blk in self.att_blocks:
            if gk_sel is not None:
                x = blk(x, gk_sel=gk_sel)
                continue
            x = blk(
                x,
                activity_sparse_mask=activity_sparse_mask,
                activity_scores=activity_scores,
                activity_retention=activity_retention
            )
        x = nhwC_2_nChw(x)  # N H W C -> N C H W
        if sparse_lstm and self.s1_rule is not None:  # the stage-1 rule
            keep_mask = self._sparse_lstm_keep_mask(activity_sparse_mask, gk_sel)
            h_c_tuple = self._s1_rule_lstm(x, h_and_c_previous, keep_mask, w_pix)
        elif sparse_lstm:
            keep_mask = self._sparse_lstm_keep_mask(activity_sparse_mask, gk_sel)
            h_c_tuple = self.lstm.forward_sparse(x, h_and_c_previous, keep_mask, skip=self.sparse_lstm_skip,
                                                 inplace_state=self.sparse_lstm_inplace, gemm=self.sparse_lstm_gemm)
        else:
            h_c_tuple = self.lstm(x, h_and_c_previous)
        x = h_c_tuple[0]
        return x, h_c_tuple

    def _sparse_lstm_keep_mask(self, stage_mask: th.Tensor, gk_sel: Optional[dict] = None) -> th.Tensor:
        """(N H W) bool mask of the tokens the LSTM computes.

        'window' / 'grid': the mask of the window / grid attention block (with per-partition Top-K these differ;
        with global Top-K both are the stage mask). 'union' / 'intersection' of the two. 'stage': the stage Top-K
        mask that the backbone builds from the stage activity scores (= the attention mask with global Top-K).
        'all': every token (a control: the dense LSTM computed through the gather / linear / scatter path).
        With more than one attention pair per stage (not in RVT-T), window and grid are taken from the last pair.
        'active' = the stage's own activity map of the active-only rule (grouped-K switches: stage 1
        score >= gk thr, stages 2-4 propagated), i.e. the token set that the window and grid attention and the
        sparse MLP of this stage use when the rule keeps every active token and nothing else (cap 80, level 1).
        It needs the grouped-K switches; 'stage' is refused with them (it would be the unused global Top-K mask).
        Window, grid, union and intersection with the grouped-K switches need the padded path (they are the masks
        recorded by the attention blocks; the grouped path records none).
        with gk lower 'top<P>', 'active' is the stage's own kept map of Top-K on event counts.
        """
        mode = self.sparse_lstm_mask
        if mode == 'active':
            assert gk_sel is not None, "sparse LSTM mask 'active' needs the active-only rule (grouped-K switches)"
            keep = gk_sel['active']
            assert keep is not None, ("sparse LSTM mask 'active': this stage has no activity map (grouped-K thr None "
                                      "or stage 2-4 rule topk40)")
        elif mode == 'stage':
            assert gk_sel is None, "sparse LSTM mask 'stage' is the global Top-K mask; not with grouped-K switches"
            keep = stage_mask
        elif mode == 'all':
            keep = th.ones_like(stage_mask, dtype=th.bool)
        else:
            last = self.att_blocks[-1]
            window, grid = last.att_window.last_attention_mask, last.att_grid.last_attention_mask
            assert window is not None and grid is not None, \
                'no recorded attention mask (with grouped-K switches only the padded path records one)'
            if mode == 'window':
                keep = window
            elif mode == 'grid':
                keep = grid
            elif mode == 'union':
                keep = window | grid
            elif mode == 'intersection':
                keep = window & grid
            else:
                raise ValueError(f'unknown sparse_lstm_mask {mode!r}')
        for blk in self.att_blocks:
            blk.att_window.last_attention_mask = None
            blk.att_grid.last_attention_mask = None
        return keep.bool()


SPARSE_LSTM_MASKS = ('window', 'grid', 'union', 'intersection', 'stage', 'all', 'active')


def set_sparse_lstm(backbone: RNNDetector, mask: Optional[str], stages=(1, 2, 3, 4), skip: str = 'hold',
                    inplace: bool = False, gemm: str = 'linear') -> int:
    """Switch the sparse LSTM on (mask not None) in the given stages (1-based) or off (mask None).
    The sparse LSTM acts only in stages whose activity sparsity is enabled (it needs the token mask).
    inplace: inference only, state tensors updated in place (for a benchmark loop that does not keep old states).
    mask 'active' = the stage's own activity map of the active-only rule (needs the grouped-K
    switches, see RNNDetectorStage._sparse_lstm_keep_mask).
    Returns the number of stages with the sparse LSTM on."""
    assert mask is None or mask in SPARSE_LSTM_MASKS, mask
    assert skip in ('hold', 'zero'), skip
    stages = tuple(int(s) for s in stages)
    n_on = 0
    for stage_idx, stage in enumerate(backbone.stages):
        on = mask is not None and (stage_idx + 1) in stages
        stage.sparse_lstm_mask = mask if on else None
        stage.sparse_lstm_skip = skip
        stage.sparse_lstm_inplace = bool(inplace) and on
        assert gemm in ('linear', 'conv'), gemm
        stage.sparse_lstm_gemm = gemm
        if not on:
            for blk in stage.att_blocks:
                blk.att_window.record_attention_mask = False
                blk.att_grid.record_attention_mask = False
                blk.att_window.last_attention_mask = None
                blk.att_grid.last_attention_mask = None
        n_on += int(on)
    return n_on


def stage1_rest_state(stage: 'RNNDetectorStage', iterations: int = 300):
    """The rest state (h*, c*) of a stage LSTM: the fixed point under the constant input beta (the bias of
    the LayerNorm after the stage's convolution; the convolution has no bias, so beta is the stage feature of a token
    without events in its window). Iterated `iterations` times from the zero state with the dense LSTM. Returns h*, c* (1, C, 1, 1) float32 on the device of the weights, and the
    largest change of h in one more step."""
    lstm = stage.lstm
    beta = stage.downsample_cf2cl.norm.bias
    with th.no_grad():
        x = beta.detach().float().reshape(1, -1, 1, 1)
        h = th.zeros_like(x)
        c = th.zeros_like(x)
        for _ in range(iterations):
            h, c = lstm(x, (h, c))
        h2, _ = lstm(x, (h, c))
    return h.clone(), c.clone(), float((h2 - h).abs().max())


S1_STAT_KEYS = ('calls', 'tok', 'E', 'kept', 'R_only', 'EorW', 'W_pixel', 'EorW_pixel', 'W_float', 'EorW_float',
                'W_pixel_ne_float', 'EorW_pixel_ne_float')


def set_stage1_rule(backbone: RNNDetector, eps_h: Optional[float], w_def: str = 'pixel', w_eps: float = 1e-4,
                    rest=None, stats: bool = False, debug: bool = False) -> Optional[dict]:
    """Switch the stage-1 rule on (eps_h not None) or off (None, the default). Stage 1 only; it needs the
    sparse LSTM on in stage 1 (set_sparse_lstm with stage 1, mask 'active'). See RNNDetectorStage._s1_rule_lstm.
    eps_h: threshold of R (mean |h_prev - h*| over the channels); w_def: 'pixel' (W from the events of the 7 x 7
    window, the rule) or 'float' (the test mean |x - beta| > w_eps on the LSTM input);
    rest: (h*, c*) to use instead of computing them (the same bits for the reference and the runtime export);
    stats: count the flags over all calls (stage.s1_rule['stats']); debug: keep the flags of the last call
    (stage.s1_last). Returns the rule dict (or None when switched off)."""
    st1 = backbone.stages[0]
    if eps_h is None:
        st1.s1_rule = None
        return None
    assert w_def in ('pixel', 'float'), w_def
    assert st1.sparse_lstm_mask is not None, 'the stage-1 rule needs the sparse LSTM on in stage 1'
    if rest is None:
        h, c, last = stage1_rest_state(st1)
    else:
        h, c = (t.detach().float().reshape(1, -1, 1, 1).clone() for t in rest)
        last = float('nan')
    beta = st1.downsample_cf2cl.norm.bias.detach().float().reshape(1, -1, 1, 1).clone()
    st1.s1_rule = dict(eps_h=float(eps_h), w_def=w_def, w_eps=float(w_eps), h_rest=h, c_rest=c, beta=beta,
                       last_step=last, stats={k: 0 for k in S1_STAT_KEYS} if stats else None, debug=bool(debug))
    return st1.s1_rule
