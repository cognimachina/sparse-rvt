import os

os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["VECLIB_MAXIMUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"

from pathlib import Path

import hashlib

import torch


# ============================================================
# PyTorch >= 2.6 compatibility
# ============================================================

# Compatibility for trusted legacy RVT Lightning checkpoints.
#
# PyTorch >= 2.6 changed the default behavior of torch.load()
# toward weights_only=True. The original RVT Lightning
# checkpoints require the legacy full-checkpoint behavior.
#
# Only use this with checkpoints from trusted sources.

_original_torch_load = torch.load


def _legacy_torch_load(*args, **kwargs):
    kwargs.setdefault(
        "weights_only",
        False,
    )

    return _original_torch_load(
        *args,
        **kwargs,
    )


torch.load = _legacy_torch_load


# ============================================================
# Torch runtime configuration
# ============================================================

from torch.backends import cuda, cudnn

# Use strict FP32 for the accuracy comparison.
cuda.matmul.allow_tf32 = False
cudnn.allow_tf32 = False

torch.multiprocessing.set_sharing_strategy(
    "file_system"
)


# ============================================================
# Project imports
# ============================================================

import hydra
from omegaconf import DictConfig, OmegaConf

import pytorch_lightning as pl

from pytorch_lightning.loggers import CSVLogger
from pytorch_lightning.callbacks import Callback, ModelSummary

from config.modifier import dynamically_modify_train_config
from modules.utils.fetch import (
    fetch_data_module,
    fetch_model_module,
)

from models.detection.recurrent_backbone.maxvit_rnn import (
    MaxVitAttentionPairCl,
    set_sparse_lstm,
)


# ============================================================
# Validation entry point
# ============================================================

# This script is located in:
#
#     experiments/validation_m4_cpu.py
#
# while the Hydra configuration directory is:
#
#     config/
#
# Therefore ../config resolves to the repository-level
# configuration directory.



def _hash_batch_item(hasher, item):
    """Hash nested tensors and metadata in one validation batch."""
    if isinstance(item, torch.Tensor):
        tensor = item.detach().cpu().contiguous()
        hasher.update(b"TENSOR")
        hasher.update(str(tensor.dtype).encode())
        hasher.update(str(tuple(tensor.shape)).encode())
        hasher.update(
            tensor.reshape(-1).view(torch.uint8).numpy().tobytes()
        )

    elif isinstance(item, dict):
        hasher.update(b"DICT")
        for key in sorted(item.keys(), key=repr):
            _hash_batch_item(hasher, key)
            _hash_batch_item(hasher, item[key])

    elif isinstance(item, (list, tuple)):
        hasher.update(type(item).__name__.encode())
        for value in item:
            _hash_batch_item(hasher, value)

    elif hasattr(item, "__dict__"):
        hasher.update(type(item).__qualname__.encode())
        _hash_batch_item(hasher, vars(item))

    else:
        hasher.update(type(item).__qualname__.encode())
        hasher.update(repr(item).encode())


class ValidationBatchHashLogger(Callback):
    """Write a fingerprint for every actual validation batch."""

    def __init__(self, output_path):
        super().__init__()
        self.output_path = Path(output_path)

    def on_validation_start(self, trainer, pl_module):
        self.output_path.parent.mkdir(parents=True, exist_ok=True)
        self.output_path.write_text(
            "# batch_index dataloader_index sha256\n",
            encoding="utf-8",
        )

    def on_validation_batch_start(
        self, trainer, pl_module, batch, batch_idx, dataloader_idx=0
    ):
        # Ignore Lightning's preliminary sanity-check batches.
        if trainer.sanity_checking:
            return

        hasher = hashlib.sha256()
        _hash_batch_item(hasher, batch)

        with self.output_path.open("a", encoding="utf-8") as file:
            file.write(
                f"{batch_idx} {dataloader_idx} {hasher.hexdigest()}\n"
            )


@hydra.main(
    config_path="../config",
    config_name="val",
    version_base="1.2",
)
def main(config: DictConfig):

    # Apply the same dynamic configuration modifications used
    # by the RVT project.
    dynamically_modify_train_config(
        config
    )

    # Select one of the six matched validation configurations.
    variant = str(config.get("run_variant", ""))

    valid_variants = {
        "dense",
        "global100",
        "global50",
        "per_partition50",
        "global50_mlp",
        "per_partition50_mlp",
    }

    if variant not in valid_variants:
        raise ValueError(
            f"run_variant must be one of {sorted(valid_variants)}, "
            f"got {variant!r}"
        )

    sparsity_cfg = config.model.backbone.activity_sparsity

    if variant == "dense":
        sparsity_cfg.enable = False
        sparsity_cfg.retention = 1.0
    else:
        sparsity_cfg.enable = True
        sparsity_cfg.retention = (
            1.0 if variant == "global100" else 0.5
        )
        sparsity_cfg.stages = [1, 2, 3, 4]

    # Verify that the complete Hydra configuration resolves.
    OmegaConf.to_container(
        config,
        resolve=True,
        throw_on_missing=True,
    )

    selection = str(
        config.model.backbone.activity_sparsity.selection
    )

    # +batch_hash_dir=<dir> writes the batch fingerprints there (default: a folder logs/ beside this script),
    # so that parallel runs do not share one log file.
    batch_hash_dir = config.get("batch_hash_dir", None)
    batch_hash_logger = ValidationBatchHashLogger(
        (Path(batch_hash_dir) if batch_hash_dir is not None
         else Path(__file__).resolve().parent / "logs")
        / f"validation_batches_{selection}.sha256"
    )

    print("Validation batch hashes:", batch_hash_logger.output_path)


    # ========================================================
    # Reproducibility
    # ========================================================

    # Reproducible validation, including Random-K sparsity
    # ablations if they are used later.
    pl.seed_everything(
        config.seed_everything,
        workers=True,
    )


    # ========================================================
    # Print resolved configuration
    # ========================================================

    print(
        "------ Configuration ------"
    )

    print(
        OmegaConf.to_yaml(
            config
        )
    )

    print(
        "---------------------------"
    )


    # ========================================================
    # GPU configuration inherited from RVT config
    # ========================================================

    # The validation itself is explicitly forced to CPU below.
    # This section is retained because the original RVT
    # configuration expects the hardware.gpus field.

    gpus = config.hardware.gpus

    assert isinstance(
        gpus,
        int,
    ), "no more than 1 GPU supported"

    gpus = [gpus]


    # ========================================================
    # Data
    # ========================================================

    data_module = fetch_data_module(
        config=config
    )


    # ========================================================
    # Logging and checkpoint
    # ========================================================

    logger = CSVLogger(
        save_dir="./validation_logs",
        name=variant,
    )

    ckpt_path = Path(
        config.checkpoint
    )


    # ========================================================
    # Model
    # ========================================================

    module = fetch_model_module(
        config=config
    )

    module = module.load_from_checkpoint(
        str(ckpt_path),
        **{
            "full_config": config
        },
    )


    # ========================================================
    # Configure the selected execution path
    # ========================================================

    enable_sparse_mlp = variant in {
        "global50_mlp",
        "per_partition50_mlp",
    }

    enable_per_partition = variant in {
        "per_partition50",
        "per_partition50_mlp",
    }

    sparse_mlp_blocks = 0

    for mod in module.mdl.modules():
        if hasattr(mod, "sparse_mlp"):
            mod.sparse_mlp = enable_sparse_mlp
            sparse_mlp_blocks += 1

    per_partition_pairs = 0

    for mod in module.mdl.modules():
        if isinstance(mod, MaxVitAttentionPairCl):
            mod.per_partition_topk = enable_per_partition
            per_partition_pairs += 1

    # Top-K selection on the CPU (the Raspberry Pi's tie order) while the rest runs on the GPU.
    topk_on_cpu = bool(config.get("topk_on_cpu", False))
    for mod in module.mdl.modules():
        if hasattr(mod, "topk_on_cpu"):
            mod.topk_on_cpu = topk_on_cpu
    print("Top-K on CPU:", topk_on_cpu)

    # grouped per-partition K (off unless +gk_cap is given). The run variant sets the sparse MLP and
    # turns on activity sparsity in stages 1-4; the grouped-K rule then replaces the selection.
    gk_cap = config.get("gk_cap", None)
    gk_stats_path = config.get("gk_record", None)
    if gk_cap is not None:
        from models.detection.recurrent_backbone.maxvit_rnn import set_grouped_k
        thr = config.get("gk_thr", 1.0)
        gk = dict(cap=int(gk_cap), level=int(config.get("gk_level", 8)),
                  thr=None if str(thr).lower() in ("none", "all") else float(thr),
                  lower=str(config.get("gk_lower", "propagate")), exec=str(config.get("gk_exec", "padded")))
        n_gk = set_grouped_k(module.mdl, gk)
        assert n_gk == 1, n_gk
        print("Grouped per-partition K:", gk)
        if gk_stats_path:
            import models.layers.maxvit.maxvit as _mv
            _mv.GK_STATS = []
            import atexit, json as _json

            def _dump_gk_stats():
                agg = {}
                for r in _mv.GK_STATS:
                    a = agg.setdefault(r["tag"], dict(calls=0, P=0, N=r["N"], n_act=0, kept=0, kept_active=0,
                                                      pairs=0, padded_pairs=0, skipped=0, levels=0,
                                                      hist=[0] * (r["N"] + 1)))
                    a["calls"] += 1
                    a["P"] += r["P"]
                    for k in ("n_act", "kept", "kept_active", "pairs", "skipped", "levels"):
                        a[k] += r[k]
                    a["padded_pairs"] += r["P"] * r["kmax"] ** 2
                    a["hist"] = [u + v for u, v in zip(a["hist"], r["hist"])]
                with open(gk_stats_path, "w") as f:
                    _json.dump(agg, f, indent=1)
                print("grouped-K counts written to", gk_stats_path)
            atexit.register(_dump_gk_stats)
    n_threads = config.get("num_threads", None)
    if n_threads is not None:
        torch.set_num_threads(int(n_threads))
        print("torch threads:", torch.get_num_threads())

    # token sparsity in the LSTM (+sparse_lstm_mask=window|grid|union|intersection|stage,
    # +sparse_lstm_stages=[1,2,3,4], +sparse_lstm_skip=hold|zero). Off when sparse_lstm_mask is not given.
    # +sparse_lstm_mask=active = the stage's own activity map of the active-only rule (needs +gk_cap).
    lstm_mask = config.get("sparse_lstm_mask", None)
    lstm_stages = list(config.get("sparse_lstm_stages", [1, 2, 3, 4]))
    lstm_skip = str(config.get("sparse_lstm_skip", "hold"))
    n_lstm = set_sparse_lstm(module.mdl.backbone, lstm_mask, stages=lstm_stages, skip=lstm_skip)
    print("Sparse LSTM:", lstm_mask, "| stages:", lstm_stages, "| skip:", lstm_skip,
          "| stages switched on:", n_lstm)

    # the stage-1 rule (+s1_eps_h=<eps>, +s1_w=pixel|float, +s1_w_eps=1e-4). Off unless +s1_eps_h is given.
    # Needs the sparse LSTM on in stage 1. A token of stage 1 is updated by the LSTM if it has events (E), events in
    # its 7 x 7 window (W) or a state away from rest (R: mean |h - h*| > eps); every other token gets the rest state.
    s1_eps_h = config.get("s1_eps_h", None)
    if s1_eps_h is not None:
        from models.detection.recurrent_backbone.maxvit_rnn import set_stage1_rule
        s1_rule = set_stage1_rule(module.mdl.backbone, float(s1_eps_h), w_def=str(config.get("s1_w", "pixel")),
                                  w_eps=float(config.get("s1_w_eps", 1e-4)), stats=True)
        _h = s1_rule["h_rest"]
        print("Stage-1 rule: eps_h", s1_rule["eps_h"], "| W:", s1_rule["w_def"],
              "| W float eps", s1_rule["w_eps"] if s1_rule["w_def"] == "float" else "-",
              f"| rest state mean|h*| {float(_h.abs().mean()):.9f}, mean|c*| "
              f"{float(s1_rule['c_rest'].abs().mean()):.9f}, last step of the iteration {s1_rule['last_step']:.1e}",
              flush=True)
        import atexit as _atexit

        def _s1_report():
            st = s1_rule["stats"]
            if st and st["tok"]:
                t = st["tok"]
                print(f"S1 rule counts: {st['calls']} calls, {t} token-frames; updated {100 * st['kept'] / t:.2f} %, "
                      f"E {100 * st['E'] / t:.2f} %, E or W(pixel) {100 * st['EorW_pixel'] / t:.2f} %, "
                      f"E or W(float) {100 * st['EorW_float'] / t:.2f} %, R only {100 * st['R_only'] / t:.2f} %; "
                      f"W pixel != W float in {st['W_pixel_ne_float']} token-frames, (E or W) pixel != float in "
                      f"{st['EorW_pixel_ne_float']}; raw {dict(st)}", flush=True)
        _atexit.register(_s1_report)
    else:
        print("Stage-1 rule: off")

    # the rule stored in the checkpoint at training time (train.py, hyper-parameter
    # 'active_train_rule') must equal the rule of this evaluation. A checkpoint without a stored rule (for example
    # the published RVT weights) passes with a note. Override: +allow_rule_mismatch=true.
    eval_gk = None
    if gk_cap is not None:
        eval_gk = dict(cap=gk["cap"], level=gk["level"], thr=gk["thr"], lower=gk["lower"])
    eval_lstm = None
    if lstm_mask is not None:
        eval_lstm = dict(mask=str(lstm_mask), stages=sorted(int(s) for s in lstm_stages), skip=lstm_skip)
    eval_rule = dict(variant=variant, gk=eval_gk, sparse_lstm=eval_lstm)
    _ck = torch.load(str(ckpt_path), map_location="cpu")
    train_rule = (_ck.get("hyper_parameters") or {}).get("active_train_rule", None)
    del _ck
    print("Evaluation rule:", eval_rule)
    if train_rule is None:
        print("Training rule of the checkpoint: none stored (checkpoint not written by train.py of this code); "
              "no rule check")
    else:
        print("Training rule of the checkpoint:", train_rule)
        trained = {k: train_rule.get(k) for k in ("variant", "gk", "sparse_lstm")}
        if trained != eval_rule:
            msg = ("RULE MISMATCH: the checkpoint was trained with " + str(trained) + " but this evaluation uses "
                   + str(eval_rule) + ". Give the training rule's arguments, or +allow_rule_mismatch=true to "
                   "evaluate it under another rule on purpose.")
            print("!" * 100 + "\n" + msg + "\n" + "!" * 100, flush=True)
            if not bool(config.get("allow_rule_mismatch", False)):
                raise SystemExit(3)
            print("allow_rule_mismatch=true: evaluating under another rule than the training rule")
        else:
            print("Rule check: the evaluation rule equals the training rule")
        if bool(train_rule.get("topk_on_cpu", False)) != topk_on_cpu:
            print("Note: Top-K on the CPU was", train_rule.get("topk_on_cpu"), "in training and", topk_on_cpu,
                  "here (tie order of Top-K rules)")

    assert sparse_mlp_blocks == 8, (
        f"Expected 8 sparse-MLP blocks, found {sparse_mlp_blocks}"
    )
    assert per_partition_pairs == 4, (
        f"Expected 4 attention pairs, found {per_partition_pairs}"
    )

    print("Validation variant:", variant)
    print(
        "Activity sparsity:",
        bool(config.model.backbone.activity_sparsity.enable),
    )
    print(
        "Retention:",
        float(config.model.backbone.activity_sparsity.retention),
    )
    print(
        "Sparse-MLP blocks:",
        sparse_mlp_blocks,
        "| enabled:",
        enable_sparse_mlp,
    )
    print(
        "Per-partition attention pairs:",
        per_partition_pairs,
        "| enabled:",
        enable_per_partition,
    )


    # ========================================================
    # Callbacks
    # ========================================================

    callbacks = [
        ModelSummary(
            max_depth=2
        )
    ]


    # ========================================================
    # Validation runtime
    # ========================================================

    validation_accelerator = str(
        config.get("validation_accelerator", "gpu")
    )

    if validation_accelerator not in {"cpu", "gpu"}:
        raise ValueError(
            "validation_accelerator must be 'cpu' or 'gpu'"
        )

    validation_devices = (
        gpus if validation_accelerator == "gpu" else 1
    )

    print("Validation accelerator:", validation_accelerator)

    trainer = pl.Trainer(
        accelerator=validation_accelerator,
        callbacks=callbacks + [batch_hash_logger],
        default_root_dir=None,
        devices=validation_devices,
        logger=logger,
        log_every_n_steps=100,
        precision=32,
        move_metrics_to_cpu=False,
        limit_val_batches=config.validation.limit_val_batches,
    )


    # ========================================================
    # Run validation / test
    # ========================================================

    with torch.inference_mode():

        if config.use_test_set:

            trainer.test(
                model=module,
                datamodule=data_module,
                ckpt_path=str(
                    ckpt_path
                ),
            )

        else:

            trainer.validate(
                model=module,
                datamodule=data_module,
                ckpt_path=str(
                    ckpt_path
                ),
            )


# ============================================================
# Main
# ============================================================

if __name__ == "__main__":
    main()
