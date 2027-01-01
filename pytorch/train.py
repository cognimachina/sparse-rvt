import os

os.environ['CUDA_DEVICE_ORDER'] = 'PCI_BUS_ID'
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["VECLIB_MAXIMUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"

import torch

torch.multiprocessing.set_sharing_strategy('file_system')
from torch.backends import cuda, cudnn

cuda.matmul.allow_tf32 = True
cudnn.allow_tf32 = True

import hydra
from omegaconf import DictConfig, OmegaConf
import pytorch_lightning as pl
from pytorch_lightning.callbacks import LearningRateMonitor, ModelSummary
from pytorch_lightning.strategies import DDPStrategy

from callbacks.custom import get_ckpt_callback, get_viz_callback
from callbacks.gradflow import GradFlowLogCallback
from config.modifier import dynamically_modify_train_config
from data.utils.types import DatasetSamplingMode
from loggers.utils import get_wandb_logger, get_ckpt_path
from modules.utils.fetch import fetch_data_module, fetch_model_module

from pytorch_lightning.loggers import CSVLogger
from callbacks.finetune_timing import StepTimingCallback
from models.detection.recurrent_backbone.maxvit_rnn import MaxVitAttentionPairCl
from models.detection.recurrent_backbone.maxvit_rnn import set_sparse_lstm
VARIANTS = ('dense', 'global100', 'global50', 'per_partition50', 'global50_mlp', 'per_partition50_mlp')


def apply_finetune_variant_config(config: DictConfig):
    """Same mapping as evaluation/validate.py."""
    variant = config.finetune.variant
    if variant is None:
        return
    assert variant in VARIANTS, f'{variant=}'
    sparsity_cfg = config.model.backbone.activity_sparsity
    sparsity_cfg.enable = variant != 'dense'
    sparsity_cfg.retention = 1.0 if variant in ('dense', 'global100') else 0.5
    if variant != 'dense':
        sparsity_cfg.stages = [1, 2, 3, 4]


def apply_finetune_variant_switches(module: pl.LightningModule, config: DictConfig):
    """The sparse-MLP and per-partition switches are attributes, not config keys. Set them on the
    module that will be trained (after load_from_checkpoint, which builds a new module)."""
    variant = config.finetune.variant
    if variant is None:
        return
    sparse_mlp = variant in ('global50_mlp', 'per_partition50_mlp')
    per_partition = variant in ('per_partition50', 'per_partition50_mlp')
    n_mlp = n_pairs = n_topk = 0
    for mod in module.mdl.modules():
        if hasattr(mod, 'sparse_mlp'):
            mod.sparse_mlp = sparse_mlp
            n_mlp += 1
        if isinstance(mod, MaxVitAttentionPairCl):
            mod.per_partition_topk = per_partition
            n_pairs += 1
        if hasattr(mod, 'topk_on_cpu'):
            mod.topk_on_cpu = bool(config.finetune.topk_on_cpu)
            n_topk += 1
    assert n_mlp == 8 and n_pairs == 4 and n_topk == 9, f'{n_mlp=} {n_pairs=} {n_topk=}'
    print(f'Fine-tune variant: {variant} | sparse-MLP blocks: {n_mlp}, enabled: {sparse_mlp} | '
          f'per-partition pairs: {n_pairs}, enabled: {per_partition} | topk_on_cpu: {config.finetune.topk_on_cpu}')
    if config.finetune.get('gk_cap', None) is not None:  # grouped per-partition K
        from models.detection.recurrent_backbone.maxvit_rnn import set_grouped_k
        assert variant not in ('dense', 'global100'), 'grouped K needs a sparse variant'
        thr = config.finetune.gk_thr
        gk = dict(cap=int(config.finetune.gk_cap), level=int(config.finetune.gk_level),
                  thr=None if thr is None else float(thr), lower=str(config.finetune.gk_lower),
                  exec=str(config.finetune.gk_exec))
        assert gk['exec'] == 'padded', 'training needs the padded path (batches mix samples)'
        assert set_grouped_k(module.mdl, gk) == 1
        print(f'Grouped per-partition K: {gk}')


def apply_sparse_lstm_switch(module: pl.LightningModule, config: DictConfig):
    """Token sparsity in the LSTM (finetune.sparse_lstm.mask/stages/skip). Off when mask is null."""
    lstm_cfg = config.finetune.get('sparse_lstm', None)
    mask = None if lstm_cfg is None else lstm_cfg.mask
    if mask is None:
        return
    assert config.finetune.variant not in (None, 'dense'), 'the sparse LSTM needs a sparse finetune.variant'
    stages = [int(s) for s in lstm_cfg.stages]
    n_on = set_sparse_lstm(module.mdl.backbone, mask, stages=stages, skip=str(lstm_cfg.skip))
    assert n_on == len(stages), f'{n_on=} {stages=}'
    print(f'Sparse LSTM: mask {mask} | stages {stages} | skip {lstm_cfg.skip} | stages switched on: {n_on}')


def training_rule(config: DictConfig) -> dict:
    """The selection rule this run trains with, as plain Python values. It is stored in the
    hyper-parameters of every checkpoint (key 'active_train_rule', the name kept for compatibility), so that the validation script can refuse to
    evaluate a checkpoint without the rule it was trained for. The execution path (padded, grouped) is not part of
    the rule: both keep the same tokens."""
    ft = config.finetune
    gk = None
    if ft.get('gk_cap', None) is not None:
        gk = dict(cap=int(ft.gk_cap), level=int(ft.gk_level), thr=None if ft.gk_thr is None else float(ft.gk_thr),
                  lower=str(ft.gk_lower))
    lstm_cfg = ft.get('sparse_lstm', None)
    lstm = None
    if lstm_cfg is not None and lstm_cfg.mask is not None:
        lstm = dict(mask=str(lstm_cfg.mask), stages=sorted(int(s) for s in lstm_cfg.stages), skip=str(lstm_cfg.skip))
    return dict(variant=None if ft.variant is None else str(ft.variant), gk=gk, sparse_lstm=lstm,
                topk_on_cpu=bool(ft.topk_on_cpu))


@hydra.main(config_path='config', config_name='train', version_base='1.2')
def main(config: DictConfig):
    dynamically_modify_train_config(config)
    apply_finetune_variant_config(config)
    # Just to check whether config can be resolved
    OmegaConf.to_container(config, resolve=True, throw_on_missing=True)

    print('------ Configuration ------')
    print(OmegaConf.to_yaml(config))
    print('---------------------------')

    # ---------------------
    # Reproducibility
    # ---------------------
    dataset_train_sampling = config.dataset.train.sampling
    assert dataset_train_sampling in iter(DatasetSamplingMode)
    disable_seed_everything = dataset_train_sampling in (DatasetSamplingMode.STREAM, DatasetSamplingMode.MIXED)
    if disable_seed_everything:
        print('Disabling PL seed everything because of unresolved issues with shuffling during training on streaming '
              'datasets')
    seed = config.reproduce.seed_everything
    if seed is not None and not disable_seed_everything:
        assert isinstance(seed, int)
        print(f'USING pl.seed_everything WITH {seed=}')
        pl.seed_everything(seed=seed, workers=True)

    # ---------------------
    # DDP
    # ---------------------
    gpu_config = config.hardware.gpus
    gpus = OmegaConf.to_container(gpu_config) if OmegaConf.is_config(gpu_config) else gpu_config
    gpus = gpus if isinstance(gpus, list) else [gpus]
    distributed_backend = config.hardware.dist_backend
    assert distributed_backend in ('nccl', 'gloo'), f'{distributed_backend=}'
    strategy = DDPStrategy(process_group_backend=distributed_backend,
                           find_unused_parameters=False,
                           gradient_as_bucket_view=True) if len(gpus) > 1 else None

    # ---------------------
    # Data
    # ---------------------
    data_module = fetch_data_module(config=config)

    # ---------------------
    # Logging and Checkpoints
    # ---------------------
    csv_logging = bool(config.finetune.csv_logger)  # local CSV log, no outside service
    if csv_logging:
        logger = CSVLogger(save_dir=config.finetune.log_dir, name=config.finetune.run_name)
    else:
        logger = get_wandb_logger(config)
    ckpt_path = None
    if config.wandb.artifact_name is not None:
        ckpt_path = get_ckpt_path(logger, wandb_config=config.wandb)

    # ---------------------
    # Model
    # ---------------------
    module = fetch_model_module(config=config)
    if ckpt_path is not None and config.wandb.resume_only_weights:
        print('Resuming only the weights instead of the full training state')
        module = module.load_from_checkpoint(str(ckpt_path), **{'full_config': config})
        ckpt_path = None
    apply_finetune_variant_switches(module, config)
    apply_sparse_lstm_switch(module, config)
    if config.finetune.variant is not None:  # store the rule in the checkpoints' hyper-parameters
        module.hparams['active_train_rule'] = training_rule(config)
        print(f'Training rule stored in the checkpoints: {module.hparams["active_train_rule"]}')

    # ---------------------
    # Callbacks and Misc
    # ---------------------
    callbacks = list()
    callbacks.append(get_ckpt_callback(config))
    if not csv_logging:  # the gradient-flow figure and the image callbacks need wandb
        callbacks.append(GradFlowLogCallback(config.logging.train.log_model_every_n_steps))
    if config.training.lr_scheduler.use:
        callbacks.append(LearningRateMonitor(logging_interval='step'))
    if (config.logging.train.high_dim.enable or config.logging.validation.high_dim.enable) and not csv_logging:
        viz_callback = get_viz_callback(config=config)
        callbacks.append(viz_callback)
    callbacks.append(ModelSummary(max_depth=2))
    if config.finetune.step_timing:
        callbacks.append(StepTimingCallback(out_path=f'{logger.log_dir}/step_timing.csv'))

    if not csv_logging:
        logger.watch(model=module, log='all', log_freq=config.logging.train.log_model_every_n_steps, log_graph=True)

    # ---------------------
    # Training
    # ---------------------

    val_check_interval = config.validation.val_check_interval
    check_val_every_n_epoch = config.validation.check_val_every_n_epoch
    assert val_check_interval is None or check_val_every_n_epoch is None

    accelerator = str(config.finetune.get('accelerator', 'gpu'))  # 'cpu' only for a CPU smoke run
    assert accelerator in ('gpu', 'cpu'), accelerator
    trainer = pl.Trainer(
        accelerator=accelerator,
        callbacks=callbacks,
        enable_checkpointing=True,
        val_check_interval=val_check_interval,
        check_val_every_n_epoch=check_val_every_n_epoch,
        default_root_dir=None,
        devices=gpus if accelerator == 'gpu' else 1,
        gradient_clip_val=config.training.gradient_clip_val,
        gradient_clip_algorithm='value',
        accumulate_grad_batches=config.training.accumulate_grad_batches,  # key existed, was unused
        limit_train_batches=config.training.limit_train_batches,
        limit_val_batches=config.validation.limit_val_batches,
        logger=logger,
        log_every_n_steps=config.logging.train.log_every_n_steps,
        plugins=None,
        precision=config.training.precision,
        max_epochs=config.training.max_epochs,
        max_steps=config.training.max_steps,
        strategy=strategy,
        sync_batchnorm=False if strategy is None else True,
        move_metrics_to_cpu=False,
        benchmark=config.reproduce.benchmark,
        deterministic=config.reproduce.deterministic_flag,
    )
    trainer.fit(model=module, ckpt_path=ckpt_path, datamodule=data_module)


if __name__ == '__main__':
    main()
