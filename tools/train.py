# ---------------------------------------------
# Copyright (c) OpenMMLab. All rights reserved.
# ---------------------------------------------
#  Modified by Zhiqi Li
# ---------------------------------------------
 
from __future__ import division

import argparse
import copy
import importlib.util
import sys
import uuid

import mmcv
import os
import time
import torch
import warnings
from mmcv import Config, DictAction
from mmcv.runner import HOOKS, Hook, get_dist_info, init_dist, wrap_fp16_model
from os import path as osp

REPO_ROOT = osp.abspath(osp.join(osp.dirname(__file__), '..'))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from mmdet import __version__ as mmdet_version
from mmdet3d import __version__ as mmdet3d_version

from mmdet3d.datasets import build_dataset
from mmdet3d.models import build_model
from mmdet3d.utils import collect_env, get_root_logger
from mmdet.apis import set_random_seed
from mmseg import __version__ as mmseg_version
from mmcv.utils import TORCH_VERSION, digit_version


@HOOKS.register_module()
class WandbConfigFilesHook(Hook):
    def __init__(self, paths):
        self.paths = list(paths)

    def before_run(self, runner):
        rank, _ = get_dist_info()
        if rank != 0:
            return

        try:
            import wandb
        except ImportError:
            return

        if wandb.run is None:
            return

        for path in self.paths:
            if not osp.isfile(path):
                continue
            # Upload only the dumped config files to W&B Files, avoiding the
            # broad artifact/code snapshot path that collides on duplicate basenames.
            wandb.save(path, base_path=runner.work_dir, policy='now')


def parse_args():
    parser = argparse.ArgumentParser(description='Train a detector')
    parser.add_argument('config', help='train config file path')
    parser.add_argument('--work-dir', help='the dir to save logs and models')
    parser.add_argument('--resume-from', help='the checkpoint file to resume from')
    parser.add_argument(
        '--no-validate',
        action='store_true',
        help='whether not to evaluate the checkpoint during training')
    group_gpus = parser.add_mutually_exclusive_group()
    group_gpus.add_argument(
        '--gpus',
        type=int,
        help='number of gpus to use '
        '(only applicable to non-distributed training)')
    group_gpus.add_argument(
        '--gpu-ids',
        type=int,
        nargs='+',
        help='ids of gpus to use '
        '(only applicable to non-distributed training)')
    parser.add_argument('--seed', type=int, default=0, help='random seed')
    parser.add_argument(
        '--deterministic',
        action='store_true',
        help='whether to set deterministic options for CUDNN backend.')
    parser.add_argument(
        '--options',
        nargs='+',
        action=DictAction,
        help='override some settings in the used config, the key-value pair '
        'in xxx=yyy format will be merged into config file (deprecate), '
        'change to --cfg-options instead.')
    parser.add_argument(
        '--cfg-options',
        nargs='+',
        action=DictAction,
        help='override some settings in the used config, the key-value pair '
        'in xxx=yyy format will be merged into config file. If the value to '
        'be overwritten is a list, it should be like key="[a,b]" or key=a,b '
        'It also allows nested list/tuple values, e.g. key="[(a,b),(c,d)]" '
        'Note that the quotation marks are necessary and that no white space '
        'is allowed.')
    parser.add_argument(
        '--launcher',
        choices=['none', 'pytorch', 'mpi'],
        default='none',
        help='job launcher')
    parser.add_argument('--local_rank', type=int, default=0)
    parser.add_argument(
        '--autoscale-lr',
        action='store_true',
        help='automatically scale lr with the number of gpus')
    parser.add_argument(
        '--vis-every',
        type=int,
        default=-1,
        help='set <=0 to disable, or N>0 to save at iter 0 and every N iterations after that')
    parser.add_argument(
        '--wandb-project',
        help='Weights & Biases project name; if set, W&B logging is enabled')
    parser.add_argument('--wandb-name', help='Weights & Biases run name')
    parser.add_argument('--wandb-entity', help='Weights & Biases entity/team')
    parser.add_argument('--wandb-group', help='Weights & Biases run group')
    parser.add_argument(
        '--wandb-vis',
        action='store_true',
        help='log train visualization images to Weights & Biases in addition to saving them locally')
    parser.add_argument(
        '--wandb-tags',
        nargs='*',
        default=None,
        help='optional Weights & Biases tags separated by spaces')
    parser.add_argument(
        '--wandb-log-artifact',
        action='store_true',
        help='upload a W&B artifact for this run; disabled by default because '
             'MMCV artifact collection can collide on duplicate basenames such '
             'as __init__.py in this repo')
    args = parser.parse_args()
    if 'LOCAL_RANK' not in os.environ:
        os.environ['LOCAL_RANK'] = str(args.local_rank)

    if args.options and args.cfg_options:
        raise ValueError(
            '--options and --cfg-options cannot be both specified, '
            '--options is deprecated in favor of --cfg-options')
    if args.options:
        warnings.warn('--options is deprecated in favor of --cfg-options')
        args.cfg_options = args.options

    return args


def _default_wandb_name(work_dir):
    work_dir = osp.normpath(work_dir)
    parts = [part for part in work_dir.split(os.sep) if part and part != '.']
    if 'work_dirs' in parts:
        parts = parts[parts.index('work_dirs') + 1:]
    return '-'.join(parts) if parts else osp.basename(work_dir)


def _wandb_run_id_path(work_dir):
    return osp.join(work_dir, 'wandb_run_id.txt')


def _extract_wandb_run_id(name):
    name = osp.basename(str(name).rstrip('/'))
    if not name.startswith('run-'):
        return None
    parts = name.split('-')
    if len(parts) < 3:
        return None
    return parts[-1]


def _recover_wandb_run_id_from_local_logs(work_dir):
    latest_run = osp.join(work_dir, 'wandb', 'latest-run')
    if osp.islink(latest_run):
        target = os.readlink(latest_run)
        run_id = _extract_wandb_run_id(target)
        if run_id:
            return run_id

    wandb_dir = osp.join(work_dir, 'wandb')
    if not osp.isdir(wandb_dir):
        return None

    candidates = []
    for entry in os.listdir(wandb_dir):
        entry_path = osp.join(wandb_dir, entry)
        run_id = _extract_wandb_run_id(entry)
        if run_id and osp.isdir(entry_path):
            candidates.append((osp.getmtime(entry_path), run_id))

    if not candidates:
        return None

    candidates.sort()
    return candidates[-1][1]


def _load_or_create_wandb_run_id(cfg, wandb_module):
    work_dir = cfg.work_dir
    run_id_path = _wandb_run_id_path(work_dir)
    rank, _ = get_dist_info()
    if rank != 0:
        for _ in range(100):
            if osp.isfile(run_id_path):
                with open(run_id_path, 'r') as file:
                    run_id = file.read().strip()
                if run_id:
                    return run_id
            time.sleep(0.1)
        raise RuntimeError(
            f'Failed to find W&B run id file at {run_id_path} on rank {rank}.')

    if osp.isfile(run_id_path):
        with open(run_id_path, 'r') as file:
            run_id = file.read().strip()
        if run_id:
            return run_id

    run_id = _recover_wandb_run_id_from_local_logs(work_dir)
    if run_id:
        with open(run_id_path, 'w') as file:
            file.write(f'{run_id}\n')
        return run_id

    if hasattr(wandb_module, 'util') and hasattr(wandb_module.util, 'generate_id'):
        run_id = wandb_module.util.generate_id()
    else:
        run_id = uuid.uuid4().hex[:8]

    with open(run_id_path, 'w') as file:
        file.write(f'{run_id}\n')
    return run_id


def _to_wandb_serializable(obj):
    if isinstance(obj, Config):
        obj = obj._cfg_dict

    if isinstance(obj, dict):
        return {str(key): _to_wandb_serializable(value) for key, value in obj.items()}

    if isinstance(obj, (list, tuple, range)):
        return [_to_wandb_serializable(value) for value in obj]

    if isinstance(obj, (str, int, float, bool)) or obj is None:
        return obj

    return str(obj)


def _inject_wandb_hook(cfg, args):
    if not args.wandb_project:
        return

    try:
        import wandb
    except ImportError as exc:
        raise ImportError(
            '--wandb-project was set, but the `wandb` package is not installed. '
            'Install it with `pip install wandb` in the active environment.'
        ) from exc

    cfg.log_config = copy.deepcopy(cfg.log_config)
    logger_hooks = []
    for hook_cfg in cfg.log_config.hooks:
        if hook_cfg.get('type') != 'WandbLoggerHook':
            logger_hooks.append(copy.deepcopy(hook_cfg))

    init_kwargs = dict(
        project=args.wandb_project,
        name=args.wandb_name or _default_wandb_name(cfg.work_dir),
        dir=cfg.work_dir,
        id=_load_or_create_wandb_run_id(cfg, wandb),
        resume='allow',
        config=_to_wandb_serializable(cfg),
    )
    if args.wandb_entity:
        init_kwargs['entity'] = args.wandb_entity
    if args.wandb_group:
        init_kwargs['group'] = args.wandb_group
    if args.wandb_tags:
        init_kwargs['tags'] = args.wandb_tags

    logger_hooks.append(
        dict(
            type='WandbLoggerHook',
            init_kwargs=init_kwargs,
            interval=cfg.log_config.interval,
            by_epoch=cfg.runner['type'] != 'IterBasedRunner',
            with_step=True,
            log_artifact=args.wandb_log_artifact,
        ))
    cfg.log_config.hooks = logger_hooks

    custom_hooks = []
    for hook_cfg in copy.deepcopy(cfg.get('custom_hooks', [])):
        if hook_cfg.get('type') != 'WandbConfigFilesHook':
            custom_hooks.append(hook_cfg)
    custom_hooks.append(
        dict(
            type='WandbConfigFilesHook',
            paths=_resolved_config_dump_paths(cfg, args),
            priority='VERY_LOW',
        ))
    cfg.custom_hooks = custom_hooks


def _inject_train_vis_hook(cfg, args):
    if args.vis_every <= 0:
        return

    module_name = 'pado_tools_train_vis'
    module_path = osp.join(osp.dirname(__file__), 'utils', 'train_vis.py')
    if module_name not in sys.modules:
        spec = importlib.util.spec_from_file_location(module_name, module_path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[module_name] = module
        spec.loader.exec_module(module)

    custom_hooks = []
    for hook_cfg in copy.deepcopy(cfg.get('custom_hooks', [])):
        if hook_cfg.get('type') != 'PeriodicTrainVisualizer':
            custom_hooks.append(hook_cfg)

    custom_hooks.append(
        dict(
            type='PeriodicTrainVisualizer',
            interval=args.vis_every,
            out_dir='vis',
            latest_name='vis.png',
            occ_names=cfg.get('occ_names', None),
            log_to_wandb=args.wandb_vis,
            priority='LOW',
        ))
    cfg.custom_hooks = custom_hooks


def _resolved_config_dump_paths(cfg, args):
    dump_names = [osp.basename(args.config)]

    visible_name = dump_names[0].lstrip('.')
    if visible_name and visible_name not in dump_names:
        dump_names.append(visible_name)

    if 'resolved_config.py' not in dump_names:
        dump_names.append('resolved_config.py')

    return [osp.join(cfg.work_dir, dump_name) for dump_name in dump_names]


def _dump_resolved_configs(cfg, args):
    dump_paths = _resolved_config_dump_paths(cfg, args)

    for dump_path in dump_paths:
        cfg.dump(dump_path)


def main():
    args = parse_args()

    cfg = Config.fromfile(args.config)
    if args.cfg_options is not None:
        cfg.merge_from_dict(args.cfg_options)
    # import modules from string list.
    if cfg.get('custom_imports', None):
        from mmcv.utils import import_modules_from_strings
        import_modules_from_strings(**cfg['custom_imports'])

    # import modules from plguin/xx, registry will be updated
    if hasattr(cfg, 'plugin'):
        if cfg.plugin:
            import importlib
            if hasattr(cfg, 'plugin_dir'):
                plugin_dir = cfg.plugin_dir
                _module_dir = os.path.dirname(plugin_dir)
                _module_dir = _module_dir.split('/')
                _module_path = _module_dir[0]

                for m in _module_dir[1:]:
                    _module_path = _module_path + '.' + m
                print(_module_path)
                plg_lib = importlib.import_module(_module_path)
            else:
                # import dir is the dirpath for the config file
                _module_dir = os.path.dirname(args.config)
                _module_dir = _module_dir.split('/')
                _module_path = _module_dir[0]
                for m in _module_dir[1:]:
                    _module_path = _module_path + '.' + m
                print(_module_path)
                plg_lib = importlib.import_module(_module_path)

            from projects.mmdet3d_plugin.core.apis.train import custom_train_model
    # set cudnn_benchmark
    if cfg.get('cudnn_benchmark', False):
        torch.backends.cudnn.benchmark = True

    # work_dir is determined in this priority: CLI > segment in file > filename
    if args.work_dir is not None:
        # update configs according to CLI args if args.work_dir is not None
        cfg.work_dir = args.work_dir
    elif cfg.get('work_dir', None) is None:
        # use config filename as default work_dir if cfg.work_dir is None
        cfg.work_dir = osp.join('./work_dirs',
                                osp.splitext(osp.basename(args.config))[0])
    # if args.resume_from is not None:
    if args.resume_from is not None and osp.isfile(args.resume_from):
        cfg.resume_from = args.resume_from
    if args.gpu_ids is not None:
        cfg.gpu_ids = args.gpu_ids
    else:
        cfg.gpu_ids = range(1) if args.gpus is None else range(args.gpus)
    if digit_version(TORCH_VERSION) == digit_version('1.8.1') and cfg.optimizer['type'] == 'AdamW':
        cfg.optimizer['type'] = 'AdamW2' # fix bug in Adamw
    if args.autoscale_lr:
        # apply the linear scaling rule (https://arxiv.org/abs/1706.02677)
        cfg.optimizer['lr'] = cfg.optimizer['lr'] * len(cfg.gpu_ids) / 8

    # init distributed env first, since logger depends on the dist info.
    if args.launcher == 'none':
        distributed = False
    else:
        distributed = True
        init_dist(args.launcher, **cfg.dist_params)
        # re-set gpu_ids with distributed training mode
        _, world_size = get_dist_info()
        cfg.gpu_ids = range(world_size)

    # create work_dir
    mmcv.mkdir_or_exist(osp.abspath(cfg.work_dir))
    _inject_wandb_hook(cfg, args)
    _inject_train_vis_hook(cfg, args)
    # dump config
    _dump_resolved_configs(cfg, args)
    # init the logger before other steps
    timestamp = time.strftime('%Y%m%d_%H%M%S', time.localtime())
    log_file = osp.join(cfg.work_dir, f'{timestamp}.log')
    # specify logger name, if we still use 'mmdet', the output info will be
    # filtered and won't be saved in the log_file
    # TODO: ugly workaround to judge whether we are training det or seg model
    if cfg.model.type in ['EncoderDecoder3D']:
        logger_name = 'mmseg'
    else:
        logger_name = 'mmdet'
    logger = get_root_logger(
        log_file=log_file, log_level=cfg.log_level, name=logger_name)

    # init the meta dict to record some important information such as
    # environment info and seed, which will be logged
    meta = dict()
    # log env info
    env_info_dict = collect_env()
    env_info = '\n'.join([(f'{k}: {v}') for k, v in env_info_dict.items()])
    dash_line = '-' * 60 + '\n'
    logger.info('Environment info:\n' + dash_line + env_info + '\n' +
                dash_line)
    meta['env_info'] = env_info
    meta['config'] = cfg.pretty_text

    # log some basic info
    logger.info(f'Distributed training: {distributed}')
    logger.info(f'Config:\n{cfg.pretty_text}')

    # set random seeds
    if args.seed is not None:
        logger.info(f'Set random seed to {args.seed}, '
                    f'deterministic: {args.deterministic}')
        set_random_seed(args.seed, deterministic=args.deterministic)
    cfg.seed = args.seed
    meta['seed'] = args.seed
    meta['exp_name'] = osp.basename(args.config)

    model = build_model(
        cfg.model,
        train_cfg=cfg.get('train_cfg'),
        test_cfg=cfg.get('test_cfg'))

    model.init_weights()

    if cfg.get('SyncBN', False):
        import torch.nn as nn
        model = nn.SyncBatchNorm.convert_sync_batchnorm(model)
        logger.info("Using SyncBN")
        
    logger.info(f'Model:\n{model}')
    datasets = [build_dataset(cfg.data.train)]
    if len(cfg.workflow) == 2:
        val_dataset = copy.deepcopy(cfg.data.val)
        # in case we use a dataset wrapper
        if 'dataset' in cfg.data.train:
            val_dataset.pipeline = cfg.data.train.dataset.pipeline
        else:
            val_dataset.pipeline = cfg.data.train.pipeline
        # set test_mode=False here in deep copied config
        # which do not affect AP/AR calculation later
        # refer to https://mmdetection3d.readthedocs.io/en/latest/tutorials/customize_runtime.html#customize-workflow  # noqa
        val_dataset.test_mode = False
        datasets.append(build_dataset(val_dataset))
    if cfg.checkpoint_config is not None:
        # save mmdet version, config file content and class names in
        # checkpoints as meta data
        cfg.checkpoint_config.meta = dict(
            mmdet_version=mmdet_version,
            mmseg_version=mmseg_version,
            mmdet3d_version=mmdet3d_version,
            config=cfg.pretty_text,
            CLASSES=datasets[0].CLASSES,
            PALETTE=datasets[0].PALETTE  # for segmentors
            if hasattr(datasets[0], 'PALETTE') else None)
    # add an attribute for visualization convenience
    model.CLASSES = datasets[0].CLASSES
    custom_train_model(
        model,
        datasets,
        cfg,
        distributed=distributed,
        validate=(not args.no_validate),
        timestamp=timestamp,
        meta=meta)


if __name__ == '__main__':
    torch.multiprocessing.set_start_method('fork', force=True)
    main()
