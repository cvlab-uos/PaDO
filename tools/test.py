# ---------------------------------------------
# Copyright (c) OpenMMLab. All rights reserved.
# ---------------------------------------------
#  Modified by Zhiqi Li
# ---------------------------------------------
import argparse
import json
import mmcv
import numpy as np
import os
import os.path as osp
import sys
import time
import torch
import warnings

REPO_ROOT = osp.abspath(osp.join(osp.dirname(__file__), '..'))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from mmcv import Config, DictAction
from mmcv.cnn import fuse_conv_bn
from mmcv.parallel import MMDataParallel, MMDistributedDataParallel
from mmcv.runner import (get_dist_info, init_dist, load_checkpoint,
                         wrap_fp16_model)

from mmdet3d.apis import single_gpu_test
from mmdet3d.datasets import build_dataset
from projects.mmdet3d_plugin.datasets.builder import build_dataloader
from mmdet3d.models import build_model
from mmdet.apis import set_random_seed
from projects.mmdet3d_plugin.core.apis.test import custom_multi_gpu_test
from mmdet.datasets import replace_ImageToTensor

def parse_args():
    parser = argparse.ArgumentParser(
        description='Test and evaluate a PaDO model')
    parser.add_argument('config',help='test config file path')
    parser.add_argument('checkpoint', help='checkpoint file')
    parser.add_argument('--panoptic-dir', help='save composed semantic and instance grids by scene and sample')
    parser.add_argument('--out', help='output result file in pickle format')
    parser.add_argument(
        '--fuse-conv-bn',
        action='store_true',
        help='Whether to fuse conv and bn, this will slightly increase'
        'the inference speed')
    parser.add_argument(
        '--format-only',
        action='store_true',
        help='Format the output results without perform evaluation. It is'
        'useful when you want to format the result to a specific format and '
        'submit it to the test server')
    parser.add_argument(
        '--eval',
        type=str,
        nargs='+',
        choices=['occ', 'bbox', 'panoptic', 'mIoU', 'binary_mIoU', 'RayIoU',
                 'riou', 'pq', 'PQ', 'RayPQ', 'raypq', 'lidar_pq',
                 'LidarPQ', 'lidar_panoptic'],
        help='evaluation metrics, e.g., occ bbox panoptic')
    parser.add_argument(
        '--dataset-split',
        choices=['test', 'val'],
        default='test',
        help='dataset split to evaluate')
    parser.add_argument('--show', action='store_true', help='show results')
    parser.add_argument(
        '--show-dir', help='directory where results will be saved')
    parser.add_argument(
        '--gpu-collect',
        action='store_true',
        help='whether to use gpu to collect results.')
    parser.add_argument(
        '--tmpdir',
        help='tmp directory used for collecting results from multiple '
        'workers, available when gpu-collect is not specified')
    parser.add_argument('--seed', type=int, default=0, help='random seed')
    parser.add_argument(
        '--deterministic',
        action='store_true',
        help='whether to set deterministic options for CUDNN backend.')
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
        '--options',
        nargs='+',
        action=DictAction,
        help='custom options for evaluation, the key-value pair in xxx=yyy '
        'format will be kwargs for dataset.evaluate() function (deprecate), '
        'change to --eval-options instead.')
    parser.add_argument(
        '--eval-options',
        nargs='+',
        action=DictAction,
        help='custom options for evaluation, the key-value pair in xxx=yyy '
        'format will be kwargs for dataset.evaluate() function')
    parser.add_argument(
        '--eval-save-dir',
        help='directory where eval_results.json/txt and command.txt will be saved')
    parser.add_argument(
        '--wandb-eval',
        action='store_true',
        help='log eval metrics/artifacts to a separate W&B eval run')
    parser.add_argument('--wandb-project', help='W&B project for eval logging')
    parser.add_argument('--wandb-entity', help='W&B entity for eval logging')
    parser.add_argument('--wandb-group', help='W&B group for eval logging')
    parser.add_argument('--wandb-name', help='W&B run name for eval logging')
    parser.add_argument('--wandb-job-type', default='eval', help='W&B job_type')
    parser.add_argument('--wandb-tags', nargs='+', help='W&B tags for eval logging')
    parser.add_argument('--wandb-train-run-id', help='source train W&B run id')
    parser.add_argument('--wandb-train-run-url', help='source train W&B run URL')
    parser.add_argument('--wandb-experiment', help='experiment identifier stored in W&B config')
    parser.add_argument(
        '--wandb-vis-num-samples',
        type=int,
        default=0,
        help='number of eval samples to log as W&B 3D visualizations')
    parser.add_argument(
        '--wandb-vis-max-occ-points',
        type=int,
        default=80000,
        help='max occupied voxels per occupancy Object3D')
    parser.add_argument(
        '--wandb-vis-det-topk',
        type=int,
        default=80,
        help='top scored predicted boxes per detection Object3D')
    parser.add_argument(
        '--launcher',
        choices=['none', 'pytorch', 'mpi'],
        default='none',
        help='job launcher')
    parser.add_argument('--local_rank', type=int, default=0)
    args = parser.parse_args()
    if 'LOCAL_RANK' not in os.environ:
        os.environ['LOCAL_RANK'] = str(args.local_rank)

    if args.options and args.eval_options:
        raise ValueError(
            '--options and --eval-options cannot be both specified, '
            '--options is deprecated in favor of --eval-options')
    if args.options:
        warnings.warn('--options is deprecated in favor of --eval-options')
        args.eval_options = args.options
    return args


def _select_dataset_split(cfg, split):
    if split == 'test':
        return
    if split not in cfg.data:
        raise KeyError(f'cfg.data.{split} is not defined')
    cfg.data.test = cfg.data[split].copy()


def _build_result_kwargs(args):
    kwargs = {} if args.eval_options is None else args.eval_options.copy()
    if args.eval_save_dir:
        kwargs['jsonfile_prefix'] = osp.join(args.eval_save_dir, 'nuscenes_results')
    else:
        kwargs['jsonfile_prefix'] = osp.join(
            'test',
            args.config.split('/')[-1].split('.')[-2],
            time.ctime().replace(' ', '_').replace(':', '_'))
    return kwargs


def _build_eval_kwargs(cfg, args):
    eval_kwargs = cfg.get('evaluation', {}).copy()
    for key in [
            'interval', 'tmpdir', 'start', 'gpu_collect', 'save_best',
            'rule'
    ]:
        eval_kwargs.pop(key, None)
    eval_kwargs.update(_build_result_kwargs(args))
    return eval_kwargs


def _json_default(obj):
    if torch.is_tensor(obj):
        return obj.detach().cpu().tolist()
    if hasattr(obj, 'item'):
        return obj.item()
    return str(obj)


def _format_eval_results(eval_results):
    if not isinstance(eval_results, dict):
        return str(eval_results)

    lines = []
    for key in sorted(eval_results):
        value = eval_results[key]
        if isinstance(value, float):
            lines.append(f'{key}: {value:.6f}')
        else:
            lines.append(f'{key}: {value}')
    return '\n'.join(lines)


def _default_eval_save_dir(config, checkpoint):
    checkpoint_dir = osp.dirname(checkpoint) or '.'
    checkpoint_name = osp.splitext(osp.basename(checkpoint))[0]
    config_name = osp.splitext(osp.basename(config))[0]
    timestamp = time.strftime('%Y%m%d_%H%M%S')
    return osp.join(checkpoint_dir, 'eval', f'{config_name}_{checkpoint_name}_{timestamp}')


def _save_eval_artifacts(save_dir, eval_results, args):
    mmcv.mkdir_or_exist(save_dir)

    results_json = osp.join(save_dir, 'eval_results.json')
    results_txt = osp.join(save_dir, 'eval_results.txt')
    command_txt = osp.join(save_dir, 'command.txt')

    with open(results_json, 'w') as f:
        json.dump(eval_results, f, indent=2, sort_keys=True, default=_json_default)
        f.write('\n')

    with open(results_txt, 'w') as f:
        f.write(_format_eval_results(eval_results))
        f.write('\n')

    with open(command_txt, 'w') as f:
        f.write(' '.join(sys.argv))
        f.write('\n')

    print(f'Eval artifacts saved to {save_dir}')


def _numeric_eval_results(eval_results):
    if not isinstance(eval_results, dict):
        return {}

    numeric = {}
    for key, value in eval_results.items():
        if torch.is_tensor(value):
            if value.numel() == 1:
                value = value.detach().cpu().item()
            else:
                continue
        elif hasattr(value, 'item'):
            value = value.item()
        if isinstance(value, (int, float)):
            numeric[key] = float(value)
    return numeric


SURROUNDOCC_NAMES = (
    'noise', 'barrier', 'bicycle', 'bus', 'car', 'construction_vehicle',
    'motorcycle', 'pedestrian', 'traffic_cone', 'trailer', 'truck',
    'driveable_surface', 'other_flat', 'sidewalk', 'terrain', 'manmade',
    'vegetation', 'free',
)


def _to_numpy(data):
    if data is None:
        return None
    if torch.is_tensor(data):
        data = data.detach().cpu().numpy()
    elif hasattr(data, 'tensor'):
        data = data.tensor.detach().cpu().numpy()
    return np.asarray(data)


def _boxes3d_to_numpy(boxes):
    boxes = _to_numpy(boxes)
    if boxes is None:
        return np.zeros((0, 9), dtype=np.float32)
    boxes = np.asarray(boxes, dtype=np.float32)
    if boxes.size == 0:
        return np.zeros((0, 9), dtype=np.float32)
    boxes = boxes.reshape(-1, boxes.shape[-1])
    if boxes.shape[-1] >= 9:
        return boxes[:, :9]
    if boxes.shape[-1] >= 7:
        pad = np.zeros((boxes.shape[0], 9 - boxes.shape[-1]), dtype=boxes.dtype)
        return np.concatenate([boxes, pad], axis=1)
    return np.zeros((0, 9), dtype=np.float32)


def _array1d(data, dtype=np.float32):
    data = _to_numpy(data)
    if data is None:
        return np.zeros((0,), dtype=dtype)
    return np.asarray(data, dtype=dtype).reshape(-1)


def _extract_occ_pred(result):
    if isinstance(result, dict):
        for key in ('occ_pred', 'occ_results', 'occ'):
            if key in result:
                return result[key]
    return None


def _extract_pts_bbox(result):
    if not isinstance(result, dict):
        return None
    if 'pts_bbox' in result:
        return result['pts_bbox']
    if all(key in result for key in ('boxes_3d', 'scores_3d', 'labels_3d')):
        return result
    return None


def _load_surroundocc_gt(dataset, index):
    if not hasattr(dataset, 'data_infos') or index >= len(dataset.data_infos):
        return None
    info = dataset.data_infos[index]
    lidar_path = osp.basename(info['lidar_path'])
    occ_gt_path = osp.join(dataset.data_root, 'surround_occ', 'samples', lidar_path + '.npy')
    if not osp.exists(occ_gt_path):
        return None
    label = np.load(occ_gt_path)
    occ_labels = np.ones((200, 200, 16), dtype=np.int64) * 17
    occ_labels[label[:, 0], label[:, 1], label[:, 2]] = label[:, 3]
    return occ_labels


def _get_pc_range(cfg, model=None):
    for source in (
            cfg.get('model', {}).get('pts_bbox_head', None),
            getattr(getattr(model, 'module', model), 'pts_bbox_head', None)):
        if source is None:
            continue
        if isinstance(source, dict) and 'pc_range' in source:
            return np.asarray(source['pc_range'], dtype=np.float32)
        if hasattr(source, 'pc_range'):
            return _to_numpy(source.pc_range).astype(np.float32)
    return np.asarray([-50.0, -50.0, -5.0, 50.0, 50.0, 3.0], dtype=np.float32)


def _get_sample_name(dataset, index):
    if hasattr(dataset, 'data_infos') and index < len(dataset.data_infos):
        info = dataset.data_infos[index]
        return info.get('token') or info.get('lidar_path') or str(index)
    return str(index)


def _get_sample_scene(dataset, index):
    if hasattr(dataset, 'data_infos') and index < len(dataset.data_infos):
        info = dataset.data_infos[index]
        return info.get('scene_name') or info.get('scene_token') or ''
    return ''


def _build_metric_tables(wandb, eval_results):
    tables = {}
    numeric = _numeric_eval_results(eval_results)
    if numeric:
        table = wandb.Table(columns=['metric', 'value'])
        for key in sorted(numeric):
            table.add_data(key, numeric[key])
        tables['tables/all_metrics'] = table

    occ_iou = {
        key[len('IoU_'):]: value
        for key, value in numeric.items()
        if key.startswith('IoU_')
    }
    if occ_iou:
        table = wandb.Table(columns=['class', 'IoU'])
        for class_name in sorted(occ_iou):
            table.add_data(class_name, occ_iou[class_name])
        tables['tables/occ_class_iou'] = table

    det_metrics = {
        key: value for key, value in numeric.items()
        if key not in ('mIoU', 'binary_mIoU') and not key.startswith('IoU_')
    }
    if det_metrics:
        table = wandb.Table(columns=['metric', 'value'])
        for key in sorted(det_metrics):
            table.add_data(key, det_metrics[key])
        tables['tables/det_metrics'] = table
    return tables


def _build_eval_visualizations(wandb, outputs, dataset, cfg, model, args):
    if not outputs or args.wandb_vis_num_samples <= 0:
        return {}

    try:
        from tools.utils.train_vis import (
            _build_wandb_object3d,
            _build_wandb_occ_object3d,
        )
    except Exception as exc:
        warnings.warn(f'Could not import W&B visualization helpers: {exc}')
        return {}

    pc_range = _get_pc_range(cfg, model)
    num_samples = min(int(args.wandb_vis_num_samples), len(outputs))
    log_dict = {}
    sample_table = wandb.Table(columns=['index', 'scene', 'sample'])

    for index in range(num_samples):
        result = outputs[index]
        scene = _get_sample_scene(dataset, index)
        sample = _get_sample_name(dataset, index)
        sample_key = f'sample_{index:04d}'
        sample_table.add_data(index, scene, sample)

        occ_pred = _extract_occ_pred(result)
        if occ_pred is not None:
            pred_object = _build_wandb_occ_object3d(
                wandb,
                occ_pred,
                pc_range,
                occ_names=SURROUNDOCC_NAMES,
                occupied_max_points=args.wandb_vis_max_occ_points,
                sample_seed=index,
                empty_label=17,
            )
            if pred_object is not None:
                log_dict[f'vis/{sample_key}/pred_occ_3d'] = pred_object

        gt_occ = _load_surroundocc_gt(dataset, index)
        if gt_occ is not None:
            gt_object = _build_wandb_occ_object3d(
                wandb,
                gt_occ,
                pc_range,
                occ_names=SURROUNDOCC_NAMES,
                occupied_max_points=args.wandb_vis_max_occ_points,
                sample_seed=index + 100000,
                empty_label=17,
            )
            if gt_object is not None:
                log_dict[f'vis/{sample_key}/gt_occ_3d'] = gt_object

        pts_bbox = _extract_pts_bbox(result)
        if pts_bbox is not None:
            det_summary = {
                'bbox_preds_world': _boxes3d_to_numpy(pts_bbox.get('boxes_3d')),
                'pred_scores': _array1d(pts_bbox.get('scores_3d'), dtype=np.float32),
                'pred_labels': _array1d(pts_bbox.get('labels_3d'), dtype=np.int64),
                'gt_bboxes_world': np.zeros((0, 9), dtype=np.float32),
                'gt_labels': np.zeros((0,), dtype=np.int64),
                'matched_query_indices': [],
            }
            if hasattr(dataset, 'get_ann_info'):
                try:
                    ann = dataset.get_ann_info(index)
                    det_summary['gt_bboxes_world'] = _boxes3d_to_numpy(ann.get('gt_bboxes_3d'))
                    det_summary['gt_labels'] = _array1d(ann.get('gt_labels_3d'), dtype=np.int64)
                except Exception as exc:
                    warnings.warn(f'Could not load GT boxes for W&B sample {index}: {exc}')
            det_object = _build_wandb_object3d(
                wandb,
                det_summary,
                topk=args.wandb_vis_det_topk,
                unmatched_topk=0,
            )
            if det_object is not None:
                log_dict[f'vis/{sample_key}/det_3d'] = det_object

    if num_samples > 0:
        log_dict['tables/visualized_samples'] = sample_table
    return log_dict


def _log_eval_to_wandb(
        eval_results,
        save_dir,
        args,
        eval_metrics=None,
        outputs=None,
        dataset=None,
        cfg=None,
        model=None):
    try:
        import wandb
    except ImportError:
        warnings.warn('--wandb-eval was set, but wandb is not installed.')
        return

    config = dict(
        phase='eval',
        experiment=args.wandb_experiment,
        source_train_run_id=args.wandb_train_run_id,
        source_train_run_url=args.wandb_train_run_url,
        config_path=args.config,
        checkpoint_path=args.checkpoint,
        eval_save_dir=save_dir,
        eval_metrics=eval_metrics,
        command=' '.join(sys.argv),
    )
    config = {k: v for k, v in config.items() if v is not None}

    run = wandb.init(
        project=args.wandb_project,
        entity=args.wandb_entity,
        group=args.wandb_group,
        name=args.wandb_name,
        job_type=args.wandb_job_type,
        tags=args.wandb_tags,
        config=config,
    )

    metrics = _numeric_eval_results(eval_results)
    if metrics:
        wandb.log(metrics)
        run.summary.update(metrics)
    table_logs = _build_metric_tables(wandb, eval_results)
    if table_logs:
        wandb.log(table_logs)
    if outputs is not None and dataset is not None and cfg is not None:
        vis_logs = _build_eval_visualizations(wandb, outputs, dataset, cfg, model, args)
        if vis_logs:
            wandb.log(vis_logs)
    run.summary.update({
        'checkpoint_path': args.checkpoint,
        'eval_save_dir': save_dir,
    })
    if args.wandb_train_run_id:
        run.summary['source_train_run_id'] = args.wandb_train_run_id
    if args.wandb_train_run_url:
        run.summary['source_train_run_url'] = args.wandb_train_run_url

    for filename in ('eval_results.json', 'eval_results.txt', 'command.txt', 'eval.log'):
        path = osp.join(save_dir, filename)
        if osp.exists(path):
            wandb.save(path, base_path=save_dir)
    wandb.finish()


def main():
    args = parse_args()
    eval_metrics = args.eval

    assert args.panoptic_dir or args.out or eval_metrics or args.format_only or args.show \
        or args.show_dir, \
        ('Please specify at least one operation (save/eval/format/show the '
         'results / save the results) with the argument "--panoptic-dir", "--out", "--eval", '
         '"--format-only", "--show" or "--show-dir"')

    if eval_metrics and args.format_only:
        raise ValueError('evaluation and --format-only cannot be both specified')

    if args.out is not None and not args.out.endswith(('.pkl', '.pickle')):
        raise ValueError('The output file must be a pkl file.')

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

    # set cudnn_benchmark
    if cfg.get('cudnn_benchmark', False):
        torch.backends.cudnn.benchmark = True

    _select_dataset_split(cfg, args.dataset_split)

    if args.seed is not None:
        set_random_seed(args.seed, deterministic=args.deterministic)

    cfg.model.pretrained = None
    # in case the test dataset is concatenated
    samples_per_gpu = 1
    if isinstance(cfg.data.test, dict):
        cfg.data.test.test_mode = True
        samples_per_gpu = cfg.data.test.pop('samples_per_gpu', 1)
        if samples_per_gpu > 1:
            # Replace 'ImageToTensor' to 'DefaultFormatBundle'
            cfg.data.test.pipeline = replace_ImageToTensor(
                cfg.data.test.pipeline)
    elif isinstance(cfg.data.test, list):
        for ds_cfg in cfg.data.test:
            ds_cfg.test_mode = True
        samples_per_gpu = max(
            [ds_cfg.pop('samples_per_gpu', 1) for ds_cfg in cfg.data.test])
        if samples_per_gpu > 1:
            for ds_cfg in cfg.data.test:
                ds_cfg.pipeline = replace_ImageToTensor(ds_cfg.pipeline)

    # init distributed env first, since logger depends on the dist info.
    if args.launcher == 'none':
        distributed = False
    else:
        distributed = True
        init_dist(args.launcher, **cfg.dist_params)

    # build the dataloader
    dataset = build_dataset(cfg.data.test)
    data_loader = build_dataloader(
        dataset,
        samples_per_gpu=samples_per_gpu,
        workers_per_gpu=cfg.data.workers_per_gpu,
        dist=distributed,
        shuffle=False,
        nonshuffler_sampler=cfg.data.nonshuffler_sampler,
    )

    # build the model and load checkpoint
    cfg.model.train_cfg = None
    model = build_model(cfg.model, test_cfg=cfg.get('test_cfg'))
    fp16_cfg = cfg.get('fp16', None)
    if fp16_cfg is not None:
        wrap_fp16_model(model)
    checkpoint = load_checkpoint(model, args.checkpoint, map_location='cpu')
    if args.fuse_conv_bn:
        model = fuse_conv_bn(model)
    # old versions did not save class info in checkpoints, this walkaround is
    # for backward compatibility
    if 'CLASSES' in checkpoint.get('meta', {}):
        model.CLASSES = checkpoint['meta']['CLASSES']
    else:
        model.CLASSES = dataset.CLASSES
    # palette for visualization in segmentation tasks
    if 'PALETTE' in checkpoint.get('meta', {}):
        model.PALETTE = checkpoint['meta']['PALETTE']
    elif hasattr(dataset, 'PALETTE'):
        # segmentation dataset has `PALETTE` attribute
        model.PALETTE = dataset.PALETTE

    if not distributed:
        model = MMDataParallel(model.cuda(), device_ids=[0])
        outputs = single_gpu_test(model, data_loader, args.show, args.show_dir)
    else:
        model = MMDistributedDataParallel(
            model.cuda(),
            device_ids=[torch.cuda.current_device()],
            broadcast_buffers=False)
        outputs = custom_multi_gpu_test(model, data_loader, args.tmpdir,
                                        args.gpu_collect)

    rank, _ = get_dist_info()
    if rank == 0:
        if args.panoptic_dir:
            dataset.export_panoptic(outputs, args.panoptic_dir, _build_eval_kwargs(cfg, args))
        if args.out:
            print(f'\nwriting results to {args.out}')
            mmcv.dump(outputs, args.out)
        kwargs = _build_result_kwargs(args)
        if args.format_only:
            dataset.format_results(outputs, **kwargs)

        if eval_metrics:
            eval_kwargs = _build_eval_kwargs(cfg, args)
            eval_kwargs.update(dict(metric=eval_metrics))
            eval_results = dataset.evaluate(outputs, **eval_kwargs)
            print(eval_results)
            save_dir = args.eval_save_dir or _default_eval_save_dir(args.config, args.checkpoint)
            _save_eval_artifacts(save_dir, eval_results, args)
            if args.wandb_eval:
                _log_eval_to_wandb(
                    eval_results,
                    save_dir,
                    args,
                    eval_metrics=eval_metrics,
                    outputs=outputs,
                    dataset=dataset,
                    cfg=cfg,
                    model=model)


if __name__ == '__main__':
    torch.multiprocessing.set_start_method('fork')
    main()
