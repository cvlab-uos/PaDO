point_cloud_range = [-40.0, -40.0, -1.0, 40.0, 40.0, 5.4]
class_names = [
    'car', 'truck', 'trailer', 'bus', 'construction_vehicle', 'bicycle',
    'motorcycle', 'pedestrian', 'traffic_cone', 'barrier'
]
dataset_type = 'NuScenesDatasetOcc3D'
data_root = './data/nuscenes/'
input_modality = dict(
    use_lidar=False,
    use_camera=True,
    use_radar=False,
    use_map=False,
    use_external=True)
file_client_args = dict(backend='disk')
train_pipeline = [
    dict(
        type='LoadMultiViewImageFromFiles',
        to_float32=False,
        color_type='color'),
    dict(type='LoadMultiViewImageFromMultiSweeps', sweeps_num=7),
    dict(
        type='LoadAnnotations3D',
        with_bbox_3d=True,
        with_label_3d=True,
        with_attr_label=False),
    dict(
        type='ObjectRangeFilter',
        point_cloud_range=[-51.2, -51.2, -5.0, 51.2, 51.2, 3.0]),
    dict(
        type='ObjectNameFilter',
        classes=[
            'car', 'truck', 'construction_vehicle', 'bus', 'trailer',
            'barrier', 'motorcycle', 'bicycle', 'pedestrian', 'traffic_cone'
        ]),
    dict(type='ConvertBBox3DToEgo'),
    dict(type='LoadOccGTFromFile'),
    dict(
        type='RandomTransformImage',
        ida_aug_conf=dict(
            resize_lim=(0.38, 0.55),
            final_dim=(256, 704),
            bot_pct_lim=(0.0, 0.0),
            rot_lim=(0.0, 0.0),
            H=900,
            W=1600,
            rand_flip=True),
        training=True),
    dict(
        type='CustomFormatBundle3D',
        class_names=[
            'car', 'truck', 'construction_vehicle', 'bus', 'trailer',
            'barrier', 'motorcycle', 'bicycle', 'pedestrian', 'traffic_cone'
        ],
        collect_keys=[
            'ego2img', 'intrinsics', 'extrinsics', 'timestamp',
            'img_timestamp', 'ego_pose', 'ego_pose_inv'
        ]),
    dict(
        type='Collect3D',
        keys=[
            'img', 'voxel_semantics', 'mask_camera', 'gt_bboxes_3d',
            'gt_labels_3d', 'ego2img', 'intrinsics', 'extrinsics', 'timestamp',
            'img_timestamp', 'ego_pose', 'ego_pose_inv'
        ],
        meta_keys=('filename', 'occ_gt_path', 'ori_shape', 'img_shape',
                   'scale_factor', 'flip', 'scene_token', 'box_mode_3d',
                   'box_type_3d'))
]
test_pipeline = [
    dict(
        type='LoadMultiViewImageFromFiles',
        to_float32=False,
        color_type='color'),
    dict(
        type='LoadMultiViewImageFromMultiSweeps', sweeps_num=7,
        test_mode=True),
    dict(
        type='RandomTransformImage',
        ida_aug_conf=dict(
            resize_lim=(0.38, 0.55),
            final_dim=(256, 704),
            bot_pct_lim=(0.0, 0.0),
            rot_lim=(0.0, 0.0),
            H=900,
            W=1600,
            rand_flip=True),
        training=False),
    dict(
        type='MultiScaleFlipAug3D',
        img_scale=(1333, 800),
        pts_scale_ratio=1,
        flip=False,
        transforms=[
            dict(
                type='CustomFormatBundle3D',
                collect_keys=[
                    'ego2img', 'intrinsics', 'extrinsics', 'timestamp',
                    'img_timestamp', 'ego_pose', 'ego_pose_inv'
                ],
                class_names=[
                    'car', 'truck', 'construction_vehicle', 'bus', 'trailer',
                    'barrier', 'motorcycle', 'bicycle', 'pedestrian',
                    'traffic_cone'
                ],
                with_label=False),
            dict(
                type='Collect3D',
                keys=[
                    'img', 'ego2img', 'intrinsics', 'extrinsics', 'timestamp',
                    'img_timestamp', 'ego_pose', 'ego_pose_inv'
                ],
                meta_keys=('filename', 'ori_shape', 'img_shape',
                           'scale_factor', 'flip', 'scene_token',
                           'box_mode_3d', 'box_type_3d'))
        ])
]
eval_pipeline = [
    dict(
        type='LoadPointsFromFile',
        coord_type='LIDAR',
        load_dim=5,
        use_dim=5,
        file_client_args=dict(backend='disk')),
    dict(
        type='LoadPointsFromMultiSweeps',
        sweeps_num=10,
        file_client_args=dict(backend='disk')),
    dict(
        type='DefaultFormatBundle3D',
        class_names=[
            'car', 'truck', 'trailer', 'bus', 'construction_vehicle',
            'bicycle', 'motorcycle', 'pedestrian', 'traffic_cone', 'barrier'
        ],
        with_label=False),
    dict(type='Collect3D', keys=['points'])
]
data = dict(
    samples_per_gpu=2,
    workers_per_gpu=4,
    train=dict(
        type='NuScenesDatasetOcc3D',
        data_root='./data/nuscenes/',
        ann_file='./data/nuscenes/nuscenes_infos_train_sweep.pkl',
        pipeline=[
            dict(
                type='LoadMultiViewImageFromFiles',
                to_float32=False,
                color_type='color'),
            dict(type='LoadMultiViewImageFromMultiSweeps', sweeps_num=7),
            dict(
                type='LoadAnnotations3D',
                with_bbox_3d=True,
                with_label_3d=True,
                with_attr_label=False),
            dict(
                type='ObjectRangeFilter',
                point_cloud_range=[-51.2, -51.2, -5.0, 51.2, 51.2, 3.0]),
            dict(
                type='ObjectNameFilter',
                classes=[
                    'car', 'truck', 'construction_vehicle', 'bus', 'trailer',
                    'barrier', 'motorcycle', 'bicycle', 'pedestrian',
                    'traffic_cone'
                ]),
            dict(type='ConvertBBox3DToEgo'),
            dict(type='LoadOccGTFromFile'),
            dict(
                type='RandomTransformImage',
                ida_aug_conf=dict(
                    resize_lim=(0.38, 0.55),
                    final_dim=(256, 704),
                    bot_pct_lim=(0.0, 0.0),
                    rot_lim=(0.0, 0.0),
                    H=900,
                    W=1600,
                    rand_flip=True),
                training=True),
            dict(
                type='CustomFormatBundle3D',
                class_names=[
                    'car', 'truck', 'construction_vehicle', 'bus', 'trailer',
                    'barrier', 'motorcycle', 'bicycle', 'pedestrian',
                    'traffic_cone'
                ],
                collect_keys=[
                    'ego2img', 'intrinsics', 'extrinsics', 'timestamp',
                    'img_timestamp', 'ego_pose', 'ego_pose_inv'
                ]),
            dict(
                type='Collect3D',
                keys=[
                    'img', 'voxel_semantics', 'mask_camera', 'gt_bboxes_3d',
                    'gt_labels_3d', 'ego2img', 'intrinsics', 'extrinsics',
                    'timestamp', 'img_timestamp', 'ego_pose', 'ego_pose_inv'
                ],
                meta_keys=('filename', 'occ_gt_path', 'ori_shape', 'img_shape',
                           'scale_factor', 'flip', 'scene_token',
                           'box_mode_3d', 'box_type_3d'))
        ],
        classes=[
            'car', 'truck', 'construction_vehicle', 'bus', 'trailer',
            'barrier', 'motorcycle', 'bicycle', 'pedestrian', 'traffic_cone'
        ],
        modality=dict(
            use_lidar=False,
            use_camera=True,
            use_radar=False,
            use_map=False,
            use_external=True),
        test_mode=False,
        box_type_3d='LiDAR',
        seq_split_num=1,
        seq_mode=True,
        use_valid_flag=True,
        filter_empty_gt=False),
    val=dict(
        type='NuScenesDatasetOcc3D',
        data_root='data/nuscenes/',
        ann_file='./data/nuscenes/nuscenes_infos_val_sweep.pkl',
        pipeline=[
            dict(
                type='LoadMultiViewImageFromFiles',
                to_float32=False,
                color_type='color'),
            dict(
                type='LoadMultiViewImageFromMultiSweeps',
                sweeps_num=7,
                test_mode=True),
            dict(
                type='RandomTransformImage',
                ida_aug_conf=dict(
                    resize_lim=(0.38, 0.55),
                    final_dim=(256, 704),
                    bot_pct_lim=(0.0, 0.0),
                    rot_lim=(0.0, 0.0),
                    H=900,
                    W=1600,
                    rand_flip=True),
                training=False),
            dict(
                type='MultiScaleFlipAug3D',
                img_scale=(1333, 800),
                pts_scale_ratio=1,
                flip=False,
                transforms=[
                    dict(
                        type='CustomFormatBundle3D',
                        collect_keys=[
                            'ego2img', 'intrinsics', 'extrinsics', 'timestamp',
                            'img_timestamp', 'ego_pose', 'ego_pose_inv'
                        ],
                        class_names=[
                            'car', 'truck', 'construction_vehicle', 'bus',
                            'trailer', 'barrier', 'motorcycle', 'bicycle',
                            'pedestrian', 'traffic_cone'
                        ],
                        with_label=False),
                    dict(
                        type='Collect3D',
                        keys=[
                            'img', 'ego2img', 'intrinsics', 'extrinsics',
                            'timestamp', 'img_timestamp', 'ego_pose',
                            'ego_pose_inv'
                        ],
                        meta_keys=('filename', 'ori_shape', 'img_shape',
                                   'scale_factor', 'flip', 'scene_token',
                                   'box_mode_3d', 'box_type_3d'))
                ])
        ],
        classes=[
            'car', 'truck', 'construction_vehicle', 'bus', 'trailer',
            'barrier', 'motorcycle', 'bicycle', 'pedestrian', 'traffic_cone'
        ],
        modality=dict(
            use_lidar=False,
            use_camera=True,
            use_radar=False,
            use_map=False,
            use_external=True),
        test_mode=True,
        box_type_3d='LiDAR'),
    test=dict(
        type='NuScenesDatasetOcc3D',
        data_root='data/nuscenes/',
        ann_file='./data/nuscenes/nuscenes_infos_val_sweep.pkl',
        pipeline=[
            dict(
                type='LoadMultiViewImageFromFiles',
                to_float32=False,
                color_type='color'),
            dict(
                type='LoadMultiViewImageFromMultiSweeps',
                sweeps_num=7,
                test_mode=True),
            dict(
                type='RandomTransformImage',
                ida_aug_conf=dict(
                    resize_lim=(0.38, 0.55),
                    final_dim=(256, 704),
                    bot_pct_lim=(0.0, 0.0),
                    rot_lim=(0.0, 0.0),
                    H=900,
                    W=1600,
                    rand_flip=True),
                training=False),
            dict(
                type='MultiScaleFlipAug3D',
                img_scale=(1333, 800),
                pts_scale_ratio=1,
                flip=False,
                transforms=[
                    dict(
                        type='CustomFormatBundle3D',
                        collect_keys=[
                            'ego2img', 'intrinsics', 'extrinsics', 'timestamp',
                            'img_timestamp', 'ego_pose', 'ego_pose_inv'
                        ],
                        class_names=[
                            'car', 'truck', 'construction_vehicle', 'bus',
                            'trailer', 'barrier', 'motorcycle', 'bicycle',
                            'pedestrian', 'traffic_cone'
                        ],
                        with_label=False),
                    dict(
                        type='Collect3D',
                        keys=[
                            'img', 'ego2img', 'intrinsics', 'extrinsics',
                            'timestamp', 'img_timestamp', 'ego_pose',
                            'ego_pose_inv'
                        ],
                        meta_keys=('filename', 'ori_shape', 'img_shape',
                                   'scale_factor', 'flip', 'scene_token',
                                   'box_mode_3d', 'box_type_3d'))
                ])
        ],
        classes=[
            'car', 'truck', 'construction_vehicle', 'bus', 'trailer',
            'barrier', 'motorcycle', 'bicycle', 'pedestrian', 'traffic_cone'
        ],
        modality=dict(
            use_lidar=False,
            use_camera=True,
            use_radar=False,
            use_map=False,
            use_external=True),
        test_mode=True,
        box_type_3d='LiDAR'),
    shuffler_sampler=dict(
        type='InfiniteGroupEachSampleInBatchSampler',
        seq_split_num=2,
        num_iters_to_seq=7032,
        random_drop=0.0),
    nonshuffler_sampler=dict(type='DistributedSampler'))
evaluation = dict(
    panoptic_score_threshold=0.6,
    panoptic_mask_threshold=0.3,
    panoptic_overlap_threshold=0.8,
    panoptic_mask_logit_scale=10.0,
    panoptic_restrict_to_occupied=True,
    panoptic_clear_uninstanced_things=True,
    interval=21096,
    pipeline=[
        dict(
            type='LoadMultiViewImageFromFiles',
            to_float32=False,
            color_type='color'),
        dict(
            type='LoadMultiViewImageFromMultiSweeps',
            sweeps_num=7,
            test_mode=True),
        dict(
            type='RandomTransformImage',
            ida_aug_conf=dict(
                resize_lim=(0.38, 0.55),
                final_dim=(256, 704),
                bot_pct_lim=(0.0, 0.0),
                rot_lim=(0.0, 0.0),
                H=900,
                W=1600,
                rand_flip=True),
            training=False),
        dict(
            type='MultiScaleFlipAug3D',
            img_scale=(1333, 800),
            pts_scale_ratio=1,
            flip=False,
            transforms=[
                dict(
                    type='CustomFormatBundle3D',
                    collect_keys=[
                        'ego2img', 'intrinsics', 'extrinsics', 'timestamp',
                        'img_timestamp', 'ego_pose', 'ego_pose_inv'
                    ],
                    class_names=[
                        'car', 'truck', 'construction_vehicle', 'bus',
                        'trailer', 'barrier', 'motorcycle', 'bicycle',
                        'pedestrian', 'traffic_cone'
                    ],
                    with_label=False),
                dict(
                    type='Collect3D',
                    keys=[
                        'img', 'ego2img', 'intrinsics', 'extrinsics',
                        'timestamp', 'img_timestamp', 'ego_pose',
                        'ego_pose_inv'
                    ],
                    meta_keys=('filename', 'ori_shape', 'img_shape',
                               'scale_factor', 'flip', 'scene_token'))
            ])
    ])
checkpoint_config = dict(interval=3516, max_keep_ckpts=3)
log_config = dict(
    interval=50,
    hooks=[dict(type='TextLoggerHook'),
           dict(type='TensorboardLoggerHook')])
dist_params = dict(backend='nccl')
log_level = 'INFO'
work_dir = 'work_dirs/pado/occ3d/pado-s'
load_from = None
resume_from = None
workflow = [('train', 1)]
plugin = True
plugin_dir = 'projects/mmdet3d_plugin/'
voxel_size = [0.4, 0.4, 0.4]
scale_range = [0.01, 3.2]
u_range = [0.1, 2]
v_range = [0.1, 2]
embed_dims = 256
num_layers = 6
num_query = 1200
memory_len = 1000
topk_proposals = 1000
num_propagated = 1000
prop_query = True
temp_fusion = True
with_ego_pos = True
num_frames = 8
num_levels = 4
num_points = 2
num_refines = [2, 2, 4, 4, 8, 8]
img_norm_cfg = dict(
    mean=[123.675, 116.28, 103.53], std=[58.395, 57.12, 57.375], to_rgb=True)
object_names = [
    'car', 'truck', 'construction_vehicle', 'bus', 'trailer', 'barrier',
    'motorcycle', 'bicycle', 'pedestrian', 'traffic_cone'
]
occ_names = [
    'others', 'barrier', 'bicycle', 'bus', 'car', 'construction_vehicle',
    'motorcycle', 'pedestrian', 'traffic_cone', 'trailer', 'truck',
    'driveable_surface', 'other_flat', 'sidewalk', 'terrain', 'manmade',
    'vegetation'
]
num_gpus = 4
batch_size = 2
num_iters_per_epoch = 3516
num_epochs = 48
num_epochs_single_frame = 2
seq_mode = True
collect_keys = [
    'ego2img', 'intrinsics', 'extrinsics', 'timestamp', 'img_timestamp',
    'ego_pose', 'ego_pose_inv'
]
nusc_class_frequencies = [
    2082349, 3012970, 234046, 5385402, 34146494, 2044124, 325765, 3330253,
    543815, 5785079, 13521112, 198278651, 4895895, 56540471, 66504617,
    227803562, 252374615, 17126390780
]
model = dict(
    type='PaDO',
    seq_mode=True,
    data_aug=dict(
        img_color_aug=False,
        img_norm_cfg=dict(
            mean=[123.675, 116.28, 103.53],
            std=[58.395, 57.12, 57.375],
            to_rgb=True),
        img_pad_cfg=dict(size_divisor=32)),
    stop_prev_grad=0,
    img_backbone=dict(
        init_cfg=dict(
            type='Pretrained',
            checkpoint=
            'ckpts/cascade_mask_rcnn_r50_fpn_coco-20e_20e_nuim_20201009_124951-40963960.pth',
            prefix='backbone.'),
        type='ResNet',
        depth=50,
        num_stages=4,
        out_indices=(0, 1, 2, 3),
        frozen_stages=1,
        norm_cfg=dict(type='BN2d', requires_grad=True),
        norm_eval=True,
        with_cp=True,
        style='pytorch'),
    img_neck=dict(
        type='FPN',
        in_channels=[256, 512, 1024, 2048],
        out_channels=256,
        num_outs=4),
    pts_bbox_head=dict(
        type='PaDOHead',
        num_classes=17,
        in_channels=256,
        num_query=1200,
        memory_len=1000,
        topk_proposals=1000,
        num_propagated=1000,
        prop_query=True,
        temp_fusion=True,
        with_ego_pos=True,
        scale_range=[0.01, 3.2],
        u_range=[0.1, 2],
        v_range=[0.1, 2],
        pc_range=[-40.0, -40.0, -1.0, 40.0, 40.0, 5.4],
        voxel_size=[0.4, 0.4, 0.4],
        nusc_class_frequencies=[
            2082349, 3012970, 234046, 5385402, 34146494, 2044124, 325765,
            3330253, 543815, 5785079, 13521112, 198278651, 4895895, 56540471,
            66504617, 227803562, 252374615, 17126390780
        ],
        score_thres=0.25,
        transformer=dict(
            type='PaDOTransformer',
            embed_dims=256,
            num_frames=8,
            num_points=2,
            num_layers=6,
            num_levels=4,
            num_classes=17,
            num_refines=[2, 2, 4, 4, 8, 8],
            pc_range=[-40.0, -40.0, -1.0, 40.0, 40.0, 5.4],
            det_pc_range=[-51.2, -51.2, -5.0, 51.2, 51.2, 3.0],
            det_num_classes=10,
            det_scale_range=[0.1, 40.0],
            use_ego=True),
        loss_occ=dict(type='CELoss', activated=True, loss_weight=10.0),
        loss_pts=dict(type='SmoothL1Loss', beta=0.2, loss_weight=0.5),
        det_num_classes=10,
        num_det_query=300,
        det_pc_range=[-51.2, -51.2, -5.0, 51.2, 51.2, 3.0],
        det_class_names=[
            'car', 'truck', 'construction_vehicle', 'bus', 'trailer',
            'barrier', 'motorcycle', 'bicycle', 'pedestrian', 'traffic_cone'
        ],
        det_scale_range=[0.1, 40.0],
        det_scale_init_range=[0.1, 15.0],
        sync_cls_avg_factor=True,
        code_weights=[1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 0.2, 0.2],
        bbox_coder=dict(
            type='NMSFreeCoder',
            post_center_range=[-61.2, -61.2, -10.0, 61.2, 61.2, 10.0],
            pc_range=[-51.2, -51.2, -5.0, 51.2, 51.2, 3.0],
            voxel_size=[0.4, 0.4, 0.4],
            max_num=300,
            score_threshold=0.05,
            num_classes=10),
        det_assigner=dict(
            type='HungarianAssigner3D',
            cls_cost=dict(type='FocalLossCost', weight=2.0),
            reg_cost=dict(type='BBox3DL1Cost', weight=0.25),
            iou_cost=dict(type='IoUCost', weight=0.0),
            pc_range=[-51.2, -51.2, -5.0, 51.2, 51.2, 3.0]),
        loss_det_cls=dict(
            type='FocalLoss',
            use_sigmoid=True,
            gamma=2.0,
            alpha=0.25,
            loss_weight=2.0),
        loss_det_bbox=dict(type='L1Loss', loss_weight=0.25),
        det_num_propagated=None))
ida_aug_conf = dict(
    resize_lim=(0.38, 0.55),
    final_dim=(256, 704),
    bot_pct_lim=(0.0, 0.0),
    rot_lim=(0.0, 0.0),
    H=900,
    W=1600,
    rand_flip=True)
optimizer = dict(
    type='AdamW',
    lr=0.0002,
    paramwise_cfg=dict(
        custom_keys=dict(
            img_backbone=dict(lr_mult=0.1), sampling_offset=dict(
                lr_mult=0.1))),
    weight_decay=0.01)
optimizer_config = dict(
    type='Fp16OptimizerHook',
    loss_scale=512.0,
    grad_clip=dict(max_norm=35, norm_type=2))
lr_config = dict(
    policy='CosineAnnealing',
    warmup='linear',
    warmup_iters=500,
    warmup_ratio=0.3333333333333333,
    min_lr_ratio=0.001)
find_unused_parameters = False
runner = dict(type='IterBasedRunner', max_iters=168768)
custom_imports = dict(
    imports=[
        'projects.mmdet3d_plugin.core.bbox.util',
        'projects.mmdet3d_plugin.core.bbox.match_costs.match_cost',
        'projects.mmdet3d_plugin.core.bbox.assigners.hungarian_assigner_3d',
        'projects.mmdet3d_plugin.core.bbox.coders.nms_free_coder',
        'projects.mmdet3d_plugin.models.detectors.pado',
        'projects.mmdet3d_plugin.models.dense_heads.pado_head',
        'projects.mmdet3d_plugin.models.utils.pado_transformer'
    ],
    allow_failed_imports=False)
occ3d_pc_range = [-40.0, -40.0, -1.0, 40.0, 40.0, 5.4]
det_pc_range = [-51.2, -51.2, -5.0, 51.2, 51.2, 3.0]
det_post_center_range = [-61.2, -61.2, -10.0, 61.2, 61.2, 10.0]
num_det_query = 300
det_num_classes = 10
det_scale_range = [0.1, 40.0]
det_scale_init_range = [0.1, 15.0]
det_num_propagated = None
