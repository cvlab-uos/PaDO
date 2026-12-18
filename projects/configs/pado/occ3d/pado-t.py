_base_ = ['./pado-s.py']

model = dict(
    pts_bbox_head=dict(
        num_query=600,
        memory_len=500,
        topk_proposals=500,
        num_propagated=500,
        num_det_query=300,
        det_num_propagated=None,
        transformer=dict(
            num_points=4,
            num_refines=[2, 2, 4, 4, 8, 8],
        ),
    ),
)

work_dir = 'work_dirs/pado/occ3d/pado-t'
