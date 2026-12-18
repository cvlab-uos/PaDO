_base_ = ['./pado-s.py']

model = dict(
    pts_bbox_head=dict(
        num_query=2400,
        memory_len=2000,
        topk_proposals=2000,
        num_propagated=2000,
        num_det_query=644,
        det_num_propagated=None,
        transformer=dict(
            num_points=2,
            num_refines=[1, 1, 2, 2, 4, 4],
        ),
    ),
)

work_dir = 'work_dirs/pado/occ3d/pado-m'
