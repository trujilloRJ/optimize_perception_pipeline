KITTI = {
    'det_cols': ['frame', 'track_id', 'type', 'truncated', 'occluded', 'alpha', 'left', 'top', 'right', 'bottom', 'height', 'width', 'length', 'x', 'y', 'z', 'rotation_y', 'score'],
    'track_cols': ['frame', 'id', 'type', 'truncated', 'occluded', 'alpha', 
                  'left', 'top', 'right', 'bottom', 
                  'height_m', 'width_m', 'length_m',
                  'x', 'y', 'z', 'rotation_y', 'score',
                  'tentative'], # not strictly part of original KITTI format
    'FPS': 10
}