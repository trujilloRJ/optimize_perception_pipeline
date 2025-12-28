import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment

COST_MIN = -9999.0  # minimum cost in iou terms to rule out detection
COST_THR = 0.2 # minimum IoU cost to declare a match

def associate_main(track_list, cur_dets):
    # 1. Separate tracks by status using list comprehensions
    primary_tracks = [t for t in track_list if not t.tentative]
    tentative_tracks = [t for t in track_list if t.tentative]

    # 2. Convert current detections to a NumPy array once for fast access
    # We keep the index for mapping back later
    det_indices = cur_dets.index.values
    det_bbs = cur_dets[['left', 'top', 'right', 'bottom']].values
    det_types = cur_dets['type'].values

    # 3. Associate Primary Tracks
    p_match_idx, p_det_idx, p_scores = associate_tracks_dets_vec(
        primary_tracks, det_bbs, det_types, det_indices
    )

    # 4. Filter unmatched detections for Tentative Tracks
    matched_det_mask = np.isin(det_indices, p_det_idx)
    unmatched_bbs = det_bbs[~matched_det_mask]
    unmatched_types = det_types[~matched_det_mask]
    unmatched_indices = det_indices[~matched_det_mask]

    # 5. Associate Tentative Tracks
    t_match_idx, t_det_idx, t_scores = associate_tracks_dets_vec(
        tentative_tracks, unmatched_bbs, unmatched_types, unmatched_indices
    )

    return p_match_idx + t_match_idx, p_det_idx + t_det_idx, p_scores + t_scores

def associate_tracks_dets_vec(tracks, det_bbs, det_types, det_indices):
    if len(tracks) == 0 or len(det_bbs) == 0:
        return [], [], []

    # Calculate cost matrix using the vectorized function from earlier
    cost_matrix = compute_cost_matrix_vectorized(tracks, det_bbs, det_types)
    
    # Hungarian Algorithm
    track_idx, d_idx = linear_sum_assignment(cost_matrix, maximize=True)

    matched_tracks_id = []
    matched_dets_id = []
    assoc_scores = []

    for i, j in zip(track_idx, d_idx):
        if cost_matrix[i, j] > COST_THR:
            matched_tracks_id.append(tracks[i].id)
            matched_dets_id.append(det_indices[j])
            assoc_scores.append(cost_matrix[i, j])

    return matched_tracks_id, matched_dets_id, assoc_scores


def compute_cost_matrix_vectorized(track_list, det_bbs: np.ndarray, det_types: np.ndarray):
    n_tracks = len(track_list)
    n_dets = len(det_bbs)
    if n_tracks == 0 or n_dets == 0:
        return np.empty((n_tracks, n_dets))

    # 1. Extract data into NumPy arrays once
    # Format: [x1, y1, x2, y2]
    track_bbs = np.array([track.bb for track in track_list]) 

    # 2. Vectorized IoU Calculation
    # Reshape to (n_tracks, 1, 4) and (1, n_dets, 4) to trigger broadcasting
    t_bbs = track_bbs[:, np.newaxis, :]
    d_bbs = det_bbs[np.newaxis, :, :]

    # Intersections
    upper_left = np.maximum(t_bbs[..., :2], d_bbs[..., :2])
    lower_right = np.minimum(t_bbs[..., 2:], d_bbs[..., 2:])
    
    inter_wh = np.maximum(0.0, lower_right - upper_left)
    area_inter = inter_wh[..., 0] * inter_wh[..., 1]

    # Unions
    area_t = (track_bbs[:, 2] - track_bbs[:, 0]) * (track_bbs[:, 3] - track_bbs[:, 1])
    area_d = (det_bbs[:, 2] - det_bbs[:, 0]) * (det_bbs[:, 3] - det_bbs[:, 1])
    area_union = area_t[:, np.newaxis] + area_d[np.newaxis, :] - area_inter

    cost_matrix = area_inter / (area_union + 1e-7)

    # # 3. Apply Class Mask (Vectorized)
    # # Define allowed groups
    # allowed_group = {'Pedestrian', 'Cyclist'}
    
    # # Efficient class matching
    # track_types = np.array([track.type for track in track_list])
    # type_match = (track_types[:, np.newaxis] == det_types[np.newaxis, :])
    
    # # Handle the 'Pedestrian/Cyclist' special case
    # is_vulnerable = np.isin(track_types, list(allowed_group))[:, np.newaxis] & \
    #                 np.isin(det_types, list(allowed_group))[np.newaxis, :]
    
    # valid_mask = type_match | is_vulnerable
    # cost_matrix[~valid_mask] = COST_MIN

    return cost_matrix