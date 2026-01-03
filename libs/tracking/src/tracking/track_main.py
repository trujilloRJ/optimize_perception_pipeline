import pandas as pd 
import numpy as np
from typing import List

from tracking.track_maintenance import create_new_track, update_track_score, SCORE_IOU, SCORE_NIS
# from tracking.association import associate_main
from tracking.association_vectorized import associate_main
from tracking.configuration import get_config
from tracking.tracks import Track

SCORE_FN = SCORE_IOU
PD = 0.9     # detection probability
PFA = 0.01   # false alarm probability
CFA = 0.25    # IoU normalizer
BFT = 1e-8   # false alarm density


def do_track_cyclic(track_list: List[Track], cur_dets, cycle, cycle_time):
    if cycle == 0:
        # create tracks from detections
        for det_id in cur_dets.index:
            det = pd.Series(cur_dets.loc[det_id, :])
            new_trk = create_new_track(track_list, det, cycle_time)
            track_list.append(new_trk)
    else:
        # predict tracks next position before association
        for trk in track_list:
            trk.predict()

        # association, giving priority to primary tracks
        if cur_dets.empty:
            matched_tracks_id, matched_dets_id, assoc_scores = [], [], []
        else:
            matched_tracks_id, matched_dets_id, assoc_scores = associate_main(track_list, cur_dets)

        tracks_ids_to_delete = []
        for i, trk in enumerate(track_list):
            trk.life_count += 1
            trk.tentative = False if trk.life_count >= 5 else True
            
            if trk.id in matched_tracks_id:
                det_index = matched_dets_id[matched_tracks_id.index(trk.id)]
                det = pd.Series(cur_dets.loc[det_index, :])
                update_matched_track(trk, det)
            else:
                trk.match = False
                trk.unmatch_count += 1

            assoc_score = assoc_scores[matched_tracks_id.index(trk.id)] if trk.match else 0
            update_track_score(trk, SCORE_FN, assoc_score, CFA, PD, PFA)

            # delete tracks exiting FoV
            if track_to_be_removed(trk):
                tracks_ids_to_delete.append(trk.id)

        # new tracks from unassociated detections
        for det_id in cur_dets.index:
            if det_id not in matched_dets_id:
                det = pd.Series(cur_dets.loc[det_id, :])
                new_trk = create_new_track(track_list,det, cycle_time)
                track_list.append(new_trk)

        # delete tracks
        if len(tracks_ids_to_delete) > 0:
            for i, trk in enumerate(track_list):
                if trk.id in tracks_ids_to_delete:
                    del track_list[i]

    return track_list


def track_to_be_removed(trk: Track):
    is_bad_tentative = (trk.tentative and trk.unmatch_count >= 1)
    is_exiting_fov = (trk.bb[1] <= -10 and trk.is_moving_left()) or (trk.bb[3] >= 1200+10 and not trk.is_moving_left())
    is_low_score = trk.score <= 0.3
    delete_track = is_bad_tentative or trk.unmatch_count >= 5 or is_exiting_fov or is_low_score
    return delete_track


def update_matched_track(trk: Track, det):
    trk.match = True
    trk.unmatch_count = 0
    meas = np.array([det['center_x'].item(), det['center_y'].item(), det['width'].item(), det['height'].item()])
    trk.update(meas)


def format_tracks_for_eval(tracks_df, dataset='KITTI'):
    config = get_config(dataset)
    
    tracks_df.loc[:, 'truncated'] = -1
    tracks_df.loc[:, 'occluded'] = -1
    tracks_df.loc[:, 'alpha'] = 0.0
    tracks_df.loc[:, 'height_m'] = 2
    tracks_df.loc[:, 'width_m'] = 3
    tracks_df.loc[:, 'length_m'] = 5
    tracks_df.loc[:, 'x'] = -1
    tracks_df.loc[:, 'y'] = -1
    tracks_df.loc[:, 'z'] = -1
    tracks_df.loc[:, 'rotation_y'] = -1

    tracks_df = tracks_df[config['track_cols']] # type: ignore

    return tracks_df

