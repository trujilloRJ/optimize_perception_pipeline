import cv2
import os

import pandas as pd

from common import DETECTION_SUFFIX, ROOT_DATA_DIR, TRACK_SUFFIX


if __name__ == "__main__":
    sequence = "0004"

    dataset_name = "kitti_object_tracking"
    data_path = os.path.join(ROOT_DATA_DIR, dataset_name)

    # load img
    img_dir = os.path.join(data_path, "data_tracking_image_2/training/image_02")
    seq_path = os.path.join(img_dir, sequence)
    img_files = sorted(os.listdir(seq_path))

    # load detections and tracks
    detections = pd.read_csv(os.path.join(seq_path, f"{sequence}{DETECTION_SUFFIX}"))
    tracks = pd.read_csv(os.path.join(seq_path, f"{sequence}{TRACK_SUFFIX}"))

    img_index = 0
    while True:
        img_file = img_files[img_index]
        img_index = int(img_file.removesuffix(".png"))
        
        img = cv2.imread(os.path.join(seq_path, img_file))
        frame_detections = detections[detections['frame'] == img_index]
        frame_tracks = tracks[tracks['frame'] == img_index]

        for _, det in frame_detections.iterrows():
            cv2.rectangle(
                img,
                (int(det['left']), int(det['top'])),
                (int(det['right']), int(det['bottom'])),
                (0, 255, 0),
                2
            )
        for _, trk in frame_tracks.iterrows():
            cv2.rectangle(
                img,
                (int(trk['left']), int(trk['top'])),
                (int(trk['right']), int(trk['bottom'])),
                (255, 0, 0),
                2
            )
            cv2.putText(
                img,
                str(int(trk['id'])),
                (int(trk['left']), int(trk['top']) - 10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.9,
                (255, 0, 0),
                2
            ) 
        cv2.imshow("Viewer", img)
        key = cv2.waitKey(0)
        if key == ord('q'):
            break
        elif key == ord('d'):
            img_index = min(img_index + 1, len(img_files) - 1)
        elif key == ord('a'):
            img_index = max(img_index - 1, 0)