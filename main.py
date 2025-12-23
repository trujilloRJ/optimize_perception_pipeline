import cv2
import pandas as pd
from common import RELEVANT_CLASSES, ROOT_DATA_DIR
import os
from ultralytics import YOLO

from custom_types import Detection

from tracking.tracks import Track
from tracking.track_main import do_track_cyclic

dataset_name = "kitti_object_tracking"
data_path = os.path.join(ROOT_DATA_DIR, dataset_name)
img_dir = os.path.join(data_path, "data_tracking_image_2/training/image_02")
sequences = os.listdir(img_dir)

cycle_time = 0.1  # time between frames in seconds

model = YOLO('yolov8m.pt')

seq = sequences[0]

seq_path = os.path.join(img_dir, seq)
img_files = sorted(os.listdir(seq_path))
global_track_list: list[Track] = []

N_IMG_TO_PROCESS = 10

for cycle, img_file in enumerate(img_files[:N_IMG_TO_PROCESS]):
    # load image
    img_path = os.path.join(seq_path, img_file)
    img = cv2.imread(img_path)
    
    # object detection
    results = model(img)
    res = results[0] # only one image
    boxes = res.boxes.xyxy.cpu().numpy().astype(int)  # [x1, y1, x2, y2]
    confs = res.boxes.conf.cpu().numpy()            # Confidence scores
    clss = res.boxes.cls.cpu().numpy().astype(int)   # Class IDs
    detections: list[Detection] = []
    for box, conf, cls in zip(boxes, confs, clss):
        label = model.names[cls]
        if label in RELEVANT_CLASSES:
            detections.append(
                {
                    "left": box[0],
                    "top": box[1],
                    "right": box[2],
                    "bottom": box[3],
                    "center_x": (box[0] + box[2]) // 2,
                    "center_y": (box[1] + box[3]) // 2,
                    "width": box[2] - box[0],
                    "height": box[3] - box[1],
                    "type": label, # type: ignore
                    "confidence": conf
                }
            )

    # object tracking
    det_df = pd.DataFrame.from_records(detections)
    global_track_list = do_track_cyclic(global_track_list, det_df, cycle, cycle_time)

    print(f"Cycle {cycle}: {len(detections)} detections, {len(global_track_list)} tracks")