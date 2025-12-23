import cv2
import pandas as pd
from common import DETECTION_SUFFIX, RELEVANT_CLASSES, ROOT_DATA_DIR, TRACK_SUFFIX
import os
import tqdm
from ultralytics import YOLO
import torch

from custom_types import Detection

from tracking.tracks import Track
from tracking.track_main import do_track_cyclic

if __name__ == "__main__":
    print(f"PyTorch version: {torch.__version__}")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    profile_mode = True
    dataset_name = "kitti_object_tracking"
    
    data_path = os.path.join(ROOT_DATA_DIR, dataset_name)
    img_dir = os.path.join(data_path, "data_tracking_image_2/training/image_02")
    sequences = os.listdir(img_dir)

    cycle_time = 0.1  # time between frames in seconds

    model = YOLO('yolov8m.pt', verbose=False)

    starter, ender = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)

    if profile_mode:
        # Warming up the GPU
        dummy_input = torch.rand(1, 3, 640, 640).float().cuda()
        for _ in range(10):
            _ = model(dummy_input, verbose=False)

    seq = "0004"
    seq_path = os.path.join(img_dir, seq)
    img_files = sorted(os.listdir(seq_path))
    out_path = seq_path

    if profile_mode:
        print("Profiling mode enabled")

    track_list: list[Track] = []
    global_track_list = []
    global_det_df = pd.DataFrame()
    inference_time_ms = []

    for cycle, img_file in enumerate(tqdm.tqdm(img_files)):
        # load image
        img_path = os.path.join(seq_path, img_file)
        img = cv2.imread(img_path)
        
        # object detection
        if profile_mode:
            starter.record()
        results = model(img, verbose=False)
        if profile_mode:
            ender.record()
            torch.cuda.synchronize()
            curr_time = starter.elapsed_time(ender)
            inference_time_ms.append(curr_time)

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
        track_list = do_track_cyclic(track_list, det_df, cycle, cycle_time)

        # saving to global lists
        img_name = img_file.removesuffix(".png")
        det_df.loc[:, "frame"] = cycle
        global_det_df = pd.concat([global_det_df, det_df], ignore_index=True)
        for trk in track_list:
            trk_dict = trk.to_dict()
            trk_dict.update({'frame': cycle})
            global_track_list.append(trk_dict)

    global_track_df = pd.DataFrame.from_records(global_track_list)
    global_track_df.to_csv(os.path.join(out_path, f"{seq}{TRACK_SUFFIX}"), index=False)
    global_det_df.to_csv(os.path.join(out_path, f"{seq}{DETECTION_SUFFIX}"), index=False)
    if profile_mode:
        # store inerence time results
        inference_time_ms_path = os.path.join(out_path, f"{seq}_inference_time_ms.txt")
        with open(inference_time_ms_path, 'w') as f:
            for t in inference_time_ms:
                f.write(f"{t}\n")
        avg_inference_time = sum(inference_time_ms) / len(inference_time_ms)
        print(f"Average inference time per image: {avg_inference_time:.2f} ms")