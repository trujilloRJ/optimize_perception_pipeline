import time
import cv2
from dotenv import load_dotenv
import numpy as np
import pandas as pd
from common import DETECTION_SUFFIX, KITTI_FPS, KITTI_HEIGHT, KITTI_WIDTH, RELEVANT_CLASSES
import os
import tqdm
from ultralytics import YOLO # type: ignore
import torch
import torch.nn.functional as F
import torch.nn as nn
from torchvision.ops import nms
from configuration import KITTI
from custom_types import Detection
from profiler import PipelineProfiler
from yolov8_engine import YOLOv8TensorRT

from tracking.tracks import Track
from tracking.track_main import do_track_cyclic

WARMUPS_RUNS = 50

load_dotenv()


def format_tracks_for_eval(tracks_df: pd.DataFrame) -> pd.DataFrame:
    config = KITTI
    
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

    # map type to either car or pedestrian
    def map_type(obj_type):
        if obj_type == 'car':
            return 'Car'
        elif obj_type == 'person':
            return 'Pedestrian'
        elif obj_type == 'truck':
            return 'Van'
        elif obj_type == 'bus':
            return 'Van'
        else:
            return 'DontCare'
    tracks_df.loc[:, 'type'] = tracks_df['type'].apply(map_type)

    tracks_df = tracks_df[config['track_cols']]
    tracks_df['tentative'] = tracks_df['tentative'].astype(int)

    return tracks_df


def post_process(prediction, conf_thres=0.25, iou_thres=0.45):
    # 1. (1, 84, 9828) -> (9828, 84) for easier indexing
    prediction = prediction[0].squeeze().transpose(0, 1)
    
    # 2. Split boxes and scores
    boxes = prediction[:, :4]  # [xc, yc, w, h]
    scores = prediction[:, 4:] # [class_scores]
    
    # 3. Get the maximum score and the corresponding class ID
    max_scores, class_ids = torch.max(scores, dim=1)
    
    # 4. Filter by confidence threshold
    mask = max_scores > conf_thres
    boxes = boxes[mask]
    max_scores = max_scores[mask]
    class_ids = class_ids[mask]
    
    if boxes.shape[0] == 0:
        return torch.empty((0, 6)), torch.empty((0,)), torch.empty((0,), dtype=torch.long)

    # 5. Convert [xc, yc, w, h] to [x1, y1, x2, y2]
    # (Standard NMS expects top-left and bottom-right corners)
    x1 = boxes[:, 0] - boxes[:, 2] / 2
    y1 = boxes[:, 1] - boxes[:, 3] / 2
    x2 = boxes[:, 0] + boxes[:, 2] / 2
    y2 = boxes[:, 1] + boxes[:, 3] / 2
    boxes = torch.stack([x1, y1, x2, y2], dim=1)

    # 6. Apply Non-Maximum Suppression (NMS)
    # We use "Batched NMS" trick: offset boxes by class ID so classes don't suppress each other
    offset = class_ids * 4096 
    indices = nms(boxes + offset.unsqueeze(1), max_scores, iou_thres)
    
    return boxes[indices], max_scores[indices], class_ids[indices]


def run_inference(model: YOLO | YOLOv8TensorRT, is_tensorrt: bool, img_tensor: torch.Tensor, use_half_precision: bool):
    if is_tensorrt and isinstance(model, YOLOv8TensorRT):
        # TensorRT inference
        results = model.inference(img_tensor)
    else:
        # Standard YOLOv8 inference
        with torch.inference_mode():
            # results = model(img_tensor, verbose=False, half=use_half_precision)
            results = model(img_tensor)
    return results


def warming_up_gpu(model: YOLO | YOLOv8TensorRT, is_tensorrt: bool, use_half_precision: bool):
    print("Warming up GPU...")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dummy_input = torch.rand(1, 3, KITTI_HEIGHT, KITTI_WIDTH).to(device)
    if use_half_precision:
        dummy_input = dummy_input.half()
    # dummy_input = cv2.cvtColor((dummy_input[0].cpu().numpy().transpose(1, 2, 0) * 255).astype(np.uint8), cv2.COLOR_RGB2BGR)
    for _ in tqdm.tqdm(range(WARMUPS_RUNS)):
        with torch.inference_mode():
            _ = run_inference(model, is_tensorrt, dummy_input, use_half_precision)


def pre_process_image(img_bgr: np.ndarray, device: torch.device, use_half_precision: bool):
    img = torch.from_numpy(img_bgr).to(device)
    img = img.permute(2, 0, 1).unsqueeze(0)  # HWC to CHW
    h, w = img.shape[2], img.shape[3]  # 375, 1242
    pad_h = (32 - h % 32) % 32 
    pad_w = (32 - w % 32) % 32  
    img = F.pad(img, (0, pad_w, 0, pad_h), value=0).float() / 255.0  # normalize to [0, 1]
    if use_half_precision:
        img = img.half()
    img = img.contiguous()

    return img


def prepare_det_df(boxes, scores, class_ids, labels_map):
    detections: list[Detection] = []
    for box, conf, cls in zip(boxes, scores, class_ids):
        label = labels_map[cls]
        if label in RELEVANT_CLASSES:
            x1, y1, x2, y2 = box  # ltrb
            detections.append(
                {
                    "left": x1,
                    "top": y1,
                    "right": x2,
                    "bottom": y2,
                    "center_x": (x1 + x2) // 2,
                    "center_y": (y1 + y2) // 2,
                    "width": x2 - x1,
                    "height": y2 - y1,
                    "type": label, # type: ignore
                    "confidence": conf
                }
            )
    return pd.DataFrame.from_records(detections)


def prepare_det_df_vectorized(boxes, scores, class_ids, labels_map):
    columns = ['left', 'top', 'right', 'bottom', 'width', 'height', 'type', 'confidence']
    if boxes.shape[0] == 0:
        return pd.DataFrame(columns=columns)

    # Vectorized mapping of IDs to names
    # Note: labels_map is usually a dict {id: "name"}
    names = np.array([labels_map[i] for i in class_ids])
    
    # Filter for relevant classes using a boolean mask
    mask = np.isin(names, RELEVANT_CLASSES)
    
    if not np.any(mask):
        return pd.DataFrame(columns=columns)

    # Build the final DataFrame efficiently
    df = pd.DataFrame(boxes[mask], columns=['left', 'top', 'right', 'bottom'])
    df['type'] = names[mask]
    df['confidence'] = scores[mask]
    df['width'] = df['right'] - df['left']
    df['height'] = df['bottom'] - df['top']
    df['center_x'] = (df['left'] + df['right']) // 2
    df['center_y'] = (df['top'] + df['bottom']) // 2
    
    return df


if __name__ == "__main__":

    # 1. Power Limit (Run in Admin CMD once)
    # nvidia-smi -pl 80

    save_results = True
    profile_mode = True
    debug_mode = True
    use_tensorrt_engine = False
    use_half_precision = False
    visualize = False
    dataset_name = "kitti_object_tracking"

    # only make sense for pytorch model
    use_half_precision = False if use_tensorrt_engine else use_half_precision

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    exp_suffix = ""
    if use_half_precision:
        exp_suffix += "_half"
    if use_tensorrt_engine:
        exp_suffix += "_tensorrt"
    
    data_path = os.path.join(os.getenv("ROOT_DATA_DIR"), dataset_name)
    img_dir = os.path.join(data_path, "data_tracking_image_2/training/image_02")
    sequences = os.listdir(img_dir)
    cycle_time = 1/KITTI_FPS # time between frames in seconds

    yolo_model_labels = YOLO('yolov8m.pt', verbose=False).names
    if use_tensorrt_engine:
        model = YOLOv8TensorRT("yolov8m.engine", device=device)
    else:
        model = YOLO('yolov8m.pt', verbose=False).model.to(device)
        if use_half_precision:
            model.half()

    if profile_mode:
        warming_up_gpu(model, use_tensorrt_engine, use_half_precision)

    # for debugging
    if debug_mode:
        # there is a lot of object in this sequence!
        sequences = ["0020"]
    # ----------------------------------------------------

    for seq in tqdm.tqdm(sequences):
        seq_path = os.path.join(img_dir, seq)
        imgs = [f for f in os.listdir(seq_path) if f.endswith('.png')]
        img_files = sorted(imgs)
        out_path = seq_path

        track_list: list[Track] = []
        global_track_list = []
        global_det_df = pd.DataFrame()
        detection_inference_time_ms = []
        tracking_time_ms = []

        profiler = PipelineProfiler(enabled=profile_mode)

        for cycle, img_file in enumerate(tqdm.tqdm(img_files)):
            # load image
            img_path = os.path.join(seq_path, img_file)
            img = cv2.imread(img_path)
            if img is None:
                print(f"Failed to load image: {img_path}")
                continue

            with profiler.profile_scope("detection_preprocessing", use_cuda=True and device.type == 'cuda'):
                img = pre_process_image(img, device, use_half_precision)
            
            # object detection
            with profiler.profile_scope("detection_inference", use_cuda=True and device.type == 'cuda'):
                results = run_inference(model, use_tensorrt_engine, img, use_half_precision)

            with profiler.profile_scope("detection_postprocessing", use_cuda=True and device.type == 'cuda'):           
                boxes, confidence, class_ids = post_process(results, conf_thres=0.25, iou_thres=0.45)

            # object tracking
            with profiler.profile_scope("detection_tracking", use_cuda=False):
                boxes, confidence, class_ids = boxes.cpu().numpy().astype(int), confidence.cpu().numpy(), class_ids.cpu().numpy().astype(int)
                det_df = prepare_det_df(boxes, confidence, class_ids, yolo_model_labels)
                track_list = do_track_cyclic(track_list, det_df, cycle, cycle_time)

            # saving to global lists
            img_name = img_file.removesuffix(".png")
            if not det_df.empty:
                det_df.loc[:, "frame"] = cycle
                global_det_df = pd.concat([global_det_df, det_df], ignore_index=True)
            for trk in track_list:
                trk_dict = trk.to_dict()
                trk_dict.update({'frame': cycle})
                global_track_list.append(trk_dict)

            # visualize detections and image with opencv (optional)
            if visualize:
                img = cv2.imread(img_path)
                for box, conf, cls in zip(boxes, confidence, class_ids):
                    label = yolo_model_labels[cls]
                    # if label in RELEVANT_CLASSES:
                    #     x1, y1, x2, y2 = box
                    #     display_label = f"{label} {conf:.2f}"

                    #     cv2.rectangle(img, (x1, y1), (x2, y2), (0, 255, 0), 1)
                    #     cv2.putText(img, display_label, (x1, y1 - 10), 
                    #                 cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
                # visualize track boxes
                for trk in track_list:
                    cv2.rectangle(img, (trk.bb[0], trk.bb[1]), (trk.bb[2], trk.bb[3]), (255, 0, 0), 2)
                    cv2.putText(img, f"ID: {trk.id}", (trk.bb[0], trk.bb[1] - 10), 
                                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 0), 1)

                cv2.imshow("Image", img)
                cv2.waitKey(1)
            # ----------------------------------------------------

        # save track in specific format for evaluation
        if save_results:
            global_det_df.to_csv(os.path.join(out_path, f"{seq}{DETECTION_SUFFIX}{exp_suffix}"), index=False)

            global_track_df = pd.DataFrame.from_records(global_track_list)
            res_file = os.path.join("results", "trackers", f"tracks{exp_suffix}", "data", f"{seq}.txt")
            os.makedirs(os.path.dirname(res_file), exist_ok=True)
            global_track_df = format_tracks_for_eval(global_track_df)
            global_track_df.to_csv(res_file, index=False, header=False, sep=' ')
        
        if profile_mode:
            # store inerence time results
            pd.DataFrame.from_dict(profiler.timings).to_csv(os.path.join(out_path, f"{seq}_detection_profiling_summary_{exp_suffix}.csv"), index=False)
            # preprocessing_time_ms_path = os.path.join(out_path, f"{seq}_detection_preprocessing_time_ms_{exp_suffix}.txt")
            # inference_time_ms_path = os.path.join(out_path, f"{seq}_detection_inference_time_ms_{exp_suffix}.txt")
            # postprocessing_time_ms_path = os.path.join(out_path, f"{seq}_detection_postprocessing_time_ms_{exp_suffix}.txt")
            # tracking_time_ms_path = os.path.join(out_path, f"{seq}_detection_tracking_time_ms_{exp_suffix}.txt")
            # with open(inference_time_ms_path, 'w') as f:
            #     for t in profiler.timings.get("detection_inference", []):
            #         f.write(f"{t}\n")
            # with open(tracking_time_ms_path, 'w') as f:
            #     for t in profiler.timings.get("detection_tracking", []):
            #         f.write(f"{t}\n")
            # with open(preprocessing_time_ms_path, 'w') as f:
            #     for t in profiler.timings.get("detection_preprocessing", []):
            #         f.write(f"{t}\n")
            # with open(postprocessing_time_ms_path, 'w') as f:
            #     for t in profiler.timings.get("detection_postprocessing", []):
            #         f.write(f"{t}\n")
            profiler.print_summary()