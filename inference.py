import os
from ultralytics import YOLO
from custom_types import Detection

import cv2

from common import RELEVANT_CLASSES, ROOT_DATA_DIR

if __name__ == "__main__":
    dataset_name = "kitti_object_tracking"
    data_path = os.path.join(ROOT_DATA_DIR, dataset_name)
    img_dir = os.path.join(data_path, "data_tracking_image_2/training/image_02")
    sequences = os.listdir(img_dir)
    model = YOLO('yolov8m.pt') 
    
    for seq in sequences[:1]:  # Process only the first sequence for now
        seq_path = os.path.join(img_dir, seq)
        img_files = sorted(os.listdir(seq_path))

        img_index = 0
        while img_index < len(img_files):
            img_path = os.path.join(seq_path, img_files[img_index])

            # do inference with yolov8
            img = cv2.imread(img_path)
            results = model(img)

            for result in results:
                boxes = result.boxes.xyxy.cpu().numpy().astype(int)  # [x1, y1, x2, y2]
                confs = result.boxes.conf.cpu().numpy()            # Confidence scores
                clss = result.boxes.cls.cpu().numpy().astype(int)   # Class IDs

                # filter boxes, confs, clss based on RELEVANT_CLASSES
                detections: list[Detection] = []
                for box, conf, cls in zip(boxes, confs, clss):
                    label = model.names[cls]
                    if label in RELEVANT_CLASSES:
                        detections.append(
                            {"box": box, "conf": conf, "cls": label}
                        )
                
                # draw boxes on img
                for detection in detections:
                    box = detection["box"]
                    conf = detection["conf"]
                    cls = detection["cls"]
                    x1, y1, x2, y2 = box
                    label = f"{cls} {conf:.2f}"

                    cv2.rectangle(img, (x1, y1), (x2, y2), (0, 255, 0), 1)
                    cv2.putText(img, label, (x1, y1 - 10), 
                                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)

            cv2.imshow("Image", img)

            # Read key and if 'q' is pressed, exit
            if cv2.waitKey(0) & 0xFF == ord('q'):
                break 
            elif cv2.waitKey(0) & 0xFF == ord('d'):
                img_index += 1  # Move to next image
            elif cv2.waitKey(0) & 0xFF == ord('a'):
                img_index = max(0, img_index - 1)  # Move to previous image
            
    cv2.destroyAllWindows()
