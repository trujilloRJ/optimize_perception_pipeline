import torch
import torch.nn.functional as F
import cv2
from ultralytics import YOLO
from torchvision.ops import nms

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

model = YOLO('yolov8m.pt', verbose=False).model.to(device)

# PRE-PROCESSING
img_bgr = cv2.imread(img_path)
img = torch.from_numpy(img_bgr).to(device)
img = img.permute(2, 0, 1).unsqueeze(0)  # HWC to CHW
h, w = img.shape[2], img.shape[3]  # 375, 1242
pad_h = (32 - h % 32) % 32 
pad_w = (32 - w % 32) % 32  
img = F.pad(img, (0, pad_w, 0, pad_h), value=0).float() / 255.0  # normalize to [0, 1]
img = img.contiguous()

results = model(img)

# POST-PROCESSING
conf_thres, iou_thres = 0.25, 0.45
prediction = results[0].squeeze().transpose(0, 1) # (1, 84, 9828) -> (9828, 84) for easier indexing
boxes = prediction[:, :4]  # [xc, yc, w, h]
scores = prediction[:, 4:] # [class_scores]
max_scores, class_ids = torch.max(scores, dim=1)
mask = max_scores > conf_thres
boxes = boxes[mask]
max_scores = max_scores[mask]
class_ids = class_ids[mask]
# Convert [xc, yc, w, h] to [x1, y1, x2, y2]
# (Standard NMS expects top-left and bottom-right corners)
x1 = boxes[:, 0] - boxes[:, 2] / 2
y1 = boxes[:, 1] - boxes[:, 3] / 2
x2 = boxes[:, 0] + boxes[:, 2] / 2
y2 = boxes[:, 1] + boxes[:, 3] / 2
boxes = torch.stack([x1, y1, x2, y2], dim=1)
# Apply Non-Maximum Suppression (NMS)
# We use "Batched NMS" trick: offset boxes by class ID so classes don't suppress each other
offset = class_ids * 4096 
indices = nms(boxes + offset.unsqueeze(1), max_scores, iou_thres)
boxes, confidence, class_ids = boxes[indices], max_scores[indices], class_ids[indices]