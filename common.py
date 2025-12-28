ROOT_DATA_DIR = r"C:\jtr\side_projects\datasets"

RELEVANT_CLASSES = [
    "car", "truck", "bus", "person"
]

TRACK_SUFFIX = "_tracks.csv"
DETECTION_SUFFIX = "_detections.csv"
KITTI_FPS = 10.0
KITTI_HEIGHT = 384 # divisible by 32 to make it compliant with YOLOv8
KITTI_WIDTH = 1248