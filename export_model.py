import torch
from ultralytics import YOLO

from common import KITTI_HEIGHT, KITTI_WIDTH
from utils import setup_runtime_paths

setup_runtime_paths()

if __name__ == "__main__":
    use_half_precision = True
    model = YOLO('yolov8m.pt')

    if torch.cuda.is_available():
        torch.cuda.set_device(0)
        torch.cuda.init()
        # Small dummy allocation to ensure the context is active
        _ = torch.tensor([1.0]).cuda()
        print(f"✅ CUDA Initialized: {torch.cuda.get_device_name(0)}")
        
    # Exporting with 'half=True' for FP16 optimization
    model_path = model.export(
        format='onnx', 
        device=0,
        imgsz=(KITTI_HEIGHT, KITTI_WIDTH),  # KITTI image size
        half=False # we will use half precision in TensorRT step
    )

    # This handles the ONNX export AND the TensorRT conversion internally
    # It includes optimizations specifically for YOLOv8 architecture
    # model.export(
    #     format='engine', 
    #     device=0, 
    #     half=use_half_precision, 
    #     imgsz=(KITTI_HEIGHT, KITTI_WIDTH),
    #     simplify=True  # Removes redundant operations that can cause NaNs
    # )