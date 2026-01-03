import torch
from torchinfo import summary
from ultralytics import YOLO


if __name__ == "__main__":
    use_fp16 = True
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    model = YOLO('yolov8m.pt', verbose=False).model.to(device)
    
    # Set the dtype for the summary input
    dtype = torch.float32
    if use_fp16:
        model.half()
        dtype = torch.float16  # Match the model's precision
    
    input_size = (1, 3, 384, 1248)
    
    # Pass the dtypes argument to summary
    model_summary = summary(
        model, 
        input_size=input_size, 
        dtypes=[dtype],  # <--- This is the crucial fix
        col_names=["input_size", "output_size", "num_params", "trainable"], 
        verbose=0
    )
    print(model_summary)