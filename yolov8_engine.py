from dotenv import load_dotenv

from utils import setup_runtime_paths

load_dotenv()
setup_runtime_paths()
        
import torch
import tensorrt as trt

class YOLOv8TensorRT:
    def __init__(self, engine_path, device="cuda", apply_nms=True):
        self.device = torch.device(device)
        self.apply_nms = apply_nms

        # to prevent using the default stream which is synchronous
        self.stream = torch.cuda.Stream(device=self.device)
        
        # 1. Load the Engine
        logger = trt.Logger(trt.Logger.WARNING)
        with open(engine_path, "rb") as f:
            runtime = trt.Runtime(logger)
            self.engine = runtime.deserialize_cuda_engine(f.read())
        
        self.context = self.engine.create_execution_context()
        
        # 2. Identify Input/Output Tensors
        self.input_name = self.engine.get_tensor_name(0)
        self.output_name = self.engine.get_tensor_name(1)
        
        # 3. Get Shapes and Dtypes
        self.input_shape = self.engine.get_tensor_shape(self.input_name) # e.g. [1, 3, 384, 1248]
        self.output_shape = self.engine.get_tensor_shape(self.output_name)

        self.input_dtype = self.engine.get_tensor_dtype(self.input_name)
        self.output_dtype = self.engine.get_tensor_dtype(self.output_name)

        # 4. Allocate GPU buffers using the detected type
        #    it is important here that the output is float32 even if the model is compiled with --fp16
        torch_dtype = torch.float32 if self.output_dtype == trt.float32 else torch.float16
        self.output_buffer = torch.zeros(tuple(self.output_shape), device=self.device, dtype=torch_dtype)

    def inference(self, input_tensor: torch.Tensor):        
        # Use a context manager to ensure all torch kernels in preprocess 
        # and postprocess land on our dedicated stream
        with torch.cuda.stream(self.stream):
            # Set Tensor Addresses
            self.context.set_tensor_address(self.input_name, input_tensor.data_ptr())
            self.context.set_tensor_address(self.output_name, self.output_buffer.data_ptr())
            
            # Run Inference using the raw cuda_stream pointer
            self.context.execute_async_v3(self.stream.cuda_stream)
            
            # Synchronize this stream specifically 
            # (Allows CPU to stay ahead of other GPU tasks if needed)
            self.stream.synchronize()
            
            return self.output_buffer


if __name__ == "__main__":
    detector = YOLOv8TensorRT("yolov8m.engine")