import os
import sys

# 1. ADD THE DLL DIRECTORY (MUST BE FIRST)
# Use the 'bin' folder from your ZIP extraction
trt_bin_path = r"C:\sorftware\TensorRT-10.14.1.48.Windows.win10.cuda-12.9\TensorRT-10.14.1.48\bin"

if os.path.exists(trt_bin_path):
    # This is the modern way to load DLLs in Python 3.8+
    os.environ['PATH'] = trt_bin_path + os.pathsep + os.environ['PATH']
    os.add_dll_directory(trt_bin_path)
    print(f"✅ Added DLL directory: {trt_bin_path}")
else:
    print(f"❌ ERROR: Path not found: {trt_bin_path}")

# 2. NOW IMPORT TENSORRT
try:
    import tensorrt as trt
    print(f"🚀 TensorRT version {trt.__version__} loaded successfully!")
    
    # 3. TEST RUNTIME CREATION
    logger = trt.Logger(trt.Logger.INFO)
    runtime = trt.Runtime(logger)
    print("💎 Successfully created TensorRT Runtime!")
    
except ImportError as e:
    print(f"❌ Failed to import: {e}")
except Exception as e:
    print(f"❌ An error occurred: {e}")