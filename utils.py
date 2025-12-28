# 1. FIX: MANUALLY ADD DLL DIRECTORIES FOR PIP-INSTALLED TENSORRT
import os
from dotenv import load_dotenv

load_dotenv()

def setup_runtime_paths():
    trt_bin_path = os.getenv("TRT_BIN_PATH")

    if trt_bin_path is None:
        print("❌ ERROR: TRT_BIN_PATH not set in environment variables.")
        return

    if os.path.exists(trt_bin_path):
        # This is the modern way to load DLLs in Python 3.8+
        os.environ['PATH'] = trt_bin_path + os.pathsep + os.environ['PATH']
        os.add_dll_directory(trt_bin_path)
        print(f"✅ Added DLL directory: {trt_bin_path}")
    else:
        print(f"❌ ERROR: Path not found: {trt_bin_path}")