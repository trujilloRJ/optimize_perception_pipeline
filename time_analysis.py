import os
import pandas as pd
from dotenv import load_dotenv

load_dotenv()

if __name__ == "__main__":
    
    suffix = "_tensorrt"
    # suffix = "_half"
    # suffix = ""
    sequence = "0020"
    dataset_name = "kitti_object_tracking"
        
    data_path = os.path.join(os.getenv("ROOT_DATA_DIR"), dataset_name)
    img_dir = os.path.join(data_path, "data_tracking_image_2/training/image_02")
    seq_path = os.path.join(img_dir, sequence)
    od_name = f"{sequence}_detection_profiling_summary_{suffix}.csv"

    data = pd.read_csv(os.path.join(seq_path, od_name))
    data["total_time"] = data.sum(axis=1)
    median_times = data.median().round(2).to_dict() # use median to reduce effect of outliers
    
    for k, v in median_times.items():
        pct_time = (v / median_times["total_time"]) * 100
        print(f"{k}: {v} ms -> {pct_time:.2f} %")
    print(f"FPS: {1/median_times['total_time']*1000}")
