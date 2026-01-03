from typing import TypedDict
import cv2
import os
import numpy as np
import tqdm

class VisuParams(TypedDict):
    name: str
    fps: float
    extra_info: str | None

def create_comparison_video(folder_top, folder_bottom, fps_top, fps_bottom, output_path, vis_params_top: VisuParams, vis_params_bottom: VisuParams):
    # fps top should be the faster one!!
    output_fps = fps_top

    files_top = sorted([os.path.join(folder_top, f) for f in os.listdir(folder_top) if f.endswith(('.png', '.jpg'))])
    files_bottom = sorted([os.path.join(folder_bottom, f) for f in os.listdir(folder_bottom) if f.endswith(('.png', '.jpg'))])
    
    # Read first frame to get dimensions
    sample_img = cv2.imread(files_top[0])
    h, w, _ = sample_img.shape
    
    # VideoWriter (Stacking vertically means height is 2*h)
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(output_path, fourcc, output_fps, (w, h * 2))

    current_frame_top = None
    current_frame_bottom = None
    refresh_interval_bottom = fps_top / fps_bottom
    total_frames = len(files_top)
    # total_frames = 100

    for i in tqdm.tqdm(range(total_frames)):
        current_frame_top = cv2.imread(files_top[i])

        # Bottom Pipeline: Only updates if 'i' is a multiple of the refresh interval
        if i % int(refresh_interval_bottom) == 0:
            current_frame_bottom = current_frame_top.copy()
        # If we haven't reached the first refresh for bottom yet, use the first frame
        if current_frame_bottom is None:
            current_frame_bottom = cv2.imread(files_bottom[0])

        # Add text overlays to indicate FPS
        for frame, vis_param in zip([current_frame_top, current_frame_bottom], [vis_params_top, vis_params_bottom]):
            color = (0, 255, 0) if vis_param == vis_params_top else (0, 0, 255)
            cv2.putText(frame, f"{vis_param['name']}: {vis_param['fps']} FPS", (50, 50), 
                        cv2.FONT_HERSHEY_SIMPLEX, 1, color, 2)
            if vis_param['extra_info']:
                cv2.putText(frame, vis_param['extra_info'], (50, 80), 
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 2)

        # Vertical stack
        combined = np.vstack((current_frame_top, current_frame_bottom))
        out.write(combined)

    out.release()
    print(f"Video saved to {output_path}")

if __name__ == "__main__":
    fps_top = 12
    fps_bottom = 5 
    base_dir = "results\\viewer"
    sequence = "0020"
    folder_top = os.path.join(base_dir, "tracks_tensorrt", sequence)
    folder_bottom = os.path.join(base_dir, "tracks", sequence)
    vis_params_top: VisuParams = {
        "name": "TensorRT Pipeline",
        "fps": 120,
        "extra_info": "10X reduction for visualization"
    }
    vis_params_bottom: VisuParams = {
        "name": "Original Pipeline",
        "fps": 50,
        "extra_info": "10X reduction for visualization"
    }
    create_comparison_video(folder_top, folder_bottom, fps_top, fps_bottom, "comparison.mp4", vis_params_top, vis_params_bottom)