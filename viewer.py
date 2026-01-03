import time
import cv2
import os
from dotenv import load_dotenv
import pandas as pd
import random

from configuration import KITTI
load_dotenv()

if __name__ == "__main__":
    tracker = "tracks"
    config = KITTI
    show_tentative = False
    save_imgs = True
    play_options = {
        "enable": True,
        "delay_s": 0.01
    }

    dataset_name = "kitti_object_tracking"
    data_path = os.path.join(os.getenv("ROOT_DATA_DIR"), dataset_name) # type: ignore
    img_dir = os.path.join(data_path, "data_tracking_image_2/training/image_02")
    sequences = os.listdir(img_dir)
    tracks_path = os.path.join("results/trackers", tracker, "data")

    seq_index = 20
    img_index = 0
    load_new_sequence = True
    while True:
        sequence = sequences[seq_index]
        if load_new_sequence:
            seq_path = os.path.join(img_dir, sequence)
            img_files = sorted(os.listdir(os.path.join(img_dir, sequence)))
            img_files = [img for img in img_files if img.endswith(".png") or img.endswith(".jpg")]
            tracks_df = pd.read_csv(os.path.join(tracks_path, f"{sequence}.txt"), sep=" ", header=None)
            tracks_df.columns = config['track_cols']
            load_new_sequence = False
        
        img_file = img_files[img_index] # type: ignore
        img = cv2.imread(os.path.join(seq_path, img_file)) # type: ignore
        frame_tracks = tracks_df[tracks_df['frame'] == img_index] # type: ignore

        # Create an overlay for transparency
        overlay_tracks = img.copy()
        alpha = 0.4  # Transparency factor (0 = invisible, 1 = solid)
        for _, trk in frame_tracks.iterrows():
            x1, y1 = int(trk['left']), int(trk['top'])
            x2, y2 = int(trk['right']), int(trk['bottom'])
            track_id = int(trk['id'])

            if trk['tentative'] == True:
                if not show_tentative:
                    continue
                color = (200, 200, 200)  # Gray for tentative tracks
            else:      
                random.seed(track_id)
                color = (random.randint(0, 255), random.randint(0, 255), random.randint(0, 255))
            
            cv2.rectangle(overlay_tracks, (x1, y1), (x2, y2), color, -1) # -1 fills the box
            cv2.rectangle(img, (x1, y1), (x2, y2), color, 1)
            # cv2.putText(
            #     img, str(int(trk['id'])), (x1, y1 - 10),
            #     cv2.FONT_HERSHEY_SIMPLEX, 0.9, color, 2
            # )
        img = cv2.addWeighted(overlay_tracks, alpha, img, 1 - alpha, 0)

        ### --- ADD HUD / LEGEND --- ###
        # Draw a dark background box for the HUD
        overlay_hud = img.copy()
        alpha = 0.8
        cv2.rectangle(overlay_hud, (10, 10), (210, 100), (0, 0, 0), -1)
        info = [
            f"Sequence: {sequence}",
            f"Frame: {img_index} / {len(img_files)-1}",
            f"Objects: {len(frame_tracks)}"
        ]
        for i, text in enumerate(info):
            cv2.putText(overlay_hud, text, (20, 35 + (i * 25)), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
        # img = cv2.addWeighted(overlay_hud, alpha, img, 1 - alpha, 0)
            
        cv2.imshow("Viewer", img)

        if play_options["enable"]:
            cv2.waitKey(int(play_options["delay_s"] * 1000))
            img_index += 1
        else:
            key = cv2.waitKey(0)
            if key == ord('q'):
                break
            elif key == ord('d'):
                img_index = min(img_index + 1, len(img_files) - 1) # type: ignore
            elif key == ord('a'):
                img_index = max(img_index - 1, 0)
            elif key == ord('w'):
                seq_index = (seq_index + 1) % len(sequences)
                img_index = 0
                load_new_sequence = True
            elif key == ord('s'):
                seq_index = (seq_index - 1) % len(sequences)
                img_index = 0
                load_new_sequence = True

        # save image if required
        if save_imgs:
            save_dir = os.path.join("results/viewer", tracker, sequence)
            os.makedirs(save_dir, exist_ok=True)
            cv2.imwrite(os.path.join(save_dir, f"{img_index:06d}.png"), img)