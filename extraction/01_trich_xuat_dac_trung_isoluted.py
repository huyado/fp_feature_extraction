import os
import cv2
import mediapipe as mp
import pandas as pd

DATASET_FOLDER = r"D:/University/10th semester/Final project/Data/dataset_video_for_human_action_recognition/test"
OUTPUT_CSV = r"D:/University/10th semester/Final project/Code/feature_extraction/output/feature_extraction/DVFHAR_test.csv"

label_map = {
    "walking": 0,
    "standing": 1,
    "standing_up": 2,
    "sitting": 3,
    "sitting_down": 4,
    "lying": 5,
    "falling": 6
}

mp_pose = mp.solutions.pose
pose = mp_pose.Pose(
    static_image_mode=False,
    model_complexity=1,
    smooth_landmarks=True,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
)


all_data = []
for class_name in os.listdir(DATASET_FOLDER):
    class_path = os.path.join(DATASET_FOLDER, class_name)
    if not os.path.isdir(class_path):
        continue
    label = label_map[class_name]
    print(f"\nCLASS: {class_name} ")

    for video_file in os.listdir(class_path):
        if not video_file.endswith((".mp4", ".MOV", ".mov", ".avi")):
            continue

        video_path = os.path.join(class_path, video_file)
        print(f"Processing: {video_file}")
        cap = cv2.VideoCapture(video_path)
        frame_idx = 0
        last_landmarks = None
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = pose.process(rgb)
            row = []

            if results.pose_landmarks:
                landmarks = results.pose_landmarks.landmark
                for lm in landmarks:
                    row.extend([lm.x, lm.y, lm.z])
                last_landmarks = row.copy()

            else:
                if last_landmarks is not None:
                    row = last_landmarks.copy()
                else:
                    row = [0] * (33 * 3)
            row.append(label)
            row.append(video_file)
            row.append(class_name)
            row.append(frame_idx)
            all_data.append(row)

            frame_idx += 1

        cap.release()
        print(f"Done: {video_file}")
columns = []
for i in range(33):
    columns += [f"x{i}", f"y{i}", f"z{i}"]

columns += ["label", "video", "class", "frame"]


df_out = pd.DataFrame(all_data, columns=columns)

df_out.to_csv(OUTPUT_CSV, index=False)

print("\nDONE")
print("Shape:", df_out.shape)
print("Saved:", OUTPUT_CSV)