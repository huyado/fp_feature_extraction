import os
import cv2
import mediapipe as mp
import pandas as pd

VIDEO_FOLDER = r"D:/University/10th semester/Final project/Data/huy_human_action_recognition"
CSV_FOLDER = r"D:/University/10th semester/Final project/Data/csv_gan_nhan"
OUTPUT_CSV = r"D:/University/10th semester/Final project/Code/feature_extraction/output/feature_extraction/HUYHAR.csv"

label_name_map = {
    0: "walking",
    1: "standing",
    2: "standing_up",
    3: "sitting",
    4: "sitting_down",
    5: "lying",
    6: "falling"
}

def time_to_seconds(t):
    if pd.isna(t):
        return None
    t = str(t).strip()
    if t == "":
        return None
    parts = t.split(":")
    try:
        if len(parts) == 3:
            h, m, s = parts
            return int(h) * 3600 + int(m) * 60 + float(s)
        elif len(parts) == 2:
            m, s = parts
            return int(m) * 60 + float(s)
        elif len(parts) == 1:
            return float(parts[0])
        else:
            return None
    except ValueError:
        return None

mp_pose = mp.solutions.pose
pose = mp_pose.Pose(
    static_image_mode=False,
    model_complexity=1,
    smooth_landmarks=True,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
)

all_data = []
total_skipped_no_label = 0
total_skipped_invalid_label = 0

for video_file in os.listdir(VIDEO_FOLDER):
    if not video_file.endswith((".mp4", ".MOV", ".mov", ".avi")):
        continue
    video_base_name = os.path.splitext(video_file)[0]
    label_csv_path = os.path.join(CSV_FOLDER, video_base_name + ".csv")
    if not os.path.exists(label_csv_path):
        print(f"\nBỏ qua video vì không tìm thấy file nhãn: {video_file}")
        print(f"Cần có file: {label_csv_path}")
        continue

    label_df = pd.read_csv(label_csv_path)
    required_cols = ["video", "label", "start", "end"]
    for col in required_cols:
        if col not in label_df.columns:
            raise ValueError(
                f"File {label_csv_path} thiếu cột '{col}'. "
                f"Các cột hiện có: {list(label_df.columns)}"
            )

    label_df["start_sec"] = label_df["start"].apply(time_to_seconds)
    label_df["end_sec"] = label_df["end"].apply(time_to_seconds)
    label_df = label_df.dropna(subset=["start_sec", "end_sec"])
    label_df = label_df[label_df["end_sec"] > label_df["start_sec"]]
    label_df = label_df.dropna(subset=["label"])
    label_df = label_df.reset_index(drop=True)
    video_path = os.path.join(VIDEO_FOLDER, video_file)

    print(f"\nProcessing video: {video_file}")
    print(f"Using label CSV: {label_csv_path}")

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print("Cannot open video:", video_path)
        continue
    fps = cap.get(cv2.CAP_PROP_FPS)
    if fps <= 0:
        fps = 30
        print("Không đọc được FPS, dùng mặc định FPS = 30")

    print("FPS:", fps)
    frame_idx = 0
    last_landmarks = None
    skipped_no_label = 0
    skipped_invalid_label = 0
    saved_frames = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break
        time_sec = frame_idx / fps
        matched = label_df[
            (label_df["start_sec"] <= time_sec) &
            (time_sec < label_df["end_sec"])
        ]

        if len(matched) == 0:
            skipped_no_label += 1
            total_skipped_no_label += 1
            frame_idx += 1
            continue

        label = int(matched.iloc[0]["label"])
        if label not in label_name_map:
            skipped_invalid_label += 1
            total_skipped_invalid_label += 1
            frame_idx += 1
            continue

        class_name = label_name_map[label]
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = pose.process(rgb)
        row = []
        if results.pose_landmarks:
            landmarks = results.pose_landmarks.landmark
            for lm in landmarks:
                row.extend([lm.x,lm.y,lm.z])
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

        saved_frames += 1
        frame_idx += 1

    cap.release()
    print(f"Done: {video_file}")
    print("Total frames:", frame_idx)
    print("Saved frames:", saved_frames)
    print("Skipped frames without label:", skipped_no_label)
    print("Skipped frames with invalid label:", skipped_invalid_label)
pose.close()
columns = []
for i in range(33):
    columns += [
        f"x{i}",
        f"y{i}",
        f"z{i}"
    ]

columns += [
    "label",
    "video",
    "class",
    "frame"
]

df_out = pd.DataFrame(all_data, columns=columns)
os.makedirs(os.path.dirname(OUTPUT_CSV), exist_ok=True)
df_out.to_csv(OUTPUT_CSV, index=False)

print("\nDONE")
print("Shape:", df_out.shape)
print("Saved:", OUTPUT_CSV)

print("\nVideos processed:")
print(df_out["video"].unique())

print("\nClass distribution:")
print(df_out["class"].value_counts())

print("\nLabel distribution:")
print(df_out["label"].value_counts().sort_index())

print("\nCheck label = -1:")
print((df_out["label"] == -1).sum())

print("\nCheck class = unknown:")
print((df_out["class"] == "unknown").sum())

print("\nTotal skipped frames without label:")
print(total_skipped_no_label)

print("\nTotal skipped frames with invalid label:")
print(total_skipped_invalid_label)