import os
import re
import pandas as pd

# ==============================
# PATH
# ==============================

MY_POSE_CSV = r"D:/University/10 semester/Final project/Code/feature_extraction/data/raw_keypoints/my_pose_dataset.csv"

CONTINUOUS_CSV = r"D:/University/10 semester/Final project/Code/feature_extraction/data/processed/test_continuous.csv"

OUTPUT_DIR = r"D:/University/10 semester/Final project/Code/feature_extraction/data/phan_con_lai"
os.makedirs(OUTPUT_DIR, exist_ok=True)

REMAINING_CSV = os.path.join(OUTPUT_DIR, "my_pose_dataset_no_continuous.csv")
ISOLATED_CSV = os.path.join(OUTPUT_DIR, "my_pose_dataset_isolated_by_label.csv")
SUMMARY_CSV = os.path.join(OUTPUT_DIR, "isolated_segments_summary.csv")

# ==============================
# CONFIG
# ==============================

VIDEO_COL = "video"
LABEL_COL = "label"

# Nếu đoạn quá ngắn vẫn muốn giữ thì để 1
MIN_SEGMENT_FRAMES = 1

label_map = {
    0: "walking",
    1: "standing",
    2: "standing_up",
    3: "sitting",
    4: "sitting_down",
    5: "lying",
    6: "falling"
}

# ==============================
# HELPER
# ==============================

def clean_name(name):
    name = str(name)
    name = os.path.splitext(os.path.basename(name))[0]
    name = re.sub(r"[^a-zA-Z0-9_]+", "_", name)
    return name


def get_label_name(label):
    try:
        return label_map[int(label)]
    except:
        return str(label)


# ==============================
# LOAD CSV
# ==============================

df = pd.read_csv(MY_POSE_CSV, low_memory=False)
continuous_df = pd.read_csv(CONTINUOUS_CSV, low_memory=False)

print("Full dataset:", df.shape)
print("Continuous dataset:", continuous_df.shape)

# Kiểm tra cột bắt buộc
if VIDEO_COL not in df.columns:
    raise ValueError(f"Không tìm thấy cột '{VIDEO_COL}' trong my_pose_dataset.csv")

if LABEL_COL not in df.columns:
    raise ValueError(f"Không tìm thấy cột '{LABEL_COL}' trong my_pose_dataset.csv")

if VIDEO_COL not in continuous_df.columns:
    raise ValueError(f"Không tìm thấy cột '{VIDEO_COL}' trong continuous.csv")

# ==============================
# REMOVE CONTINUOUS VIDEOS
# ==============================

continuous_videos = set(continuous_df[VIDEO_COL].unique())

remaining_df = df[~df[VIDEO_COL].isin(continuous_videos)].copy()

print("Số video full:", df[VIDEO_COL].nunique())
print("Số video continuous:", len(continuous_videos))
print("Số video còn lại:", remaining_df[VIDEO_COL].nunique())
print("Remaining dataset:", remaining_df.shape)

remaining_df.to_csv(REMAINING_CSV, index=False, encoding="utf-8-sig")
print("Đã lưu:", REMAINING_CSV)

# ==============================
# FIND FRAME COLUMN
# ==============================

frame_candidates = ["frame", "frame_idx", "frame_id", "frame_index"]
frame_col = None

for col in frame_candidates:
    if col in remaining_df.columns:
        frame_col = col
        break

if frame_col is not None:
    print("Sử dụng cột frame:", frame_col)
    remaining_df = remaining_df.sort_values([VIDEO_COL, frame_col]).reset_index(drop=True)
else:
    print("Không tìm thấy cột frame, giữ nguyên thứ tự dòng trong CSV.")
    remaining_df = remaining_df.reset_index(drop=True)

# ==============================
# SPLIT INTO ISOLATED SEGMENTS
# ==============================

isolated_parts = []
summary_rows = []

for original_video, video_df in remaining_df.groupby(VIDEO_COL, sort=False):
    video_df = video_df.reset_index(drop=True)

    segment_id = 0
    start_idx = 0
    current_label = video_df.loc[0, LABEL_COL]

    for i in range(1, len(video_df)):
        label_i = video_df.loc[i, LABEL_COL]

        # Khi nhãn thay đổi thì cắt đoạn
        if label_i != current_label:
            end_idx = i - 1

            segment_df = video_df.iloc[start_idx:end_idx + 1].copy()
            num_frames = len(segment_df)

            if num_frames >= MIN_SEGMENT_FRAMES:
                label_name = get_label_name(current_label)
                base_name = clean_name(original_video)

                new_video_name = f"{base_name}_{label_name}_{segment_id:03d}"

                segment_df["original_video"] = original_video
                segment_df["segment_id"] = segment_id
                segment_df[VIDEO_COL] = new_video_name

                isolated_parts.append(segment_df)

                if frame_col is not None:
                    start_frame = segment_df[frame_col].iloc[0]
                    end_frame = segment_df[frame_col].iloc[-1]
                else:
                    start_frame = start_idx
                    end_frame = end_idx

                summary_rows.append({
                    "original_video": original_video,
                    "segment_video": new_video_name,
                    "segment_id": segment_id,
                    "label": current_label,
                    "label_name": label_name,
                    "start_frame": start_frame,
                    "end_frame": end_frame,
                    "num_frames": num_frames
                })

                segment_id += 1

            # Bắt đầu đoạn mới
            start_idx = i
            current_label = label_i

    # Xử lý đoạn cuối cùng của video
    end_idx = len(video_df) - 1

    segment_df = video_df.iloc[start_idx:end_idx + 1].copy()
    num_frames = len(segment_df)

    if num_frames >= MIN_SEGMENT_FRAMES:
        label_name = get_label_name(current_label)
        base_name = clean_name(original_video)

        new_video_name = f"{base_name}_{label_name}_{segment_id:03d}"

        segment_df["original_video"] = original_video
        segment_df["segment_id"] = segment_id
        segment_df[VIDEO_COL] = new_video_name

        isolated_parts.append(segment_df)

        if frame_col is not None:
            start_frame = segment_df[frame_col].iloc[0]
            end_frame = segment_df[frame_col].iloc[-1]
        else:
            start_frame = start_idx
            end_frame = end_idx

        summary_rows.append({
            "original_video": original_video,
            "segment_video": new_video_name,
            "segment_id": segment_id,
            "label": current_label,
            "label_name": label_name,
            "start_frame": start_frame,
            "end_frame": end_frame,
            "num_frames": num_frames
        })

# ==============================
# SAVE RESULT
# ==============================

if len(isolated_parts) == 0:
    raise ValueError("Không tạo được đoạn isolated nào. Kiểm tra lại cột video/label.")

isolated_df = pd.concat(isolated_parts, ignore_index=True)
summary_df = pd.DataFrame(summary_rows)

isolated_df.to_csv(ISOLATED_CSV, index=False, encoding="utf-8-sig")
summary_df.to_csv(SUMMARY_CSV, index=False, encoding="utf-8-sig")

print("\n===== DONE =====")
print("Isolated dataset:", isolated_df.shape)
print("Số video con:", isolated_df[VIDEO_COL].nunique())

print("\nPhân bố số frame theo nhãn:")
print(isolated_df[LABEL_COL].value_counts().sort_index())

print("\nPhân bố số video con theo nhãn:")
print(summary_df["label_name"].value_counts())

print("\nĐã lưu:")
print(ISOLATED_CSV)
print(SUMMARY_CSV)