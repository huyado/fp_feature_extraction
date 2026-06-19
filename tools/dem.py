import os
import cv2
import pandas as pd

ROOT_FOLDER = r"D:/University/Seminar 10/Final project/Data/dataset_splited_video/fall_dataset_comfirm/test"

video_extensions = (".mp4", ".avi", ".mov", ".mkv", ".wmv", ".flv")

OUTPUT_CSV = r"D:/University/Seminar 10/Final project/Code/pose_estimate/video_inf/fall_dataset_comfirm_test.csv"

def seconds_to_hms(seconds):
    seconds = int(seconds)
    h = seconds // 3600
    m = (seconds % 3600) // 60
    s = seconds % 60
    return f"{h:02d}:{m:02d}:{s:02d}"

def get_video_duration(video_path):
    cap = cv2.VideoCapture(video_path)

    if not cap.isOpened():
        print(f"Không mở được video: {video_path}")
        return 0

    frame_count = cap.get(cv2.CAP_PROP_FRAME_COUNT)
    fps = cap.get(cv2.CAP_PROP_FPS)

    cap.release()

    if fps == 0:
        print(f"FPS lỗi bằng 0: {video_path}")
        return 0

    return frame_count / fps


results = []

total_videos = 0
total_duration_all = 0

for subfolder in os.listdir(ROOT_FOLDER):
    subfolder_path = os.path.join(ROOT_FOLDER, subfolder)

    if os.path.isdir(subfolder_path):
        video_count = 0
        total_duration = 0

        for file in os.listdir(subfolder_path):
            if file.lower().endswith(video_extensions):
                video_path = os.path.join(subfolder_path, file)
                duration = get_video_duration(video_path)

                video_count += 1
                total_duration += duration

        total_videos += video_count
        total_duration_all += total_duration

        results.append({
            "class": subfolder,
            "video_count": video_count,
            "total_duration_seconds": round(total_duration, 2),
            "total_duration_hms": seconds_to_hms(total_duration)
        })

# Thêm dòng tổng
results.append({
    "class": "TOTAL",
    "video_count": total_videos,
    "total_duration_seconds": round(total_duration_all, 2),
    "total_duration_hms": seconds_to_hms(total_duration_all)
})

df_result = pd.DataFrame(results)

print(df_result)

df_result.to_csv(OUTPUT_CSV, index=False, encoding="utf-8-sig")

print("\nĐã lưu file CSV tại:")
print(OUTPUT_CSV)