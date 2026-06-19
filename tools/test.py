import pandas as pd

# ==============================
# PATH
# ==============================

CSV_PATH = r"D:/University/10 semester/Final project/Code/feature_extraction/data/raw_keypoints/DVFHAR_dataset_isoluted_test.csv"

# FPS của video
FPS = 30

# ==============================
# LOAD CSV
# ==============================

df = pd.read_csv(CSV_PATH, low_memory=False)

print("Dataset shape:", df.shape)

# ==============================
# TOTAL FRAME + SECOND
# ==============================

total_frames = len(df)
total_seconds = total_frames / FPS
total_minutes = total_seconds / 60

print("\n===== TỔNG DATASET =====")
print("Tổng số frame:", total_frames)
print("Tổng thời lượng giây:", round(total_seconds, 2))
print("Tổng thời lượng phút:", round(total_minutes, 2))