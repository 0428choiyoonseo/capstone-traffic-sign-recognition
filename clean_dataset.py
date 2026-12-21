import os
import shutil
import pandas as pd

# 경로 설정
labels_path = "traffic_Data/labels/labels.csv"
train_dir = "traffic_Data/Train"
test_dir = "traffic_Data/Test"

print("데이터 정제 및 번호 재정렬 시작...")

# 1. labels.csv 읽기
df = pd.read_csv(labels_path)

# 2. Unknown 클래스 식별
df_unknown = df[df['Name'].str.contains("Unknown", case=False)]
unknown_ids = df_unknown['ClassId'].tolist()
df_clean = df[~df['Name'].str.contains("Unknown", case=False)].copy()

print(f"삭제할 Unknown 클래스 ID: {unknown_ids}")

# 3. Unknown 폴더 및 파일 삭제
# Train 폴더 삭제
for uid in unknown_ids:
    path = os.path.join(train_dir, str(uid))
    if os.path.exists(path):
        shutil.rmtree(path)
        print(f"Train 폴더 삭제됨: {path}")

# Test 파일 삭제 (파일명이 '000_...' 형식이므로 3자리 패딩 적용)
for f in os.listdir(test_dir):
    try:
        prefix = f.split('_')[0]
        if int(prefix) in unknown_ids:
            os.remove(os.path.join(test_dir, f))
    except (ValueError, IndexError):
        continue

# 4. 재정렬 매핑 생성
df_clean = df_clean.reset_index(drop=True)
id_map = {} # {old_id: new_id}
for new_id, row in df_clean.iterrows():
    id_map[int(row['ClassId'])] = new_id

# 5. Train 폴더 이름 변경 (충돌 방지를 위해 임시 이름 사용)
for old_id, new_id in id_map.items():
    if old_id != new_id:
        src = os.path.join(train_dir, str(old_id))
        dst = os.path.join(train_dir, f"temp_{new_id}")
        if os.path.exists(src):
            os.rename(src, dst)

for new_id in id_map.values():
    src = os.path.join(train_dir, f"temp_{new_id}")
    dst = os.path.join(train_dir, str(new_id))
    if os.path.exists(src):
        os.rename(src, dst)

# 6. Test 파일 이름 변경
for f in os.listdir(test_dir):
    try:
        parts = f.split('_')
        old_id_str = parts[0]
        old_id = int(old_id_str)
        if old_id in id_map:
            new_id = id_map[old_id]
            if old_id != new_id:
                new_id_str = f"{new_id:03d}"
                new_f = f.replace(old_id_str, new_id_str, 1)
                os.rename(os.path.join(test_dir, f), os.path.join(test_dir, new_f))
    except (ValueError, IndexError):
        continue

# 7. labels.csv 업데이트
df_clean['ClassId'] = df_clean.index
df_clean.to_csv(labels_path, index=False)

print("작업 완료: Unknown 제거 및 클래스 번호 재정렬이 완료되었습니다.")
