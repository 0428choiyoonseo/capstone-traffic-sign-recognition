import os
import shutil
import random
from math import ceil # floor 대신 ceil을 사용하여 최소 1장 보장

train_base_dir = "traffic_Data/Train"
valid_base_dir = "traffic_Data/Valid"

print("데이터 복구 및 재분할 시작...")

# 1. Valid의 파일을 모두 Train으로 복구
if os.path.exists(valid_base_dir):
    for cls in os.listdir(valid_base_dir):
        valid_cls_dir = os.path.join(valid_base_dir, cls)
        train_cls_dir = os.path.join(train_base_dir, cls)
        if os.path.isdir(valid_cls_dir):
            for img in os.listdir(valid_cls_dir):
                shutil.move(os.path.join(valid_cls_dir, img), os.path.join(train_cls_dir, img))
    shutil.rmtree(valid_base_dir)

# 2. 다시 분할 (최소 1장 보장 로직 추가)
os.makedirs(valid_base_dir)
classes = [d for d in os.listdir(train_base_dir) if os.path.isdir(os.path.join(train_base_dir, d))]

for cls in classes:
    train_cls_dir = os.path.join(train_base_dir, cls)
    valid_cls_dir = os.path.join(valid_base_dir, cls)
    os.makedirs(valid_cls_dir, exist_ok=True)
    
    images = [f for f in os.listdir(train_cls_dir) if os.path.isfile(os.path.join(train_cls_dir, f))]
    random.seed(42)
    random.shuffle(images)
    
    # 데이터가 1장이라도 있으면 최소 1장은 Valid로 보냄
    split_idx = max(1, int(len(images) * 0.2)) if len(images) > 0 else 0
    valid_images = images[:split_idx]
    
    for img in valid_images:
        shutil.move(os.path.join(train_cls_dir, img), os.path.join(valid_cls_dir, img))
    
    if len(valid_images) > 0:
        print(f"클래스 {cls}: {len(images)}개 중 {len(valid_images)}개 이동 완료")

print("\n데이터 재분할 완료!")
