import os
import shutil
import random
from math import floor

# 경로 설정
train_base_dir = "traffic_Data/Train"
valid_base_dir = "traffic_Data/Valid"

# 1. Valid 폴더 생성
if not os.path.exists(valid_base_dir):
    os.makedirs(valid_base_dir)
    print(f"디렉토리 생성됨: {valid_base_dir}")

# 2. Train의 각 클래스 폴더 순회
classes = [d for d in os.listdir(train_base_dir) if os.path.isdir(os.path.join(train_base_dir, d))]

for cls in classes:
    train_cls_dir = os.path.join(train_base_dir, cls)
    valid_cls_dir = os.path.join(valid_base_dir, cls)
    
    # Valid 내 클래스 폴더 생성
    os.makedirs(valid_cls_dir, exist_ok=True)
    
    # 이미지 파일 목록 가져오기
    images = [f for f in os.listdir(train_cls_dir) if os.path.isfile(os.path.join(train_cls_dir, f))]
    random.seed(42) # 재현성을 위해 시드 고정
    random.shuffle(images)
    
    # 20% 계산
    split_idx = floor(len(images) * 0.2)
    valid_images = images[:split_idx]
    
    # 파일 이동 (Train -> Valid)
    for img in valid_images:
        src = os.path.join(train_cls_dir, img)
        dst = os.path.join(valid_cls_dir, img)
        shutil.move(src, dst)
    
    print(f"클래스 {cls}: {len(images)}개 중 {len(valid_images)}개를 Valid로 이동 완료")

print("\n모든 데이터 분리가 완료되었습니다.")
