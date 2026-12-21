# 도로 표지판 인식 프로젝트

YOLO 분류 모델을 사용해 도로 표지판 이미지를 학습하고 평가하는 캡스톤 프로젝트입니다.

## 주요 파일

- `yolo_train.py`: YOLO 분류 모델 학습 스크립트
- `yolo_test.py`: 최종 가중치로 테스트 이미지 평가
- `clean_dataset.py`, `fix_split_data.py`, `split_valid_data.py`: 데이터셋 정리 및 분할 스크립트
- `day_6.ipynb`: 실험 노트북
- `models/yolo/traffic_sign_yolo_improved/weights/best.pt`: 현재 테스트 코드가 사용하는 최종 모델 가중치

## 환경

Python 3.10 이상과 다음 패키지가 필요합니다.

```bash
pip install ultralytics torch torchvision tqdm
```

## 데이터셋 준비

학습 스크립트는 프로젝트 루트의 `traffic_Data` 폴더를 기본으로 사용합니다. 데이터셋을 별도로 준비한 뒤 다음 구조에 맞춰 배치하세요.

```text
traffic_Data/
├── train/
├── val/
└── Test/
```

데이터셋의 사용 조건과 출처를 확인하고, 데이터 파일 자체는 이 저장소에 올리지 마세요.

## 실행

```bash
python yolo_train.py --data traffic_Data --model yolov8n-cls.pt --project models/yolo --name traffic_sign_yolo_improved
python yolo_test.py
```

학습 스크립트의 기본 출력 위치는 `models/yolo/traffic_sign_yolo`입니다. 테스트 스크립트는 `models/yolo/traffic_sign_yolo_improved/weights/best.pt`를 우선 사용합니다. 다른 위치의 가중치를 사용하려면 `yolo_test.py`의 모델 경로를 수정하세요.

## Git에 포함하는 파일

코드와 문서, 최종 `best.pt`만 추적합니다. 데이터셋, 학습 로그, 중간 체크포인트, Python 캐시는 `.gitignore`에서 제외합니다.
