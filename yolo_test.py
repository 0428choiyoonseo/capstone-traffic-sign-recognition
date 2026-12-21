from pathlib import Path

from tqdm import tqdm
from ultralytics import YOLO


# 이 파일이 있는 capstone_car 폴더를 기준 경로로 사용한다.
# 절대 경로를 직접 쓰지 않아도 되어서 다른 위치에서 실행해도 경로 문제가 줄어든다.
BASE_DIR = Path(__file__).resolve().parent

# 최종 평가에 사용할 테스트 이미지 폴더
TEST_DIR = BASE_DIR / "traffic_Data" / "Test"

# 기존에 학습해둔 YOLO 모델 파일 경로.
# best.pt는 학습 중 val 데이터에서 성능이 가장 좋았던 모델 가중치이다.
OLD_MODEL_PATH = (
    BASE_DIR
    / "runs"
    / "classify"
    / "models"
    / "yolo"
    / "traffic_sign_yolo-3"
    / "weights"
    / "best.pt"
)

# 정확도 개선 설정으로 새로 학습했을 때 생성되는 모델 파일 경로.
IMPROVED_MODEL_PATH = (
    BASE_DIR
    / "models"
    / "yolo"
    / "traffic_sign_yolo_improved"
    / "weights"
    / "best.pt"
)

# 개선 모델이 있으면 우선 사용하고, 아직 재학습 전이면 기존 모델을 사용한다.
MODEL_PATH = IMPROVED_MODEL_PATH if IMPROVED_MODEL_PATH.exists() else OLD_MODEL_PATH


def test_yolo() -> None:
    """학습된 YOLOv8n-cls 모델을 Test 데이터로 평가한다."""
    # 테스트할 모델 파일이 실제로 존재하는지 확인한다.
    # 경로가 틀렸거나 학습 결과가 없으면 여기서 에러가 발생한다.
    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Selected model not found: {MODEL_PATH}")

    # 테스트 이미지 폴더가 없으면 평가를 진행할 수 없다.
    if not TEST_DIR.exists():
        raise FileNotFoundError(f"Test directory not found: {TEST_DIR}")

    print(f"Loading selected model: {MODEL_PATH}")

    # Ultralytics YOLO 객체로 best.pt 모델을 불러온다.
    # .pth 파일처럼 torch.load로 직접 불러오는 것이 아니라 YOLO(...)로 불러와야 한다.
    model = YOLO(str(MODEL_PATH))

    # Test 폴더 안의 이미지 파일만 골라서 리스트로 만든다.
    # sorted를 사용해서 매번 같은 순서로 테스트되도록 한다.
    test_images = sorted(
        path
        for path in TEST_DIR.iterdir()
        if path.suffix.lower() in {".png", ".jpg", ".jpeg"}
    )

    # correct: 맞힌 이미지 개수
    # total: 실제로 평가한 이미지 개수
    correct = 0
    total = 0

    print(f"Test start: {len(test_images)} images")

    for img_path in tqdm(test_images):
        try:
            # 이 프로젝트의 Test 이미지 파일명은 앞부분에 정답 클래스 번호가 들어있다고 가정한다.
            # 예: 12_0001.png -> 실제 정답 클래스는 12
            true_label = int(img_path.name.split("_")[0])

            # 학습된 YOLO 모델로 이미지 1장을 예측한다.
            # verbose=False는 예측할 때마다 긴 로그가 출력되지 않게 하는 옵션이다.
            results = model.predict(str(img_path), verbose=False)

            # YOLO classification 결과에서 가장 확률이 높은 클래스 번호를 가져온다.
            # results[0].probs.top1은 모델이 예측한 클래스의 인덱스이다.
            pred_idx = results[0].probs.top1

            # names는 클래스 인덱스와 클래스 이름을 연결하는 딕셔너리이다.
            # 현재 데이터셋은 클래스 폴더명이 0, 1, 2처럼 숫자라서 pred_name도 숫자 문자열이 된다.
            pred_name = results[0].names[pred_idx]

            # 예측 클래스 이름을 정수로 바꿔서 실제 정답 라벨과 비교할 수 있게 한다.
            pred_label = int(pred_name)

            # 예측한 클래스와 실제 클래스가 같으면 정답 개수를 1 증가시킨다.
            if pred_label == true_label:
                correct += 1

            # 파일명이 잘못된 이미지가 아니라면 평가 개수에 포함한다.
            total += 1
        except (ValueError, IndexError, AttributeError):
            # 파일명에서 정답 라벨을 뽑을 수 없거나,
            # 예측 결과 형식이 예상과 다르면 해당 이미지는 건너뛴다.
            continue

    # 평가 가능한 이미지가 하나도 없으면 정확도를 계산할 수 없다.
    if total == 0:
        print("No valid test images were found.")
        return

    # 최종 정확도 계산.
    # 예: correct=80, total=100이면 accuracy=80.0
    accuracy = (correct / total) * 100

    # 테스트 결과 출력.
    print("\n" + "=" * 40)
    print("YOLOv8n-cls traffic sign test result")
    print("-" * 40)
    print(f"Total images: {total}")
    print(f"Correct: {correct}")
    print(f"Accuracy: {accuracy:.2f}%")
    print("=" * 40)


if __name__ == "__main__":
    # 이 파일을 직접 실행했을 때만 테스트 함수가 실행된다.
    # 다른 파일에서 import할 경우에는 자동으로 실행되지 않는다.
    test_yolo()
