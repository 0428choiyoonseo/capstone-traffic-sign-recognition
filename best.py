from ultralytics import YOLO
 
 
# 모델 불러오기
model = YOLO("runs/classify/models/yolo/traffic_sign_yolo-3/weights/best.pt")

# 