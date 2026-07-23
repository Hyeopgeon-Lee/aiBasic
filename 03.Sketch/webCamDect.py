import cv2
from ultralytics import YOLO

# YOLOv8 Open Images V7 모델 불러오기
model = YOLO("../model/yolov8m-oiv7.pt")

# 기본 웹캠 열기
cam = cv2.VideoCapture(0, cv2.CAP_DSHOW)

while True:
    # 웹캠 영상 읽기
    ret, frame = cam.read()

    if not ret:
        break

    # 사물 인식
    result = model.predict(
        frame,
        conf=0.5,
        verbose=False
    )[0]

    # 인식 결과 표시
    result_frame = result.plot()

    cv2.imshow("YOLOv8 Object Detection", result_frame)

    # q 키를 누르면 종료
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cam.release()
cv2.destroyAllWindows()
