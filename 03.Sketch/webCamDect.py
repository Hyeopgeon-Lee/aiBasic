import time

import cv2
from ultralytics import YOLO


# YOLOv8 Nano 모델 불러오기
# 모델 파일이 없으면 처음 실행할 때 자동으로 다운로드됨
model = YOLO("../model/yolov8m.pt")

# 웹캠 열기
# 0: 기본 웹캠
cam = cv2.VideoCapture(0, cv2.CAP_DSHOW)

if not cam.isOpened():
    raise RuntimeError("웹캠을 열 수 없습니다.")

# 웹캠 해상도 설정
cam.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
cam.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

previous_time = time.time()

try:
    while True:
        # 웹캠에서 프레임 1장 읽기
        ret, frame = cam.read()

        if not ret:
            print("웹캠 영상을 가져오지 못했습니다.")
            break

        # YOLOv8 객체 검출
        results = model.predict(
            source=frame,
            conf=0.5,       # 신뢰도 50% 이상만 표시
            imgsz=640,      # 모델 입력 이미지 크기
            verbose=False
        )

        result = results[0]

        # 바운딩 박스와 클래스 이름을 영상에 표시
        annotated_frame = result.plot()

        # 현재 검출된 객체 출력
        if result.boxes is not None:
            for box in result.boxes:
                class_id = int(box.cls[0])
                confidence = float(box.conf[0])
                class_name = model.names[class_id]

                print(
                    f"객체: {class_name}, "
                    f"신뢰도: {confidence:.2f}"
                )

        # FPS 계산
        current_time = time.time()
        fps = 1 / (current_time - previous_time)
        previous_time = current_time

        cv2.putText(
            annotated_frame,
            f"FPS: {fps:.1f}",
            (20, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            (0, 255, 255),
            2
        )

        # 결과 화면 출력
        cv2.imshow("YOLOv8 Webcam Object Detection", annotated_frame)

        # q 키를 누르면 종료
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

finally:
    cam.release()
    cv2.destroyAllWindows()