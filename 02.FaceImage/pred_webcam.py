from PIL import ImageFont, ImageDraw, Image
import cv2
import numpy as np

# 한글 폰트 설정
FONT_PATH = "C:/Windows/Fonts/malgun.ttf"
font = ImageFont.truetype(FONT_PATH, 18)


# 이미지 위에 한글을 출력하는 함수
def draw_korean_text(image, text, pos, color):
    # OpenCV 이미지는 BGR, Pillow 이미지는 RGB를 사용하므로 변환합니다.
    image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    image_pil = Image.fromarray(image_rgb)

    draw = ImageDraw.Draw(image_pil)

    # OpenCV 색상 BGR을 Pillow 색상 RGB로 변환합니다.
    color_rgb = (color[2], color[1], color[0])

    # 한글 출력
    draw.text(pos, text, font=font, fill=color_rgb)

    # 다시 OpenCV에서 사용할 수 있도록 BGR로 변환합니다.
    return cv2.cvtColor(np.array(image_pil), cv2.COLOR_RGB2BGR)


# 나이, 성별, 인종 예측 모델 파일 경로
predict_model_path = "../model/saved_multihead_model.onnx"

# YuNet 얼굴 검출 모델 파일 경로
model_path = "../model/face_detection_yunet_2023mar.onnx"

# 나이, 성별, 인종 예측 모델의 입력 이미지 크기
IMG_SIZE = 128
MAX_AGE = 116.0

# 예측 결과 번호를 한글로 바꾸기 위한 표
GENDER = {
    0: "남자",
    1: "여자"
}

RACE = {
    0: "백인",
    1: "흑인",
    2: "아시아인",
    3: "인디언",
    4: "기타"
}

# 나이, 성별, 인종 예측 모델 불러오기
net = cv2.dnn.readNetFromONNX(predict_model_path)

# 예측 모델의 출력 이름 가져오기
output_names = net.getUnconnectedOutLayersNames()

# YuNet 얼굴 검출기 생성
# 웹캠 이미지 크기는 실행 중에 계속 설정합니다.
face_detector = cv2.FaceDetectorYN.create(
    model_path,  # 얼굴 검출에 사용할 YuNet 모델 파일 경로
    "",  # 추가 설정 파일은 사용하지 않으므로 빈 문자열 입력
    (320, 320),  # 임시 입력 이미지 크기
    0.9,  # 얼굴로 판단할 최소 신뢰도
    0.3,  # 중복으로 검출된 얼굴 박스를 정리하는 기준
    5000  # 얼굴 후보를 최대 몇 개까지 검사할지 설정
)


# 얼굴 이미지를 입력받아 나이, 성별, 인종을 예측하는 함수
def predict_face(face_image):
    # OpenCV 이미지는 BGR 순서입니다.
    # 딥러닝 모델은 보통 RGB 이미지를 사용하므로 RGB로 변환합니다.
    image = cv2.cvtColor(face_image, cv2.COLOR_BGR2RGB)

    # 모델 입력 크기인 128 x 128로 변경합니다.
    image = cv2.resize(image, (IMG_SIZE, IMG_SIZE))

    # 픽셀값을 0~255에서 0~1 사이 값으로 바꿉니다.
    image = image.astype(np.float32) / 255.0

    # 모델 입력 형태로 변경합니다.
    # (128, 128, 3) -> (1, 128, 128, 3)
    image = np.expand_dims(image, 0)

    # 모델에 이미지 입력
    net.setInput(image)

    # 모델 예측 실행
    results = net.forward(output_names)

    # 출력 이름과 결과를 연결합니다.
    result_dict = {
        output_names[i]: results[i]
        for i in range(len(output_names))
    }

    # 나이, 성별, 인종 결과 꺼내기
    age_result = result_dict["age_out"]
    gender_result = result_dict["gender_out"]
    race_result = result_dict["race_out"]

    # 나이 계산
    age = float(age_result.reshape(-1)[0]) * MAX_AGE

    # 가장 높은 확률의 성별 번호 선택
    gender_id = int(np.argmax(gender_result.reshape(-1)))

    # 가장 높은 확률의 인종 번호 선택
    race_id = int(np.argmax(race_result.reshape(-1)))

    return int(round(age)), GENDER[gender_id], RACE[race_id]


# 웹캠 열기
cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("웹캠을 열 수 없습니다.")
    exit()

print("실행 중입니다. 종료하려면 q 키를 누르세요.")

while True:
    # 웹캠에서 한 장의 이미지를 읽습니다.
    ret, image = cap.read()

    if not ret:
        break

    # 이미지 크기 구하기
    height, width = image.shape[:2]

    # YuNet에게 현재 이미지 크기를 알려줍니다.
    face_detector.setInputSize((width, height))

    # 얼굴 검출
    result, faces = face_detector.detect(image)

    # 얼굴이 검출된 경우
    if faces is not None:
        print(f"검출된 얼굴 수: {len(faces)}")

        # 검출된 얼굴을 하나씩 꺼내서 처리합니다.
        for face in faces:
            # face에는 얼굴 1개에 대한 여러 정보가 들어 있습니다.
            x = int(face[0])  # 얼굴 사각형의 시작 x좌표
            y = int(face[1])  # 얼굴 사각형의 시작 y좌표
            w = int(face[2])  # 얼굴 사각형의 너비
            h = int(face[3])  # 얼굴 사각형의 높이

            # 좌표가 이미지 밖으로 나가지 않도록 보정합니다.
            x = max(0, x)
            y = max(0, y)
            w = min(w, width - x)
            h = min(h, height - y)

            # 얼굴 부분만 잘라냅니다.
            face_image = image[y:y + h, x:x + w]

            # 얼굴 이미지가 비어 있으면 건너뜁니다.
            if face_image.size == 0:
                continue

            # 잘라낸 얼굴 이미지로 나이, 성별, 인종을 예측합니다.
            age, gender, race = predict_face(face_image)

            # 화면에 표시할 문장
            text = f"나이 {age}세 · 성별 {gender} · 인종 {race}"

            # 초록색
            color = (0, 255, 0)

            # 얼굴 위치에 사각형 그리기
            cv2.rectangle(image, (x, y), (x + w, y + h), color, 2)

            # 얼굴 위에 예측 결과 출력
            image = draw_korean_text(image, text, (x, max(0, y - 30)), color)

    # 결과 이미지 출력
    cv2.imshow("Age/Gender/Race - YuNet", image)

    # q 키를 누르면 종료
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

# 웹캠 닫기
cap.release()

# OpenCV 창 닫기
cv2.destroyAllWindows()
