import cv2

# 이미지 파일 경로
# 현재 파이썬 파일이 있는 폴더를 기준으로 한 단계 위로 올라간 뒤 image 폴더 안의 my_face.jpg 파일을 사용합니다.
image_path = "../image/my_face.jpg"

# YuNet 모델 파일 경로
# YuNet은 얼굴을 찾기 위해 미리 학습된 AI 모델 파일(.onnx)을 사용합니다. 이 파일이 없으면 얼굴 검출을 할 수 없습니다.
model_path = "../model/face_detection_yunet_2023mar.onnx"

# 이미지 읽기
# cv2.imread()는 이미지 파일을 읽어서 파이썬에서 사용할 수 있는 이미지 데이터로 변환합니다.
# cv2.IMREAD_COLOR는 이미지를 컬러 이미지로 읽겠다는 의미입니다.
image = cv2.imread(image_path, cv2.IMREAD_COLOR)

# 이미지가 제대로 열리지 않은 경우, 파일 경로가 틀렸거나, 이미지 파일이 없으면 image에는 None이 들어갑니다.
if image is None:
    print("이미지를 불러올 수 없습니다.")
    exit()

# 이미지 크기 구하기
# image.shape에는 이미지의 높이, 너비, 색상 채널 수가 들어 있습니다.
# 예: 720 x 1280 컬러 이미지라면 (720, 1280, 3)
# 여기서는 높이와 너비만 사용합니다.
height, width = image.shape[:2]

# YuNet 얼굴 검출기 생성
# FaceDetectorYN.create()는 YuNet 모델을 이용해서 얼굴 검출기를 만듭니다.
face_detector = cv2.FaceDetectorYN.create(
    model_path,  # 얼굴 검출에 사용할 YuNet 모델 파일 경로
    "",  # 추가 설정 파일은 사용하지 않으므로 빈 문자열 입력
    (width, height),  # 입력 이미지의 크기, 순서는 (가로, 세로)
    0.9,  # 얼굴로 판단할 최소 신뢰도, 0.9 이상일 때 얼굴로 인정
    0.3,  # 중복으로 검출된 얼굴 박스를 정리하는 기준
    5000  # 얼굴 후보를 최대 몇 개까지 검사할지 설정
)

# 얼굴 검출
# detect() 함수는 이미지에서 얼굴을 찾습니다.
# faces에는 검출된 얼굴의 위치, 눈/코/입 위치, 신뢰도 값이 들어갑니다.
result, faces = face_detector.detect(image)

# 얼굴이 하나도 검출되지 않은 경우
# faces가 None이면 찾은 얼굴이 없다는 의미입니다.
if faces is None:
    print("검출된 얼굴 수: 0")

# 얼굴이 검출된 경우
else:
    # 검출된 얼굴의 수
    facesCnt = len(faces)

    # 검출된 얼굴의 수 출력
    print(f"검출된 얼굴 수: {facesCnt}")

    # 검출된 얼굴을 하나씩 꺼내서 처리합니다.
    for face in faces:
        # face에는 얼굴 1개에 대한 여러 정보가 들어 있습니다.
        x = int(face[0])  # face[0] : 얼굴 사각형의 시작 x좌표
        y = int(face[1])  # face[1] : 얼굴 사각형의 시작 y좌표
        w = int(face[2])  # face[2] : 얼굴 사각형의 너비
        h = int(face[3])  # face[3] : 얼굴 사각형의 높이

        # 좌표가 이미지 밖으로 나가지 않도록 보정합니다.
        x = max(0, x)
        y = max(0, y)
        w = min(w, width - x)
        h = min(h, height - y)

        # 원본 이미지로부터 얼굴 영역 가져오기
        face_image = image[y:y + h, x:x + w]

        # 얼굴 영역이 비어 있으면 건너뜁니다.
        if face_image.size == 0:
            continue

        # 얼굴 영역에 블러 처리
        # Kernel Size가 클수록 블러가 강해집니다.
        blur_face_image = cv2.blur(face_image, (50, 50))

        # 원본 이미지에 블러 처리한 얼굴 이미지 붙이기
        image[y:y + h, x:x + w] = blur_face_image

# 블러 처리된 이미지 파일 생성하기
result_path = "../result/face_blur.jpg"
cv2.imwrite(result_path, image)

# 블러 처리된 이미지 보여주기
cv2.imshow("Face Blur - YuNet", image)

# 입력받는 것 대기하기, 작성하지 않으면 결과창이 바로 닫힙니다.
cv2.waitKey(0)

# 열린 OpenCV 창을 모두 닫습니다.
cv2.destroyAllWindows()
