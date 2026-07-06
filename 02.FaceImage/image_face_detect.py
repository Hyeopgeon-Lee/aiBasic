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
    print(f"검출된 얼굴 수: {len(faces)}")

    # 검출된 얼굴을 하나씩 꺼내서 처리합니다.
    for face in faces:
        # face에는 얼굴 1개에 대한 여러 정보가 들어 있습니다.
        x = int(face[0])  # face[0] : 얼굴 사각형의 시작 x좌표
        y = int(face[1])  # face[1] : 얼굴 사각형의 시작 y좌표
        w = int(face[2])  # face[2] : 얼굴 사각형의 너비
        h = int(face[3])  # face[3] : 얼굴 사각형의 높이

        # face[14]에는 이 영역이 얼굴일 가능성을 나타내는 신뢰도 점수가 들어 있습니다.
        # 값이 1에 가까울수록 얼굴일 가능성이 높습니다.
        score = face[14]

        # 얼굴 위치에 사각형 그리기
        # (x, y)는 사각형의 왼쪽 위 좌표입니다.
        # (x + w, y + h)는 사각형의 오른쪽 아래 좌표입니다.
        # (255, 0, 0)은 파란색을 의미합니다. OpenCV는 BGR 순서를 사용합니다.
        # 마지막 숫자 4는 선의 두께입니다.
        cv2.rectangle(image, (x, y), (x + w, y + h), (255, 0, 0), 4)

        # 얼굴 검출 신뢰도 표시
        # 얼굴 박스 위쪽에 신뢰도 점수를 글자로 출력합니다.
        cv2.putText(
            image,  # 글자를 표시할 이미지
            f"{score:.2f}",  # 신뢰도 점수, 소수점 둘째 자리까지 표시
            (x, y - 10),  # 글자를 표시할 위치
            cv2.FONT_HERSHEY_SIMPLEX,  # 글꼴
            0.8,  # 글자 크기
            (255, 0, 0),  # 글자 색상, 파란색
            2  # 글자 두께
        )

# 결과 이미지 출력
# 얼굴이 검출된 이미지를 새 창에 보여줍니다.
cv2.imshow("Detected Faces - YuNet", image)

# 키보드 입력이 있을 때까지 창을 닫지 않고 기다립니다.
cv2.waitKey(0)

# 열린 OpenCV 창을 모두 닫습니다.
cv2.destroyAllWindows()
