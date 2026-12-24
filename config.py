# config.py : 바뀔 수 있는 설정값을 모아 둔 파일 (팀장만 고친다)
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent  # 이 프로젝트 폴더

# 서버
HOST = "0.0.0.0"
PORT = 5050

# AI
MODEL_FILE = BASE_DIR / "yolo26n.pt"
CONFIDENCE = 0.25  # 25% 이상 확실한 것만 표시한다

# 카메라, 녹화
STREAM_URL = "http://{address}/stream"
RECORD_FPS = 10  # 녹화 파일의 1초당 장수
LOG_SECONDS = 2  # 탐지 기록 간격(초)

# 저장 위치
RECORD_DIR = BASE_DIR / "recordings"
SNAP_DIR = BASE_DIR / "snapshots"
LOG_FILE = BASE_DIR / "logs" / "detections_photo.csv"

# 처음부터 등록해 둘 연습용 카메라 (d55_fake_video.py 를 먼저 실행한다)
# 영상 추가·보기 페이지가 완성되기 전에도 다른 페이지를 만들 수 있게 넣어 둔 값이다
START_CAMERAS = {
    "cam1": "127.0.0.1:8101",
    "cam2": "127.0.0.1:8102",
    "cam3": "127.0.0.1:8103",
}
