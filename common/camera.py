# common/camera.py : 모든 페이지가 같이 쓰는 카메라·AI 코드 (팀장만 고친다)
# 사용 예: from common.camera import cameras, get_hub
import csv
import ipaddress
import threading
import time

import cv2
from ultralytics import YOLO

import config

model = YOLO(str(config.MODEL_FILE))  # 시작할 때 모델 객체를 한 번 만든다
model_lock = threading.Lock()  # 여러 일꾼이 모델을 동시에 호출하지 않게 한다

cameras = dict(config.START_CAMERAS)  # 등록된 카메라: 이름 -> 주소
hubs = {}     # 방송허브: 카메라 이름 -> 그 카메라의 방송허브(딕셔너리)
hubs_lock = threading.Lock()  # 방송허브 목록을 한 번에 한 사람만 고치게 하는 자물쇠
log_lock = threading.Lock()  # CSV 읽기와 쓰기가 겹치지 않게 한다
config.LOG_FILE.parent.mkdir(exist_ok=True)  # logs 폴더가 없으면 만든다
config.SNAP_DIR.mkdir(exist_ok=True)  # snapshots 폴더가 없으면 만든다


def check_name(name) -> bool:
    """이름이 1~20자이고 글자와 숫자로만 되어 있으면 참."""
    return 1 <= len(name) <= 20 and name.isalnum()


def check_address(text) -> bool:
    """192.168.0.23 처럼 내부(사설) IP 만 참. 뒤에 :숫자 가 붙은 주소도 받는다."""
    text = text.partition("/")[0]  # 폰 IP캠처럼 뒤에 /video 같은 길이 붙어도 IP 부분만 검사한다
    host, colon, port = text.partition(":")
    try:
        ip = ipaddress.IPv4Address(host)
    except ValueError:
        return False
    if not ip.is_private:
        return False
    return port == "" or (port.isdigit() and int(port) <= 65535)


def save_log(name, result, picture) -> None:  # 반환 없음. 찾은 것을 세어 CSV 에 적고 사진도 저장한다
    """찾은 것이 있으면 사진을 snapshots 에 저장하고, 시각·카메라·종류·개수·사진 이름을 한 줄씩 적는다."""
    counts = {}  # 종류 -> 몇 개
    for number in result.boxes.cls:
        label = result.names[int(number)]
        if label in counts:
            counts[label] += 1
        else:
            counts[label] = 1
    if not counts:
        return  # 아무것도 못 찾았으면 사진도 기록도 만들지 않는다

    now = time.strftime("%Y-%m-%d %H:%M:%S")
    photo = name + "_" + time.strftime("%Y%m%d_%H%M%S") + ".jpg"
    cv2.imwrite(str(config.SNAP_DIR / photo), picture)  # 상자가 그려진 사진을 파일로 저장한다
    with log_lock:
        with open(config.LOG_FILE, "a", newline="", encoding="utf-8-sig") as file:
            writer = csv.writer(file)
            if file.tell() == 0:
                writer.writerow(["시각", "카메라", "종류", "개수", "사진"])
            for label in counts:
                writer.writerow([now, name, label, counts[label], photo])


def read_camera(hub, url, name) -> None:  # 반환 없음. 일꾼으로 돌며 장면을 방송허브에 놓는다
    """방송허브 일꾼: 카메라를 한 번만 읽어 새 장면을 방송허브에 둔다. 시청과 녹화가 모두 없으면 약 5초 뒤 멈춘다."""
    # 열기 3초·읽기 5초까지만 기다린다(꺼진 카메라 하나가 오래 붙잡지 않게)
    capture = cv2.VideoCapture(url, cv2.CAP_FFMPEG, [cv2.CAP_PROP_OPEN_TIMEOUT_MSEC, 3000, cv2.CAP_PROP_READ_TIMEOUT_MSEC, 5000])
    quiet_since = time.time()
    last_log = time.monotonic() - config.LOG_SECONDS  # 첫 장면부터 기록할 수 있게 한다
    writer = None      # 녹화 중일 때만 있는 파일 기록기
    next_time = 0.0    # 다음 장을 파일에 쓸 시각
    try:
        while capture.isOpened() and hub["alive"]:  # 삭제·재등록으로 방송허브가 닫히면 읽기도 멈춘다
            if hub["viewers"] > 0 or hub["recording"]:
                quiet_since = time.time()
            elif time.time() - quiet_since > 5:
                with hubs_lock:
                    if hub["viewers"] == 0 and not hub["recording"]:
                        hub["alive"] = False  # 이 방송허브는 닫는다. 새 시청자는 새 방송허브를 쓴다
                        break

            ok, frame = capture.read()
            if not ok:
                break
            if hub["recording"]:
                if writer is None:  # 녹화를 막 시작했다: 파일을 연다
                    config.RECORD_DIR.mkdir(exist_ok=True)
                    file_name = name + "_" + time.strftime("%H%M%S") + ".mp4"
                    height, width = frame.shape[:2]
                    writer = cv2.VideoWriter(str(config.RECORD_DIR / file_name), cv2.VideoWriter_fourcc(*"mp4v"), config.RECORD_FPS, (width, height))
                    hub["record_file"] = file_name
                    next_time = time.time()
                now = time.time()
                if now - next_time > 1:
                    next_time = now  # 오래 멈췄으면 따라잡지 않는다
                while now >= next_time:  # 시간에 맞춰 같은 장면을 필요한 만큼 쓴다
                    writer.write(frame)
                    next_time += 1 / config.RECORD_FPS
            elif writer is not None:  # 녹화 정지: 파일을 닫는다
                writer.release()
                writer = None

            with model_lock:
                results = model(frame, conf=config.CONFIDENCE, verbose=False)
            result = results[0]
            preview = result.plot()  # 상자를 그린 화면용 장면(녹화는 원본)
            now_log = time.monotonic()
            if now_log - last_log >= config.LOG_SECONDS:
                save_log(name, result, preview)
                last_log = now_log
            encoded, buffer = cv2.imencode(".jpg", preview)
            if encoded:
                with hub["condition"]:
                    hub["number"] += 1
                    hub["jpeg"] = buffer.tobytes()
                    hub["condition"].notify_all()  # 기다리는 사람 모두에게 새 장면을 알린다
    finally:
        capture.release()  # 오류로 끝나도 카메라를 닫고, 기다리는 사람을 깨운다
        if writer is not None:
            writer.release()  # 녹화 파일도 닫는다
        with hub["condition"]:
            hub["alive"] = False
            hub["recording"] = False
            hub["condition"].notify_all()


def get_hub(name) -> dict:  # 반환: 방송허브(딕셔너리)
    """카메라 이름의 방송허브를 돌려준다. 없으면 만들고 일꾼을 세운다."""
    with hubs_lock:
        hub = hubs.get(name)
        if hub is None or not hub["alive"]:
            hub = {"condition": threading.Condition(), "number": 0,
                   "jpeg": b"", "viewers": 0, "alive": True,
                   "recording": False, "record_file": ""}
            hubs[name] = hub
            address = cameras[name]
            if "/" in address:  # 폰 IP캠처럼 길이 붙은 주소는 그대로 쓴다
                url = "http://" + address
            else:  # 보드 IP 만 있으면 /stream 을 붙인다
                url = config.STREAM_URL.format(address=address)
            threading.Thread(target=read_camera, args=(hub, url, name), daemon=True).start()
        return hub


def watch(hub):  # 반환 없음(return 대신 yield 로 장면을 하나씩 내준다)
    """보는 사람 한 명에게 새 장면이 나올 때마다 보낸다."""
    with hubs_lock:
        hub["viewers"] += 1  # 보기 시작: 보는 사람이 한 명 늘었다
    last_number = 0
    try:
        while True:
            with hub["condition"]:
                if hub["number"] == last_number and hub["alive"]:
                    hub["condition"].wait(timeout=10)  # 새 장면이 올 때까지 기다린다
                number = hub["number"]
                jpeg = hub["jpeg"]
                alive = hub["alive"]

            if number == last_number:
                if not alive:
                    break  # 카메라 읽기가 끝났다
                continue
            last_number = number

            length = f"Content-Length: {len(jpeg)}\r\n".encode("ascii")
            yield (
                b"--frame\r\n"
                b"Content-Type: image/jpeg\r\n"
                + length
                + b"\r\n"
                + jpeg
                + b"\r\n"
            )
    finally:
        with hubs_lock:
            hub["viewers"] -= 1  # 브라우저를 닫아도 마지막에 한 명을 뺀다


def read_rows() -> list:  # 반환: CSV 의 모든 줄(딕셔너리 목록)
    with log_lock:
        if not config.LOG_FILE.exists():
            return []
        with open(config.LOG_FILE, newline="", encoding="utf-8-sig") as file:
            return list(csv.DictReader(file))
