# pages/total.py : 탐지 합계 페이지의 주소를 모아 둔 파일
# 영상을 처음부터 끝까지 딱 한 번만 보고, 객체 ID 마다 몇 프레임 나왔는지 센다
import csv
import threading
import time

import cv2
from flask import Blueprint, jsonify, render_template
from ultralytics import YOLO

import config
from common.camera import log_lock
from pages.search import VEHICLE_TYPES
from pages.view import ASSET_DIR, ASSET_VIDEOS

bp = Blueprint("total", __name__)  # 탐지 합계 페이지의 주소 묶음
total_lock = threading.Lock()  # 합계 계산을 한 번에 하나만 하게 하는 자물쇠
COLUMNS = ["카메라", "객체 ID", "종류", "프레임 수", "초"]
# 검색용 기록의 칸. 앞 5칸은 common/camera.py 의 save_log 와 순서가 같아야 하고, 객체 ID 는 맨 뒤에 둔다
SEARCH_COLUMNS = ["시각", "카메라", "종류", "개수", "사진", "객체 ID"]


def total_file(name):  # 반환: 이 카메라의 합계 CSV 위치
    return config.LOG_FILE.parent / ("total_" + name + ".csv")


def draw_box(picture, box, text):  # 반환: 이 물체에만 상자를 그린 사진
    photo = picture.copy()  # 원본에 그리면 다른 물체 사진에도 상자가 남아서 복사한다
    x1, y1, x2, y2 = [int(value) for value in box.xyxy[0]]
    cv2.rectangle(photo, (x1, y1), (x2, y2), (0, 0, 255), 2)
    cv2.putText(photo, text, (x1, max(y1 - 8, 20)), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
    return photo


def save_search(name, rows, photos) -> None:  # 반환 없음. 검색 페이지가 읽는 기록과 사진을 저장한다
    """차량만 객체 ID 마다 한 줄씩 검색용 CSV 에 적는다. 이 카메라의 지난 합계 기록은 새것으로 바꾼다."""
    now = time.strftime("%Y-%m-%d %H:%M:%S")  # 합계를 낸 시각
    new_rows = []
    for row in rows:
        if row["종류"] not in VEHICLE_TYPES:
            continue  # 검색 페이지는 차량만 보여 준다
        object_id = row["객체 ID"]
        photo = "total_" + name + "_" + str(object_id) + ".jpg"
        cv2.imwrite(str(config.SNAP_DIR / photo), photos[object_id])
        new_rows.append({"시각": now, "카메라": name, "종류": row["종류"],
                         "개수": 1, "사진": photo, "객체 ID": object_id})

    with log_lock:
        old_rows = []
        if config.LOG_FILE.exists():
            with open(config.LOG_FILE, newline="", encoding="utf-8-sig") as file:
                for row in csv.DictReader(file):
                    if row.get("객체 ID") and row["카메라"] == name:
                        continue  # 이 카메라의 지난 합계 기록은 뺀다
                    old_rows.append(row)
        with open(config.LOG_FILE, "w", newline="", encoding="utf-8-sig") as file:
            writer = csv.DictWriter(file, fieldnames=SEARCH_COLUMNS)
            writer.writeheader()
            writer.writerows(old_rows + new_rows)


def count_frames(name) -> tuple:  # 반환: (객체 ID 마다 한 줄씩 목록, 객체 ID -> 사진)
    """영상을 한 바퀴만 보면서 객체 ID 마다 나온 프레임 수를 센다."""
    path = str(ASSET_DIR / ASSET_VIDEOS[name])

    # 1. 영상 길이 확인: 최대 프레임 수와 1초당 프레임 수
    capture = cv2.VideoCapture(path)
    max_frame = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = capture.get(cv2.CAP_PROP_FPS)
    capture.release()
    if max_frame <= 0 or fps <= 0:
        raise ValueError("영상을 읽을 수 없습니다.")

    # 2. 한 프레임씩 탐지한다. 모델을 새로 만들어야 ID 가 1번부터 시작한다
    model = YOLO(str(config.MODEL_FILE))
    results = model.track(path, conf=config.CONFIDENCE, stream=True, verbose=False)
    frames = {}  # 객체 ID -> 나온 프레임 수
    labels = {}  # 객체 ID -> {종류: 그 종류로 보인 프레임 수}
    photos = {}  # 객체 ID -> 가장 확실하게 보인 순간의 사진
    best = {}  # 객체 ID -> 그 사진의 확실한 정도(0~1)
    frame = 0
    for result in results:
        frame += 1
        for box in result.boxes:
            if box.id is None:
                continue  # 아직 번호를 못 받은 물체는 세지 않는다
            object_id = int(box.id[0])
            label = result.names[int(box.cls[0])]
            if object_id not in frames:
                frames[object_id] = 0
                labels[object_id] = {}
            frames[object_id] += 1
            labels[object_id][label] = labels[object_id].get(label, 0) + 1
            confidence = float(box.conf[0])
            if confidence > best.get(object_id, 0):  # 더 확실하게 보이면 사진을 바꾼다
                best[object_id] = confidence
                photos[object_id] = draw_box(result.orig_img, box, "ID " + str(object_id))
        if frame >= max_frame:
            break  # 최대 프레임까지 봤으면 멈춘다

    # 3. ID 마다 한 줄로 정리한다
    rows = []
    for object_id in sorted(frames):
        seen = labels[object_id]
        rows.append({
            "카메라": name,
            "객체 ID": object_id,
            "종류": max(seen, key=seen.get),  # 가장 많이 보인 종류를 쓴다
            "프레임 수": frames[object_id],
            "초": round(frames[object_id] / fps, 1),
        })
    return rows, photos


@bp.route("/total")
def index() -> str:  # 반환: 화면 글자(HTML)
    return render_template("total.html", camera_names=sorted(ASSET_VIDEOS))


@bp.route("/api/total", methods=["GET"])
def list_total():  # 반환: 모든 카메라의 합계를 하나로 합친 목록(JSON 응답)
    rows = []
    with total_lock:
        for name in sorted(ASSET_VIDEOS):
            if total_file(name).exists():
                with open(total_file(name), newline="", encoding="utf-8-sig") as file:
                    rows.extend(csv.DictReader(file))
    return jsonify(rows)


@bp.route("/api/total/<name>", methods=["POST"])
def make_total(name):  # 반환: (JSON 응답, 상태 번호) 한 쌍
    if name not in ASSET_VIDEOS:
        return jsonify(error="합계를 낼 영상이 없는 카메라입니다."), 404
    if not (ASSET_DIR / ASSET_VIDEOS[name]).is_file():
        return jsonify(error="assets 영상 파일을 찾을 수 없습니다."), 404

    with total_lock:
        try:
            rows, photos = count_frames(name)
        except ValueError as error:
            return jsonify(error=str(error)), 500
        # "w" 는 새로 쓰기라서, 여러 번 눌러도 합계가 두 배로 늘지 않는다
        with open(total_file(name), "w", newline="", encoding="utf-8-sig") as file:
            writer = csv.DictWriter(file, fieldnames=COLUMNS)
            writer.writeheader()
            writer.writerows(rows)
        save_search(name, rows, photos)  # 검색 페이지에서도 찾을 수 있게 저장한다
    return jsonify(name=name, count=len(rows)), 200
