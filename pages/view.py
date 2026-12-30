# pages/view.py : 영상 추가·보기 페이지의 주소를 모아 둔 파일
# d55_app4.py 에서 옮겨 올 함수: video, list_cameras, add_camera, delete_camera, list_records, set_record
# 옮길 때 @app.route 는 @bp.route 로 바꾼다
import time
import threading
from pathlib import Path

import cv2
import config
from flask import Blueprint, Response, jsonify, render_template, request

from common.camera import (
    cameras,
    check_address,
    check_name,
    get_hub,
    hubs,
    hubs_lock,
    model,
    model_lock,
)

bp = Blueprint("view", __name__)  # 영상 추가·보기 페이지의 주소 묶음
ASSET_DIR = Path(__file__).resolve().parent.parent / "assets"
ASSET_VIDEOS = {
    "cam1": "small_1.mp4",
    "cam2": "small_2.mp4",
    "cam3": "small_3.mp4",
    "cam4": "small_4.mp4",
}
# Show bundled demo videos in the camera picker even when they are not in config.START_CAMERAS.
for asset_camera, asset_name in ASSET_VIDEOS.items():
    if (ASSET_DIR / asset_name).is_file():
        cameras.setdefault(asset_camera, f"asset:{asset_name}")
detection_lock = threading.Lock()
detection_enabled = False


def _detection_state() -> bool:
    with detection_lock:
        return detection_enabled


def _asset_stream(path: Path):
    """assets MP4를 반복해서 MJPEG 프레임으로 보낸다."""
    capture = cv2.VideoCapture(str(path))
    if not capture.isOpened():
        capture.release()
        return

    fps = capture.get(cv2.CAP_PROP_FPS)
    frame_delay = 1 / fps if fps and fps > 0 else 1 / 10
    try:
        while True:
            ok, frame = capture.read()
            if not ok:
                capture.set(cv2.CAP_PROP_POS_FRAMES, 0)
                continue

            preview = frame
            if _detection_state():
                with model_lock:
                    result = model(
                        frame,
                        conf=config.CONFIDENCE,
                        classes=[2, 5],
                        verbose=False,
                    )[0]
                preview = result.plot()

            encoded, buffer = cv2.imencode(".jpg", preview)
            if encoded:
                jpeg = buffer.tobytes()
                length = f"Content-Length: {len(jpeg)}\r\n".encode("ascii")
                yield (
                    b"--frame\r\n"
                    b"Content-Type: image/jpeg\r\n"
                    + length
                    + b"\r\n"
                    + jpeg
                    + b"\r\n"
                )
            time.sleep(frame_delay)
    finally:
        capture.release()


def _camera_stream(address: str):
    if "/" in address:
        url = "http://" + address
    else:
        url = config.STREAM_URL.format(address=address)
    capture = cv2.VideoCapture(
        url,
        cv2.CAP_FFMPEG,
        [cv2.CAP_PROP_OPEN_TIMEOUT_MSEC, 3000, cv2.CAP_PROP_READ_TIMEOUT_MSEC, 5000],
    )
    if not capture.isOpened():
        capture.release()
        return

    fps = capture.get(cv2.CAP_PROP_FPS)
    frame_delay = 1 / fps if fps and fps > 0 else 1 / 10
    try:
        while True:
            ok, frame = capture.read()
            if not ok:
                break

            preview = frame
            if _detection_state():
                with model_lock:
                    result = model(
                        frame,
                        conf=config.CONFIDENCE,
                        classes=[2, 5],
                        verbose=False,
                    )[0]
                preview = result.plot()

            encoded, buffer = cv2.imencode(".jpg", preview)
            if encoded:
                jpeg = buffer.tobytes()
                length = f"Content-Length: {len(jpeg)}\r\n".encode("ascii")
                yield (
                    b"--frame\r\n"
                    b"Content-Type: image/jpeg\r\n"
                    + length
                    + b"\r\n"
                    + jpeg
                    + b"\r\n"
                )
            time.sleep(frame_delay)
    finally:
        capture.release()


@bp.route("/view")
def index() -> str:  # 반환: 화면 글(HTML)
    return render_template("view.html")


@bp.route("/api/detection", methods=["GET", "POST"])
def set_detection() -> Response | tuple:
    global detection_enabled
    if request.method == "POST":
        data = request.get_json(silent=True)
        if not isinstance(data, dict) or not isinstance(data.get("on"), bool):
            return jsonify(error="on 값은 true 또는 false여야 합니다."), 400
        with detection_lock:
            detection_enabled = data["on"]
    return jsonify(enabled=_detection_state())


@bp.route("/api/cameras", methods=["GET"])
def list_cameras() -> Response:  # 반환: 카메라 이름 목록(JSON 응답)
    return jsonify(sorted(cameras))


@bp.route("/api/cameras", methods=["POST"])
def add_camera() -> tuple:  # 반환: (JSON 응답, 상태 번호) 한 쌍
    data = request.get_json(silent=True)
    if not isinstance(data, dict):
        data = {}
    name = str(data.get("name", "")).strip()
    address = str(data.get("address", "")).strip()
    address = address.removeprefix("http://").rstrip("/")

    if not check_name(name):
        return jsonify(error="이름은 글자와 숫자만 1~20자입니다."), 400
    if not check_address(address):
        return jsonify(error="192.168.0.23 같은 내부(사설) IP 만 등록합니다."), 400

    changed = cameras.get(name) != address
    cameras[name] = address
    if changed:
        with hubs_lock:
            old_hub = hubs.pop(name, None)
            if old_hub is not None:
                old_hub["alive"] = False
    return jsonify(name=name, address=address), 201


@bp.route("/api/cameras/<name>", methods=["DELETE"])
def delete_camera(name) -> tuple:  # 반환: (JSON 응답, 상태 번호) 한 쌍
    if name not in cameras:
        return jsonify(error="등록되지 않은 카메라입니다."), 404
    del cameras[name]
    with hubs_lock:
        old_hub = hubs.pop(name, None)
        if old_hub is not None:
            old_hub["alive"] = False
    return jsonify(name=name), 200


@bp.route("/api/records", methods=["GET"])
def list_records() -> Response:  # 반환: 카메라별 녹화 상태(JSON 응답)
    result = {}
    for name in cameras:
        hub = hubs.get(name)
        recording = hub is not None and hub["alive"] and hub["recording"]
        result[name] = {"recording": recording, "file": hub["record_file"] if hub else ""}
    return jsonify(result)


@bp.route("/api/cameras/<name>/record", methods=["POST"])
def set_record(name) -> tuple:  # 반환: (JSON 응답, 상태 번호) 한 쌍
    data = request.get_json(silent=True)
    if name not in cameras:
        return jsonify(error="등록되지 않은 카메라입니다."), 404
    if not isinstance(data, dict):
        data = {}
    hub = get_hub(name)
    hub["recording"] = data.get("on") is True
    return jsonify(name=name, recording=hub["recording"]), 200


@bp.route("/video/<name>")
def video(name):  # 반환: 영상 응답 / 없는 이름이면 (JSON, 404) 한 쌍
    if name not in cameras:
        return jsonify(error="등록되지 않은 카메라입니다."), 404

    asset_name = ASSET_VIDEOS.get(name)
    if asset_name:
        asset_path = ASSET_DIR / asset_name
        if not asset_path.is_file():
            return jsonify(error="assets 영상 파일을 찾을 수 없습니다."), 404
        return Response(
            _asset_stream(asset_path),
            mimetype="multipart/x-mixed-replace; boundary=frame",
        )

    return Response(
        _camera_stream(cameras[name]),
        mimetype="multipart/x-mixed-replace; boundary=frame",
    )
