import csv
import hashlib
import threading
import tempfile
import time
from datetime import datetime
from pathlib import Path
from uuid import uuid4

import cv2
from flask import Blueprint, Response, abort, jsonify, redirect, render_template, request, send_file, url_for

bp = Blueprint("area", __name__)
PROJECT_DIR = Path(__file__).resolve().parent.parent
ASSET_DIR = PROJECT_DIR / "assets"
MODEL_PATH = PROJECT_DIR / "yolo26n.pt"
VIDEO_EXTENSIONS = {".mp4", ".m4v", ".webm", ".ogv"}
LOG_FILE = PROJECT_DIR / "logs" / "area_user_settings_records.csv"
LOG_FIELDS = ["timestamp", "session", "video", "video_time", "message", "label", "count", "threshold"]

model = None
model_lock = threading.Lock()
log_lock = threading.Lock()
area_status = {}
last_alert_times = {}
media_cache_lock = threading.Lock()


def _video_path(filename: str) -> Path:
    path = (ASSET_DIR / filename).resolve()
    if path.parent != ASSET_DIR.resolve() or path.suffix.lower() not in VIDEO_EXTENSIONS or not path.is_file():
        abort(404)
    return path


def _get_model():
    global model
    with model_lock:
        if model is None:
            from ultralytics import YOLO

            model = YOLO(str(MODEL_PATH))
        return model


def _read_region() -> tuple[int, int, int, int]:
    try:
        x1, y1, x2, y2 = (int(request.values[key]) for key in ("x1", "y1", "x2", "y2"))
    except (KeyError, TypeError, ValueError):
        abort(400, description="구역 좌표가 올바르지 않습니다.")
    if x1 == x2 or y1 == y2 or min(x1, y1, x2, y2) < 0:
        abort(400, description="가로와 세로 길이가 있는 구역을 지정해 주세요.")
    return x1, y1, x2, y2


def _inside_counts_and_draw(frame, result, region, selected_label=None, threshold=None):
    left, top = min(region[0], region[2]), min(region[1], region[3])
    right, bottom = max(region[0], region[2]), max(region[1], region[3])
    current_centers = {}

    for box in result.boxes:
        x_min, y_min, x_max, y_max = (int(value) for value in box.xyxy[0].tolist())
        center_x = (x_min + x_max) // 2
        center_y = (y_min + y_max) // 2
        if not (left <= center_x <= right and top <= center_y <= bottom):
            continue

        class_id = int(box.cls[0])
        label = result.names[class_id]
        confidence = float(box.conf[0])
        current_centers.setdefault(label, []).append((center_x, center_y, confidence))
        color = (40, 210, 70)
        cv2.rectangle(frame, (x_min, y_min), (x_max, y_max), color, 2)
        cv2.putText(frame, f"{label} {confidence:.2f}", (x_min, max(20, y_min - 7)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2)

    cv2.rectangle(frame, (left, top), (right, bottom), (0, 180, 255), 3)
    cv2.putText(frame, "DETECTION AREA", (left, max(22, top - 9)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 180, 255), 2)

    selected_count = len(current_centers.get(selected_label, [])) if selected_label else 0
    return selected_count >= threshold if selected_label and threshold else False, selected_count


def _record_alert(session_id: str, video_name: str, video_time: str, label: str, count: int, threshold: int) -> None:
    LOG_FILE.parent.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().astimezone().isoformat(timespec="seconds")
    row = {
        "timestamp": timestamp,
        "session": session_id,
        "video": video_name,
        "video_time": video_time,
        "message": "객체가 이상 검출되었습니다",
        "label": label,
        "count": count,
        "threshold": threshold,
    }
    with log_lock:
        new_file = not LOG_FILE.exists() or LOG_FILE.stat().st_size == 0
        with LOG_FILE.open("a", newline="", encoding="utf-8-sig") as file:
            writer = csv.DictWriter(file, fieldnames=LOG_FIELDS)
            if new_file:
                writer.writeheader()
            writer.writerow(row)


def _stream(path: Path, region=None, selected_label=None, threshold=None, session_id=""):
    def frames():
        capture = cv2.VideoCapture(str(path))
        if not capture.isOpened():
            capture.release()
            return

        fps = capture.get(cv2.CAP_PROP_FPS)
        frame_delay = 1 / fps if fps and fps > 0 else 0.1
        detector = _get_model() if region is not None else None
        frame_number = 0
        last_alert_time = 0.0
        height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
        width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
        if region is not None and (min(region) < 0 or max(region[::2]) > width or max(region[1::2]) > height):
            capture.release()
            return

        try:
            while True:
                ok, frame = capture.read()
                if not ok:
                    break

                if detector is None:
                    output = frame
                else:
                    frame_number += 1
                    with model_lock:
                        result = detector(frame, conf=0.25, verbose=False)[0]
                    warning, selected_count = _inside_counts_and_draw(
                        frame, result, region, selected_label, threshold
                    )
                    video_seconds = frame_number / fps if fps and fps > 0 else frame_number / 10
                    whole_seconds = int(video_seconds)
                    video_time = f"{whole_seconds // 3600:02d}:{(whole_seconds % 3600) // 60:02d}:{whole_seconds % 60:02d}"
                    area_status[session_id] = {
                        "warning": warning,
                        "frame": frame_number,
                        "video_time": video_time,
                        "label": selected_label,
                        "count": selected_count,
                    }
                    now = time.monotonic()
                    if warning and now - last_alert_time >= 1.0:
                        _record_alert(session_id, path.name, video_time, selected_label, selected_count, threshold)
                        last_alert_time = now
                    output = frame

                encoded, buffer = cv2.imencode(".jpg", output)
                if encoded:
                    jpeg = buffer.tobytes()
                    yield (
                        b"--frame\r\n"
                        b"Content-Type: image/jpeg\r\n"
                        + f"Content-Length: {len(jpeg)}\r\n\r\n".encode("ascii")
                        + jpeg
                        + b"\r\n"
                    )
                time.sleep(frame_delay)
        finally:
            capture.release()

    return Response(frames(), mimetype="multipart/x-mixed-replace; boundary=frame")


@bp.route("/area")
def index() -> str:
    videos = sorted(
        path.name
        for path in ASSET_DIR.iterdir()
        if path.is_file() and path.suffix.lower() in VIDEO_EXTENSIONS
    ) if ASSET_DIR.is_dir() else []
    return render_template(
        "area.html",
        videos=videos,
        monitor=False,
        drag_instruction="원하시는 구역을 드래그해주세요.",
    )


@bp.route("/area/videos/<path:filename>/stream")
def video_stream(filename: str):
    return _stream(_video_path(filename))


@bp.route("/area/confirm", methods=["POST"])
def confirm_area():
    filename = request.form.get("video", "")
    _video_path(filename)
    x1, y1, x2, y2 = _read_region()
    return redirect(url_for("area.monitor", filename=filename, x1=x1, y1=y1, x2=x2, y2=y2))


@bp.route("/area/monitor/<path:filename>")
def monitor(filename: str):
    _video_path(filename)
    region = _read_region()
    selected_label = request.args.get("label", "")
    try:
        threshold = max(1, int(request.args.get("threshold", "3")))
    except ValueError:
        threshold = 3
    session_id = request.args.get("session") or uuid4().hex
    return render_template(
        "area.html",
        videos=[],
        monitor=True,
        video_name=filename,
        region=region,
        media_url=url_for("area.media", filename=filename),
        analysis_url=url_for("area.analyze", filename=filename, x1=region[0], y1=region[1], x2=region[2], y2=region[3], session=session_id),
        records_url=url_for("area.list_records", video=filename, session=session_id),
        records_view_url=url_for("area.records_view", filename=filename, x1=region[0], y1=region[1],
                                 x2=region[2], y2=region[3], session=session_id,
                                 label=selected_label, threshold=threshold),
        classes_url=url_for("area.classes"),
        status_url=url_for("area.status", session=session_id),
        session_id=session_id,
        selected_label=selected_label,
        threshold=threshold,
    )


@bp.route("/area/records/view/<path:filename>")
def records_view(filename: str):
    _video_path(filename)
    session_id = request.args.get("session", "")
    try:
        region = tuple(int(request.args[key]) for key in ("x1", "y1", "x2", "y2"))
        if min(region) < 0 or region[0] == region[2] or region[1] == region[3]:
            raise ValueError
        back_url = url_for("area.monitor", filename=filename,
                           x1=region[0], y1=region[1], x2=region[2], y2=region[3],
                           session=session_id, label=request.args.get("label", ""),
                           threshold=request.args.get("threshold", "3"))
    except (KeyError, TypeError, ValueError):
        back_url = url_for("area.index")
    return render_template(
        "area.html", videos=[], monitor=False, records_view=True,
        video_name=filename,
        records_url=url_for("area.list_records", video=filename, session=session_id),
        frame_url=url_for("area.frame_at_time", filename=filename),
        back_url=back_url,
    )


@bp.route("/area/media/<path:filename>")
def media(filename: str):
    path = _video_path(filename)
    stat = path.stat()
    cache_key = hashlib.sha256(f"{path.resolve()}:{stat.st_mtime_ns}:{stat.st_size}".encode()).hexdigest()
    cache_dir = Path(tempfile.gettempdir()) / "flask_camera_area_media"
    webm_path = cache_dir / f"{cache_key}.webm"
    with media_cache_lock:
        if not webm_path.is_file() or webm_path.stat().st_size == 0:
            cache_dir.mkdir(parents=True, exist_ok=True)
            capture = cv2.VideoCapture(str(path))
            if not capture.isOpened():
                capture.release()
                abort(500, description="영상을 변환할 수 없습니다.")
            fps = capture.get(cv2.CAP_PROP_FPS)
            fps = fps if fps and fps > 0 else 25.0
            width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
            height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
            writer = cv2.VideoWriter(str(webm_path), cv2.VideoWriter_fourcc(*"VP80"), fps, (width, height))
            if not writer.isOpened():
                capture.release()
                writer.release()
                webm_path.unlink(missing_ok=True)
                abort(500, description="브라우저 재생 형식으로 영상을 변환할 수 없습니다.")
            try:
                while True:
                    ok, frame = capture.read()
                    if not ok:
                        break
                    writer.write(frame)
            finally:
                capture.release()
                writer.release()
            if not webm_path.is_file() or webm_path.stat().st_size == 0:
                webm_path.unlink(missing_ok=True)
                abort(500, description="영상 변환 결과가 비어 있습니다.")
    return send_file(webm_path, mimetype="video/webm", conditional=True)


@bp.route("/area/monitor/<path:filename>/analyze", methods=["POST"])
def analyze(filename: str):
    path = _video_path(filename)
    region = _read_region()
    payload = request.get_json(silent=True) or {}
    try:
        video_seconds = max(0.0, float(payload.get("time", 0)))
        threshold = max(1, int(payload.get("threshold", 3)))
    except (TypeError, ValueError):
        abort(400, description="재생 시각 또는 기준 개수가 올바르지 않습니다.")
    selected_label = str(payload.get("label", ""))
    session_id = request.args.get("session", "")

    capture = cv2.VideoCapture(str(path))
    if not capture.isOpened():
        capture.release()
        abort(404)
    fps = capture.get(cv2.CAP_PROP_FPS)
    total_frames = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    frame_number = max(1, int(round(video_seconds * fps)) + 1) if fps and fps > 0 else 1
    if total_frames > 0:
        frame_number = min(frame_number, total_frames)
    capture.set(cv2.CAP_PROP_POS_FRAMES, frame_number - 1)
    ok, frame = capture.read()
    capture.release()
    if not ok:
        return jsonify({"warning": False, "time": video_seconds, "frame": frame_number, "boxes": []})

    height, width = frame.shape[:2]
    left, top = min(region[0], region[2]), min(region[1], region[3])
    right, bottom = max(region[0], region[2]), max(region[1], region[3])
    if min(region) < 0 or right > width or bottom > height:
        abort(400, description="설정 구역이 영상 크기를 벗어났습니다.")

    detector = _get_model()
    with model_lock:
        result = detector(frame, conf=0.25, verbose=False)[0]
    boxes = []
    selected_count = 0
    names = result.names
    for box in result.boxes:
        x1, y1, x2, y2 = (float(value) for value in box.xyxy[0].tolist())
        center_x, center_y = (x1 + x2) / 2, (y1 + y2) / 2
        if not (left <= center_x <= right and top <= center_y <= bottom):
            continue
        label = names[int(box.cls[0])]
        boxes.append({"x1": x1, "y1": y1, "x2": x2, "y2": y2, "label": label,
                      "confidence": float(box.conf[0])})
        if label == selected_label:
            selected_count += 1

    warning = bool(selected_label and selected_count >= threshold)
    whole_seconds = int(video_seconds)
    video_time = f"{whole_seconds // 3600:02d}:{(whole_seconds % 3600) // 60:02d}:{whole_seconds % 60:02d}"
    area_status[session_id] = {
        "warning": warning, "frame": frame_number, "video_time": video_time,
        "label": selected_label, "count": selected_count,
    }
    now = time.monotonic()
    should_record = False
    with log_lock:
        last_alert_time = last_alert_times.get(session_id, 0.0)
        if warning and now - last_alert_time >= 1.0:
            last_alert_times[session_id] = now
            should_record = True
    if should_record:
        _record_alert(session_id, path.name, video_time, selected_label, selected_count, threshold)
    return jsonify({"warning": warning, "frame": frame_number, "video_time": video_time,
                    "count": selected_count, "boxes": boxes, "width": width, "height": height})


@bp.route("/area/monitor/<path:filename>/stream")
def monitor_stream(filename: str):
    path = _video_path(filename)
    region = _read_region()
    selected_label = request.args.get("label", "")
    try:
        threshold = max(1, int(request.args.get("threshold", "3")))
    except ValueError:
        threshold = 3
    return _stream(path, region=region, selected_label=selected_label, threshold=threshold,
                   session_id=request.args.get("session", ""))


@bp.route("/area/classes")
def classes():
    names = _get_model().names
    if isinstance(names, dict):
        items = sorted(names.items())
    else:
        items = enumerate(names)
    return jsonify([{"id": int(class_id), "name": str(name)} for class_id, name in items])


@bp.route("/area/status")
def status():
    return jsonify(area_status.get(request.args.get("session", ""), {"warning": False, "frame": 0}))


@bp.route("/area/records")
def list_records():
    video = request.args.get("video", "")
    session_id = request.args.get("session", "")
    rows = []
    with log_lock:
        if LOG_FILE.is_file():
            with LOG_FILE.open("r", newline="", encoding="utf-8-sig") as file:
                rows = [row for row in csv.DictReader(file)
                        if (not video or row.get("video") == video)
                        and (not session_id or row.get("session") == session_id)]
    return jsonify(rows[-30:][::-1])


@bp.route("/area/frame/<path:filename>")
def frame_at_time(filename: str):
    path = _video_path(filename)
    timestamp = request.args.get("time", "")
    try:
        hours, minutes, seconds = (int(part) for part in timestamp.split(":"))
        if hours < 0 or not 0 <= minutes < 60 or not 0 <= seconds < 60:
            raise ValueError
    except (TypeError, ValueError):
        abort(400, description="영상 시각 형식이 올바르지 않습니다.")

    capture = cv2.VideoCapture(str(path))
    if not capture.isOpened():
        capture.release()
        abort(404)
    try:
        video_seconds = hours * 3600 + minutes * 60 + seconds
        fps = capture.get(cv2.CAP_PROP_FPS)
        frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        if fps and fps > 0 and frame_count > 0:
            video_seconds = min(video_seconds, max(0, (frame_count - 1) / fps))
        capture.set(cv2.CAP_PROP_POS_MSEC, video_seconds * 1000)
        ok, frame = capture.read()
    finally:
        capture.release()

    if not ok:
        abort(404)
    encoded, buffer = cv2.imencode(".jpg", frame)
    if not encoded:
        abort(500)
    return Response(buffer.tobytes(), mimetype="image/jpeg")


@bp.route("/area/snapshots/<path:filename>")
def area_snapshot(filename: str):
    path = (SNAPSHOT_DIR / filename).resolve()
    if path.parent != SNAPSHOT_DIR.resolve() or not path.is_file():
        abort(404)
    return Response(path.read_bytes(), mimetype="image/jpeg")
