# pages/search.py : 탐지 검색 페이지의 주소를 모아 둔 파일
import csv

from flask import Blueprint, Response, jsonify, render_template, request, send_from_directory, url_for

import config

bp = Blueprint("search", __name__)  # 탐지 검색 페이지의 주소 묶음
VEHICLE_TYPES = {"car", "truck", "bus", "motorcycle"}


@bp.route("/search")
def index() -> str:  # 반환: 화면 글자(HTML)
    # 기본 카메라와 지난 탐지 기록의 카메라를 중복 없이 모은다.
    camera_names = set(config.START_CAMERAS)
    try:
        with config.LOG_FILE.open(newline="", encoding="utf-8-sig") as file:
            for row in csv.DictReader(file):
                if row.get("카메라"):
                    camera_names.add(row["카메라"])
    except FileNotFoundError:
        pass  # 탐지 기록이 아직 없어도 기본 카메라는 선택할 수 있다.
    return render_template("search.html", camera_names=sorted(camera_names))


@bp.route("/api/search")
def search_photos() -> Response | tuple[Response, int]:
    object_id = request.args.get("object_id", "").strip()
    camera = request.args.get("camera", "")
    if not object_id.isascii() or not object_id.isdecimal():
        return jsonify(error="객체 ID는 숫자로 입력해 주세요."), 400

    # 검색 화면에서 YOLO 모델을 불러올 필요가 없으므로 저장된 CSV만 읽는다.
    found = []
    try:
        with config.LOG_FILE.open(newline="", encoding="utf-8-sig") as file:
            for row in csv.DictReader(file):
                # 기존 집계 기록에는 객체 ID가 없어 이 조건을 통과하지 못한다.
                if row.get("객체 ID") != object_id or row.get("종류") not in VEHICLE_TYPES:
                    continue
                if not row.get("시각") or not row.get("카메라"):
                    continue
                if camera and row["카메라"] != camera:
                    continue  # 전체 카메라를 골랐을 때는 이 조건으로 걸러내지 않는다.

                photo = row.get("사진")
                found.append({
                    "object_id": row["객체 ID"],
                    "vehicle_type": row["종류"],
                    "detected_at": row["시각"],
                    "camera": row["카메라"],
                    "photo_url": url_for("search.snapshot", photo=photo) if photo else None,
                })
    except FileNotFoundError:
        # 아직 첫 탐지 기록이 저장되지 않았으면 빈 목록을 돌려준다.
        return jsonify([])

    found.sort(key=lambda row: row["detected_at"], reverse=True)
    return jsonify(found)


@bp.route("/snapshots/<path:photo>")
def snapshot(photo: str) -> Response:
    # Flask가 사진 경로를 검사하고 snapshots 폴더 안의 파일만 내려준다.
    return send_from_directory(config.SNAP_DIR, photo)
