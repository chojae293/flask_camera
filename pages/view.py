# pages/view.py : 영상 추가·보기 페이지의 주소를 모아 둔 파일
# d55_app4.py 에서 옮겨 올 함수: video, list_cameras, add_camera, delete_camera, list_records, set_record
# 옮길 때 @app.route 는 @bp.route 로 바꾼다
from flask import Blueprint, render_template

bp = Blueprint("view", __name__)  # 영상 추가·보기 페이지의 주소 묶음


@bp.route("/view")
def index() -> str:  # 반환: 화면 글자(HTML)
    return render_template("view.html")
