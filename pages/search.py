# pages/search.py : 탐지 검색 페이지의 주소를 모아 둔 파일
# d55_app4.py 에서 옮겨 올 함수: search_options, search_photos, snapshot
# 옮길 때 @app.route 는 @bp.route 로 바꾼다
from flask import Blueprint, render_template

bp = Blueprint("search", __name__)  # 탐지 검색 페이지의 주소 묶음


@bp.route("/search")
def index() -> str:  # 반환: 화면 글자(HTML)
    return render_template("search.html")
