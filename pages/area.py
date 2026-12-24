# pages/area.py : 구역 설정 페이지의 주소를 모아 둔 파일
# 새로 만드는 기능: 사용자가 정한 탐지 구역을 받아서 저장한다
from flask import Blueprint, render_template

bp = Blueprint("area", __name__)  # 구역 설정 페이지의 주소 묶음


@bp.route("/area")
def index() -> str:  # 반환: 화면 글자(HTML)
    return render_template("area.html")
