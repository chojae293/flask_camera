# pages/total.py : 탐지 합계 페이지의 주소를 모아 둔 파일
# 새로 만드는 기능: common.camera 의 read_rows() 로 탐지 기록을 읽어서 계산한다
from flask import Blueprint, render_template

bp = Blueprint("total", __name__)  # 탐지 합계 페이지의 주소 묶음


@bp.route("/total")
def index() -> str:  # 반환: 화면 글자(HTML)
    return render_template("total.html")
