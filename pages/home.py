# pages/home.py : 홈 페이지의 주소를 모아 둔 파일
from flask import Blueprint, render_template

bp = Blueprint("home", __name__)  # 홈 페이지의 주소 묶음


@bp.route("/")
def index() -> str:  # 반환: 화면 글자(HTML)
    return render_template("home.html")
