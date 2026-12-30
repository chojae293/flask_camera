# app.py : 서버를 시작하고 페이지들을 연결한다 (팀장만 고친다)
from flask import Flask

import config
from pages import area, home, search, total, view

app = Flask(__name__)

# 페이지마다 따로 만든 주소 묶음(Blueprint)을 서버에 연결한다
app.register_blueprint(home.bp)
app.register_blueprint(view.bp)
app.register_blueprint(search.bp)









app.register_blueprint(total.bp)
app.register_blueprint(area.bp)

if __name__ == "__main__":
    app.run(host=config.HOST, port=config.PORT)
