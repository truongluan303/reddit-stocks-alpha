from flask import Flask

from src.config import FLASK_SECRET_KEY
from src.config import HOST
from src.config import PORT
from src.routes import *

app = Flask(__name__, template_folder="src/templates")
app.config["SECRET_KEY"] = FLASK_SECRET_KEY
app.register_blueprint(app_routes)

if __name__ == "__main__":
    app.run(host=HOST, port=PORT)
