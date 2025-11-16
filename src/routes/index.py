from __future__ import annotations

from flask import render_template

from . import app_routes


@app_routes.route("/", methods=["GET"])
def index():
    return render_template("index.html")
