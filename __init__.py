from flask import Flask

from app.config import Config
from app.ml.predictor import Predictor


def create_app(config=None):
    app = Flask(__name__)
    app.config.from_object(Config)
    if config:
        app.config.update(config)
    app.extensions["predictor"] = Predictor(app.config["MODEL_PATH"], app.config["META_PATH"])
    from app.routes.api import bp
    app.register_blueprint(bp)
    return app
