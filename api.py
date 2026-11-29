from flask import Blueprint, current_app, jsonify, request

from app.ml.validator import ValidationError, validasi

bp = Blueprint("api", __name__)


@bp.before_request
def cek_api_key():
    kunci = current_app.config.get("API_KEY")
    if kunci and request.path != "/health" and request.headers.get("X-API-Key") != kunci:
        return jsonify(error="API key tidak valid."), 401


@bp.get("/health")
def health():
    return jsonify(status="ok", model=current_app.extensions["predictor"].meta["model"])


@bp.get("/api/model-info")
def model_info():
    return jsonify(current_app.extensions["predictor"].meta)


@bp.post("/api/predict")
def predict():
    try:
        data = validasi(request.get_json(silent=True))
    except ValidationError as e:
        return jsonify(error=str(e)), 400
    return jsonify(current_app.extensions["predictor"].predict([data])[0])


@bp.post("/api/predict/batch")
def predict_batch():
    body = request.get_json(silent=True)
    items = body.get("items") if isinstance(body, dict) else None
    if not isinstance(items, list) or not items:
        return jsonify(error="Sertakan 'items' berupa daftar tidak kosong."), 400
    if len(items) > current_app.config["MAX_BATCH"]:
        return jsonify(error=f"Maksimal {current_app.config['MAX_BATCH']} item."), 400
    try:
        bersih = [validasi(i) for i in items]  # atomik: satu salah -> semua ditolak
    except ValidationError as e:
        return jsonify(error=str(e)), 400
    return jsonify(jumlah=len(bersih), hasil=current_app.extensions["predictor"].predict(bersih))
