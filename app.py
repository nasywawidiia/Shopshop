"""
ShopIntent (Flask): menyajikan website dan endpoint prediksi dalam satu aplikasi.

Lokal   : python app.py            lalu buka http://127.0.0.1:5000
Hosting : gunicorn app:app         (Render, Railway, PythonAnywhere, dll.)

Endpoint:
    GET  /          Halaman website (index.html)
    POST /predict   {"model": "lengkap"|"tanpa_pagevalues", "data": {17 fitur}} -> Random Forest
    POST /compare   {"varian": "lengkap"|"tanpa_pagevalues", "data": {17 fitur}} -> tiga model
"""
import json, os, sys, warnings

from flask import Flask, jsonify, request, send_from_directory

BASE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, BASE)  # fe_utils.py harus bisa diimpor saat memuat model

import joblib
import pandas as pd
import sklearn

app = Flask(__name__, static_folder=None)

with open(os.path.join(BASE, "model_info.json"), encoding="utf-8") as f:
    INFO = json.load(f)
FITUR = INFO["fitur_masukan"]
VERSI_LATIH = INFO.get("versi", {}).get("scikit-learn")
if VERSI_LATIH and VERSI_LATIH != sklearn.__version__:
    print(f"[peringatan] Model dilatih dengan scikit-learn {VERSI_LATIH}, di sini {sklearn.__version__}. "
          "Jika muncul galat, jalankan python train_models.py.")

with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    SEMUA = {k: dict(v, model=joblib.load(os.path.join(BASE, v["berkas"]))) for k, v in INFO["semua"].items()}
MODELS = {"lengkap": SEMUA["rf_lengkap"]["model"], "tanpa_pagevalues": SEMUA["rf_tanpa_pagevalues"]["model"]}
THR = {"lengkap": SEMUA["rf_lengkap"]["threshold"], "tanpa_pagevalues": SEMUA["rf_tanpa_pagevalues"]["threshold"]}
URUTAN = ["lr", "dt", "rf"]


@app.after_request
def tanpa_cache(resp):
    resp.headers["Cache-Control"] = "no-store"
    return resp


@app.get("/")
def beranda():
    return send_from_directory(BASE, "index.html")


@app.get("/style.css")
def css():
    return send_from_directory(BASE, "style.css")


@app.get("/icon/foto.jpg")
def foto():
    return send_from_directory(os.path.join(BASE, "icon"), "foto.jpg")


def _ambil(kunci_varian):
    body = request.get_json(force=True, silent=True)
    if not isinstance(body, dict):
        raise ValueError("Body harus berupa JSON.")
    varian, data = body.get(kunci_varian), body.get("data")
    if varian not in MODELS:
        raise ValueError("Varian model tidak dikenal.")
    if not isinstance(data, dict):
        raise ValueError("Field data tidak ada.")
    hilang = [k for k in FITUR if k not in data]
    if hilang:
        raise ValueError("Fitur belum lengkap: " + ", ".join(hilang))
    return varian, pd.DataFrame([data])[FITUR]


@app.post("/predict")
def predict():
    try:
        varian, df = _ambil("model")
        p = float(MODELS[varian].predict_proba(df)[0, 1])
        t = float(THR[varian])
        return jsonify(probability=p, label=int(p >= t), threshold=t)
    except (KeyError, ValueError, TypeError) as e:
        return jsonify(error=str(e)), 400
    except Exception as e:
        return jsonify(error=f"Gagal memprediksi: {e}"), 500


@app.post("/compare")
def compare():
    try:
        varian, df = _ambil("varian")
        hasil = []
        for kode in URUTAN:
            m = SEMUA[f"{kode}_{varian}"]
            p = float(m["model"].predict_proba(df)[0, 1])
            t = float(m["threshold"])
            hasil.append({"kode": kode, "nama": m["nama"], "probability": p, "threshold": t,
                          "label": int(p >= t), "f1_uji": m["metrik_uji"]["F1"], "prauc_uji": m["metrik_uji"]["PR-AUC"]})
        return jsonify(varian=varian, hasil=hasil)
    except (KeyError, ValueError, TypeError) as e:
        return jsonify(error=str(e)), 400
    except Exception as e:
        return jsonify(error=f"Gagal memprediksi: {e}"), 500


if __name__ == "__main__":
    port = int(os.environ.get("PORT", "5000"))
    app.run(host=os.environ.get("HOST", "127.0.0.1"), port=port)
