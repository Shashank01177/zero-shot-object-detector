from __future__ import annotations
import base64, io, os, time
from flask import Flask, jsonify, render_template, request
from PIL import Image, ImageDraw
from detector.engine import GroundedDetector

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 15 * 1024 * 1024
_detector: GroundedDetector | None = None

def detector() -> GroundedDetector:
    global _detector
    if _detector is None:
        _detector = GroundedDetector()
    return _detector

def annotate(image: Image.Image, detections: list[dict]) -> str:
    canvas = image.copy().convert("RGB")
    draw = ImageDraw.Draw(canvas)
    for d in detections:
        box = d["box"]
        draw.rectangle(box, outline="#ff4d4d", width=max(2, canvas.width // 400))
        label = f'{d["label"]} {d["score"]:.0%}'
        x, y = int(box[0]), max(0, int(box[1])-18)
        draw.rectangle((x,y,x+max(100,len(label)*7),y+18), fill="#ff4d4d")
        draw.text((x+4,y+2), label, fill="white")
    buffer = io.BytesIO()
    canvas.save(buffer, format="JPEG", quality=88)
    return base64.b64encode(buffer.getvalue()).decode("ascii")

@app.get("/")
def home():
    return render_template("index.html")

@app.get("/health")
def health():
    return jsonify({"status":"ok","model_id":os.getenv("MODEL_ID","IDEA-Research/grounding-dino-tiny"),
                    "model_loaded":_detector is not None})

@app.post("/api/detect")
def api_detect():
    started = time.perf_counter()
    upload = request.files.get("image")
    if upload is None:
        return jsonify({"error":"Upload an image using the image field."}), 400
    try:
        image = Image.open(upload.stream).convert("RGB")
    except Exception:
        return jsonify({"error":"The uploaded file is not a valid image."}), 400
    queries = [q.strip() for q in request.form.get("queries","person, car, dog").split(",") if q.strip()]
    try:
        model = detector()
        results = model.detect(image, queries, request.form.get("box_threshold",type=float),
                                request.form.get("text_threshold",type=float))
        return jsonify({"success":True,"image_size":{"width":image.width,"height":image.height},
            "count":len(results),"detections":results,"annotated_image":annotate(image,results),
            "inference_ms":round((time.perf_counter()-started)*1000,1),"device":model.device})
    except ValueError as exc:
        return jsonify({"error":str(exc)}), 400
    except Exception:
        app.logger.exception("Detection failed")
        return jsonify({"error":"Model inference failed. Check server logs and model availability."}), 500

if __name__ == "__main__":
    app.run(host="0.0.0.0",port=int(os.getenv("PORT","5000")),debug=False)
