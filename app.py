import os
import json
import uuid
import shutil
from flask import Flask, render_template, request, jsonify, send_from_directory
from werkzeug.utils import secure_filename

import config
from inference.predictor import predictor

try:
    from training.dataset_loader import scan_dataset
    from training.train import training_manager
    from training.evaluate import evaluate_model
    HAS_TRAINING = True
except ImportError:
    scan_dataset = None
    training_manager = None
    evaluate_model = None
    HAS_TRAINING = False

def _read_json_if_exists(path, default=None):
    if os.path.exists(path):
        with open(path, "r") as f:
            return json.load(f)
    return default

def _get_fallback_training_status():
    history = _read_json_if_exists(config.HISTORY_PATH, {
        "epochs": [], "train_loss": [], "val_loss": [], "train_acc": [], "val_acc": []
    })
    epochs = history.get("epochs", [])
    val_accs = history.get("val_acc", [])
    train_accs = history.get("train_acc", [])
    val_losses = history.get("val_loss", [])
    train_losses = history.get("train_loss", [])
    return {
        "is_training": False,
        "current_epoch": epochs[-1] if epochs else 0,
        "total_epochs": epochs[-1] if epochs else 0,
        "current_batch": 0,
        "total_batches": 0,
        "progress_percent": 100.0 if epochs else 0.0,
        "current_loss": train_losses[-1] if train_losses else 0.0,
        "train_acc": train_accs[-1] if train_accs else 0.0,
        "val_loss": val_losses[-1] if val_losses else 0.0,
        "val_acc": val_accs[-1] if val_accs else 0.0,
        "best_val_acc": max(val_accs) if val_accs else 0.0,
        "status_message": "Trained model ready (ONNX inference mode). Live retraining requires a local PyTorch environment.",
        "device": str(config.DEVICE),
        "history": history
    }

app = Flask(__name__)
app.config["SECRET_KEY"] = "musical-instrument-classification-secret-key-2026"
app.config["MAX_CONTENT_LENGTH"] = 32 * 1024 * 1024  # 32MB max upload

# Cached dataset summary
_DATASET_CACHE = None

def get_cached_dataset_summary(force_refresh=False):
    global _DATASET_CACHE
    if _DATASET_CACHE is None or force_refresh:
        scanned = scan_dataset(config.DATASET_DIR) if scan_dataset else {"valid": False}
        if scanned.get("valid"):
            _DATASET_CACHE = scanned
        elif os.path.exists(config.DATASET_SUMMARY_PATH):
            with open(config.DATASET_SUMMARY_PATH, "r") as f:
                _DATASET_CACHE = json.load(f)
        else:
            _DATASET_CACHE = scanned
    return _DATASET_CACHE

# -------------------------------------------------------------
# Frontend Page Routes
# -------------------------------------------------------------

@app.route("/")
def index():
    return render_template("index.html", active_page="index")

@app.route("/dataset")
def dataset_page():
    return render_template("dataset.html", active_page="dataset")

@app.route("/training")
def training_page():
    return render_template("training.html", active_page="training")

@app.route("/recognition")
def recognition_page():
    return render_template("recognition.html", active_page="recognition")

@app.route("/evaluation")
def evaluation_page():
    return render_template("evaluation.html", active_page="evaluation")

@app.route("/about")
def about_page():
    return render_template("about.html", active_page="about")

# -------------------------------------------------------------
# RESTful API Endpoints
# -------------------------------------------------------------

@app.route("/api/status", methods=["GET"])
def api_status():
    """Returns system status including model loading, device, and active training status."""
    is_ready = predictor.is_ready()
    num_classes = len(predictor.classes) if is_ready else 0
    t_status = training_manager.get_status() if training_manager else _get_fallback_training_status()

    return jsonify({
        "status": "online",
        "model_loaded": is_ready,
        "num_classes": num_classes,
        "classes": predictor.classes if is_ready else [],
        "device": str(config.DEVICE),
        "is_training": t_status["is_training"],
        "dataset_dir": config.DATASET_DIR
    })

@app.route("/api/dataset", methods=["GET"])
def api_dataset():
    """Returns dataset summary, image counts, splits, and per-class distributions."""
    summary = get_cached_dataset_summary()
    # Remove internal splits_data from JSON output to keep response lightweight
    response_data = {k: v for k, v in summary.items() if k != "splits_data"}
    return jsonify(response_data)

@app.route("/api/dataset/select", methods=["POST"])
def api_dataset_select():
    """Allows updating dataset path dynamically."""
    data = request.get_json() or {}
    new_dir = data.get("dataset_dir")
    if not new_dir or not os.path.exists(new_dir):
        return jsonify({"valid": False, "error": "Specified directory does not exist."}), 400

    config.DATASET_DIR = new_dir
    summary = get_cached_dataset_summary(force_refresh=True)
    return jsonify(summary)

@app.route("/api/classes", methods=["GET"])
def api_classes():
    """Returns list of detected musical instrument classes."""
    summary = get_cached_dataset_summary()
    return jsonify({
        "classes": summary.get("classes", []),
        "num_classes": summary.get("num_classes", 0)
    })

@app.route("/api/train/start", methods=["POST"])
def api_train_start():
    """Starts asynchronous background training."""
    if not HAS_TRAINING or training_manager is None:
        return jsonify({
            "success": False,
            "message": "Live training is unavailable in lightweight serverless deployment. Run locally with PyTorch to train."
        }), 400

    data = request.get_json() or {}
    epochs = int(data.get("epochs", config.DEFAULT_EPOCHS))
    lr = float(data.get("lr", config.DEFAULT_LR))
    batch_size = int(data.get("batch_size", config.BATCH_SIZE))
    resume = bool(data.get("resume", False))

    success, message = training_manager.start_training(
        epochs=epochs, lr=lr, batch_size=batch_size, resume=resume
    )
    return jsonify({"success": success, "message": message})

@app.route("/api/train/stop", methods=["POST"])
def api_train_stop():
    """Requests graceful stop of training loop."""
    if not HAS_TRAINING or training_manager is None:
        return jsonify({"success": False, "message": "No active training process in serverless mode."})
    success, message = training_manager.stop_training()
    return jsonify({"success": success, "message": message})

@app.route("/api/train/status", methods=["GET"])
def api_train_status():
    """Returns real-time telemetry metrics of training."""
    if not HAS_TRAINING or training_manager is None:
        return jsonify(_get_fallback_training_status())
    status = training_manager.get_status()
    # If training just finished and model not loaded in predictor, reload it
    if not status["is_training"] and not predictor.is_ready():
        predictor.reload()
    return jsonify(status)

@app.route("/api/predict", methods=["POST"])
def api_predict():
    """
    Inference endpoint: handles file upload or sample name, runs enhancement,
    segmentation, visual feature extraction, and neural network classification.
    """
    image_path = None

    # Option 1: File Upload
    if "image" in request.files:
        file = request.files["image"]
        if file.filename != "":
            ext = os.path.splitext(file.filename)[1].lower()
            if ext not in [".jpg", ".jpeg", ".png", ".bmp", ".webp"]:
                return jsonify({"success": False, "error": f"Unsupported file type: {ext}"}), 400

            unique_name = f"upload_{uuid.uuid4().hex[:8]}{ext}"
            saved_path = os.path.join(config.UPLOADS_DIR, unique_name)
            file.save(saved_path)
            image_path = saved_path

    # Option 2: Test sample selection
    elif "sample" in request.form:
        sample_name = secure_filename(request.form.get("sample"))
        sample_path = os.path.join(config.SAMPLE_TEST_DIR, sample_name)
        if os.path.exists(sample_path):
            image_path = sample_path
        else:
            return jsonify({"success": False, "error": f"Sample not found: {sample_name}"}), 404

    if not image_path:
        return jsonify({"success": False, "error": "No image or sample provided."}), 400

    # Ensure predictor is loaded
    if not predictor.is_ready():
        predictor.reload()

    results = predictor.predict(image_path, run_visual_analysis=True)
    return jsonify(results)

@app.route("/api/evaluation", methods=["GET"])
def api_evaluation():
    """Returns evaluation metrics, confusion matrix, and per-class reports."""
    if not os.path.exists(config.EVALUATION_PATH):
        # If model exists but evaluation hasn't been run, run it now
        if HAS_TRAINING and evaluate_model and os.path.exists(config.BEST_MODEL_PATH) and os.path.exists(config.LABELS_PATH):
            try:
                results = evaluate_model()
                return jsonify(results)
            except Exception as e:
                return jsonify({"error": f"Evaluation error: {str(e)}"}), 500
        else:
            return jsonify({
                "error": "Model not trained yet. Please train the model first.",
                "overall": None
            })

    try:
        with open(config.EVALUATION_PATH, "r") as f:
            data = json.load(f)
        return jsonify(data)
    except Exception as e:
        return jsonify({"error": str(e)}), 500

@app.route("/api/evaluation/run", methods=["POST"])
def api_evaluation_run():
    """Manually re-runs evaluation on test dataset."""
    if not HAS_TRAINING or evaluate_model is None:
        return jsonify({
            "success": False,
            "error": "Re-evaluation requires the full dataset and PyTorch locally. Showing precomputed test results."
        }), 400
    try:
        results = evaluate_model()
        predictor.reload()
        return jsonify({"success": True, "results": results})
    except Exception as e:
        return jsonify({"success": False, "error": str(e)}), 500

@app.route("/api/samples", methods=["GET"])
def api_samples():
    """Returns list of available sample images in 6 test samples folder."""
    samples = []
    if os.path.exists(config.SAMPLE_TEST_DIR):
        for fname in sorted(os.listdir(config.SAMPLE_TEST_DIR)):
            if fname.lower().endswith((".jpg", ".png", ".jpeg")):
                samples.append({
                    "filename": fname,
                    "url": f"/api/samples/{fname}"
                })
    return jsonify({"samples": samples})

@app.route("/api/samples/<filename>")
def serve_sample(filename):
    """Serves test sample image directly."""
    return send_from_directory(config.SAMPLE_TEST_DIR, secure_filename(filename))

@app.route("/static/results/<path:filename>")
def serve_generated_result(filename):
    """Serves generated result images from /tmp/results in read-only environments, falling back to static/results."""
    safe_name = secure_filename(filename)
    tmp_candidate = os.path.join(config.RESULTS_DIR, safe_name)
    if os.path.exists(tmp_candidate):
        return send_from_directory(config.RESULTS_DIR, safe_name)
    return send_from_directory(os.path.join(config.STATIC_DIR, "results"), safe_name)

# -------------------------------------------------------------
# Main Application Entry Point
# -------------------------------------------------------------

if __name__ == "__main__":
    print(f"Starting Musical Instrument Classification Server on port 5000...")
    print(f"Dataset location: {config.DATASET_DIR}")
    print(f"PyTorch Device: {config.DEVICE}")
    app.run(host="0.0.0.0", port=5000, debug=False)
