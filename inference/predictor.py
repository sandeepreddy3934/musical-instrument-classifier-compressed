import os
import json
import uuid
import cv2
import numpy as np
from PIL import Image

try:
    import onnxruntime as ort
    HAS_ORT = True
except ImportError:
    ort = None
    HAS_ORT = False

try:
    import torch
    from torchvision import transforms
    from training.model import build_model
    HAS_TORCH = True
except ImportError:
    torch = None
    transforms = None
    build_model = None
    HAS_TORCH = False

import config
from preprocessing.image_enhancement import enhance_image
from preprocessing.segmentation import segment_instrument
from preprocessing.feature_extraction import extract_all_visual_features

def _softmax(logits):
    shifted = logits - np.max(logits)
    exps = np.exp(shifted)
    return exps / np.sum(exps)

class InstrumentPredictor:
    """
    Production-grade inference engine for musical instrument classification.
    Supports both ONNX Runtime (lightweight serverless deployment) and PyTorch.
    Performs image validation, computer vision preprocessing, instrument region segmentation,
    visual feature extraction, and deep learning classification with top-k probabilities.
    """
    def __init__(self):
        self.device = config.DEVICE
        self.model = None
        self.ort_session = None
        self.ort_input_name = None
        self.backend = None
        self.classes = []
        self.class_to_idx = {}
        self.idx_to_class = {}
        self._load_model_if_available()

        if HAS_TORCH and transforms is not None:
            self.transform = transforms.Compose([
                transforms.Resize((224, 224)),
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                     std=[0.229, 0.224, 0.225])
            ])
        else:
            self.transform = None

    def _load_model_if_available(self):
        """Loads trained weights (ONNX or PyTorch) and label mappings if they exist on disk."""
        if not os.path.exists(config.LABELS_PATH):
            print("[Predictor] labels.json not found yet.")
            self.model = None
            self.ort_session = None
            return False

        try:
            with open(config.LABELS_PATH, "r") as f:
                labels_data = json.load(f)
            self.classes = labels_data["classes"]
            self.class_to_idx = labels_data.get("class_to_idx", {})
            self.idx_to_class = {int(k): v for k, v in labels_data.get("idx_to_class", {}).items()}
            num_classes = len(self.classes)

            # Prefer ONNX Runtime when best_model.onnx exists (lightweight and PyTorch-free)
            if HAS_ORT and os.path.exists(config.ONNX_MODEL_PATH) and (
                not HAS_TORCH or bool(os.environ.get("VERCEL")) or not os.path.exists(config.BEST_MODEL_PATH)
            ):
                self.ort_session = ort.InferenceSession(
                    config.ONNX_MODEL_PATH, providers=["CPUExecutionProvider"]
                )
                self.ort_input_name = self.ort_session.get_inputs()[0].name
                self.backend = "onnx"
                self.model = None
                print(f"[Predictor] Successfully loaded ONNX model with {num_classes} classes.")
                return True

            if HAS_TORCH and os.path.exists(config.BEST_MODEL_PATH):
                self.model = build_model(
                    num_classes=num_classes,
                    pretrained_weights_path=None,
                    freeze_backbone=False,
                    device=self.device
                )
                checkpoint = torch.load(config.BEST_MODEL_PATH, map_location=self.device)
                if "model_state_dict" in checkpoint:
                    self.model.load_state_dict(checkpoint["model_state_dict"])
                else:
                    self.model.load_state_dict(checkpoint)
                self.model.eval()
                self.ort_session = None
                self.backend = "pytorch"
                print(f"[Predictor] Successfully loaded PyTorch model with {num_classes} classes on {self.device}.")
                return True

            # Fallback to ONNX if PyTorch checkpoint isn't present
            if HAS_ORT and os.path.exists(config.ONNX_MODEL_PATH):
                self.ort_session = ort.InferenceSession(
                    config.ONNX_MODEL_PATH, providers=["CPUExecutionProvider"]
                )
                self.ort_input_name = self.ort_session.get_inputs()[0].name
                self.backend = "onnx"
                self.model = None
                print(f"[Predictor] Successfully loaded ONNX model with {num_classes} classes.")
                return True

            print("[Predictor] No trained model file (.onnx or .pth) found.")
            return False
        except Exception as e:
            print(f"[Predictor] Error loading model: {e}")
            self.model = None
            self.ort_session = None
            return False

    def reload(self):
        """Reloads latest trained model weights."""
        return self._load_model_if_available()

    def is_ready(self):
        return (self.model is not None or self.ort_session is not None) and len(self.classes) > 0

    def predict(self, image_path, run_visual_analysis=True):
        """
        Full inference and visual feature pipeline:
        1. Validate image
        2. Enhance image
        3. Segment instrument region
        4. Extract shape, texture, structural, and HOG features
        5. Deep learning model classification
        """
        if not os.path.exists(image_path):
            return {"success": False, "error": f"Image file not found: {image_path}"}

        # Validate image format and integrity
        try:
            with Image.open(image_path) as pil_test:
                pil_test.verify()
            img_bgr = cv2.imread(image_path)
            if img_bgr is None:
                return {"success": False, "error": "Image file could not be decoded by OpenCV."}
        except Exception as e:
            return {"success": False, "error": f"Corrupted or invalid image file: {str(e)}"}

        unique_id = uuid.uuid4().hex[:8]

        # 1. Computer Vision Enhancements
        enhanced_filename = f"enh_{unique_id}.jpg"
        enhanced_path = os.path.join(config.RESULTS_DIR, enhanced_filename)
        enhanced_bgr = enhance_image(img_bgr, target_size=(224, 224), save_path=enhanced_path)

        visual_data = {}
        if run_visual_analysis:
            # 2. Instrument Region Segmentation
            seg_results = segment_instrument(img_bgr, save_dir=config.RESULTS_DIR, prefix=f"seg_{unique_id}")

            # 3. Shape, Texture, Structural & HOG Features
            feat_results = extract_all_visual_features(img_bgr, save_dir=config.RESULTS_DIR, prefix=f"feat_{unique_id}")

            visual_data = {
                "segmentation": {
                    "bounding_box": seg_results["bounding_box"],
                    "contour_area": seg_results["contour_area"],
                    "coverage_percent": seg_results["coverage_percent"],
                    "mask_url": f"/static/results/{os.path.basename(seg_results['mask_path'])}",
                    "segmented_url": f"/static/results/{os.path.basename(seg_results['segmented_path'])}",
                    "overlay_url": f"/static/results/{os.path.basename(seg_results['overlay_path'])}"
                },
                "features": {
                    "shape": feat_results["shape"],
                    "texture": feat_results["texture"],
                    "structural": {
                        "edge_pixel_count": feat_results["structural"]["edge_pixel_count"],
                        "edge_density": feat_results["structural"]["edge_density"],
                        "mean_gradient_magnitude": feat_results["structural"]["mean_gradient_magnitude"],
                        "corner_keypoint_count": feat_results["structural"]["corner_keypoint_count"],
                        "edge_url": f"/static/results/{os.path.basename(feat_results['structural']['edge_path'])}",
                        "corner_url": f"/static/results/{os.path.basename(feat_results['structural']['corner_path'])}"
                    },
                    "hog": {
                        "dimension": feat_results["hog"]["hog_descriptor_dimension"],
                        "mean_energy": feat_results["hog"]["mean_gradient_energy"],
                        "hog_url": f"/static/results/{os.path.basename(feat_results['hog']['hog_path'])}"
                    },
                    "color": feat_results["color"]
                }
            }

        # 4. Check if model is trained
        if not self.is_ready():
            if not self._load_model_if_available():
                return {
                    "success": False,
                    "error": "Model not trained. Please train the model before performing instrument recognition.",
                    "visual_data": visual_data,
                    "enhanced_url": f"/static/results/{enhanced_filename}"
                }

        # 5. Deep Learning Classification
        try:
            pil_img = Image.fromarray(cv2.cvtColor(enhanced_bgr, cv2.COLOR_BGR2RGB))

            if self.backend == "onnx" and self.ort_session is not None:
                resized_pil = pil_img.resize((224, 224), Image.BILINEAR)
                arr = np.asarray(resized_pil, dtype=np.float32) / 255.0
                mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
                std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
                arr = (arr - mean) / std
                ort_input = np.transpose(arr, (2, 0, 1))[np.newaxis, ...].astype(np.float32)
                logits = self.ort_session.run(None, {self.ort_input_name: ort_input})[0][0]
                probabilities = _softmax(logits)
            else:
                input_tensor = self.transform(pil_img).unsqueeze(0).to(self.device)
                with torch.no_grad():
                    logits = self.model(input_tensor)
                    probabilities = torch.softmax(logits, dim=1).squeeze(0).cpu().numpy()

            # Top predictions
            topk_indices = np.argsort(probabilities)[::-1][:min(5, len(self.classes))]

            top_predictions = []
            for rank, idx in enumerate(topk_indices):
                cls_name = self.classes[idx]
                prob = float(probabilities[idx])
                top_predictions.append({
                    "rank": rank + 1,
                    "class": cls_name,
                    "confidence": round(prob * 100.0, 2),
                    "probability": round(prob, 4)
                })

            top1 = top_predictions[0]
            confidence = top1["confidence"]

            # Out-of-distribution / uncertain prediction warning
            is_uncertain = (top1["probability"] < config.CONFIDENCE_THRESHOLD)

            return {
                "success": True,
                "predicted_class": top1["class"],
                "confidence": confidence,
                "top3": top_predictions[:3],
                "all_top5": top_predictions,
                "is_uncertain": is_uncertain,
                "uncertainty_note": (
                    "Warning: Low prediction confidence (< 25%). The uploaded image may be ambiguous, "
                    "have heavy occlusion, or be outside known musical instrument classes."
                    if is_uncertain else None
                ),
                "enhanced_url": f"/static/results/{enhanced_filename}",
                "visual_data": visual_data
            }

        except Exception as e:
            return {"success": False, "error": f"Inference execution error: {str(e)}"}

# Global predictor instance
predictor = InstrumentPredictor()
