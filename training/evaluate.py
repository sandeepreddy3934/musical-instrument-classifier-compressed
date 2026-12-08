import os
import json
import torch
import numpy as np
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, confusion_matrix
import config
from training.dataset_loader import scan_dataset, build_dataloaders
from training.model import build_model

def evaluate_model(model=None, test_loader=None, class_list=None, device=None, save_path=None):
    """
    Evaluates trained PyTorch model on test dataset.
    Computes overall accuracy, top-3 accuracy, macro/weighted precision/recall/F1,
    per-class classification breakdown, and confusion matrix.
    Saves comprehensive metrics to JSON.
    """
    if device is None:
        device = config.DEVICE

    # If model is not passed directly, load best saved model
    if model is None:
        if not os.path.exists(config.BEST_MODEL_PATH) or not os.path.exists(config.LABELS_PATH):
            raise FileNotFoundError("Trained model or labels.json not found. Please train model first.")

        with open(config.LABELS_PATH, "r") as f:
            labels_data = json.load(f)
        class_list = labels_data["classes"]
        num_classes = len(class_list)

        model = build_model(num_classes=num_classes, pretrained_weights_path=None, freeze_backbone=False, device=device)
        checkpoint = torch.load(config.BEST_MODEL_PATH, map_location=device)
        if "model_state_dict" in checkpoint:
            model.load_state_dict(checkpoint["model_state_dict"])
        else:
            model.load_state_dict(checkpoint)

    if test_loader is None:
        summary = scan_dataset(config.DATASET_DIR)
        loaders = build_dataloaders(summary, batch_size=config.BATCH_SIZE, num_workers=0)
        test_loader = loaders["test_loader"]
        class_list = summary["classes"]

    model.eval()
    all_preds = []
    all_targets = []
    top3_correct = 0
    total_samples = 0

    with torch.no_grad():
        for inputs, targets in test_loader:
            inputs = inputs.to(device)
            targets = targets.to(device)

            outputs = model(inputs)
            probs = torch.softmax(outputs, dim=1)

            # Top-1
            _, preds = torch.max(probs, 1)

            # Top-3
            _, top3_indices = torch.topk(probs, k=min(3, probs.shape[1]), dim=1)
            for i in range(targets.size(0)):
                if targets[i] in top3_indices[i]:
                    top3_correct += 1

            all_preds.extend(preds.cpu().numpy().tolist())
            all_targets.extend(targets.cpu().numpy().tolist())
            total_samples += targets.size(0)

    all_preds = np.array(all_preds)
    all_targets = np.array(all_targets)

    # Core overall metrics
    test_acc = float(accuracy_score(all_targets, all_preds))
    top3_acc = float(top3_correct / total_samples) if total_samples > 0 else 0.0

    prec_macro, rec_macro, f1_macro, _ = precision_recall_fscore_support(
        all_targets, all_preds, average="macro", zero_division=0
    )
    prec_weighted, rec_weighted, f1_weighted, _ = precision_recall_fscore_support(
        all_targets, all_preds, average="weighted", zero_division=0
    )

    # Per-class metrics
    p_class, r_class, f1_class, support_class = precision_recall_fscore_support(
        all_targets, all_preds, labels=list(range(len(class_list))), zero_division=0
    )

    per_class_metrics = {}
    for idx, cls_name in enumerate(class_list):
        per_class_metrics[cls_name] = {
            "class_index": idx,
            "precision": round(float(p_class[idx]), 4),
            "recall": round(float(r_class[idx]), 4),
            "f1_score": round(float(f1_class[idx]), 4),
            "support": int(support_class[idx])
        }

    # Confusion matrix
    cm = confusion_matrix(all_targets, all_preds, labels=list(range(len(class_list))))
    cm_list = cm.tolist()

    results = {
        "overall": {
            "test_accuracy": round(test_acc * 100.0, 2),
            "top3_accuracy": round(top3_acc * 100.0, 2),
            "precision_macro": round(float(prec_macro) * 100.0, 2),
            "recall_macro": round(float(rec_macro) * 100.0, 2),
            "f1_macro": round(float(f1_macro) * 100.0, 2),
            "precision_weighted": round(float(prec_weighted) * 100.0, 2),
            "recall_weighted": round(float(rec_weighted) * 100.0, 2),
            "f1_weighted": round(float(f1_weighted) * 100.0, 2),
            "total_test_samples": int(total_samples)
        },
        "classes": class_list,
        "per_class": per_class_metrics,
        "confusion_matrix": cm_list
    }

    out_file = save_path or config.EVALUATION_PATH
    os.makedirs(os.path.dirname(out_file), exist_ok=True)
    with open(out_file, "w") as f:
        json.dump(results, f, indent=2)

    print(f"[Evaluation] Completed. Test Accuracy: {results['overall']['test_accuracy']}%")
    return results

if __name__ == "__main__":
    evaluate_model()
