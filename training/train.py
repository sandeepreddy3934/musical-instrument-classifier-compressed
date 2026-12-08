import os
import time
import json
import threading
import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim.lr_scheduler import ReduceLROnPlateau
import config
from training.dataset_loader import scan_dataset, build_dataloaders
from training.model import build_model
from training.evaluate import evaluate_model

class TrainingManager:
    """
    Singleton thread-safe background manager for training deep learning models.
    Provides live status reporting for frontend progress bars and charts.
    """
    _instance = None
    _lock = threading.Lock()

    def __new__(cls):
        with cls._lock:
            if cls._instance is None:
                cls._instance = super().__new__(cls)
                cls._instance._init_state()
            return cls._instance

    def _init_state(self):
        self.is_training = False
        self.stop_requested = False
        self.current_epoch = 0
        self.total_epochs = 0
        self.current_batch = 0
        self.total_batches = 0
        self.current_loss = 0.0
        self.train_acc = 0.0
        self.val_loss = 0.0
        self.val_acc = 0.0
        self.best_val_acc = 0.0
        self.status_message = "Idle. Ready to train."
        self.history = {
            "epochs": [],
            "train_loss": [],
            "val_loss": [],
            "train_acc": [],
            "val_acc": []
        }
        self.thread = None
        self.device = config.DEVICE

        # Load existing history if present
        if os.path.exists(config.HISTORY_PATH):
            try:
                with open(config.HISTORY_PATH, "r") as f:
                    self.history = json.load(f)
                    if self.history["epochs"]:
                        self.best_val_acc = max(self.history["val_acc"], default=0.0)
            except Exception:
                pass

    def get_status(self):
        """Returns thread-safe snapshot of training metrics for API."""
        with self._lock:
            progress_percent = 0.0
            if self.total_epochs > 0:
                epoch_fraction = (self.current_batch / max(1, self.total_batches))
                progress_percent = min(100.0, round(((self.current_epoch - 1 + epoch_fraction) / self.total_epochs) * 100.0, 1))

            return {
                "is_training": self.is_training,
                "current_epoch": self.current_epoch,
                "total_epochs": self.total_epochs,
                "current_batch": self.current_batch,
                "total_batches": self.total_batches,
                "progress_percent": progress_percent,
                "current_loss": round(self.current_loss, 4),
                "train_acc": round(self.train_acc, 2),
                "val_loss": round(self.val_loss, 4),
                "val_acc": round(self.val_acc, 2),
                "best_val_acc": round(self.best_val_acc, 2),
                "status_message": self.status_message,
                "device": str(self.device),
                "history": self.history
            }

    def start_training(self, epochs=5, lr=0.001, batch_size=32, resume=False):
        """Starts asynchronous background training."""
        with self._lock:
            if self.is_training:
                return False, "Training is already in progress."

            self.is_training = True
            self.stop_requested = False
            self.current_epoch = 0
            self.total_epochs = epochs
            self.status_message = "Initializing dataset and model architecture..."

            if not resume:
                self.history = {
                    "epochs": [],
                    "train_loss": [],
                    "val_loss": [],
                    "train_acc": [],
                    "val_acc": []
                }
                self.best_val_acc = 0.0

            self.thread = threading.Thread(
                target=self._run_training_loop,
                args=(epochs, lr, batch_size, resume),
                daemon=True
            )
            self.thread.start()
            return True, "Training started successfully."

    def stop_training(self):
        """Requests graceful termination of training loop."""
        with self._lock:
            if not self.is_training:
                return False, "No active training process."
            self.stop_requested = True
            self.status_message = "Stopping training after current batch completes..."
            return True, "Stop request sent."

    def _run_training_loop(self, epochs, lr, batch_size, resume):
        """Background worker thread executing PyTorch training loop."""
        try:
            print("[TrainWorker] Scanning dataset...")
            summary = scan_dataset(config.DATASET_DIR)
            if not summary["valid"]:
                with self._lock:
                    self.is_training = False
                    self.status_message = f"Dataset Error: {summary.get('error')}"
                return

            num_classes = summary["num_classes"]
            class_list = summary["classes"]

            # Save labels.json immediately
            labels_info = {
                "num_classes": num_classes,
                "classes": class_list,
                "class_to_idx": summary["class_to_idx"],
                "idx_to_class": summary["idx_to_class"]
            }
            with open(config.LABELS_PATH, "w") as f:
                json.dump(labels_info, f, indent=2)

            # Build PyTorch DataLoaders
            loaders = build_dataloaders(summary, batch_size=batch_size, num_workers=0)
            train_loader = loaders["train_loader"]
            val_loader = loaders["val_loader"]
            test_loader = loaders["test_loader"]

            with self._lock:
                self.total_batches = len(train_loader)
                self.status_message = f"Building MobileNetV2 with {num_classes} classes on {self.device}..."

            # Instantiate model
            model = build_model(
                num_classes=num_classes,
                pretrained_weights_path=config.PRETRAINED_MODEL_PATH,
                freeze_backbone=True,
                device=self.device
            )

            # Optimizers & Loss
            criterion = nn.CrossEntropyLoss()
            optimizer = optim.AdamW(filter(lambda p: p.requires_grad, model.parameters()), lr=lr, weight_decay=1e-4)
            scheduler = ReduceLROnPlateau(optimizer, mode="max", factor=0.5, patience=1)

            start_epoch = 1
            if resume and os.path.exists(config.LAST_CHECKPOINT_PATH):
                try:
                    checkpoint = torch.load(config.LAST_CHECKPOINT_PATH, map_location=self.device)
                    model.load_state_dict(checkpoint["model_state_dict"])
                    optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
                    start_epoch = checkpoint.get("epoch", 0) + 1
                    self.best_val_acc = checkpoint.get("best_val_acc", 0.0)
                    print(f"[TrainWorker] Resumed from epoch {start_epoch}")
                except Exception as e:
                    print(f"[TrainWorker] Resume failed, starting fresh: {e}")

            patience_counter = 0

            for epoch in range(start_epoch, epochs + 1):
                if self.stop_requested:
                    print("[TrainWorker] Stopping early on user request.")
                    break

                with self._lock:
                    self.current_epoch = epoch
                    self.current_batch = 0
                    self.status_message = f"Epoch {epoch}/{epochs}: Training batches..."

                model.train()
                running_loss = 0.0
                correct_train = 0
                total_train = 0

                epoch_start_time = time.time()

                for batch_idx, (inputs, targets) in enumerate(train_loader):
                    if self.stop_requested:
                        break

                    inputs = inputs.to(self.device)
                    targets = targets.to(self.device)

                    optimizer.zero_grad()
                    outputs = model(inputs)
                    loss = criterion(outputs, targets)
                    loss.backward()
                    optimizer.step()

                    running_loss += loss.item() * inputs.size(0)
                    _, predicted = outputs.max(1)
                    total_train += targets.size(0)
                    correct_train += predicted.eq(targets).sum().item()

                    # Update batch progress
                    if batch_idx % 5 == 0 or batch_idx == len(train_loader) - 1:
                        with self._lock:
                            self.current_batch = batch_idx + 1
                            self.current_loss = loss.item()
                            self.train_acc = (100.0 * correct_train / total_train) if total_train > 0 else 0.0

                if self.stop_requested:
                    break

                epoch_train_loss = running_loss / total_train if total_train > 0 else 0.0
                epoch_train_acc = 100.0 * correct_train / total_train if total_train > 0 else 0.0

                # Validation phase
                with self._lock:
                    self.status_message = f"Epoch {epoch}/{epochs}: Evaluating validation split..."

                model.eval()
                val_loss_total = 0.0
                val_correct = 0
                val_total = 0

                with torch.no_grad():
                    for inputs, targets in val_loader:
                        inputs = inputs.to(self.device)
                        targets = targets.to(self.device)
                        outputs = model(inputs)
                        loss = criterion(outputs, targets)

                        val_loss_total += loss.item() * inputs.size(0)
                        _, predicted = outputs.max(1)
                        val_total += targets.size(0)
                        val_correct += predicted.eq(targets).sum().item()

                epoch_val_loss = val_loss_total / val_total if val_total > 0 else 0.0
                epoch_val_acc = 100.0 * val_correct / val_total if val_total > 0 else 0.0

                scheduler.step(epoch_val_acc)

                epoch_time = time.time() - epoch_start_time
                print(f"[TrainWorker] Epoch {epoch}/{epochs} ({round(epoch_time, 1)}s) - "
                      f"Train Loss: {epoch_train_loss:.4f}, Train Acc: {epoch_train_acc:.2f}% | "
                      f"Val Loss: {epoch_val_loss:.4f}, Val Acc: {epoch_val_acc:.2f}%")

                with self._lock:
                    self.train_acc = epoch_train_acc
                    self.val_loss = epoch_val_loss
                    self.val_acc = epoch_val_acc
                    self.history["epochs"].append(epoch)
                    self.history["train_loss"].append(round(epoch_train_loss, 4))
                    self.history["val_loss"].append(round(epoch_val_loss, 4))
                    self.history["train_acc"].append(round(epoch_train_acc, 2))
                    self.history["val_acc"].append(round(epoch_val_acc, 2))

                # Save history to disk
                with open(config.HISTORY_PATH, "w") as f:
                    json.dump(self.history, f, indent=2)

                # Save last checkpoint
                torch.save({
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "best_val_acc": self.best_val_acc,
                    "history": self.history
                }, config.LAST_CHECKPOINT_PATH)

                # Check if best model
                if epoch_val_acc > self.best_val_acc:
                    self.best_val_acc = epoch_val_acc
                    patience_counter = 0
                    torch.save({
                        "model_state_dict": model.state_dict(),
                        "classes": class_list,
                        "num_classes": num_classes,
                        "best_val_acc": epoch_val_acc,
                        "epoch": epoch
                    }, config.BEST_MODEL_PATH)
                    print(f"[TrainWorker] New best model saved with Val Acc: {epoch_val_acc:.2f}%")
                else:
                    patience_counter += 1
                    if patience_counter >= config.EARLY_STOPPING_PATIENCE:
                        print(f"[TrainWorker] Early stopping triggered after {patience_counter} epochs without improvement.")
                        break

            # If best_model.pth was never saved (e.g. 1 epoch), save current model
            if not os.path.exists(config.BEST_MODEL_PATH):
                torch.save({
                    "model_state_dict": model.state_dict(),
                    "classes": class_list,
                    "num_classes": num_classes,
                    "best_val_acc": self.val_acc,
                    "epoch": self.current_epoch
                }, config.BEST_MODEL_PATH)

            # Trigger final test set evaluation
            with self._lock:
                self.status_message = "Training completed! Running final test set evaluation..."

            print("[TrainWorker] Performing test set evaluation...")
            eval_results = evaluate_model(
                model=model,
                test_loader=test_loader,
                class_list=class_list,
                device=self.device,
                save_path=config.EVALUATION_PATH
            )

            with self._lock:
                self.is_training = False
                final_acc = eval_results["overall"]["test_accuracy"]
                self.status_message = f"Completed successfully! Test Accuracy: {final_acc}%"

        except Exception as e:
            import traceback
            traceback.print_exc()
            with self._lock:
                self.is_training = False
                self.status_message = f"Error during training: {str(e)}"

# Global singleton
training_manager = TrainingManager()
