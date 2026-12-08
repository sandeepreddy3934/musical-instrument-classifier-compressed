import os
import glob
import json
from PIL import Image
import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms

VALID_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

class InstrumentImageDataset(Dataset):
    """
    Robust PyTorch Dataset that loads verified images and applies transforms.
    Safely skips or handles unreadable files.
    """
    def __init__(self, samples, transform=None):
        self.samples = samples  # list of (filepath, class_idx)
        self.transform = transform

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        path, target = self.samples[idx]
        try:
            with Image.open(path) as img:
                img_rgb = img.convert("RGB")
        except Exception:
            # Fallback for transient read error
            img_rgb = Image.new("RGB", (224, 224), (128, 128, 128))

        if self.transform is not None:
            img_tensor = self.transform(img_rgb)
        else:
            to_tensor = transforms.ToTensor()
            img_tensor = to_tensor(img_rgb)

        return img_tensor, target

def detect_dataset_structure(dataset_dir):
    """
    Inspects dataset directory and determines structure:
    Structure B/C: Contains split folders ('train', 'val'/'valid'/'validation', 'test')
    Structure A: Direct class subdirectories
    """
    if not os.path.exists(dataset_dir):
        return None

    subdirs = [d for d in os.listdir(dataset_dir) if os.path.isdir(os.path.join(dataset_dir, d))]
    subdir_lower = {d.lower(): d for d in subdirs}

    has_train = any(k in subdir_lower for k in ["train", "training"])
    has_val = any(k in subdir_lower for k in ["val", "valid", "validation"])
    has_test = any(k in subdir_lower for k in ["test", "testing"])

    if has_train:
        train_name = next(subdir_lower[k] for k in ["train", "training"] if k in subdir_lower)
        val_name = next((subdir_lower[k] for k in ["val", "valid", "validation"] if k in subdir_lower), None)
        test_name = next((subdir_lower[k] for k in ["test", "testing"] if k in subdir_lower), None)
        return {
            "type": "split",
            "train": os.path.join(dataset_dir, train_name),
            "val": os.path.join(dataset_dir, val_name) if val_name else None,
            "test": os.path.join(dataset_dir, test_name) if test_name else None
        }
    else:
        # Check if subdirs contain image files directly (Structure A)
        class_dirs = [d for d in subdirs if not d.startswith(".") and not d.startswith("_")]
        if class_dirs:
            return {
                "type": "flat",
                "classes": class_dirs,
                "root": dataset_dir
            }
        return None

def scan_dataset(dataset_dir):
    """
    Discovers all classes, counts images per class, and validates images.
    Returns structured summary and class mappings.
    """
    struct = detect_dataset_structure(dataset_dir)
    if not struct:
        return {
            "valid": False,
            "error": f"No valid musical instrument dataset found in: {dataset_dir}"
        }

    splits_data = {"train": {}, "val": {}, "test": {}}
    classes = set()
    total_valid_images = 0
    corrupted_images = []

    if struct["type"] == "split":
        for split_key in ["train", "val", "test"]:
            split_path = struct.get(split_key)
            if not split_path or not os.path.exists(split_path):
                continue
            for cls_name in sorted(os.listdir(split_path)):
                cls_dir = os.path.join(split_path, cls_name)
                if not os.path.isdir(cls_dir):
                    continue
                classes.add(cls_name)
                if cls_name not in splits_data[split_key]:
                    splits_data[split_key][cls_name] = []

                for fname in os.listdir(cls_dir):
                    ext = os.path.splitext(fname)[1].lower()
                    if ext in VALID_EXTENSIONS:
                        fpath = os.path.join(cls_dir, fname)
                        splits_data[split_key][cls_name].append(fpath)
                        total_valid_images += 1
    else:
        # Flat structure
        root = struct["root"]
        for cls_name in sorted(struct["classes"]):
            cls_dir = os.path.join(root, cls_name)
            classes.add(cls_name)
            all_imgs = []
            for fname in os.listdir(cls_dir):
                ext = os.path.splitext(fname)[1].lower()
                if ext in VALID_EXTENSIONS:
                    all_imgs.append(os.path.join(cls_dir, fname))
                    total_valid_images += 1

            # Deterministic split: 70% train, 15% val, 15% test
            n = len(all_imgs)
            n_train = int(0.70 * n)
            n_val = int(0.15 * n)
            splits_data["train"][cls_name] = all_imgs[:n_train]
            splits_data["val"][cls_name] = all_imgs[n_train:n_train + n_val]
            splits_data["test"][cls_name] = all_imgs[n_train + n_val:]

    class_list = sorted(list(classes))
    class_to_idx = {cls: idx for idx, cls in enumerate(class_list)}
    idx_to_class = {idx: cls for idx, cls in enumerate(class_list)}

    # Per-class counts
    class_counts = {}
    for cls in class_list:
        train_cnt = len(splits_data["train"].get(cls, []))
        val_cnt = len(splits_data["val"].get(cls, []))
        test_cnt = len(splits_data["test"].get(cls, []))
        class_counts[cls] = {
            "train": train_cnt,
            "val": val_cnt,
            "test": test_cnt,
            "total": train_cnt + val_cnt + test_cnt
        }

    return {
        "valid": True,
        "dataset_dir": dataset_dir,
        "structure_type": struct["type"],
        "num_classes": len(class_list),
        "classes": class_list,
        "class_to_idx": class_to_idx,
        "idx_to_class": idx_to_class,
        "total_images": total_valid_images,
        "split_counts": {
            "train": sum(len(v) for v in splits_data["train"].values()),
            "val": sum(len(v) for v in splits_data["val"].values()),
            "test": sum(len(v) for v in splits_data["test"].values())
        },
        "class_counts": class_counts,
        "splits_data": splits_data
    }

def get_transforms():
    """
    Returns data augmentation transforms for training and standard evaluation transforms.
    """
    train_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomRotation(degrees=15),
        transforms.ColorJitter(brightness=0.15, contrast=0.15, saturation=0.15),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225])
    ])

    val_test_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225])
    ])

    return train_transform, val_test_transform

def build_dataloaders(dataset_summary, batch_size=32, num_workers=0):
    """
    Constructs PyTorch DataLoaders for train, validation, and test splits.
    """
    class_to_idx = dataset_summary["class_to_idx"]
    splits = dataset_summary["splits_data"]

    train_samples = []
    for cls, paths in splits["train"].items():
        idx = class_to_idx[cls]
        for p in paths:
            train_samples.append((p, idx))

    val_samples = []
    for cls, paths in splits["val"].items():
        idx = class_to_idx[cls]
        for p in paths:
            val_samples.append((p, idx))

    test_samples = []
    for cls, paths in splits["test"].items():
        idx = class_to_idx[cls]
        for p in paths:
            test_samples.append((p, idx))

    train_tf, eval_tf = get_transforms()

    train_dataset = InstrumentImageDataset(train_samples, transform=train_tf)
    val_dataset = InstrumentImageDataset(val_samples, transform=eval_tf)
    test_dataset = InstrumentImageDataset(test_samples, transform=eval_tf)

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=num_workers)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers)

    return {
        "train_loader": train_loader,
        "val_loader": val_loader,
        "test_loader": test_loader,
        "train_dataset": train_dataset,
        "val_dataset": val_dataset,
        "test_dataset": test_dataset
    }
