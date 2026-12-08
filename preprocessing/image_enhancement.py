import os
import cv2
import numpy as np

def resize_and_normalize(image, target_size=(224, 224)):
    """
    Resizes an image to the target size and returns both normalized float representation
    (0.0 to 1.0) and uint8 representation.
    """
    resized = cv2.resize(image, target_size, interpolation=cv2.INTER_AREA)
    normalized = resized.astype(np.float32) / 255.0
    return resized, normalized

def reduce_noise(image, method="bilateral"):
    """
    Applies edge-preserving noise reduction (Bilateral filter) or Gaussian filtering.
    Bilateral filter is preferred as it preserves sharp instrument edges while smoothing surface noise.
    """
    if method == "bilateral":
        return cv2.bilateralFilter(image, d=7, sigmaColor=50, sigmaSpace=50)
    elif method == "gaussian":
        return cv2.GaussianBlur(image, (5, 5), 0)
    else:
        return cv2.medianBlur(image, 5)

def apply_clahe(image, clip_limit=2.5, tile_grid_size=(8, 8)):
    """
    Applies Contrast Limited Adaptive Histogram Equalization (CLAHE).
    Converts image to LAB color space, equalizes the Lightness (L) channel,
    and converts back to BGR to avoid color distortion.
    """
    if len(image.shape) == 2:
        clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_grid_size)
        return clahe.apply(image)
    
    lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_grid_size)
    l_eq = clahe.apply(l)
    lab_eq = cv2.merge((l_eq, a, b))
    return cv2.cvtColor(lab_eq, cv2.COLOR_LAB2BGR)

def enhance_image(image_or_path, target_size=(224, 224), save_path=None):
    """
    Complete enhancement pipeline:
    1. Read / standardize image
    2. Resize to target dimension
    3. Noise reduction via bilateral filter
    4. Contrast enhancement via CLAHE in LAB space
    5. Subtle unsharp masking for structural instrument ridge clarity
    """
    if isinstance(image_or_path, str):
        if not os.path.exists(image_or_path):
            raise FileNotFoundError(f"Image not found at: {image_or_path}")
        img = cv2.imread(image_or_path)
        if img is None:
            raise ValueError(f"Could not read image from: {image_or_path}")
    else:
        img = image_or_path.copy()

    # 1. Resize
    resized, _ = resize_and_normalize(img, target_size)

    # 2. Noise reduction
    denoised = reduce_noise(resized, method="bilateral")

    # 3. CLAHE contrast enhancement
    clahe_enhanced = apply_clahe(denoised, clip_limit=2.2, tile_grid_size=(8, 8))

    # 4. Unsharp masking to accentuate fine instrument details (strings, frets, keys, bells)
    gaussian = cv2.GaussianBlur(clahe_enhanced, (0, 0), 2.0)
    enhanced = cv2.addWeighted(clahe_enhanced, 1.25, gaussian, -0.25, 0)
    enhanced = np.clip(enhanced, 0, 255).astype(np.uint8)

    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        cv2.imwrite(save_path, enhanced)

    return enhanced
