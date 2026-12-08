import os
import cv2
import numpy as np

def segment_instrument(image_or_path, save_dir=None, prefix="seg"):
    """
    Performs instrument region segmentation using classical computer vision techniques:
    1. Grayscale conversion & Gaussian smoothing
    2. Adaptive / Otsu multi-level thresholding to isolate instrument silhouette
    3. Morphological operations (opening/closing) to consolidate the body & fill interior cavities
    4. Contour detection & selection of the primary instrument contour
    5. Bounding box & Convex hull computation
    6. Mask generation & Segmented foreground extraction
    
    Returns a dictionary of result paths and metadata:
    - mask_path
    - segmented_path (instrument isolated on neutral dark background)
    - contour_overlay_path (original image with contour, bounding box, and convex hull)
    - bounding_box: [x, y, w, h]
    - contour_area: float
    - instrument_coverage_percent: float
    """
    if isinstance(image_or_path, str):
        img = cv2.imread(image_or_path)
    else:
        img = image_or_path.copy()

    if img is None:
        raise ValueError("Invalid image input for segmentation")

    h, w = img.shape[:2]
    total_area = h * w

    # Step 1: Grayscale & Blur
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)

    # Step 2: Adaptive & Otsu Thresholding
    # Combine Otsu with morphological gradient to capture both dark-on-light and light-on-dark instruments
    _, otsu_thresh = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    
    # Compute edge gradient to avoid missing edges of low contrast instruments
    grad_x = cv2.Sobel(blurred, cv2.CV_32F, 1, 0, ksize=3)
    grad_y = cv2.Sobel(blurred, cv2.CV_32F, 0, 1, ksize=3)
    grad_mag = cv2.magnitude(grad_x, grad_y)
    grad_norm = cv2.normalize(grad_mag, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    _, edge_thresh = cv2.threshold(grad_norm, 30, 255, cv2.THRESH_BINARY)

    combined_binary = cv2.bitwise_or(otsu_thresh, edge_thresh)

    # Step 3: Morphological Consolidation
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    closed = cv2.morphologyEx(combined_binary, cv2.MORPH_CLOSE, kernel, iterations=2)
    opened = cv2.morphologyEx(closed, cv2.MORPH_OPEN, kernel, iterations=1)

    # Step 4: Contour Extraction & Selection
    contours, _ = cv2.findContours(opened, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    primary_contour = None
    max_area = 0
    bounding_box = [0, 0, w, h]
    convex_hull = None

    if contours:
        # Filter small noise contours (< 1% of total image area)
        valid_contours = [c for c in contours if cv2.contourArea(c) > 0.005 * total_area]
        if valid_contours:
            primary_contour = max(valid_contours, key=cv2.contourArea)
            max_area = cv2.contourArea(primary_contour)
            x, y, bw, bh = cv2.boundingRect(primary_contour)
            bounding_box = [int(x), int(y), int(bw), int(bh)]
            convex_hull = cv2.convexHull(primary_contour)
        else:
            primary_contour = max(contours, key=cv2.contourArea)
            max_area = cv2.contourArea(primary_contour)
            x, y, bw, bh = cv2.boundingRect(primary_contour)
            bounding_box = [int(x), int(y), int(bw), int(bh)]
            convex_hull = cv2.convexHull(primary_contour)

    # Step 5: Mask Creation
    instrument_mask = np.zeros((h, w), dtype=np.uint8)
    if primary_contour is not None:
        cv2.drawContours(instrument_mask, [primary_contour], -1, 255, thickness=-1)
        if convex_hull is not None:
            # Smooth out jagged boundaries using hull blending
            hull_mask = np.zeros((h, w), dtype=np.uint8)
            cv2.drawContours(hull_mask, [convex_hull], -1, 255, thickness=-1)
            instrument_mask = cv2.bitwise_or(instrument_mask, cv2.bitwise_and(opened, hull_mask))

    # Fallback if mask is practically empty: use adaptive threshold
    if cv2.countNonZero(instrument_mask) < 0.02 * total_area:
        instrument_mask = opened

    # Segmented foreground extraction
    masked_foreground = cv2.bitwise_and(img, img, mask=instrument_mask)

    # Visualization overlay with contours, bounding box, and hull
    overlay = img.copy()
    if primary_contour is not None:
        # Green contour line
        cv2.drawContours(overlay, [primary_contour], -1, (46, 204, 113), 2)
        # Blue bounding box
        bx, by, bw, bh = bounding_box
        cv2.rectangle(overlay, (bx, by), (bx + bw, by + bh), (52, 152, 219), 2)
        # Cyan convex hull
        if convex_hull is not None:
            cv2.drawContours(overlay, [convex_hull], -1, (241, 196, 15), 1, cv2.LINE_AA)

    coverage_percent = round((float(cv2.countNonZero(instrument_mask)) / total_area) * 100.0, 2)

    results = {
        "bounding_box": bounding_box,
        "contour_area": float(max_area),
        "coverage_percent": coverage_percent,
        "mask": instrument_mask,
        "segmented_foreground": masked_foreground,
        "overlay": overlay
    }

    if save_dir:
        os.makedirs(save_dir, exist_ok=True)
        mask_path = os.path.join(save_dir, f"{prefix}_mask.jpg")
        seg_path = os.path.join(save_dir, f"{prefix}_segmented.jpg")
        overlay_path = os.path.join(save_dir, f"{prefix}_overlay.jpg")
        cv2.imwrite(mask_path, instrument_mask)
        cv2.imwrite(seg_path, masked_foreground)
        cv2.imwrite(overlay_path, overlay)
        results["mask_path"] = mask_path
        results["segmented_path"] = seg_path
        results["overlay_path"] = overlay_path

    return results
