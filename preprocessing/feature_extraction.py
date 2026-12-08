import os
import cv2
import numpy as np

def compute_glcm_features(gray_img, levels=16):
    """
    Computes Gray-Level Co-occurrence Matrix (GLCM) texture descriptors:
    - Contrast
    - Dissimilarity
    - Homogeneity
    - Energy (Angular Second Moment)
    - Correlation
    - Entropy
    Uses quantized intensity levels for fast, robust texture analysis.
    """
    # Quantize grayscale image to specified levels
    quantized = (gray_img // (256 // levels)).astype(np.int32)
    h, w = quantized.shape

    # 4 directional offsets: 0 deg (horizontal), 45 deg, 90 deg (vertical), 135 deg
    offsets = [(0, 1), (-1, 1), (-1, 0), (-1, -1)]
    glcm_sum = np.zeros((levels, levels), dtype=np.float64)

    for dy, dx in offsets:
        # Source and destination slices
        if dy == 0:
            src = quantized[:, :-dx]
            dst = quantized[:, dx:]
        elif dy == -1 and dx == 1:
            src = quantized[1:, :-1]
            dst = quantized[:-1, 1:]
        elif dy == -1 and dx == 0:
            src = quantized[1:, :]
            dst = quantized[:-1, :]
        elif dy == -1 and dx == -1:
            src = quantized[1:, 1:]
            dst = quantized[:-1, :-1]

        # Accumulate co-occurrences
        for i in range(levels):
            mask_i = (src == i)
            if not np.any(mask_i):
                continue
            for j in range(levels):
                count = np.sum(dst[mask_i] == j)
                glcm_sum[i, j] += count
                glcm_sum[j, i] += count  # Symmetrical GLCM

    # Normalize to probability distribution
    total = np.sum(glcm_sum)
    if total > 0:
        p = glcm_sum / total
    else:
        p = np.ones((levels, levels)) / (levels * levels)

    i_indices, j_indices = np.indices((levels, levels))
    diff = i_indices - j_indices

    # 1. Contrast: measures local variations
    contrast = float(np.sum(p * (diff ** 2)))

    # 2. Dissimilarity
    dissimilarity = float(np.sum(p * np.abs(diff)))

    # 3. Homogeneity: measures closeness of element distribution to GLCM diagonal
    homogeneity = float(np.sum(p / (1.0 + diff ** 2)))

    # 4. Energy: uniformity of texture
    energy = float(np.sqrt(np.sum(p ** 2)))

    # 5. Correlation: linear dependency of gray levels
    mean_i = np.sum(i_indices * p)
    mean_j = np.sum(j_indices * p)
    std_i = np.sqrt(np.sum(((i_indices - mean_i) ** 2) * p))
    std_j = np.sqrt(np.sum(((j_indices - mean_j) ** 2) * p))
    if std_i * std_j > 1e-6:
        correlation = float(np.sum((i_indices - mean_i) * (j_indices - mean_j) * p) / (std_i * std_j))
    else:
        correlation = 0.0

    # 6. Entropy: measure of randomness / complexity
    p_safe = p[p > 0]
    entropy = float(-np.sum(p_safe * np.log2(p_safe)))

    return {
        "contrast": round(contrast, 4),
        "dissimilarity": round(dissimilarity, 4),
        "homogeneity": round(homogeneity, 4),
        "energy": round(energy, 4),
        "correlation": round(correlation, 4),
        "entropy": round(entropy, 4)
    }

def extract_shape_features(contour, total_image_area):
    """
    Extracts geometric and morphometric shape descriptors from primary contour.
    """
    if contour is None or len(contour) < 5:
        return {
            "area": 0.0,
            "perimeter": 0.0,
            "circularity": 0.0,
            "aspect_ratio": 1.0,
            "extent": 0.0,
            "solidity": 0.0
        }

    area = cv2.contourArea(contour)
    perimeter = cv2.arcLength(contour, True)

    # Circularity (compactness): 4 * pi * Area / Perimeter^2 (1.0 for perfect circle)
    circularity = (4.0 * np.pi * area / (perimeter ** 2)) if perimeter > 0 else 0.0

    # Bounding Box Extent
    x, y, w, h = cv2.boundingRect(contour)
    rect_area = w * h
    extent = (area / rect_area) if rect_area > 0 else 0.0
    aspect_ratio = (w / float(h)) if h > 0 else 1.0

    # Convex Hull Solidity
    hull = cv2.convexHull(contour)
    hull_area = cv2.contourArea(hull)
    solidity = (area / hull_area) if hull_area > 0 else 0.0

    return {
        "area": round(float(area), 2),
        "perimeter": round(float(perimeter), 2),
        "circularity": round(float(circularity), 4),
        "aspect_ratio": round(float(aspect_ratio), 4),
        "extent": round(float(extent), 4),
        "solidity": round(float(solidity), 4)
    }

def extract_structural_features(img_gray, save_dir=None, prefix="feat"):
    """
    Extracts structural edge & keypoint features using Canny, Sobel, and Harris corner detector.
    """
    h, w = img_gray.shape

    # 1. Canny edge detection
    edges = cv2.Canny(img_gray, threshold1=50, threshold2=150)
    edge_pixel_count = cv2.countNonZero(edges)
    edge_density = float(edge_pixel_count) / (h * w)

    # 2. Sobel Gradients
    sobel_x = cv2.Sobel(img_gray, cv2.CV_64F, 1, 0, ksize=3)
    sobel_y = cv2.Sobel(img_gray, cv2.CV_64F, 0, 1, ksize=3)
    gradient_magnitude = np.sqrt(sobel_x**2 + sobel_y**2)
    mean_gradient = float(np.mean(gradient_magnitude))

    # 3. Harris Corner Keypoints
    corners = cv2.cornerHarris(np.float32(img_gray), blockSize=2, ksize=3, k=0.04)
    corners_norm = cv2.dilate(corners, None)
    corner_count = int(np.sum(corners_norm > 0.01 * corners_norm.max()))

    # Edge visualization color map
    edge_vis = cv2.applyColorMap(edges, cv2.COLORMAP_MAGMA)

    # Corner visualization
    corner_vis = cv2.cvtColor(img_gray, cv2.COLOR_GRAY2BGR)
    corner_vis[corners_norm > 0.01 * corners_norm.max()] = [0, 0, 255]

    results = {
        "edge_pixel_count": int(edge_pixel_count),
        "edge_density": round(edge_density, 4),
        "mean_gradient_magnitude": round(mean_gradient, 2),
        "corner_keypoint_count": corner_count
    }

    if save_dir:
        os.makedirs(save_dir, exist_ok=True)
        edge_path = os.path.join(save_dir, f"{prefix}_edges.jpg")
        corner_path = os.path.join(save_dir, f"{prefix}_corners.jpg")
        cv2.imwrite(edge_path, edge_vis)
        cv2.imwrite(corner_path, corner_vis)
        results["edge_path"] = edge_path
        results["corner_path"] = corner_path

    return results

def compute_hog_features(img_gray, save_dir=None, prefix="feat"):
    """
    Computes Histogram of Oriented Gradients (HOG) descriptor using OpenCV.
    Visualizes gradient orientation cells across the instrument image.
    """
    target_size = (128, 128)
    resized_gray = cv2.resize(img_gray, target_size, interpolation=cv2.INTER_AREA)

    win_size = (128, 128)
    block_size = (16, 16)
    block_stride = (8, 8)
    cell_size = (8, 8)
    nbins = 9

    hog = cv2.HOGDescriptor(win_size, block_size, block_stride, cell_size, nbins)
    hog_features = hog.compute(resized_gray)

    # Render HOG visualization map
    gx = cv2.Sobel(resized_gray, cv2.CV_32F, 1, 0, ksize=1)
    gy = cv2.Sobel(resized_gray, cv2.CV_32F, 0, 1, ksize=1)
    mag, ang = cv2.cartToPolar(gx, gy, angleInDegrees=True)

    hog_vis = np.zeros((128, 128, 3), dtype=np.uint8)
    cell_h, cell_w = 8, 8
    num_cells_y = 128 // cell_h
    num_cells_x = 128 // cell_w

    for cy in range(num_cells_y):
        for cx in range(num_cells_x):
            y_start = cy * cell_h
            x_start = cx * cell_w
            cell_mag = mag[y_start:y_start+cell_h, x_start:x_start+cell_w]
            cell_ang = ang[y_start:y_start+cell_h, x_start:x_start+cell_w]
            
            avg_mag = np.mean(cell_mag)
            avg_ang = np.mean(cell_ang) * (np.pi / 180.0)

            if avg_mag > 5:
                # Draw small orientation vector line for cell center
                center_x = x_start + cell_w // 2
                center_y = y_start + cell_h // 2
                dx = int(3 * np.cos(avg_ang))
                dy = int(3 * np.sin(avg_ang))
                cv2.line(hog_vis, (center_x - dx, center_y - dy), (center_x + dx, center_y + dy), (0, 255, 255), 1)

    # Resize visualization back to standard 224x224 for clean display
    hog_vis_large = cv2.resize(hog_vis, (224, 224), interpolation=cv2.INTER_NEAREST)

    results = {
        "hog_descriptor_dimension": int(len(hog_features)) if hog_features is not None else 0,
        "mean_gradient_energy": round(float(np.mean(hog_features)), 4) if hog_features is not None else 0.0
    }

    if save_dir:
        os.makedirs(save_dir, exist_ok=True)
        hog_path = os.path.join(save_dir, f"{prefix}_hog.jpg")
        cv2.imwrite(hog_path, hog_vis_large)
        results["hog_path"] = hog_path

    return results

def extract_all_visual_features(image_or_path, save_dir=None, prefix="feat"):
    """
    Extracts combined shape, texture, structural and HOG features for the instrument.
    Returns comprehensive feature dictionary with analysis metrics and generated visualization images.
    """
    if isinstance(image_or_path, str):
        img = cv2.imread(image_or_path)
    else:
        img = image_or_path.copy()

    if img is None:
        raise ValueError("Invalid image input for visual feature extraction")

    h, w = img.shape[:2]
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    # 1. Texture Features via GLCM
    texture_features = compute_glcm_features(gray)

    # 2. Shape Features via Contour
    _, thresh = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    primary_contour = max(contours, key=cv2.contourArea) if contours else None
    shape_features = extract_shape_features(primary_contour, h * w)

    # 3. Structural & Edge Features
    structural_features = extract_structural_features(gray, save_dir=save_dir, prefix=prefix)

    # 4. HOG Features
    hog_features = compute_hog_features(gray, save_dir=save_dir, prefix=prefix)

    # 5. Color Moment Statistics
    b, g, r = cv2.split(img)
    color_features = {
        "mean_red": round(float(np.mean(r)), 1),
        "mean_green": round(float(np.mean(g)), 1),
        "mean_blue": round(float(np.mean(b)), 1),
        "std_red": round(float(np.std(r)), 1),
        "std_green": round(float(np.std(g)), 1),
        "std_blue": round(float(np.std(b)), 1)
    }

    return {
        "shape": shape_features,
        "texture": texture_features,
        "structural": structural_features,
        "hog": hog_features,
        "color": color_features
    }
