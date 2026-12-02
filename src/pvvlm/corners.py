"""Image-guided corner refinement for large panel and crack polygons."""
import cv2
import numpy as np


def refine_corners(gray, points, min_side=0):
    """Refine a convex quadrilateral only above the requested short-side length."""
    original = np.asarray(points, np.float32)
    height, width = gray.shape
    if original.shape != (4, 2) or not cv2.isContourConvex(original):
        return points
    if min(cv2.minAreaRect(original)[1]) < min_side:
        return points
    if np.any(original < 4) or np.any(original >= (width - 4, height - 4)):
        return points
    corners = original.copy()
    cv2.cornerSubPix(gray, corners, (3, 3), (-1, -1),
                     (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 12, 0.05))
    offsets = corners - original
    offsets[np.linalg.norm(offsets, axis=1) > 3] = 0
    refined = original + offsets * 0.5
    return refined.tolist() if cv2.isContourConvex(refined) else points
