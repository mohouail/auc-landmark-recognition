"""Panorama stitching (step 5).  Owner: ME

How it works:
1. Neighbouring photos are matched with SIFT + ratio test + RANSAC
   (matching.match_images), which gives the homography between them.
2. The middle photo stays as it is; every other photo is mapped onto it by
   chaining the neighbour homographies. Using the middle (not the first)
   photo keeps the stretching at both ends small.
3. All photos are warped onto one canvas and blended: where photos overlap,
   each pixel is a weighted average, and a photo's weight falls off towards
   its own edges, so no hard seams show.
"""
import cv2
import numpy as np

from src.matching import match_images

MAX_CANVAS_PIXELS = 40_000_000   # a bad homography can explode the canvas


def _neighbour_homographies(images):
    """H[i] maps photo i onto photo i+1."""
    hs = []
    for i in range(len(images) - 1):
        r = match_images(images[i], images[i + 1])
        if r["H"] is None:
            raise ValueError(f"photos {i} and {i + 1} do not match "
                             f"({len(r['inliers'])} good matches): too little overlap?")
        hs.append(r["H"])
    return hs


def _to_middle(images):
    """Homography mapping every photo onto the middle photo."""
    n, mid = len(images), len(images) // 2
    pair = _neighbour_homographies(images)
    to_mid = [None] * n
    to_mid[mid] = np.eye(3)
    for i in range(mid - 1, -1, -1):          # left of the middle: i -> i+1 -> ... -> mid
        to_mid[i] = to_mid[i + 1] @ pair[i]
    for i in range(mid + 1, n):               # right of the middle: i -> i-1 -> ... -> mid
        to_mid[i] = to_mid[i - 1] @ np.linalg.inv(pair[i - 1])
    return to_mid


def _weight(h, w):
    """1 in the middle of a photo, falling to 0 at its edges (feathering)."""
    mask = np.zeros((h, w), np.uint8)
    mask[1:-1, 1:-1] = 255
    dist = cv2.distanceTransform(mask, cv2.DIST_L2, 3)
    return dist / max(dist.max(), 1e-6)


def stitch_many(images):
    """Stitch a left-to-right ordered list of overlapping photos
    (stretch goal: 4 or more).

    Returns:
        np.ndarray, the panorama
    """
    if len(images) < 2:
        raise ValueError("need at least 2 photos")
    hs = _to_middle(images)

    # Canvas: where the corners of every photo land.
    corners = []
    for img, H in zip(images, hs):
        h, w = img.shape[:2]
        c = np.float32([[0, 0], [w, 0], [w, h], [0, h]]).reshape(-1, 1, 2)
        corners.append(cv2.perspectiveTransform(c, H))
    corners = np.concatenate(corners).reshape(-1, 2)
    x0, y0 = np.floor(corners.min(axis=0)).astype(int)
    x1, y1 = np.ceil(corners.max(axis=0)).astype(int)
    width, height = x1 - x0, y1 - y0
    if width * height > MAX_CANVAS_PIXELS:
        raise ValueError(f"panorama would be {width}x{height} px: a homography is "
                         "probably wrong (check the photo order)")
    shift = np.array([[1, 0, -x0], [0, 1, -y0], [0, 0, 1]], dtype=np.float64)

    total = np.zeros((height, width, 3), np.float64)
    weights = np.zeros((height, width), np.float64)
    for img, H in zip(images, hs):
        img3 = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR) if img.ndim == 2 else img
        M = shift @ H
        warped = cv2.warpPerspective(img3, M, (width, height)).astype(np.float64)
        wgt = cv2.warpPerspective(_weight(*img.shape[:2]).astype(np.float32), M, (width, height))
        total += warped * wgt[..., None]
        weights += wgt
    pano = total / np.maximum(weights, 1e-6)[..., None]
    pano[weights == 0] = 0
    return np.clip(pano, 0, 255).astype(np.uint8)


def stitch_pair(img_left, img_right):
    """Warp img_right onto img_left using matching.match_good's homography
    and blend the overlap.

    Returns:
        np.ndarray, the stitched image
    """
    return stitch_many([img_left, img_right])
