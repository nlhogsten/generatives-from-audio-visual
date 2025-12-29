import cv2
import numpy as np

def apply_canny_edges(
    frame,
    threshold1=100,
    threshold2=200,
    invert: bool = True,
    line_bgr: tuple[int, int, int] = (0, 0, 0),
    bg_bgr: tuple[int, int, int] = (255, 255, 255),
    bg_mode: str = "solid",
    line_alpha: float = 1.0,
):
    """Apply Canny edge detection to the frame"""
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(blurred, threshold1, threshold2)

    if invert:
        edges = cv2.bitwise_not(edges)

    mask = edges > 0

    if bg_mode == "original":
        out = frame.copy()
    else:
        out = np.zeros_like(frame)
        out[:, :] = (int(bg_bgr[0]), int(bg_bgr[1]), int(bg_bgr[2]))

    a = float(line_alpha)
    if a < 0.0:
        a = 0.0
    if a > 1.0:
        a = 1.0

    line_color = np.array([int(line_bgr[0]), int(line_bgr[1]), int(line_bgr[2])], dtype=np.float32)

    if a >= 1.0:
        out[mask] = line_color.astype(np.uint8)
        return out

    # Alpha blend lines onto background
    base = out.astype(np.float32)
    base[mask] = (1.0 - a) * base[mask] + a * line_color
    return base.astype(np.uint8)

def apply_abstract_effect(frame, volume, width, height):
    """Apply the abstract visualization effect on top of the video"""
    # Start with a copy of the original frame
    result = frame.copy()
    
    # Audio-reactive elements
    radius = int(volume * 2)
    center = (width // 2, height // 2)
    
    # Draw audio-reactive elements on top of the video
    if volume > 5:  # High volume
        cv2.circle(result, center, radius, (0, 255, 0), 2)  # Green circle outline
        cv2.circle(result, center, radius + 20, (0, 165, 255), 1)  # Orange outer circle
    else:  # Low volume
        color = (255, 0, 255)  # Purple
        top_left = (center[0] - radius, center[1] - radius)
        bottom_right = (center[0] + radius, center[1] + radius)
        cv2.rectangle(result, top_left, bottom_right, color, 2)  # Rectangle outline
    
    return result
