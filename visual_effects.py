import cv2
import numpy as np

def apply_canny_edges(frame, threshold1=100, threshold2=200):
    """Apply Canny edge detection to the frame"""
    # Convert to grayscale
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    # Apply Gaussian blur to reduce noise
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    # Apply Canny edge detection
    edges = cv2.Canny(blurred, threshold1, threshold2)
    # Convert single channel edges to 3-channel black and white image
    edges_bgr = cv2.cvtColor(edges, cv2.COLOR_GRAY2BGR)
    # Invert colors (black background, white edges)
    edges_bgr = cv2.bitwise_not(edges_bgr)
    return edges_bgr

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
