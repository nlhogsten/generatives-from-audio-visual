import cv2
import mediapipe as mp

def init_face_mesh():
    """Initialize the face mesh model"""
    mp_face_mesh = mp.solutions.face_mesh
    face_mesh = mp_face_mesh.FaceMesh(
        static_image_mode=False,
        max_num_faces=1,
        refine_landmarks=False,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5
    )
    return face_mesh, mp.solutions.drawing_utils, mp.solutions.drawing_styles

def detect_smile(landmarks, width, height):
    """Detect if the face is smiling"""
    if not landmarks:
        return False
        
    left_corner_y = landmarks[61].y * height
    right_corner_y = landmarks[291].y * height
    upper_lip_y = landmarks[0].y * height
    corners_avg_y = (left_corner_y + right_corner_y) / 2
    return corners_avg_y < (upper_lip_y - 2)

def draw_face_mesh(frame, face_landmarks, drawing_specs):
    """Draw face mesh on the frame"""
    mp_drawing, mp_drawing_styles = drawing_specs
    mp_drawing.draw_landmarks(
        image=frame,
        landmark_list=face_landmarks,
        connections=mp.solutions.face_mesh.FACEMESH_TESSELATION,
        landmark_drawing_spec=None,
        connection_drawing_spec=mp_drawing_styles.get_default_face_mesh_tesselation_style()
    )
