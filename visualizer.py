import cv2
import mediapipe as mp
import numpy as np
import sounddevice as sd

# --- SETTINGS ---
CAMERA_ID = 0
current_volume = 0
mode = "video"  # Options: "video" or "abstract"

# --- SETUP ML ---
mp_face_mesh = mp.solutions.face_mesh
# FIX: refine_landmarks=False prevents the Apple Silicon crash
face_mesh = mp_face_mesh.FaceMesh(
    static_image_mode=False,
    max_num_faces=1,
    refine_landmarks=False, 
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
)
mp_drawing = mp.solutions.drawing_utils
mp_drawing_styles = mp.solutions.drawing_styles

# --- SETUP AUDIO ---
def audio_callback(indata, frames, time, status):
    global current_volume
    # Smooth out the audio data to prevent jitter
    volume_norm = np.linalg.norm(indata) * 10
    current_volume = int(volume_norm)

stream = sd.InputStream(callback=audio_callback)
stream.start()

# --- HELPER: SMILE DETECTOR ---
def is_smiling(landmarks, width, height):
    left_corner_y = landmarks[61].y * height
    right_corner_y = landmarks[291].y * height
    upper_lip_y = landmarks[0].y * height
    corners_avg_y = (left_corner_y + right_corner_y) / 2
    return corners_avg_y < (upper_lip_y - 2)

# --- MAIN LOOP ---
cap = cv2.VideoCapture(CAMERA_ID)

print("Starting... Press 't' to toggle modes, 'q' to quit.")

while cap.isOpened():
    success, frame = cap.read()
    if not success:
        continue

    frame = cv2.flip(frame, 1)
    height, width, _ = frame.shape

    # Process Face Mesh
    frame.flags.writeable = False
    results = face_mesh.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    frame.flags.writeable = True

    smiling = False
    if results.multi_face_landmarks:
        face_landmarks = results.multi_face_landmarks[0]
        smiling = is_smiling(face_landmarks.landmark, width, height)

    if mode == "video":
        final_image = frame
        if results.multi_face_landmarks:
            mp_drawing.draw_landmarks(
                image=final_image,
                landmark_list=face_landmarks,
                connections=mp_face_mesh.FACEMESH_TESSELATION,
                connection_drawing_spec=mp_drawing_styles.get_default_face_mesh_tesselation_style()
            )
    elif mode == "abstract":
        final_image = np.zeros((height, width, 3), dtype=np.uint8)
        
        # Audio-reactive size
        radius = 20 + (current_volume * 10)
        if radius > (height // 2): radius = height // 2
        
        center_x, center_y = width // 2, height // 2

        if smiling:
            color = (0, 255, 255) # Yellow
            cv2.circle(final_image, (center_x, center_y), radius, color, -1)
            cv2.circle(final_image, (center_x, center_y), radius + 20, (0, 165, 255), 2)
            text = "VIBE: RADIANT"
        else:
            color = (255, 0, 255) # Purple
            top_left = (center_x - radius, center_y - radius)
            bottom_right = (center_x + radius, center_y + radius)
            cv2.rectangle(final_image, top_left, bottom_right, color, -1)
            text = "VIBE: FOCUS"
        
        cv2.putText(final_image, text, (50, height - 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (255,255,255), 2)

    cv2.imshow('Generative Art Console', final_image)

    key = cv2.waitKey(5) & 0xFF
    if key == ord('q'):
        break
    elif key == ord('t'):
        mode = "abstract" if mode == "video" else "video"

cap.release()
stream.stop()
cv2.destroyAllWindows()