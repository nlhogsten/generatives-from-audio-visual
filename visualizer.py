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
face_mesh = mp_face_mesh.FaceMesh(refine_landmarks=True)
mp_drawing = mp.solutions.drawing_utils
mp_drawing_styles = mp.solutions.drawing_styles

# --- SETUP AUDIO ---
def audio_callback(indata, frames, time, status):
    global current_volume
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

    # Flip frame for mirror effect
    frame = cv2.flip(frame, 1)
    height, width, _ = frame.shape

    # Process Face Mesh
    frame.flags.writeable = False
    results = face_mesh.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    frame.flags.writeable = True

    # --- DATA EXTRACTION ---
    # We gather data FIRST, then decide how to draw it based on the mode.
    smiling = False
    
    if results.multi_face_landmarks:
        # Just grab the first face found
        face_landmarks = results.multi_face_landmarks[0]
        smiling = is_smiling(face_landmarks.landmark, width, height)

    # --- RENDER LOGIC ---
    
    if mode == "video":
        # MODE A: DRAW ON THE VIDEO
        final_image = frame
        
        # Draw the mesh if face exists
        if results.multi_face_landmarks:
            mp_drawing.draw_landmarks(
                image=final_image,
                landmark_list=face_landmarks,
                connections=mp_face_mesh.FACEMESH_TESSELATION,
                connection_drawing_spec=mp_drawing_styles.get_default_face_mesh_tesselation_style()
            )

    elif mode == "abstract":
        # MODE B: DRAW ON BLACK CANVAS
        # Create a black image of the same size as the camera
        final_image = np.zeros((height, width, 3), dtype=np.uint8)

        # Set Colors & Size based on Data
        # Volume controls size (min 20px, max 400px)
        radius = 20 + (current_volume * 5)
        if radius > 400: radius = 400
        
        # Sentiment controls Color and Shape
        center_x, center_y = int(width//2), int(height//2)

        if smiling:
            # Happy = Warm Colors (Yellow/Orange) & Smooth Circles
            color = (0, 255, 255) # Yellow in BGR
            cv2.circle(final_image, (center_x, center_y), radius, color, -1)
            # Add a "glow" ring
            cv2.circle(final_image, (center_x, center_y), radius + 20, (0, 165, 255), 2)
            text = "VIBE: RADIANT"
        else:
            # Neutral/Sad = Cool Colors (Blue/Purple) & Rectangles
            color = (255, 0, 255) # Purple in BGR
            # Draw a rectangle centered on screen
            top_left = (center_x - radius, center_y - radius)
            bottom_right = (center_x + radius, center_y + radius)
            cv2.rectangle(final_image, top_left, bottom_right, color, -1)
            # Add a "tech" border
            cv2.rectangle(final_image, top_left, bottom_right, (255, 255, 0), 2)
            text = "VIBE: FOCUS"
        
        # Add visual text
        cv2.putText(final_image, text, (50, height - 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (255,255,255), 2)

    # --- DISPLAY ---
    cv2.imshow('Generative Art Console', final_image)

    # Key Controls
    key = cv2.waitKey(5) & 0xFF
    if key == ord('q'):
        break
    elif key == ord('t'):
        # Toggle logic: if video, go abstract. If abstract, go video.
        if mode == "video":
            mode = "abstract"
        else:
            mode = "video"

cap.release()
stream.stop()
cv2.destroyAllWindows()