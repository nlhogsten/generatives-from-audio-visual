import cv2
import numpy as np
import sounddevice as sd
import visual_effects as fx
from face_utils import init_face_mesh, detect_smile, draw_face_mesh

# --- SETTINGS ---
CAMERA_ID = 0
current_volume = 0
MODES = ["video", "abstract", "edges"]
mode_index = 0

# --- SETUP ML ---
face_mesh, mp_drawing, mp_drawing_styles = init_face_mesh()
drawing_specs = (mp_drawing, mp_drawing_styles)

# --- SETUP AUDIO ---
def audio_callback(indata, frames, time, status):
    global current_volume
    volume_norm = np.linalg.norm(indata) * 10
    current_volume = int(volume_norm)

stream = sd.InputStream(callback=audio_callback)
stream.start()

# --- MAIN LOOP ---
cap = cv2.VideoCapture(CAMERA_ID)
print("Starting... Press 't' to cycle modes, 'q' to quit.")

while cap.isOpened():
    success, frame = cap.read()
    if not success:
        continue

    frame = cv2.flip(frame, 1)  # Mirror the frame
    height, width = frame.shape[:2]
    
    # Process frame based on current mode
    if MODES[mode_index] == "video" or MODES[mode_index] == "abstract":
        # Convert to RGB for face mesh
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = face_mesh.process(rgb_frame)
        
        if results.multi_face_landmarks:
            for face_landmarks in results.multi_face_landmarks:
                draw_face_mesh(frame, face_landmarks, drawing_specs)
                if detect_smile(face_landmarks.landmark, width, height):
                    cv2.putText(frame, "Smiling!", (50, 50), 
                               cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
        
        if MODES[mode_index] == "abstract":
            frame = fx.apply_abstract_effect(frame, current_volume, width, height)
    
    elif MODES[mode_index] == "edges":
        frame = fx.apply_canny_edges(frame, threshold1=30, threshold2=100)
    
    # Show current mode in the window
    cv2.putText(frame, f"Mode: {MODES[mode_index].upper()}", 
               (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
    
    cv2.imshow('Audio-Visualizer', frame)

    key = cv2.waitKey(1) & 0xFF
    if key == ord('q'):
        break
    elif key == ord('t'):
        mode_index = (mode_index + 1) % len(MODES)  # Cycle forward
    elif key == ord('b'):
        mode_index = (mode_index - 1) % len(MODES)  # Cycle backward

# Cleanup
cap.release()
cv2.destroyAllWindows()
stream.stop()
stream.close()