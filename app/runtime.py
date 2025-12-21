import cv2
import numpy as np
import sounddevice as sd
import visual_effects as fx
from face_utils import init_face_mesh, detect_smile, draw_face_mesh
from utils.video_recorder import VideoRecorder

MODES = ["video", "abstract", "edges"]


def run_visualizer(camera_id=0, start_mode=None, start_recording=False, recordings_dir="recordings"):
    mode_index = 0
    if start_mode in MODES:
        mode_index = MODES.index(start_mode)

    current_volume = 0

    def audio_callback(indata, frames, time_info, status):
        nonlocal current_volume
        volume_norm = float(np.linalg.norm(indata) * 10)
        current_volume = int(volume_norm)

    stream = sd.InputStream(callback=audio_callback)
    stream.start()

    face_mesh, mp_drawing, mp_drawing_styles = init_face_mesh()
    drawing_specs = (mp_drawing, mp_drawing_styles)

    cap = cv2.VideoCapture(camera_id)
    if not cap.isOpened():
        print("Failed to open camera")
        stream.stop(); stream.close()
        return

    fps = int(cap.get(cv2.CAP_PROP_FPS) or 30)
    recorder = VideoRecorder(output_dir=recordings_dir, fps=fps)
    print("Starting... Press 't' forward, 'b' back, 'r' record, 'q' quit.")

    pre_started = False

    while cap.isOpened():
        success, frame = cap.read()
        if not success:
            continue

        frame = cv2.flip(frame, 1)
        height, width = frame.shape[:2]

        if MODES[mode_index] in ("video", "abstract"):
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = face_mesh.process(rgb_frame)

            if results.multi_face_landmarks:
                for face_landmarks in results.multi_face_landmarks:
                    draw_face_mesh(frame, face_landmarks, drawing_specs)
                    if detect_smile(face_landmarks.landmark, width, height):
                        cv2.putText(frame, "Smiling!", (50, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

            if MODES[mode_index] == "abstract":
                frame = fx.apply_abstract_effect(frame, current_volume, width, height)
        elif MODES[mode_index] == "edges":
            frame = fx.apply_canny_edges(frame, threshold1=30, threshold2=100)

        cv2.putText(frame, f"Mode: {MODES[mode_index].upper()}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)

        if recorder.is_recording:
            cv2.putText(frame, "REC", (width - 80, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
            recorder.write(frame)
        elif start_recording and not pre_started:
            recorder.start(frame)
            pre_started = True

        cv2.imshow('Audio-Visualizer', frame)

        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break
        elif key == ord('t'):
            mode_index = (mode_index + 1) % len(MODES)
        elif key == ord('b'):
            mode_index = (mode_index - 1) % len(MODES)
        elif key == ord('r'):
            if recorder.is_recording:
                path = recorder.stop()
                if path:
                    print(f"Saved recording to {path}")
            else:
                recorder.start(frame)
                print("Recording started...")

    if recorder.is_recording:
        path = recorder.stop()
        if path:
            print(f"Saved recording to {path}")
    cap.release()
    cv2.destroyAllWindows()
    stream.stop()
    stream.close()


if __name__ == "__main__":
    run_visualizer()
