import sys
import cv2
import numpy as np
import tensorflow as tf
from PyQt5.QtWidgets import (QApplication, QMainWindow, QWidget, QVBoxLayout,
                             QHBoxLayout, QLabel, QPushButton, QSlider)
from PyQt5.QtCore import QTimer, Qt, pyqtSignal, QThread
from PyQt5.QtGui import QImage, QPixmap, QFont
import pygame
from collections import deque
import time
import os
import threading

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config
from src.preprocess import FaceDetector

# ==================== GPU ====================
gpus = tf.config.experimental.list_physical_devices('GPU')
if gpus:
    try:
        for gpu in gpus:
            tf.config.experimental.set_memory_growth(gpu, True)
        print(f"TensorFlow GPU(s) available: {len(gpus)}")
    except RuntimeError as e:
        print("GPU configuration error:", e)
else:
    print("No GPU found. Running on CPU.")
# =============================================

# ── Target size must match training ──────────────────────────────────────────
TARGET_SIZE = config.IMG_SIZE   # (224, 224)


def build_inference_function(model):
    """
    Wrap the model in a @tf.function with a fixed input signature.
    This compiles the graph once at warm-up time so every subsequent
    call is a direct GPU kernel launch with zero Python overhead.
    """
    img_spec = tf.TensorSpec(shape=(1, *TARGET_SIZE, 3), dtype=tf.float32)
    ear_spec = tf.TensorSpec(shape=(1, 2),               dtype=tf.float32)

    @tf.function(input_signature=[[img_spec, ear_spec]])
    def infer(inputs):
        return model(inputs, training=False)

    return infer


class VideoThread(QThread):
    frame_processed = pyqtSignal(object, dict)

    def __init__(self):
        super().__init__()
        self.running        = False
        self.face_detector  = None
        self.model          = None
        self._infer         = None          # compiled tf.function

        # ── Smoothing window ──────────────────────────────────────────────────
        # Stores raw sigmoid floats; threshold applied to the rolling mean.
        self.pred_window  = deque(maxlen=8)   # short window = responsive
        self.ear_history  = deque(maxlen=config.CONSECUTIVE_FRAMES_THRESHOLD)

        # ── TECD state ────────────────────────────────────────────────────────
        self.closed_count      = 0
        self.blink_counter     = 0
        self.ear_frame_counter = 0
        self.drowsy_start_time = None

        # ── Tunable threshold (exposed to UI slider) ──────────────────────────
        self.CLOSED_THRESHOLD = 0.50

        # ── Frame-skip: run dlib every N frames, reuse bounding boxes between ─
        # dlib HOG face detection + 68-point landmark fit is ~15-25 ms on CPU.
        # Running it every frame at 30 fps costs 450-750 ms/s just on dlib.
        # By caching the face rect and landmarks for DLIB_SKIP_FRAMES frames
        # we cut that cost by ~75 % while keeping detection responsive.
        self.DLIB_SKIP_FRAMES  = 3          # run dlib every 3rd frame
        self._frame_idx        = 0
        self._cached_face      = None       # last dlib face rect
        self._cached_left_ear  = 0.0
        self._cached_right_ear = 0.0

        # ── Async inference ───────────────────────────────────────────────────
        # Model inference runs in a background thread so the capture loop
        # never blocks waiting for the GPU.  The capture thread deposits a
        # pre-processed eye crop into _infer_input; the inference thread reads
        # it, runs the model, and writes the result to _infer_output.
        self._infer_input  = None           # (eye_batch, ear_batch)
        self._infer_output = 0.0            # latest raw sigmoid
        self._infer_lock   = threading.Lock()
        self._infer_event  = threading.Event()
        self._infer_thread = None

    # ── Model loading ─────────────────────────────────────────────────────────
    def load_model(self):
        model_path = os.path.join(config.MODEL_DIR, 'best_model.h5')
        if not os.path.exists(model_path):
            print(f"Warning: model not found at {model_path}")
            return

        self.model  = tf.keras.models.load_model(model_path)
        self._infer = build_inference_function(self.model)

        # Warm up — triggers graph compilation so first real frame is fast
        dummy_img = tf.zeros((1, *TARGET_SIZE, 3), dtype=tf.float32)
        dummy_ear = tf.zeros((1, 2),               dtype=tf.float32)
        self._infer([dummy_img, dummy_ear])
        print("Model loaded and compiled (tf.function warm-up done).")

    # ── Inference worker (runs in its own thread) ─────────────────────────────
    def _inference_worker(self):
        """
        Dedicated thread: waits for a new eye crop, runs the compiled model,
        stores the result.  The capture thread never blocks on this.
        """
        while self.running:
            triggered = self._infer_event.wait(timeout=0.05)
            if not triggered:
                continue
            self._infer_event.clear()

            with self._infer_lock:
                payload = self._infer_input

            if payload is None:
                continue

            eye_batch, ear_batch = payload
            result = float(self._infer([eye_batch, ear_batch])[0][0])

            with self._infer_lock:
                self._infer_output = result

    # ── Thread entry point ────────────────────────────────────────────────────
    def run(self):
        self.running       = True
        self.face_detector = FaceDetector()
        self.load_model()

        # Start async inference worker
        self._infer_thread = threading.Thread(
            target=self._inference_worker, daemon=True)
        self._infer_thread.start()

        cap = cv2.VideoCapture(config.CAMERA_ID)
        cap.set(cv2.CAP_PROP_FRAME_WIDTH,  config.FRAME_WIDTH)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, config.FRAME_HEIGHT)
        cap.set(cv2.CAP_PROP_FPS,          config.FPS_TARGET)
        # Minimise capture buffer so we always get the freshest frame
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

        frame_time = 1.0 / config.FPS_TARGET
        last_time  = time.time()

        while self.running:
            ret, frame = cap.read()
            if not ret:
                continue

            processed_frame, metrics = self.process_frame(frame)
            self.frame_processed.emit(processed_frame, metrics)

            # Pace to target FPS without busy-waiting
            elapsed    = time.time() - last_time
            sleep_time = frame_time - elapsed
            if sleep_time > 0.002:
                time.sleep(sleep_time)
            last_time = time.time()

        cap.release()

    # ── Preprocessing (matches training pipeline exactly) ─────────────────────
    @staticmethod
    def preprocess_eye(eye_bgr):
        """
        Resize → BGR→RGB → normalise → add batch dim.
        Must mirror DataGenerator.__getitem__ in train.py exactly.
        """
        resized  = cv2.resize(eye_bgr, TARGET_SIZE)
        rgb      = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
        normed   = rgb.astype('float32') / 255.0
        return tf.constant(normed[np.newaxis], dtype=tf.float32)

    # ── Per-frame processing ──────────────────────────────────────────────────
    def process_frame(self, frame):
        metrics = {
            'status':     'SAFE',
            'ear_left':   self._cached_left_ear,
            'ear_right':  self._cached_right_ear,
            'blinks':     self.blink_counter,
            'prediction': 'Open',
            'confidence': 0.0,
        }

        display = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        self._frame_idx += 1
        run_dlib = (self._frame_idx % self.DLIB_SKIP_FRAMES == 0)

        # ── Face detection (throttled) ────────────────────────────────────────
        if run_dlib:
            # Downscale for detection only — much faster, no quality loss
            small  = cv2.resize(frame, (0, 0), fx=0.5, fy=0.5)
            faces  = self.face_detector.detect_face(small)
            if len(faces) > 0:
                # Scale the rect back up to original resolution
                import dlib
                f = faces[0]
                self._cached_face = dlib.rectangle(
                    f.left() * 2, f.top()    * 2,
                    f.right()* 2, f.bottom() * 2,
                )
            else:
                self._cached_face = None

        face = self._cached_face

        if face is None:
            cv2.putText(display, "No face detected",
                        (10, 30), cv2.FONT_HERSHEY_SIMPLEX,
                        0.7, (0, 165, 255), 2)
        else:
            # Draw face box
            cv2.rectangle(display,
                          (face.left(),  face.top()),
                          (face.right(), face.bottom()),
                          (0, 255, 0), 2)

            # ── EAR (every frame — cheap once we have the face rect) ──────────
            try:
                left_ear, right_ear = self.face_detector.get_ears(frame, face)
                self._cached_left_ear  = left_ear
                self._cached_right_ear = right_ear
            except Exception:
                left_ear  = self._cached_left_ear
                right_ear = self._cached_right_ear

            avg_ear = (left_ear + right_ear) / 2.0
            metrics['ear_left']  = left_ear
            metrics['ear_right'] = right_ear
            self.ear_history.append(avg_ear)

            # EAR blink counter
            if avg_ear < config.EAR_THRESHOLD:
                self.ear_frame_counter += 1
            else:
                if self.ear_frame_counter >= 3:
                    self.blink_counter += 1
                self.ear_frame_counter = 0
            metrics['blinks'] = self.blink_counter

            # ── Eye crop ──────────────────────────────────────────────────────
            try:
                left_eye, right_eye = self.face_detector.get_eye_regions(
                    frame, face)
                eye_img = (right_eye if (right_eye is not None
                                         and right_eye.size > 0)
                           else left_eye)
            except Exception:
                eye_img = None

            if eye_img is None or eye_img.size == 0:
                # Fallback: crop eye-band from face ROI
                fx, fy = face.left(), face.top()
                fw, fh = face.width(), face.height()
                eye_img = frame[fy + fh//4 : fy + fh//2,
                                fx + fw//8 : fx + 7*fw//8]

            # ── Dispatch to async inference thread ────────────────────────────
            if eye_img is not None and eye_img.size > 0 and self.model is not None:
                eye_batch = self.preprocess_eye(eye_img)
                ear_batch = tf.constant(
                    [[left_ear, right_ear]], dtype=tf.float32)

                with self._infer_lock:
                    self._infer_input = (eye_batch, ear_batch)
                self._infer_event.set()     # wake inference thread

            # ── Read latest inference result (non-blocking) ───────────────────
            with self._infer_lock:
                raw_pred = self._infer_output

            self.pred_window.append(raw_pred)
            smoothed  = float(np.mean(self.pred_window))
            is_closed = smoothed > self.CLOSED_THRESHOLD

            metrics['prediction'] = 'Closed' if is_closed else 'Open'
            metrics['confidence'] = min(
                abs(smoothed - self.CLOSED_THRESHOLD) * 2.0, 1.0)
            metrics['smoothed']   = smoothed

            # ── TECD counter ──────────────────────────────────────────────────
            if is_closed:
                self.closed_count += 1
            else:
                self.closed_count = max(0, self.closed_count - 2)

            ratio = self.closed_count / config.CONSECUTIVE_FRAMES_THRESHOLD
            if ratio >= 1.0:
                metrics['status'] = 'DROWSY'
                if self.drowsy_start_time is None:
                    self.drowsy_start_time = time.time()
            elif ratio >= 0.5:
                metrics['status'] = 'WARNING'
                self.drowsy_start_time = None
            else:
                metrics['status'] = 'SAFE'
                self.drowsy_start_time = None

            # ── Frame overlays ────────────────────────────────────────────────
            eye_color = (255, 60, 60) if is_closed else (60, 220, 60)
            cv2.putText(display,
                        f"Eye: {metrics['prediction']}  [{smoothed:.2f}]",
                        (10, 30), cv2.FONT_HERSHEY_SIMPLEX,
                        0.65, eye_color, 2)
            cv2.putText(display,
                        f"EAR: {avg_ear:.3f}",
                        (10, 56), cv2.FONT_HERSHEY_SIMPLEX,
                        0.65, (255, 255, 255), 2)

            # TECD bar
            bar_w  = 200
            filled = int(min(ratio, 1.0) * bar_w)
            bar_c  = ((255, 60,  60)  if ratio >= 1.0 else
                      (255, 165,  0)  if ratio >= 0.5 else
                      (60,  220, 60))
            cv2.rectangle(display, (10, 68), (10 + bar_w, 80),
                          (50, 50, 50), -1)
            if filled > 0:
                cv2.rectangle(display, (10, 68), (10 + filled, 80),
                              bar_c, -1)
            cv2.putText(display, "Closure duration",
                        (10, 94), cv2.FONT_HERSHEY_SIMPLEX,
                        0.4, (180, 180, 180), 1)

        # ── Status banner ─────────────────────────────────────────────────────
        status = metrics['status']
        sc = ((255, 60,  60)  if status == 'DROWSY'  else
              (255, 165,  0)  if status == 'WARNING' else
              (60,  220, 60))
        cv2.putText(display,
                    f"Status: {status}",
                    (10, display.shape[0] - 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, sc, 2)

        return display, metrics

    def stop(self):
        self.running = False
        self._infer_event.set()   # unblock inference thread so it can exit
        self.wait()


# ─────────────────────────────────────────────────────────────────────────────
# Qt UI
# ─────────────────────────────────────────────────────────────────────────────

class DrowsinessDetectorApp(QMainWindow):
    def __init__(self):
        super().__init__()
        self.video_thread = VideoThread()
        self.init_ui()
        self.init_alarm()

    def init_ui(self):
        self.setWindowTitle("Driver Drowsiness Detection — GPU Accelerated")
        self.setGeometry(100, 100, 900, 750)

        central = QWidget()
        self.setCentralWidget(central)
        layout  = QVBoxLayout(central)

        self.video_label = QLabel()
        self.video_label.setMinimumSize(640, 480)
        self.video_label.setAlignment(Qt.AlignCenter)
        self.video_label.setStyleSheet(
            "border: 2px solid gray; background-color: black;")
        layout.addWidget(self.video_label)

        # ── Metrics row ───────────────────────────────────────────────────────
        metrics_w = QWidget()
        metrics_l = QHBoxLayout(metrics_w)

        self.status_label = QLabel("STATUS: SAFE")
        self.status_label.setFont(QFont("Arial", 16, QFont.Bold))
        self.status_label.setStyleSheet("color: green; padding: 10px;")
        metrics_l.addWidget(self.status_label)

        self.ear_label = QLabel("EAR: 0.000")
        self.ear_label.setFont(QFont("Arial", 12))
        metrics_l.addWidget(self.ear_label)

        self.blink_label = QLabel("Blinks: 0")
        self.blink_label.setFont(QFont("Arial", 12))
        metrics_l.addWidget(self.blink_label)

        self.confidence_label = QLabel("Confidence: 0.0 %")
        self.confidence_label.setFont(QFont("Arial", 12))
        metrics_l.addWidget(self.confidence_label)

        self.smoothed_label = QLabel("Smoothed: 0.00")
        self.smoothed_label.setFont(QFont("Arial", 11))
        self.smoothed_label.setStyleSheet("color: gray;")
        metrics_l.addWidget(self.smoothed_label)

        layout.addWidget(metrics_w)

        # ── Controls row ──────────────────────────────────────────────────────
        ctrl_w = QWidget()
        ctrl_l = QHBoxLayout(ctrl_w)

        self.start_button = QPushButton("Start Detection")
        self.start_button.clicked.connect(self.start_detection)
        ctrl_l.addWidget(self.start_button)

        self.stop_button = QPushButton("Stop Detection")
        self.stop_button.clicked.connect(self.stop_detection)
        self.stop_button.setEnabled(False)
        ctrl_l.addWidget(self.stop_button)

        ctrl_l.addWidget(QLabel("Threshold:"))
        self.threshold_slider = QSlider(Qt.Horizontal)
        self.threshold_slider.setMinimum(30)
        self.threshold_slider.setMaximum(80)
        self.threshold_slider.setValue(50)
        self.threshold_slider.setFixedWidth(130)
        self.threshold_slider.valueChanged.connect(self._on_threshold_change)
        ctrl_l.addWidget(self.threshold_slider)
        self.threshold_val_label = QLabel("0.50")
        ctrl_l.addWidget(self.threshold_val_label)

        layout.addWidget(ctrl_w)
        self.video_thread.frame_processed.connect(self.update_display)

    def _on_threshold_change(self, value):
        t = value / 100.0
        self.threshold_val_label.setText(f"{t:.2f}")
        self.video_thread.CLOSED_THRESHOLD = t

    def init_alarm(self):
        pygame.mixer.init()
        self.alarm_sound = None
        if os.path.exists(config.ALERT_SOUND_PATH):
            self.alarm_sound = pygame.mixer.Sound(config.ALERT_SOUND_PATH)
        else:
            print(f"Warning: alarm not found at {config.ALERT_SOUND_PATH}")

    def start_detection(self):
        self.video_thread.start()
        self.start_button.setEnabled(False)
        self.stop_button.setEnabled(True)

    def stop_detection(self):
        self.video_thread.stop()
        self.start_button.setEnabled(True)
        self.stop_button.setEnabled(False)

    def update_display(self, frame, metrics):
        h, w, ch = frame.shape
        qt_img   = QImage(frame.data, w, h, ch * w, QImage.Format_RGB888)
        self.video_label.setPixmap(
            QPixmap.fromImage(qt_img).scaled(
                self.video_label.size(), Qt.KeepAspectRatio))

        status = metrics['status']
        color  = ('red'    if status == 'DROWSY'  else
                  'orange' if status == 'WARNING' else
                  'green')
        self.status_label.setText(f"STATUS: {status}")
        self.status_label.setStyleSheet(f"color: {color}; padding: 10px;")

        avg_ear = (metrics['ear_left'] + metrics['ear_right']) / 2.0
        self.ear_label.setText(f"EAR: {avg_ear:.3f}")
        self.blink_label.setText(f"Blinks: {metrics['blinks']}")
        self.confidence_label.setText(
            f"Confidence: {metrics['confidence']*100:.1f} %")

        if 'smoothed' in metrics:
            self.smoothed_label.setText(f"Smoothed: {metrics['smoothed']:.2f}")

        if status in ('DROWSY', 'WARNING') and self.alarm_sound:
            if not pygame.mixer.get_busy():
                self.alarm_sound.play(-1)
        elif self.alarm_sound:
            self.alarm_sound.stop()

    def closeEvent(self, event):
        self.video_thread.stop()
        if self.alarm_sound:
            self.alarm_sound.stop()
        event.accept()


def main():
    app = QApplication(sys.argv)
    app.setStyle('Fusion')
    window = DrowsinessDetectorApp()
    window.show()
    sys.exit(app.exec_())


if __name__ == "__main__":
    main()