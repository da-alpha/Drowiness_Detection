import cv2
import dlib
import numpy as np
import os
import sys

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config


class FaceDetector:
    def __init__(self):
        if dlib.DLIB_USE_CUDA:
            print(f"dlib CUDA enabled. Devices: {dlib.cuda.get_num_devices()}")
        else:
            print("dlib running on CPU.")

        self.face_detector = dlib.get_frontal_face_detector()

        # Landmark path is read from config so the hard-coded absolute path
        # in the original file doesn't break on other machines.
        landmark_path = config.LANDMARK_PATH

        if not os.path.exists(landmark_path):
            print(f"Error: Landmark file not found at {landmark_path}")
            print("Download from: http://dlib.net/files/shape_predictor_68_face_landmarks.dat.bz2")
            raise FileNotFoundError(f"Landmark file not found: {landmark_path}")

        self.landmark_predictor = dlib.shape_predictor(landmark_path)

        # dlib landmark indices
        self.RIGHT_EYE_START = 36
        self.RIGHT_EYE_END   = 41
        self.LEFT_EYE_START  = 42
        self.LEFT_EYE_END    = 47

    def detect_face(self, image):
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if len(image.shape) == 3 else image
        return self.face_detector(gray, 1)

    def get_eye_regions(self, image, face_rect):
        landmarks    = self.landmark_predictor(image, face_rect)
        landmarks_np = np.array([[p.x, p.y] for p in landmarks.parts()])

        right_eye_pts = landmarks_np[self.RIGHT_EYE_START:self.RIGHT_EYE_END + 1]
        left_eye_pts  = landmarks_np[self.LEFT_EYE_START:self.LEFT_EYE_END + 1]

        return (self.extract_eye_region(image, right_eye_pts),
                self.extract_eye_region(image, left_eye_pts))

    def extract_eye_region(self, image, eye_points, padding=10):
        x_min = max(0, int(np.min(eye_points[:, 0])) - padding)
        x_max = min(image.shape[1], int(np.max(eye_points[:, 0])) + padding)
        y_min = max(0, int(np.min(eye_points[:, 1])) - padding)
        y_max = min(image.shape[0], int(np.max(eye_points[:, 1])) + padding)
        return image[y_min:y_max, x_min:x_max]

    def calculate_ear(self, eye_points):
        A = np.linalg.norm(eye_points[1] - eye_points[5])
        B = np.linalg.norm(eye_points[2] - eye_points[4])
        C = np.linalg.norm(eye_points[0] - eye_points[3])
        return (A + B) / (2.0 * C)

    def get_ears(self, image, face_rect):
        landmarks    = self.landmark_predictor(image, face_rect)
        landmarks_np = np.array([[p.x, p.y] for p in landmarks.parts()])

        right_eye_pts = landmarks_np[self.RIGHT_EYE_START:self.RIGHT_EYE_END + 1]
        left_eye_pts  = landmarks_np[self.LEFT_EYE_START:self.LEFT_EYE_END + 1]

        return self.calculate_ear(right_eye_pts), self.calculate_ear(left_eye_pts)

