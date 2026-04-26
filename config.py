import os

# BASE_DIR resolves to whichever folder this file lives in (src/ or project root)
BASE_DIR     = os.path.dirname(os.path.abspath(__file__))
# If config.py is inside src/, step one level up to reach the project root
PROJECT_ROOT = os.path.dirname(BASE_DIR) if os.path.basename(BASE_DIR) == 'src' else BASE_DIR

DATA_DIR  = os.path.join(PROJECT_ROOT, 'data')
MODEL_DIR = os.path.join(PROJECT_ROOT, 'models')

# ── Dataset directories ───────────────────────────────────────────────────────
# Point DATASET_DIR at your Kaggle folder that contains Drowsy/ and Natural/.
# train.py loads everything from here and splits in memory.
DATASET_DIR = os.path.join(DATA_DIR, 'data')
TRAIN_DIR   = os.path.join(DATA_DIR, 'train')   # kept for backwards-compat
TEST_DIR    = os.path.join(DATA_DIR, 'test')     # kept for backwards-compat

# ── Split ratios ──────────────────────────────────────────────────────────────
TRAIN_RATIO = 0.70
VAL_RATIO   = 0.15
TEST_RATIO  = 0.15
RANDOM_SEED = 42

# ── Model parameters ──────────────────────────────────────────────────────────
IMG_SIZE      = (224, 224)
BATCH_SIZE    = 32
EPOCHS        = 20
LEARNING_RATE = 0.001

# ── Grid-search parameter grid ────────────────────────────────────────────────
# Every combination of these values will be tried automatically.
# Add or remove values freely without touching train.py.
GRID_SEARCH_PARAMS = {
    'learning_rate': [1e-3, 5e-4, 1e-4],
    'batch_size':    [16, 32],
    'dropout_rate':  [0.3, 0.5],
    'dense_units':   [64, 128],
}

# ── dlib landmark file ────────────────────────────────────────────────────────
# os.path.join handles backslashes safely on Windows — never use raw strings here.
LANDMARK_PATH = os.path.join(
    PROJECT_ROOT,
    'shape_predictor_68_face_landmarks.dat'
)

# ── Drowsiness detection thresholds ──────────────────────────────────────────
EAR_THRESHOLD                = 0.25
CONSECUTIVE_FRAMES_THRESHOLD = 48

# ── Alert sound ───────────────────────────────────────────────────────────────
ALERT_SOUND_PATH = os.path.join(PROJECT_ROOT, 'alert.wav')

# ── Real-time video parameters ────────────────────────────────────────────────
CAMERA_ID    = 0
FRAME_WIDTH  = 640
FRAME_HEIGHT = 480
FPS_TARGET   = 30
