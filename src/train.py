import os
import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'

import itertools
import json
import tensorflow as tf
import numpy as np
import cv2
from sklearn.model_selection import train_test_split
import matplotlib.pyplot as plt

import config
from src.preprocess import FaceDetector
from src.model import create_hybrid_model

# ==================== GPU CONFIGURATION ====================
gpus = tf.config.experimental.list_physical_devices('GPU')
if gpus:
    try:
        for gpu in gpus:
            tf.config.experimental.set_memory_growth(gpu, True)
        print(f"TensorFlow GPU(s) available: {len(gpus)}")
    except RuntimeError as e:
        print("GPU configuration error:", e)
else:
    print("No GPU found. Training will run on CPU.")
# ===========================================================


# ─────────────────────────────────────────────────────────────────────────────
# Data generator
# ─────────────────────────────────────────────────────────────────────────────

class DataGenerator(tf.keras.utils.Sequence):
    def __init__(self, image_paths, labels, batch_size, face_detector,
                 augment=False, target_size=(224, 224)):
        self.image_paths   = image_paths
        self.labels        = labels
        self.batch_size    = batch_size
        self.face_detector = face_detector
        self.augment       = augment
        self.target_size   = target_size
        self.indices       = np.arange(len(self.image_paths))

    def __len__(self):
        return int(np.ceil(len(self.image_paths) / self.batch_size))

    def __getitem__(self, idx):
        start         = idx * self.batch_size
        end           = min(start + self.batch_size, len(self.image_paths))
        batch_indices = self.indices[start:end]

        batch_images, batch_ears, batch_labels = [], [], []

        for i in batch_indices:
            try:
                img = cv2.imread(self.image_paths[i])
                if img is None:
                    continue
                img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

                faces = self.face_detector.detect_face(img)
                if len(faces) == 0:
                    continue
                face = faces[0]

                left_eye, right_eye = self.face_detector.get_eye_regions(img, face)
                eye_img = right_eye if right_eye.size > 0 else left_eye
                if eye_img.size == 0:
                    continue

                eye_img = cv2.resize(eye_img, self.target_size)
                if self.augment:
                    eye_img = self._augment_image(eye_img)
                eye_img = eye_img.astype('float32') / 255.0

                left_ear, right_ear = self.face_detector.get_ears(img, face)

                batch_images.append(eye_img)
                batch_ears.append(np.array([left_ear, right_ear], dtype='float32'))
                batch_labels.append(self.labels[i])

            except Exception as e:
                print(f"Error processing {self.image_paths[i]}: {e}")
                continue

        # ── Handle empty batch case ─────────────────────────────────────────────────
       
        if len(batch_images) == 0:
            dummy_img = np.zeros((1, *self.target_size, 3), dtype='float32')
            dummy_ear = np.zeros((1, 2), dtype='float32')
            dummy_lbl = np.array([0], dtype='float32')
            return [dummy_img, dummy_ear], dummy_lbl

        return (
            [np.array(batch_images, dtype='float32'),
             np.array(batch_ears,   dtype='float32')],
            np.array(batch_labels,  dtype='float32'),
        )

    def _augment_image(self, image):
        if np.random.random() > 0.5:
            image = np.clip(
                image * np.random.uniform(0.7, 1.3), 0, 255
            ).astype(np.uint8)
        if np.random.random() > 0.5:
            image = cv2.flip(image, 1)
        return image

    def on_epoch_end(self):
        np.random.shuffle(self.indices)


# ─────────────────────────────────────────────────────────────────────────────
# Dataset loading
# ─────────────────────────────────────────────────────────────────────────────

def load_all_paths(data_dir):
    image_paths, labels = [], []
    for class_name, label in [('Drowsy', 1), ('Natural', 0)]:
        class_dir = os.path.join(data_dir, class_name)
        if not os.path.exists(class_dir):
            continue
        for fname in os.listdir(class_dir):
            if fname.lower().endswith(('.png', '.jpg', '.jpeg')):
                image_paths.append(os.path.join(class_dir, fname))
                labels.append(label)
    return image_paths, labels


# ─────────────────────────────────────────────────────────────────────────────
# 70 / 15 / 15 stratified split
# ─────────────────────────────────────────────────────────────────────────────

def split_dataset(image_paths, labels):
    """
    Two-step stratification split:
      Step 1 will devide into 70 % training data and 30 % temporary set.
      Step 2 will devide the temporary set into 50 % validation 50 % test set (which result in each = 15 % of total)
    """
    val_test_ratio = config.VAL_RATIO + config.TEST_RATIO   # 0.30
    val_of_temp    = config.VAL_RATIO / val_test_ratio       # 0.50

    train_paths, temp_paths, train_labels, temp_labels = train_test_split(
        image_paths, labels,
        test_size=val_test_ratio,
        random_state=config.RANDOM_SEED,
        stratify=labels,
    )
    val_paths, test_paths, val_labels, test_labels = train_test_split(
        temp_paths, temp_labels,
        test_size=1.0 - val_of_temp,
        random_state=config.RANDOM_SEED,
        stratify=temp_labels,
    )

    # Convert to plain lists so .count() works after split
    train_labels = list(train_labels)
    val_labels   = list(val_labels)
    test_labels  = list(test_labels)

    total = len(image_paths)
    print(f"\n── Dataset split ────────────────────────────────")
    print(f"  Total   : {total:>5}  images")
    print(f"  Train   : {len(train_paths):>5}  ({len(train_paths)/total*100:.1f} %)"
          f"  |  Drowsy: {sum(train_labels)}  Natural: {train_labels.count(0)}")
    print(f"  Val     : {len(val_paths):>5}  ({len(val_paths)/total*100:.1f} %)"
          f"  |  Drowsy: {sum(val_labels)}  Natural: {val_labels.count(0)}")
    print(f"  Test    : {len(test_paths):>5}  ({len(test_paths)/total*100:.1f} %)"
          f"  |  Drowsy: {sum(test_labels)}  Natural: {test_labels.count(0)}")
    print(f"─────────────────────────────────────────────────\n")

    return (train_paths, train_labels,
            val_paths,   val_labels,
            test_paths,  test_labels)


# ─────────────────────────────────────────────────────────────────────────────
# Helper — build generators for a given param combo
# ─────────────────────────────────────────────────────────────────────────────

def make_generators(train_paths, train_labels, val_paths, val_labels,
                    batch_size, face_detector):
    train_gen = DataGenerator(
        train_paths, train_labels, batch_size, face_detector, augment=True)
    val_gen = DataGenerator(
        val_paths, val_labels, batch_size, face_detector, augment=False)
    return train_gen, val_gen


# ─────────────────────────────────────────────────────────────────────────────
# Grid search
# ─────────────────────────────────────────────────────────────────────────────

def run_grid_search(train_paths, train_labels, val_paths, val_labels,
                    face_detector):
    param_names  = list(config.GRID_SEARCH_PARAMS.keys())
    param_values = list(config.GRID_SEARCH_PARAMS.values())
    combinations = list(itertools.product(*param_values))
    total        = len(combinations)

    print(f"\n══ Grid search: {total} combinations ══\n")

    results      = []
    best_val_acc = 0.0
    best_params  = None

    os.makedirs(config.MODEL_DIR, exist_ok=True)

    for run_idx, combo in enumerate(combinations, 1):
        params = dict(zip(param_names, combo))
        print(f"── Run {run_idx}/{total}  params: {params} ──")

        train_gen, val_gen = make_generators(
            train_paths, train_labels,
            val_paths,   val_labels,
            params['batch_size'], face_detector,
        )

        model = create_hybrid_model(
            learning_rate=params['learning_rate'],
            dropout_rate=params['dropout_rate'],
            dense_units=params['dense_units'],
        )

        gs_epochs = min(config.EPOCHS, 10)

        callbacks = [
            tf.keras.callbacks.EarlyStopping(
                monitor='val_loss', patience=3,
                restore_best_weights=True,
            ),
            tf.keras.callbacks.ReduceLROnPlateau(
                monitor='val_loss', factor=0.5,
                patience=2, min_lr=1e-6,
            ),
        ]

        history = model.fit(
            train_gen,
            validation_data=val_gen,
            epochs=gs_epochs,
            callbacks=callbacks,
            verbose=1,
            # ── Windows fix ───────────────────────────────────────────────────
            # use_multiprocessing=True crashes on Windows (spawn-based
            # multiprocessing cannot pickle Keras Sequence objects).
            # workers=1 + use_multiprocessing=False is safe on all platforms.
            workers=1,
            use_multiprocessing=False,
            max_queue_size=10,
        )

        val_acc  = max(history.history['val_accuracy'])
        val_loss = min(history.history['val_loss'])
        print(f"   → val_accuracy: {val_acc:.4f}  val_loss: {val_loss:.4f}\n")

        results.append({**params,
                        'val_accuracy': round(val_acc,  4),
                        'val_loss':     round(val_loss, 4)})

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_params  = params

        # Free GPU memory between runs
        tf.keras.backend.clear_session()

    # Save full results table
    results_path = os.path.join(config.MODEL_DIR, 'grid_search_results.json')
    with open(results_path, 'w') as f:
        json.dump(results, f, indent=2)

    print(f"══ Grid search complete ══")
    print(f"  Best val_accuracy : {best_val_acc:.4f}")
    print(f"  Best params       : {best_params}")
    print(f"  Results saved to  : {results_path}\n")

    return best_params


# ─────────────────────────────────────────────────────────────────────────────
# Final training with best params
# ─────────────────────────────────────────────────────────────────────────────

def train_final_model(train_paths, train_labels,
                      val_paths,   val_labels,
                      test_paths,  test_labels,
                      face_detector, best_params):

    print(f"── Final training  params: {best_params} ──\n")

    train_gen, val_gen = make_generators(
        train_paths, train_labels,
        val_paths,   val_labels,
        best_params['batch_size'], face_detector,
    )
    test_gen = DataGenerator(
        test_paths, test_labels,
        best_params['batch_size'], face_detector, augment=False,
    )

    model = create_hybrid_model(
        learning_rate=best_params['learning_rate'],
        dropout_rate=best_params['dropout_rate'],
        dense_units=best_params['dense_units'],
    )
    model.summary()

    callbacks = [
        tf.keras.callbacks.ModelCheckpoint(
            os.path.join(config.MODEL_DIR, 'best_model.h5'),
            monitor='val_accuracy', save_best_only=True,
            mode='max', verbose=1,
        ),
        tf.keras.callbacks.EarlyStopping(
            monitor='val_loss', patience=5,
            restore_best_weights=True,
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor='val_loss', factor=0.5,
            patience=3, min_lr=1e-6,
        ),
    ]

    history = model.fit(
        train_gen,
        validation_data=val_gen,
        epochs=config.EPOCHS,
        callbacks=callbacks,
        verbose=1,
        workers=1,                  # Windows-safe
        use_multiprocessing=False,  # Windows-safe
        max_queue_size=10,
    )

    # ── Evaluate on held-out test set ─────────────────────────────────────────
    print("\n── Test-set evaluation ──")
    test_results = model.evaluate(test_gen, verbose=1)
    for name, val in zip(model.metrics_names, test_results):
        print(f"  test_{name}: {val:.4f}")

    test_log = {
        'best_params': best_params,
        **{f'test_{n}': round(float(v), 4)
           for n, v in zip(model.metrics_names, test_results)},
    }
    with open(os.path.join(config.MODEL_DIR, 'test_results.json'), 'w') as f:
        json.dump(test_log, f, indent=2)

    plot_training_history(history)
    model.save(os.path.join(config.MODEL_DIR, 'final_model.h5'))
    print("\nFinal model saved.")

    return model, history


# ─────────────────────────────────────────────────────────────────────────────
# Plot
# ─────────────────────────────────────────────────────────────────────────────

def plot_training_history(history):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))

    axes[0].plot(history.history['accuracy'],     label='Train')
    axes[0].plot(history.history['val_accuracy'], label='Val')
    axes[0].set_title('Accuracy')
    axes[0].set_xlabel('Epoch'); axes[0].set_ylabel('Accuracy')
    axes[0].legend(); axes[0].grid(True)

    axes[1].plot(history.history['loss'],     label='Train')
    axes[1].plot(history.history['val_loss'], label='Val')
    axes[1].set_title('Loss')
    axes[1].set_xlabel('Epoch'); axes[1].set_ylabel('Loss')
    axes[1].legend(); axes[1].grid(True)

    plt.tight_layout()
    plt.savefig(os.path.join(config.MODEL_DIR, 'training_history.png'))
    plt.show()


# ─────────────────────────────────────────────────────────────────────────────
# Entry point
# ─────────────────────────────────────────────────────────────────────────────

def train_model():
    print("Initialising face detector...")
    face_detector = FaceDetector()

    # Load all image paths (try unified DATASET_DIR, fall back to train+test dirs)
    if os.path.exists(config.DATASET_DIR):
        all_paths, all_labels = load_all_paths(config.DATASET_DIR)
    else:
        print(f"DATASET_DIR not found ({config.DATASET_DIR}).")
        print("Falling back to TRAIN_DIR + TEST_DIR …")
        p1, l1 = load_all_paths(config.TRAIN_DIR)
        p2, l2 = load_all_paths(config.TEST_DIR)
        all_paths  = p1 + p2
        all_labels = l1 + l2

    if len(all_paths) == 0:
        print("\nERROR: No images found. Check your data directories in config.py.")
        return None, None

    all_labels = list(all_labels)

    # 70 / 15 / 15 stratified split
    (train_paths, train_labels,
     val_paths,   val_labels,
     test_paths,  test_labels) = split_dataset(all_paths, all_labels)

    # Grid search over config.GRID_SEARCH_PARAMS
    best_params = run_grid_search(
        train_paths, train_labels,
        val_paths,   val_labels,
        face_detector,
    )

    # Final training + test-set evaluation
    os.makedirs(config.MODEL_DIR, exist_ok=True)
    model, history = train_final_model(
        train_paths, train_labels,
        val_paths,   val_labels,
        test_paths,  test_labels,
        face_detector, best_params,
    )

    return model, history


if __name__ == "__main__":
    os.makedirs(config.MODEL_DIR, exist_ok=True)
    train_model()