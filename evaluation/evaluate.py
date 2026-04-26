# evaluation/evaluate.py
import os
import sys
import json
import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, roc_auc_score, confusion_matrix,
                             classification_report, roc_curve)

# Add project root to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import config
from src.preprocess import FaceDetector
from src.model import create_hybrid_model
from src.train import DataGenerator, load_all_paths, split_dataset

# ==================== GPU configuration ====================
gpus = tf.config.experimental.list_physical_devices('GPU')
if gpus:
    try:
        for gpu in gpus:
            tf.config.experimental.set_memory_growth(gpu, True)
        print(f"TensorFlow GPU(s) available: {len(gpus)}")
    except RuntimeError as e:
        print("GPU configuration error:", e)
else:
    print("No GPU found. Evaluation will run on CPU.")
# ============================================================

def load_best_model(model_dir=config.MODEL_DIR):
    """Load the best model (prefer best_model.h5 over final_model.h5)."""
    best_path = os.path.join(model_dir, 'best_model.h5')
    final_path = os.path.join(model_dir, 'final_model.h5')
    if os.path.exists(best_path):
        print(f"Loading model: {best_path}")
        return tf.keras.models.load_model(best_path)
    elif os.path.exists(final_path):
        print(f"Loading model: {final_path}")
        return tf.keras.models.load_model(final_path)
    else:
        raise FileNotFoundError(f"No model found in {model_dir}")

def load_best_params(results_path=os.path.join(config.MODEL_DIR, 'test_results.json')):
    """Load best_params from test_results.json (saved during training)."""
    if os.path.exists(results_path):
        with open(results_path, 'r') as f:
            data = json.load(f)
        return data.get('best_params', {})
    else:
        print("test_results.json not found. Using default batch_size=32.")
        return {'batch_size': 32}   # fallback

def evaluate_model(model, test_gen):
    """Run predictions and compute metrics."""
    y_true = []
    y_pred_proba = []
    y_pred_class = []

    print("Evaluating on test set...")
    for batch_inputs, batch_labels in test_gen:
        preds = model.predict(batch_inputs, verbose=0)
        y_true.extend(batch_labels)
        y_pred_proba.extend(preds.flatten())
        y_pred_class.extend((preds >= 0.5).astype(int).flatten())

    y_true = np.array(y_true)
    y_pred_class = np.array(y_pred_class)
    y_pred_proba = np.array(y_pred_proba)

    # Metrics
    accuracy = accuracy_score(y_true, y_pred_class)
    precision = precision_score(y_true, y_pred_class)
    recall = recall_score(y_true, y_pred_class)
    f1 = f1_score(y_true, y_pred_class)
    auc = roc_auc_score(y_true, y_pred_proba)

    # Confusion matrix
    cm = confusion_matrix(y_true, y_pred_class)
    # Classification report
    report = classification_report(y_true, y_pred_class,
                                   target_names=['Natural (Open)', 'Drowsy (Closed)'],
                                   output_dict=True)

    metrics = {
        'accuracy': float(accuracy),
        'precision': float(precision),
        'recall': float(recall),
        'f1_score': float(f1),
        'auc_roc': float(auc),
        'confusion_matrix': cm.tolist(),
        'classification_report': report
    }
    return metrics, y_true, y_pred_proba, y_pred_class

def plot_confusion_matrix(cm, save_path):
    plt.figure(figsize=(6,5))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=['Natural', 'Drowsy'],
                yticklabels=['Natural', 'Drowsy'])
    plt.xlabel('Predicted')
    plt.ylabel('True')
    plt.title('Confusion Matrix')
    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()
    print(f"Confusion matrix saved to {save_path}")

def plot_roc_curve(y_true, y_pred_proba, save_path):
    fpr, tpr, _ = roc_curve(y_true, y_pred_proba)
    auc = roc_auc_score(y_true, y_pred_proba)
    plt.figure(figsize=(6,5))
    plt.plot(fpr, tpr, label=f'ROC curve (AUC = {auc:.3f})')
    plt.plot([0,1], [0,1], 'k--')
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('Receiver Operating Characteristic (ROC) Curve')
    plt.legend(loc='lower right')
    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()
    print(f"ROC curve saved to {save_path}")

def save_metrics_json(metrics, save_path):
    with open(save_path, 'w') as f:
        json.dump(metrics, f, indent=4)
    print(f"Metrics JSON saved to {save_path}")

def main():
    # Create evaluation output directory
    os.makedirs('evaluation', exist_ok=True)

    # 1. Load face detector
    print("Initializing face detector...")
    face_detector = FaceDetector()

    # 2. Load all image paths (same logic as train.py)
    if os.path.exists(config.DATASET_DIR):
        all_paths, all_labels = load_all_paths(config.DATASET_DIR)
    else:
        print(f"DATASET_DIR not found ({config.DATASET_DIR}).")
        print("Falling back to TRAIN_DIR + TEST_DIR …")
        p1, l1 = load_all_paths(config.TRAIN_DIR)
        p2, l2 = load_all_paths(config.TEST_DIR)
        all_paths = p1 + p2
        all_labels = l1 + l2

    if len(all_paths) == 0:
        print("ERROR: No images found. Check your data directories in config.py.")
        return

    all_labels = list(all_labels)

    # 3. Perform stratified split to get test set (same as training)
    (_, _,
     _, _,
     test_paths, test_labels) = split_dataset(all_paths, all_labels)

    print(f"\nTest set size: {len(test_paths)} images")

    # 4. Load best hyperparameters (batch size)
    best_params = load_best_params()
    batch_size = best_params.get('batch_size', 32)

    # 5. Create test generator
    test_gen = DataGenerator(
        test_paths, test_labels, batch_size, face_detector,
        augment=False, target_size=config.IMG_SIZE
    )

    # 6. Load trained model
    model = load_best_model()

    # 7. Evaluate
    metrics, y_true, y_pred_proba, y_pred_class = evaluate_model(model, test_gen)

    # 8. Print summary
    print("\n========== Evaluation Results ==========")
    print(f"Accuracy : {metrics['accuracy']:.4f}")
    print(f"Precision: {metrics['precision']:.4f}")
    print(f"Recall   : {metrics['recall']:.4f}")
    print(f"F1-Score : {metrics['f1_score']:.4f}")
    print(f"AUC-ROC  : {metrics['auc_roc']:.4f}")
    print("========================================\n")

    # 9. Save plots and JSON
    plot_confusion_matrix(np.array(metrics['confusion_matrix']),
                          os.path.join('evaluation', 'confusion_matrix.png'))
    plot_roc_curve(y_true, y_pred_proba,
                   os.path.join('evaluation', 'roc_curve.png'))
    save_metrics_json(metrics, os.path.join('evaluation', 'metrics.json'))

    # Optionally save classification report as text
    report_text = classification_report(y_true, y_pred_class,
                                        target_names=['Natural', 'Drowsy'])
    with open(os.path.join('evaluation', 'classification_report.txt'), 'w') as f:
        f.write(report_text)

    print("Evaluation complete. All results saved in 'evaluation' folder.")

if __name__ == "__main__":
    main()