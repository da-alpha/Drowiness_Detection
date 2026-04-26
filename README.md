# drowsiness_detection
Driver Drowsiness Detection System Based On Eyes Closure
Below is a complete `README.md` file suitable for your GitHub repository. It includes all essential sections: project description, requirements, installation, usage, dataset, results, and acknowledgments.

---

```markdown
# Driver Drowsiness Detection System

A real‑time driver drowsiness detection system using a hybrid deep learning model (MobileNetV2 + Eye Aspect Ratio) with a modern PyQt5 interface. The system detects eye closures, computes drowsiness metrics, and triggers an audio‑visual alert when the driver shows signs of fatigue.

---

## 🚀 Features

- **Hybrid CNN + EAR model** – fuses visual features from MobileNetV2 with geometric Eye Aspect Ratio measurements.
- **Real‑time performance** – asynchronous GPU inference, frame skipping for dlib, >30 FPS on a laptop RTX 4050.
- **Grid search hyperparameter tuning** – automatically finds optimal learning rate, batch size, dropout, and dense units.
- **Stratified 70‑15‑15 data split** – ensures balanced class distribution.
- **Comprehensive evaluation** – confusion matrix, ROC curve, accuracy, precision, recall, F1, AUC.
- **Modern PyQt5 GUI** – live video feed, adjustable threshold, blink counter, and audio alarm.

---

## 📁 Repository Structure

```
driver-drowsiness-detection/
├── data/                 # (optional) place dataset here
├── src/
│   ├── train.py          # training + grid search pipeline
│   ├── preprocess.py     # face/eye detection & EAR
│   ├── model.py          # hybrid and CNN models
│   └── config.py         # all configuration parameters
├── app/
│   └── main.py           # PyQt5 real‑time application
├── evaluation/
│   └── evaluate.py       # post‑training evaluation script
├── models/               # saved models and training history
├── requirements.txt
├── shape_predictor_68_face_landmarks.dat (download, see below)
└── README.md
```

---

## ⚙️ Requirements

- Python 3.9 or 3.10
- TensorFlow 2.10 (GPU version recommended)
- NVIDIA GPU + CUDA 11.2 + cuDNN 8.1 (for GPU acceleration)
- Other dependencies listed in `requirements.txt`

Install all dependencies with:

```bash
pip install -r requirements.txt
```

**Important**: The `dlib` library requires a pre‑compiled wheel on Windows. Download the appropriate wheel from [Dlib Windows Wheels](https://github.com/z-mahmud22/Dlib_Windows_Python3.x/releases) and install it manually.

---

## 📦 Installation

1. **Clone the repository**

   ```bash
   git clone https://github.com/yourusername/driver-drowsiness-detection.git
   cd driver-drowsiness-detection
   ```

2. **Create a virtual environment**

   ```bash
   python -m venv venv
   source venv/bin/activate      # Linux/Mac
   venv\Scripts\activate          # Windows
   ```

3. **Install dependencies**

   ```bash
   pip install -r requirements.txt
   # If on Windows, additionally install dlib from a pre‑compiled wheel
   ```

4. **Download the dlib facial landmark predictor**

   ```bash
   # Download from:
   http://dlib.net/files/shape_predictor_68_face_landmarks.dat.bz2
   # Extract the .dat file and place it in the project root.
   ```

5. **Prepare the dataset** (see below)

---

## 📊 Dataset

The project uses the **"Stay Awake, Stay Safe"** dataset from Kaggle.

- **Link**: [Kaggle Dataset](https://www.kaggle.com/datasets/yasharjebraeily/stay-awake-stay-safe)
- **Content**: 7,342 images – 3,671 “Drowsy” (eyes closed) and 3,671 “Natural” (eyes open).
- **Setup**: Place the downloaded `data/` folder (containing `Drowsy/` and `Natural/`) inside the project’s `data/data/` directory.

After placing the dataset, the training script will automatically split it into **70% training, 15% validation, 15% testing** with stratification.

---

## 🏋️ Training

Run the training pipeline (includes grid search and final model training):

```bash
python src/train.py
```

What happens:
- Loads all images, performs stratified split.
- Runs grid search over 24 hyperparameter combinations (learning rate, batch size, dropout, dense units).
- Trains a final model with the best parameters.
- Saves the best model to `models/best_model.h5` and training history plot.

**Outputs** (saved in `models/`):
- `best_model.h5` / `final_model.h5`
- `grid_search_results.json`
- `test_results.json`
- `training_history.png`

---

## 📈 Evaluation

After training, evaluate the final model on the held‑out test set:

```bash
python evaluation/evaluate.py
```

This will produce:
- Console output of metrics (accuracy, precision, recall, F1, AUC).
- `evaluation/confusion_matrix.png`
- `evaluation/roc_curve.png`
- `evaluation/metrics.json`
- `evaluation/classification_report.txt`

---

## 🎥 Real‑Time Detection

Launch the PyQt5 application:

```bash
python app/main.py
```

**Controls**:
- **Start Detection** – begins webcam capture and drowsiness monitoring.
- **Stop Detection** – stops the camera.
- **Threshold Slider** – adjusts the probability threshold for “closed eye” classification (default 0.5).
- **Alarm** – plays `alert.wav` when drowsy state persists for ~1.6 seconds (48 frames).

The interface shows:
- Live video with face bounding box.
- Eye state (Open / Closed) and confidence.
- Current EAR value and blink counter.
- A horizontal bar indicating eye‑closure duration.
- Overall status: SAFE / WARNING / DROWSY.

---

## 📊 Results

The final hybrid model achieves the following performance on the test set:

| Metric               | Value   |
|----------------------|---------|
| Accuracy             | 97.68%  |
| Precision (Drowsy)   | 95.58%  |
| Recall (Drowsy)      | 96.86%  |
| F1‑score (Drowsy)    | 96.21%  |
| AUC‑ROC              | 0.995   |
| False Positive Rate  | 2.4%    |
| False Negative Rate  | 3.1%    |

**Confusion Matrix**:

```
              Predicted
              Natural  Drowsy
Actual Natural   413      10
       Drowsy      7     216
```

Training curves and ROC curve are available in the `models/` and `evaluation/` folders after running the scripts.

---

## 🧠 Hybrid Model Architecture

- **Image branch**: MobileNetV2 (frozen, pre‑trained on ImageNet) → Global Average Pooling → Dense(128) → Dropout.
- **EAR branch**: Input (left EAR, right EAR) → Dense(16) → Dense(32).
- **Fusion**: Concatenate features → Dense(64) → Dropout → Sigmoid output.
- **Optimiser**: Adam, learning rate = 0.001 (after grid search).
- **Loss**: Binary cross‑entropy.

---

## 🛠️ Customisation

All important parameters are centralised in `src/config.py`. You can modify:

- Dataset paths, split ratios, random seed.
- Default image size, batch size, epochs.
- Grid search hyperparameter ranges.
- EAR threshold, consecutive frames threshold.
- Camera resolution and target FPS.

---

## 🤝 Acknowledgements

- Dataset: [Stay Awake, Stay Safe](https://www.kaggle.com/datasets/yasharjebraeily/stay-awake-stay-safe) by Yashar Jebraeily.
- dlib facial landmark predictor.
- TensorFlow, OpenCV, PyQt5, scikit‑learn.

---

## 📄 License

This project is for academic purposes. You may use and modify it for non‑commercial research.

---

## 👥 Authors

[Your Name] – [Your Email / GitHub link]

---

## ⚠️ Notes

- The dlib face detector runs on CPU by default unless you compile it with CUDA support. The frame‑skip strategy (every 3rd frame) keeps CPU usage low even without GPU.
- For GPU inference, ensure TensorFlow 2.10, CUDA 11.2, and cuDNN 8.1 are correctly installed.
- The alarm sound file `alert.wav` must be placed in the project root or you can change the path in `config.py`.

---

## 🚦 Example Usage (Quick Start)

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Download dlib landmark file and place in root

# 3. Prepare dataset in data/data/

# 4. Train the model
python src/train.py

# 5. Evaluate
python evaluation/evaluate.py

# 6. Run real‑time detection
python app/main.py
```

---

Enjoy drowsiness detection! 😴🚫