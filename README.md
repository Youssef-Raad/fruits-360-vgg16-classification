# 🍎 Fruits-360 VGG16 Image Classification

Multi-class image classification on the **Fruits-360 (`fruits-360_original-size`)** dataset across **163 classes** using transfer learning and fine-tuning with **VGG16** in TensorFlow/Keras.

## 📂 Dataset
- Downloaded via `kagglehub` (`moltean/fruits`), using `fruits-360_original-size/fruits-360-original-size`.
- Splits loaded at `64x64` resolution (`batch_size=20`, `categorical` labels):
  - **Training:** 59,670 images (with rotation, shift, shear, zoom, and horizontal flip augmentation)
  - **Validation:** 29,845 images
  - **Test:** 29,670 images

## 🧠 Model & Training Pipeline
- **Base Model:** Pretrained `VGG16` (`include_top=False`, `input_shape=(64, 64, 3)`) with weights frozen initially.
- **Classification Head:** `GlobalAveragePooling2D` → `Dense(256, activation='relu')` → `BatchNormalization` → `Dropout(0.3)` → `Dense(163, activation='softmax')`.
- **Stage 1 (Feature Extraction):** Compiled with `Adam` and `categorical_crossentropy`, trained for 5 epochs (`75` steps/epoch, `25` validation steps) with `ReduceLROnPlateau` and `EarlyStopping`.
- **Stage 2 (Fine-Tuning):** Unfroze the last 5 layers of `VGG16` (keeping `BatchNormalization` frozen) and trained with `Adam(learning_rate=1e-5)`.

## 📊 Results
- **Test Evaluation (50 steps):**
  - **Test Accuracy:** `0.3660`
  - **Test Loss:** `2.7532`
- Includes training/validation accuracy and loss curves as well as sample test image prediction visualizations.

## 🛠️ Tech Stack
- Python, TensorFlow / Keras, NumPy, Matplotlib, `kagglehub`, Google Colab
