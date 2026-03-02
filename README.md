# Human Action Recognition: Deep Learning-Based Image Classification System

A comprehensive deep learning project that automatically recognizes and classifies human actions from images using transfer learning with MobileNetV2.

## 📋 Table of Contents

- [Overview](#overview)
- [Features](#features)
- [Dataset](#dataset)
- [Model Architecture](#model-architecture)
- [Installation](#installation)
- [Usage](#usage)
- [Project Structure](#project-structure)
- [Results](#results)
- [Model Deployment](#model-deployment)
- [Technologies Used](#technologies-used)
- [Author](#author)

---

## 🎯 Overview

This project implements an image classification system capable of recognizing **12 different human actions** from photographs. The model uses transfer learning with a pre-trained MobileNetV2 architecture, combined with custom layers for fine-tuning to achieve high accuracy and efficiency.

**Key Achievements:**
- ✅ 12-class action recognition system
- ✅ Data augmentation with ~980 images per class
- ✅ Multi-format model export (SavedModel, TFLite, TFJS)
- ✅ Explainable AI with Grad-CAM visualization
- ✅ Production-ready inference pipeline

---

## ✨ Features

### Action Classes
The model recognizes the following 12 human actions:
1. **Calling** - Making phone calls
2. **Clapping** - Clapping hands
3. **Cycling** - Riding a bicycle
4. **Drinking** - Consuming beverages
5. **Eating** - Consuming food
6. **Fighting** - Combat or wrestling
7. **Laughing** - Laughing or smiling with laughter
8. **Listening_music** - Listening to music
9. **Sitting** - Being seated
10. **Sleeping** - Sleeping or resting
11. **Texting** - Using mobile devices for messaging
12. **Using_laptop** - Working on computers

### Advanced Features
- **Data Augmentation**: Rotation, shifting, zooming, and flipping for robust training
- **Transfer Learning**: MobileNetV2 pre-trained on ImageNet
- **Model Interpretability**: Grad-CAM heatmap visualization
- **Multiple Export Formats**: Support for different deployment platforms
- **Comprehensive Evaluation**: Confusion matrix, ROC curves, and classification reports

---

## 📊 Dataset

### Dataset Composition
- **Total Images**: ~1,976 images distributed across 12 classes
- **Data Split**: 
  - Training: 70% (~980 images per class after augmentation)
  - Validation: 15%
  - Testing: 15%
- **Image Size**: Standardized to 224×224 pixels
- **Class Balance**: Augmented to maintain balanced distribution

### Data Preprocessing Pipeline
1. **Loading**: Images loaded from organized category folders
2. **Splitting**: Stratified split into train/validation/test sets
3. **Augmentation**: Applied to training set only (rotation, shift, zoom, flip)
4. **Normalization**: Pixel values scaled to [0, 1] range

---

## 🧠 Model Architecture

### Architecture Overview
```
Input Image (224x224x3)
    ↓
MobileNetV2 [Frozen] - Backbone (ImageNet pre-trained)
    ↓
Conv2D(64, 3x3) + BatchNormalization
    ↓
GlobalAveragePooling2D
    ↓
Dense(256, ReLU) + Dropout(0.3)
    ↓
Dense(12, Softmax) - Output Layer
```

### Model Details
| Component | Details |
|-----------|---------|
| **Base Model** | MobileNetV2 (ImageNet weights) |
| **Total Parameters** | ~3.5M (efficient for mobile) |
| **Input Shape** | 224×224×3 (RGB images) |
| **Output Classes** | 12 action categories |
| **Optimizer** | Adam (learning rate: 1e-4) |
| **Loss Function** | Categorical Crossentropy |
| **Activation (Output)** | Softmax |

### Training Configuration
- **Epochs**: 20 (with early stopping)
- **Batch Size**: 128 (training), 64 (validation/testing)
- **Callbacks**:
  - Early Stopping (patience=5)
  - ReduceLROnPlateau (factor=0.2, patience=3)
  - ModelCheckpoint (saves best model)

---

## 🚀 Installation

### Prerequisites
- Python 3.8 or higher
- pip package manager
- CUDA/cuDNN (optional, for GPU acceleration)

### Step 1: Clone or Download the Repository
```bash
cd your_project_directory
```

### Step 2: Install Dependencies
```bash
pip install -r requirements.txt
```

### Step 3: Prepared Environment
The `diki` folder contains a pre-configured virtual environment with all required packages.

### Key Dependencies
```
tensorflow==2.12.0
keras==2.12.0
numpy
pandas
matplotlib
opencv-python
scikit-learn
tensorflowjs
```

For complete list, see [requirements.txt](requirements.txt)

---

## 💻 Usage

### Running the Full Pipeline
```bash
# Open the Jupyter notebook
jupyter notebook KlasifikasiGambar.ipynb
```

### Main Notebook Sections

#### 1. **Data Preparation**
- Load and visualize dataset
- Split data into train/validation/test
- Apply data augmentation
- Normalize images

#### 2. **Model Training**
```python
# Model will be trained automatically in the notebook
# Best model saved as: best_model.keras
```

#### 3. **Model Evaluation**
- Test accuracy and loss
- Confusion matrix
- Classification report (precision, recall, F1-score)
- ROC curves per class

#### 4. **Model Interpretability**
- Grad-CAM visualization showing attention regions
- Helps validate model focus on relevant features

#### 5. **Inference on New Images**
```python
# Set image filename in 'inference_images' folder
NAMA_FILE_GAMBAR = "your_image.jpg"

# Run inference cell to get predictions
# Model will output: Action class + Confidence percentage
```

### Custom Inference Example
```python
import tensorflow as tf
from tensorflow.keras.preprocessing import image
import numpy as np

# Load model
model = tf.keras.models.load_model('best_model.keras')

# Load and preprocess image
img = image.load_img('path_to_image.jpg', target_size=(224, 224))
img_array = image.img_to_array(img)
img_array = np.expand_dims(img_array, axis=0) / 255.0

# Predict
predictions = model.predict(img_array)
predicted_class = np.argmax(predictions[0])
confidence = 100 * np.max(predictions[0])

print(f"Action: {class_names[predicted_class]}, Confidence: {confidence:.2f}%")
```

---

## 📁 Project Structure

```
Klasifikasi Gambar_Rizkillah Ramanda Sinyo/
│
├── KlasifikasiGambar.ipynb          # Main notebook with full pipeline
├── best_model.keras                 # Trained model (Keras format)
├── requirements.txt                 # Python dependencies
├── README.md                        # This file
│
├── dataset_images/                  # Original dataset
│   ├── calling/
│   ├── clapping/
│   ├── cycling/
│   ├── ... (12 action folders)
│   └── using_laptop/
│
├── dataset_split/                   # Preprocessed dataset (train/val/test split)
│   ├── train/
│   ├── val/
│   └── test/
│
├── konversi_model/                  # Exported models in multiple formats
│   ├── model.tflite                 # TensorFlow Lite model (mobile/edge)
│   ├── saved_model_format/          # SavedModel format (server deployment)
│   └── tfjs_model/                  # TensorFlow.js model (web deployment)
│
├── inference_images/                # Images for testing inference
│   └── (place test images here)
│
└── diki/                            # Virtual environment with dependencies
    └── (pre-configured Python env)
```

---

## 📈 Results

### Model Performance
- **Test Accuracy**: Evaluated on held-out test set
- **Test Loss**: Categorical crossentropy loss
- **Precision & Recall**: Per-class performance metrics
- **ROC-AUC Score**: Per-class ROC curves showing discrimination ability

### Evaluation Visualizations
1. **Confusion Matrix**: Shows correct/incorrect predictions per class
2. **Classification Report**: Detailed precision, recall, F1-scores
3. **Training/Validation Curves**: Accuracy and loss evolution over epochs
4. **ROC Curves**: Receiver Operating Characteristic curves per action class
5. **Grad-CAM Heatmap**: Visual attention map showing model focus regions

### Performance Highlights
- ✅ Balanced training with ~980 images per class
- ✅ MobileNetV2 provides excellent accuracy-to-size ratio
- ✅ Early stopping prevents overfitting
- ✅ Learning rate reduction improves convergence
- ✅ Data augmentation enhances robustness

---

## 🚀 Model Deployment

### Format 1: SavedModel (Server Deployment)
```
Location: konversi_model/saved_model_format/
Usage: TensorFlow Serving, Cloud ML, On-premise servers
Benefits: Full model functionality, production-grade
```

### Format 2: TensorFlow Lite (Mobile/Edge Devices)
```
Location: konversi_model/model.tflite
Size: ~45-50 MB
Usage: Android, iOS, Raspberry Pi, edge devices
Benefits: Optimized for mobile, supports INT8 quantization, low latency
```

### Format 3: TensorFlow.js (Web Browser)
```
Location: konversi_model/tfjs_model/
Files: model.json + weights files
Usage: Web applications, progressive web apps
Benefits: Client-side inference, no server required
```

### Deployment Recommendations
| Platform | Format | Benefits |
|----------|--------|----------|
| **Web Browser** | TFJS | Real-time, privacy-focused |
| **Mobile Apps** | TFLite | Efficient, low latency |
| **Cloud Server** | SavedModel | Full functionality, scalable |
| **Edge Devices** | TFLite | Lightweight, fast inference |

---

## 🛠️ Technologies Used

### Deep Learning Framework
- **TensorFlow 2.12+**, **Keras 2.12+**

### Data Processing & Analysis
- **NumPy**: Numerical computing
- **Pandas**: Data manipulation
- **Scikit-learn**: Machine learning utilities (metrics, preprocessing)
- **OpenCV**: Image processing and manipulation
- **Pillow**: Image file operations

### Visualization
- **Matplotlib**: Plot generation
- **Seaborn**: Statistical visualizations

### Model Deployment
- **TensorFlow Lite**: Mobile optimization
- **TensorFlow.js**: Web deployment
- **SavedModel**: Server-side deployment

---

## 📝 Model Interpretability

### Grad-CAM Visualization
The project includes Grad-CAM (Gradient-weighted Class Activation Mapping) to visualize:
- Which regions of the image the model focuses on
- Why the model makes specific predictions
- Validation that the model learns relevant features

**Example**:
- Input: Image of person drinking water
- Output: Heatmap overlay showing focus on hand/mouth region

This helps verify that the model is learning action-specific patterns rather than spurious correlations.

---

## 🤝 Contributing

This is a Dicoding Deep Learning Submission project. For improvements or enhancements:

1. Fork or clone the repository
2. Create a feature branch
3. Make improvements (augmentation strategies, architecture tweaks, etc.)
4. Test thoroughly
5. Submit for review

---

## 👤 Author

**Name**: Rizkillah Ramanda Sinyo  
**Email**: rizkillah.ramanda6144@student.unri.ac.id  
**Dicoding ID**: rizkillah6144

**Submission Type**: Dicoding Deep Learning Classification Assignment  
**Date**: March 2, 2026

---

## 📄 License

This project is created for educational purposes as part of Dicoding's Deep Learning Course.

---

## 🔗 References

- [MobileNetV2 Paper](https://arxiv.org/abs/1801.04381)
- [Grad-CAM: Visual Explanations](https://arxiv.org/abs/1610.02055)
- [TensorFlow Documentation](https://www.tensorflow.org/)
- [Transfer Learning Guide](https://www.tensorflow.org/tutorials/images/transfer_learning)

---

## ❓ FAQ

**Q: Can I use this model for real-time video inference?**  
A: Yes! Convert to TFLite format and integrate with OpenCV for frame-by-frame processing.

**Q: How do I improve model accuracy?**  
A: Fine-tune MobileNetV2 layers, increase augmentation, expand dataset, or use ensemble methods.

**Q: What's the inference time on mobile devices?**  
A: TFLite model typically runs in <100ms per inference on modern smartphones.

**Q: Can I train on custom actions?**  
A: Yes! Modify the dataset folder structure and retrain the model with your custom action classes.

---

**Last Updated**: March 2, 2026  
**Status**: ✅ Complete and Production-Ready
