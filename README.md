# Medical Image Interpretation System

A deep learning-based project that analyzes **chest X-ray images** to detect **pneumonia** using Convolutional Neural Networks (CNN). This project is useful for assisting in early diagnosis and medical image analysis.

---

## Table of Contents

- [Installation](#installation)
- [Usage](#usage)
- [Model](#model)
- [Technologies Used](#technologies-used)

---

## Installation

Instructions to set up the project locally:

```bash
# Clone the repository
git clone <repo-link>
cd <project-folder>

# Create virtual environment
python -m venv venv

# Activate environment (Windows)
venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```
## Usage
After installation, run the following commands:

```bash
python train.py
python evaluate.py
python predict_random.py
```
## Model
The project uses a **Convolutional Neural Network (CNN)** for medical image classification.

### Architecture:
- Conv2D layers for feature extraction  
- MaxPooling layers for downsampling  
- Dropout layers to reduce overfitting  
- Flatten layer  
- Dense (Fully Connected) layers  
- Output layer (Binary classification: Normal vs Pneumonia)

## Technologies Used
- **Python**
- **TensorFlow & Keras** – deep learning framework for model development  
- **CNN (Convolutional Neural Networks)** – for medical image classification  
- **Keras ImageDataGenerator** – real-time data augmentation and preprocessing  
- **Matplotlib** – visualization of model performance (accuracy & loss curves)  
