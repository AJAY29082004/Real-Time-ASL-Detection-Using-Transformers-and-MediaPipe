# Real-Time ASL Detection using Transformers and MediaPipe

## Overview

This project is a real-time American Sign Language (ASL) alphabet detection system built using:

- MediaPipe Hands
- Hugging Face Transformers
- SigLIP Image Classification
- OpenCV
- PyTorch

The system captures live webcam input, detects hand landmarks, extracts the hand region, and predicts ASL alphabets in real time with prediction smoothing and animated CNN visualization.

---

# Features

✅ Real-time webcam inference  
✅ Hand tracking using MediaPipe  
✅ Transformer-based image classification  
✅ Prediction smoothing buffer  
✅ Animated CNN visualization  
✅ GPU acceleration support (CUDA)  
✅ Real-time prediction confidence display  

---

# Tech Stack

| Technology | Usage |
|---|---|
| Python | Core Programming |
| OpenCV | Video Processing |
| MediaPipe | Hand Detection |
| PyTorch | Deep Learning |
| Transformers | Image Classification |
| NumPy | Numerical Operations |
| Pillow | Image Processing |

---

# Model Used

Hugging Face Model:

`prithivMLmods/Alphabet-Sign-Language-Detection`

---

# System Architecture

1. Webcam captures live frames
2. MediaPipe detects hand landmarks
3. Hand ROI is extracted
4. Transformer model classifies ASL alphabet
5. Prediction smoothing improves stability
6. Animated CNN visualization displays inference flow

---

# Installation

## Clone Repository

```bash
git clone https://github.com/YOUR_USERNAME/Real-Time-ASL-Detection-Using-Transformers-and-MediaPipe.git
```

## Move into Project Folder

```bash
cd Real-Time-ASL-Detection-Using-Transformers-and-MediaPipe
```

## Install Dependencies

```bash
pip install -r requirements.txt
```

---

# Run Project

```bash
python app.py
```

Press `Q` to quit the application.

---

# Requirements

```txt
opencv-python
mediapipe
numpy
Pillow
torch
transformers
```

---

# Future Improvements

- Sentence formation
- Word prediction
- Text-to-speech integration
- Multi-hand support
- Mobile deployment
- Web deployment using Streamlit

---

# Applications

- Accessibility Technology
- Real-time Sign Language Recognition
- Human Computer Interaction
- Assistive AI Systems
- Educational Tools

---

# Demo

Add screenshots and demo videos here after uploading.

Example:

```markdown
![Demo](assets/demo.png)
```

---

# Author

Ajay Kumar

---

# License

This project is licensed under the MIT License.
