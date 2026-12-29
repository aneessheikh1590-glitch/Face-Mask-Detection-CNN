# Face Mask Detection Using CNN

**Live Demo:**  https://anees-face-mask-detection.streamlit.app/

## Introduction
A CNN trained from scratch with TensorFlow/Keras that classifies a face image as **Mask** or **No Mask**, with a Streamlit upload interface.

## Problem Statement
Checking by eye whether people wear masks is slow and error-prone. This project automates that check for a single close-up face image.

## Objectives
- Use a public image dataset with two classes.
- Train a CNN and evaluate it on unseen test images.
- Provide a simple interface to upload and classify images.

## Dataset Source
[chandrikadeb7/Face-Mask-Detection](https://github.com/chandrikadeb7/Face-Mask-Detection/tree/master/dataset), commit `7e50074`. The repository is MIT licensed; its images were collected from web and public sources, so use them for study only. The notebook downloads it automatically.

| Stage | Mask | No Mask | Total |
|---|---|---|---|
| Downloaded | 2165 | 1930 | 4095 |
| After removing 181 duplicates | 2108 | 1806 | 3914 |
| Train / Validation / Test | 1475 / 316 / 317 | 1264 / 271 / 271 | 2739 / 587 / 588 |

## Technologies Used
Python, TensorFlow/Keras, OpenCV, NumPy, Pillow, Scikit-learn, Matplotlib, Streamlit, Google Colab.

## CNN Architecture
Input 128x128x3 → augmentation (training only) → rescale to 0-1 → 4 × [Conv2D (32, 64, 128, 128) + ReLU + MaxPooling] → Flatten → Dense 128 ReLU → Dropout 0.5 → Dense 1 sigmoid. 830,913 parameters. Adam, binary cross-entropy, batch size 32, up to 25 epochs with EarlyStopping. Output ≥ 0.5 means No Mask.

## Project Structure
```
face_mask_detection.ipynb   training and evaluation
app.py                      Streamlit interface
requirements.txt
models/face_mask_cnn.keras  trained model
reports/                    graphs and screenshots
```

## Model Evaluation Results
Test set: 588 images. Precision, recall and F1 are for the No Mask class.

| Accuracy | Precision | Recall | F1-Score |
|---|---|---|---|
| 95.07% | 92.91% | 96.68% | 94.76% |

![Confusion matrix](reports/confusion_matrix.png)
![Accuracy](reports/accuracy_plot.png)
![Loss](reports/loss_plot.png)

## Installation Instructions
Needs 64-bit Python 3.11 or 3.12.
```
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
```

## How to Run the Application
```
streamlit run app.py
```
Open http://localhost:8501, and upload a JPG, JPEG, PNG or WEBP. Then click **Predict**.

If the largest detected face covers less than 10% of the photo, the app crops it (20% margin) before the CNN.

## Screenshots
![Mask](reports/app_mask.png)
Distant-face test (face pasted on a plain background, then auto-cropped):

![No Mask](reports/app_no_mask.png)

## Limitations
- OpenCV Haar Cascade often misses masked faces (it found 45 of 317 masked test faces). The app then warns and uses the full image.
- A cup, hand or heavy beard over the lower face can be classified as Mask.
- Test scores above are for full-image input, without the face-cropping step.
- An improperly worn mask (below the nose) is not a separate class.
- The two classes come partly from different sources, so the model may learn background or quality differences. Real-world accuracy will likely be lower.
- Duplicate removal catches exact and very similar copies only; the same person could appear in train and test. A check found 13 test images very similar to a training image; accuracy without them is 94.96%.
- Confidence is the model's score, not a guaranteed probability of being correct.

## Author Information
**Muhammad Anees**, 3rd-year AI & Data Science student, Karachi, Pakistan

[GitHub](https://github.com/aneessheikh1590-glitch) | [LinkedIn](https://www.linkedin.com/in/anees-sheikh-8646b9366/)
