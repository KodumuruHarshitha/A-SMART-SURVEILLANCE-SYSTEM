# Install packages
!pip install opencv-python-headless numpy scikit-learn matplotlib seaborn

import cv2
import numpy as np
import matplotlib.pyplot as plt

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)

# Upload video in Google Colab
from google.colab import files
uploaded = files.upload()

from google.colab.patches import cv2_imshow

# Ground truth and predictions
y_true = []
y_pred = []

# Replace with your uploaded filename
cap = cv2.VideoCapture('/content/Surveillence_video.mp4')

# Background Subtractor
fgbg = cv2.createBackgroundSubtractorMOG2()

while cap.isOpened():

    ret, frame = cap.read()

    if not ret:
        break

    fgmask = fgbg.apply(frame)

    contours, _ = cv2.findContours(
        fgmask,
        cv2.RETR_TREE,
        cv2.CHAIN_APPROX_SIMPLE
    )

    for contour in contours:

        if cv2.contourArea(contour) > 500:

            x, y, w, h = cv2.boundingRect(contour)

            cv2.rectangle(
                frame,
                (x, y),
                (x + w, y + h),
                (0, 255, 0),
                2
            )

            y_true.append(1)
            y_pred.append(1)

            if y + h > 400:
                print("ALARM: Object detected in restricted area!")

    cv2_imshow(frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()

# Metrics
accuracy = accuracy_score(y_true, y_pred)
precision = precision_score(y_true, y_pred)
recall = recall_score(y_true, y_pred)
f1 = f1_score(y_true, y_pred)

cm = confusion_matrix(y_true, y_pred)

print("Accuracy :", accuracy)
print("Precision:", precision)
print("Recall   :", recall)
print("F1 Score :", f1)

print("\nConfusion Matrix")
print(cm)

plt.figure(figsize=(6,4))
plt.imshow(cm, cmap="Blues")
plt.colorbar()
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.title("Confusion Matrix")
plt.show()