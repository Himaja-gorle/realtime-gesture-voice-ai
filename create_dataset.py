import cv2
import mediapipe as mp
import numpy as np
import os
import csv

# Config
gesture_label = input("Enter gesture name: ")  # e.g., "Hello"
samples = 300  # Number of samples to collect
output_dir = "landmark_dataset"
os.makedirs(output_dir, exist_ok=True)
csv_path = os.path.join(output_dir, "gesture_landmarks.csv")

# Setup MediaPipe Hands
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(static_image_mode=False, max_num_hands=1)
mp_draw = mp.solutions.drawing_utils

# Prepare CSV
if not os.path.exists(csv_path):
    with open(csv_path, mode='w', newline='') as f:
        writer = csv.writer(f)
        header = [f"x{i}" for i in range(21)] + [f"y{i}" for i in range(21)] + ["label"]
        writer.writerow(header)

# Webcam loop
cap = cv2.VideoCapture(0)
count = 0

print(f"Show gesture '{gesture_label}' in front of webcam. Press ESC to stop.")

while cap.isOpened() and count < samples:
    ret, frame = cap.read()
    if not ret:
        break
    frame = cv2.flip(frame, 1)
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    result = hands.process(rgb)

    if result.multi_hand_landmarks:
        for hand_landmarks in result.multi_hand_landmarks:
            # Extract x and y for 21 landmarks
            x_list = [lm.x for lm in hand_landmarks.landmark]
            y_list = [lm.y for lm in hand_landmarks.landmark]
            data_row = x_list + y_list + [gesture_label]

            # Save to CSV
            with open(csv_path, mode='a', newline='') as f:
                writer = csv.writer(f)
                writer.writerow(data_row)
            count += 1

            mp_draw.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)

    cv2.putText(frame, f"Samples Collected: {count}/{samples}", (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
    cv2.imshow("Collecting Landmarks", frame)

    if cv2.waitKey(1) & 0xFF == 27:
        break

cap.release()
cv2.destroyAllWindows()