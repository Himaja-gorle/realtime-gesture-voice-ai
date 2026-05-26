import tkinter as tk
import cv2
import threading
import numpy as np
import mediapipe as mp
import pyttsx3
import time
from tensorflow.keras.models import load_model
from deepface import DeepFace
import os
import subprocess
import platform
from tkinter import messagebox

# ——— Load Models & Helpers ———
gesture_model = load_model("landmark_classifier.h5")
gesture_labels = np.load("landmark_dataset/label_classes.npy", allow_pickle=True)
face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(static_image_mode=False, max_num_hands=1)
mp_draw = mp.solutions.drawing_utils

# Text-to-Speech setup
engine = pyttsx3.init()
voices = engine.getProperty('voices')
engine.setProperty('voice', voices[0].id)

# Function to speak text
def speak(text):
    if speech_enabled.get():
        engine.say(text)
        engine.runAndWait()

# Cross-platform offline-safe function to open user manual
def open_manual():
    manual_path = "Gestures.docx"
    if os.path.exists(manual_path):
        try:
            if platform.system() == "Windows":
                os.startfile(manual_path)
            elif platform.system() == "Darwin":  # macOS
                subprocess.Popen(["open", manual_path])
            else:  # Linux and others
                subprocess.Popen(["xdg-open", manual_path])
        except Exception as e:
            messagebox.showerror("Error", f"Could not open the manual: {e}")
    else:
        messagebox.showerror("Error", f"User manual '{manual_path}' not found.")

# GUI application
app = tk.Tk()
app.title("SILENT SPEAK")
app.geometry("900x700")
app.resizable(False, False)
app.configure(bg="#ee82ee")  # violet theme

# Speech controls
speech_enabled = tk.BooleanVar(value=True)
rate_var = tk.IntVar(value=200)
volume_var = tk.DoubleVar(value=1.0)

# Flash label animation
def flash_label(lbl):
    orig = lbl.cget("bg")
    lbl.config(bg="#d17fd4")  # lighter violet flash
    lbl.after(200, lambda: lbl.config(bg=orig))

# Update TTS rate and volume
def update_rate(val):
    engine.setProperty('rate', rate_var.get())

def update_volume(val):
    engine.setProperty('volume', volume_var.get())

# Detection logic
is_running = False
prev_label = ""
last_spoken = time.time()

def start_detection():
    global is_running, prev_label, last_spoken
    is_running = True
    cap = cv2.VideoCapture(0)

    while is_running:
        ret, frame = cap.read()
        if not ret:
            break

        frame = cv2.flip(frame, 1)
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        # — Gesture Recognition —
        gesture_text = "None"
        detected = False
        result = hands.process(rgb)
        if result.multi_hand_landmarks:
            detected = True
            lm = result.multi_hand_landmarks[0]
            mp_draw.draw_landmarks(frame, lm, mp_hands.HAND_CONNECTIONS)
            xs = [p.x for p in lm.landmark]
            ys = [p.y for p in lm.landmark]
            feat = np.array(xs + ys).reshape(1, -1)
            pred = gesture_model.predict(feat)
            idx = np.argmax(pred)
            predicted_gesture = gesture_labels[idx]
            gesture_text = f"{predicted_gesture} ({pred[0][idx]:.2f})"

            if predicted_gesture != prev_label or (time.time() - last_spoken > 3):
                speak(predicted_gesture)
                prev_label = predicted_gesture
                last_spoken = time.time()
                flash_label(gesture_label)
        gesture_label.config(text=f"Gesture: {gesture_text}", fg="#FF6347")

        # — Emotion Recognition —
        emotion_text = "None"
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = face_cascade.detectMultiScale(gray, 1.1, 5)
        if len(faces) > 0:
            x, y, w, h = faces[0]
            face_img = frame[y:y+h, x:x+w]
            cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 0, 255), 2)
            try:
                analysis = DeepFace.analyze(face_img, actions=['emotion'], enforce_detection=False)
                dom = analysis[0]['dominant_emotion'] if isinstance(analysis, list) else analysis['dominant_emotion']
                emotion_text = dom
                cv2.putText(frame, dom, (x, y-10), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0,0,255), 2)

                if detected and (dom != prev_label or (time.time() - last_spoken > 3)):
                    speak(dom)
                    prev_label = dom
                    last_spoken = time.time()
                    flash_label(emotion_label)
            except:
                pass
        emotion_label.config(text=f"Expression: {emotion_text}", fg="#FF6347")

        cv2.imshow("Gesture with Facial Expression", frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()
    gesture_label.config(text="Gesture: Stopped", fg="black")
    emotion_label.config(text="Expression: Stopped", fg="black")

# Thread wrapper
def run_detection():
    threading.Thread(target=start_detection, daemon=True).start()

def stop_detection():
    global is_running
    is_running = False

# ——— GUI Layout ———
main_frame = tk.Frame(app, bg="#ee82ee")
main_frame.place(relx=0.5, rely=0.5, anchor='center')

# Title
title = tk.Label(main_frame, text="SILENT SPEAK", font=("Helvetica", 32, "bold"), bg="#ee82ee", fg="#4B0082")
title.pack(pady=20)

# Display labels
gesture_label = tk.Label(main_frame, text="Gesture: None", font=("Helvetica", 20), bg="#ee82ee", fg="black")
gesture_label.pack(pady=10)

emotion_label = tk.Label(main_frame, text="Expression: None", font=("Helvetica", 20), bg="#ee82ee", fg="black")
emotion_label.pack(pady=10)

# Control buttons
control_frame = tk.Frame(main_frame, bg="#ee82ee")
control_frame.pack(pady=20)
start_btn = tk.Button(control_frame, text="Start", font=("Helvetica", 16), width=10, bg="#00FFFF", fg="black", activebackground="#d17fd4", command=run_detection)
start_btn.grid(row=0, column=0, padx=20)
stop_btn = tk.Button(control_frame, text="Stop", font=("Helvetica", 16), width=10, bg="#00FFFF", fg="black", activebackground="#d17fd4", command=stop_detection)
stop_btn.grid(row=0, column=1, padx=20)

# Enable Speech checkbox
speech_check = tk.Checkbutton(main_frame, text="Enable Speech", var=speech_enabled, font=("Helvetica", 14), bg="#ee82ee", fg="black", selectcolor="#ee82ee")
speech_check.pack(pady=10)

# Settings sliders
settings_frame = tk.Frame(main_frame, bg="#ee82ee")
settings_frame.pack(pady=20)
settings_frame.grid_columnconfigure(0, weight=1)
settings_frame.grid_columnconfigure(1, weight=1)

rate_label = tk.Label(settings_frame, text="Speech Rate:", font=("Helvetica", 14), bg="#ee82ee", fg="black")
rate_label.grid(row=0, column=0, sticky="e")
rate_slider = tk.Scale(settings_frame, from_=100, to=300, orient="horizontal", var=rate_var, command=update_rate, length=200, bg="#444444", troughcolor="black", fg="white", highlightbackground="#ee82ee")
rate_slider.grid(row=0, column=1, sticky="w")

volume_label = tk.Label(settings_frame, text="Volume:", font=("Helvetica", 14), bg="#ee82ee", fg="black")
volume_label.grid(row=1, column=0, sticky="e")
volume_slider = tk.Scale(settings_frame, from_=0.0, to=1.0, resolution=0.1, orient="horizontal", var=volume_var, command=update_volume, length=200, bg="#444444", troughcolor="black", fg="white", highlightbackground="#ee82ee")
volume_slider.grid(row=1, column=1, sticky="w")

# User manual button
manual_btn = tk.Button(main_frame, text="Open User Manual", font=("Helvetica", 14), bg="#9370DB", fg="black",
                       activebackground="#d17fd4", command=open_manual)
manual_btn.pack(pady=10)

# Run app
app.mainloop()