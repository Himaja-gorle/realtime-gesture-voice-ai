import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout
from tensorflow.keras.utils import to_categorical

# Load dataset
data = pd.read_csv("landmark_dataset/gesture_landmarks.csv")

# Split features and labels
X = data.iloc[:, :-1].values.astype('float32')  # landmark coordinates
y = data.iloc[:, -1].values  # gesture labels

# Encode class labels
label_encoder = LabelEncoder()
y_encoded = label_encoder.fit_transform(y)
y_onehot = to_categorical(y_encoded)

# Save label classes for inference
np.save("landmark_dataset/label_classes.npy", label_encoder.classes_)

# Train/test split
X_train, X_test, y_train, y_test = train_test_split(X, y_onehot, test_size=0.2, random_state=42)

# Define simple dense neural network
model = Sequential([
    Dense(128, input_shape=(42,), activation='relu'),
    Dropout(0.3),
    Dense(64, activation='relu'),
    Dropout(0.3),
    Dense(len(label_encoder.classes_), activation='softmax')
])

model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])

# Train
model.fit(X_train, y_train, validation_data=(X_test, y_test), epochs=20, batch_size=16)

# Save model
model.save("landmark_classifier.h5")
print("Model saved as landmark_classifier.h5")