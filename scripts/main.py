import os
import tkinter as tk
from tkinter import filedialog
from scripts.train_model import train_and_save
from scripts.evaluate import evaluate_model
from scripts.webcam_test import run_webcam
import tensorflow as tf
import cv2
import numpy as np

train_dir = "data/train"
test_dir = "data/test"
model_path = "models/emotion_model.h5"
labels = ["angry","disgust","fear","happy","neutral","sad","surprise"]

def predict_image(model_path, labels):
    root = tk.Tk()
    root.withdraw()
    file_path = filedialog.askopenfilename(title="Select an image file",
                                           filetypes=[("Image files", "*.jpg *.jpeg *.png")])
    if not file_path:
        print("No file selected")
        return

    model = tf.keras.models.load_model(model_path)
    img = cv2.imread(file_path, cv2.IMREAD_GRAYSCALE)
    img = cv2.resize(img, (48,48))
    img = img.astype("float32") / 255.0
    img = np.expand_dims(img, axis=-1)
    img = np.expand_dims(img, axis=0)
    preds = model.predict(img)[0]
    label = labels[np.argmax(preds)]
    print(f"Predicted Emotion: {label}")

def menu():
    while True:
        print("\n===== Emotion Recognition Menu =====")
        print("1. Train Model")
        print("2. Evaluate Model")
        print("3. Test with Webcam")
        print("4. Upload Image for Prediction")
        print("5. Exit")
        choice = input("Enter choice (1-5): ")

        if choice == "1":
            train_and_save(train_dir, test_dir, model_path=model_path, epochs=30)
        elif choice == "2":
            loss, acc = evaluate_model(model_path, test_dir)
            print(f"Test Accuracy: {acc*100:.2f}%")
        elif choice == "3":
            run_webcam(model_path, labels)
        elif choice == "4":
            predict_image(model_path, labels)
        elif choice == "5":
            print("Exiting program...")
            break
        else:
            print("Invalid choice. Try again.")

if __name__ == "__main__":
    os.makedirs("models", exist_ok=True)
    menu()
