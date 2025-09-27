import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout
from scripts.preprocess import load_data

def create_model(input_shape=(48,48,1), num_classes=7):
    model = Sequential([
        Conv2D(32, (3,3), activation='relu', input_shape=input_shape),
        MaxPooling2D(2,2),
        Conv2D(64, (3,3), activation='relu'),
        MaxPooling2D(2,2),
        Conv2D(128, (3,3), activation='relu'),
        MaxPooling2D(2,2),
        Flatten(),
        Dense(128, activation='relu'),
        Dropout(0.5),
        Dense(num_classes, activation='softmax')
    ])
    model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])
    return model

def train_and_save(train_dir, test_dir, model_path="models/emotion_model.h5", epochs=30, batch_size=32):
    train_gen, test_gen = load_data(train_dir, test_dir, batch_size=batch_size)
    model = create_model(num_classes=train_gen.num_classes)
    model.fit(train_gen, validation_data=test_gen, epochs=epochs)
    model.save(model_path)
    return model
