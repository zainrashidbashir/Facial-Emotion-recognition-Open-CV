import tensorflow as tf
from scripts.preprocess import load_data

def evaluate_model(model_path, test_dir, batch_size=32):
    model = tf.keras.models.load_model(model_path)
    _, test_gen = load_data("", test_dir, batch_size=batch_size)
    loss, acc = model.evaluate(test_gen)
    return loss, acc
