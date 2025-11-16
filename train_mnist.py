# train_mnist.py
import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.keras.utils import to_categorical
import numpy as np

def load_preprocess_mnist():
    (x_train, y_train), (x_test, y_test) = tf.keras.datasets.mnist.load_data()
    x_train = x_train.astype("float32") / 255.0
    x_test  = x_test.astype("float32")  / 255.0
    x_train = np.expand_dims(x_train, -1)
    x_test  = np.expand_dims(x_test, -1)
    y_train = to_categorical(y_train, 10)
    y_test  = to_categorical(y_test, 10)
    return (x_train, y_train), (x_test, y_test)

def build_mnist_cnn():
    model = models.Sequential([
        layers.Conv2D(32, (3,3), padding="same", activation="relu", input_shape=(28,28,1)),
        layers.MaxPooling2D((2,2)),
        layers.Conv2D(64, (3,3), padding="same", activation="relu"),
        layers.MaxPooling2D((2,2)),
        layers.Flatten(),
        layers.Dense(128, activation="relu"),
        layers.Dropout(0.5),
        layers.Dense(10, activation="softmax")
    ])
    return model

def main():
    (x_train, y_train), (x_test, y_test) = load_preprocess_mnist()
    model = build_mnist_cnn()

    model.compile(optimizer="adam",
                  loss="categorical_crossentropy",
                  metrics=["accuracy"])

    model.fit(x_train, y_train,
              epochs=6,
              batch_size=128,
              validation_split=0.1)

    loss, acc = model.evaluate(x_test, y_test)
    print("MNIST Test accuracy:", acc)

    model.save("mnist_cnn.h5")
    print("Saved mnist_cnn.h5")

if __name__ == "__main__":
    main()
