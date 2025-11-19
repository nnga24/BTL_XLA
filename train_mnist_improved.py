
import os
import shutil
import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, models, optimizers, callbacks
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.utils import to_categorical
import random

# Cầu hình
SEED = 42 # đặt seed cố định để kết quả chạy lại giống nhau
random.seed(SEED)
np.random.seed(SEED)
tf.random.set_seed(SEED)

# Đường dẫn tới tập datasets
PROJECT_ROOT = os.path.abspath(os.path.dirname(__file__))
DATA_DIR = os.path.join(PROJECT_ROOT, "datasets", "digits")
MODELS_DIR = os.path.join(PROJECT_ROOT, "models")
os.makedirs(MODELS_DIR, exist_ok=True)

# File lưu model
OUT_MODEL = os.path.join(MODELS_DIR, "mnist_cnn.h5")
OUT_BAK = os.path.join(MODELS_DIR, "mnist_cnn_backup.h5") # model cũ đã train
# Các tham số
IMG_SIZE = (28, 28) # kích thước ảnh đầu vào
BATCH_SIZE = 128 # số ảnh xử lý cùng lúc
EPOCHS = 30
LR = 1e-3


# Sao lưu lại model đã train cũ
def backup_old_model():
    if os.path.exists(OUT_MODEL):
        print(f"Sao lưu lại model cũ -> {OUT_BAK}")
        shutil.copy2(OUT_MODEL, OUT_BAK)

# Xây dựng mạng CNN
def build_cnn(input_shape=(28,28,1), num_classes=10):
    inputs = layers.Input(shape=input_shape)

    x = layers.Conv2D(32, 3, padding="same", activation="relu")(inputs) # 32 filter 3x3
    x = layers.BatchNormalization()(x)
    x = layers.Conv2D(32, 3, padding="same", activation="relu")(x)
    x = layers.MaxPooling2D()(x) # Giảm kích thước xuống 14x14
    x = layers.Dropout(0.2)(x)   # Giảm overfit

    x = layers.Conv2D(64, 3, padding="same", activation="relu")(x)
    x = layers.BatchNormalization()(x)
    x = layers.Conv2D(64, 3, padding="same", activation="relu")(x)
    x = layers.MaxPooling2D()(x)   # Xuống 7x7
    x = layers.Dropout(0.3)(x)

    x = layers.Conv2D(128, 3, padding="same", activation="relu")(x)
    x = layers.BatchNormalization()(x)
    x = layers.MaxPooling2D()(x)   # Xuống 3x3

    x = layers.Flatten()(x) # Duỗi thành vector 1 chiều
    x = layers.Dense(256, activation="relu")(x)
    x = layers.Dropout(0.4)(x)

    outputs = layers.Dense(num_classes, activation="softmax")(x) # Output 10 lớp
    return models.Model(inputs, outputs)

def load_custom_dataset():
    train_dir = os.path.join(DATA_DIR, "train")
    val_dir   = os.path.join(DATA_DIR, "val")
    test_dir  = os.path.join(DATA_DIR, "test")

    if not (os.path.isdir(train_dir) and os.path.isdir(val_dir) and os.path.isdir(test_dir)):
        return None

    print("Sử dụng dữ liệu từ datasets/digits/")
    # Tăng cường dữ liệu cho tập train
    train_gen = ImageDataGenerator(
        rescale=1./255,
        rotation_range=15,
        width_shift_range=0.15,
        height_shift_range=0.15,
        shear_range=0.1,
        zoom_range=0.15,
        fill_mode="nearest"
    ).flow_from_directory(
        train_dir,
        target_size=IMG_SIZE,
        color_mode="grayscale",
        batch_size=BATCH_SIZE,
        class_mode="categorical",
        seed=SEED
    )

    val_gen = ImageDataGenerator(rescale=1./255).flow_from_directory(
        val_dir,
        target_size=IMG_SIZE,
        color_mode="grayscale",
        batch_size=BATCH_SIZE,
        class_mode="categorical"
    )

    test_gen = ImageDataGenerator(rescale=1./255).flow_from_directory(
        test_dir,
        target_size=IMG_SIZE,
        color_mode="grayscale",
        batch_size=BATCH_SIZE,
        class_mode="categorical",
        shuffle=False
    )

    return train_gen, val_gen, test_gen, train_gen.num_classes

def load_builtin_mnist():
    print("Không tìm thấy datasets tự tạo thì sử dung Mnist có sẵn của keras.")

    (x_train, y_train), (x_test, y_test) = tf.keras.datasets.mnist.load_data()
    #Chuẩn hóa về [0,1]
    x_train = x_train.astype("float32")/255.0
    x_test  = x_test.astype("float32")/255.0

    x_train = np.expand_dims(x_train, -1)
    x_test  = np.expand_dims(x_test, -1)

    y_train = to_categorical(y_train, 10)
    y_test  = to_categorical(y_test, 10)

    # Tách 10% train làm validation
    val_size = int(len(x_train)*0.1)
    x_val, y_val = x_train[:val_size], y_train[:val_size]
    x_train, y_train = x_train[val_size:], y_train[val_size:]
    #Tăng cường cho dữ liệu mnist
    train_gen = ImageDataGenerator(
        rotation_range=10,
        width_shift_range=0.1,
        height_shift_range=0.1,
        zoom_range=0.1
    ).flow(x_train, y_train, batch_size=BATCH_SIZE, seed=SEED)

    return train_gen, (x_val, y_val), (x_test, y_test), 10


# Hàm chính

def main():

    dataset = load_custom_dataset()

    if dataset:
        train_gen, val_gen, test_gen, num_classes = dataset
        using_flow = True
    else:
        train_gen, val_gen, test_gen, num_classes = load_builtin_mnist()
        using_flow = False

    model = build_cnn((28,28,1), num_classes)
    model.compile(optimizer=optimizers.Adam(LR),
                  loss="categorical_crossentropy",
                  metrics=["accuracy"])

    model.summary()

    backup_old_model()
    # callback giúp train ổn định và hiệu quả cao
    cb = [
        callbacks.ModelCheckpoint(OUT_MODEL, monitor="val_accuracy", save_best_only=True, verbose=1),
        callbacks.EarlyStopping(monitor="val_loss", patience=6, restore_best_weights=True),
        callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=3, verbose=1)
    ]

    print("Bắt đầu huấn luyện ...")

    if using_flow:
        history = model.fit(
            train_gen,
            validation_data=val_gen,
            epochs=EPOCHS,
            callbacks=cb,
            verbose=1
        )
    else:
        x_val, y_val = val_gen
        history = model.fit(
            train_gen,
            validation_data=(x_val, y_val),
            epochs=EPOCHS,
            callbacks=cb,
            verbose=1
        )

    print("\nĐánh giá kết quả ...")

    if using_flow:
        steps = test_gen.samples // test_gen.batch_size + 1
        preds = model.predict(test_gen, steps=steps)
        y_pred = np.argmax(preds, axis=1)
        y_true = test_gen.classes

        from sklearn.metrics import classification_report
        print(classification_report(y_true, y_pred))

    else:
        x_test, y_test = test_gen
        loss, acc = model.evaluate(x_test, y_test, verbose=1)
        print(f"Độ chính xác trên tập test = {acc:.4f}")

    print(f"\nModel đã lưu : {OUT_MODEL}")


if __name__ == "__main__":
    main()
