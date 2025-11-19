import os
import numpy as np
import matplotlib.pyplot as plt
import itertools
import argparse
import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras import layers, models, callbacks, optimizers
from sklearn.metrics import classification_report, confusion_matrix


# Cấu hình
DATA_DIR = "datasets/shapes"
IMG_SIZE = (224, 224)
BATCH_SIZE = 32
EPOCHS_HEAD = 12
EPOCHS_FINETUNE = 25
OUT_MODEL = "shapes_mobilenetv2.h5"
SEED = 42
VERBOSE = 1


# Hàm hỗ trợ

def get_generators(data_dir=DATA_DIR, img_size=IMG_SIZE, batch_size=BATCH_SIZE, seed=SEED):
    # Augmentation mạnh cho tập train giúp mô hình chống overfitting
    train_datagen = ImageDataGenerator(
        rescale=1./255,
        rotation_range=30,          # Xoay ngẫu nhiên ±30 độ
        width_shift_range=0.15,     # Dịch ngang 15%
        height_shift_range=0.15,    # Dịch dọc 15%
        shear_range=0.15,           # Biến dạng cắt
        zoom_range=0.2,             # Phóng to/thu nhỏ 20%
        horizontal_flip=True,       # Lật ngang ngẫu nhiên
        brightness_range=(0.7, 1.3),# Thay đổi độ sáng
        fill_mode='nearest'
    )

    # Chỉ chuẩn hóa cho val và test
    val_datagen = ImageData = ImageDataGenerator(rescale=1./255)
    test_datagen = ImageDataGenerator(rescale=1./255)

    # Đường dẫn tới các thư mục con
    train_dir = os.path.join(data_dir, "train")
    val_dir   = os.path.join(data_dir, "val")
    test_dir  = os.path.join(data_dir, "test")

    # Tạo generator tự động đọc ảnh từ thư mục và gán nhãn theo tên thư mục
    train_gen = train_datagen.flow_from_directory(
        train_dir,
        target_size=img_size,
        batch_size=batch_size,
        class_mode='categorical',
        shuffle=True,
        seed=seed
    )
    val_gen = val_datagen.flow_from_directory(
        val_dir,
        target_size=img_size,
        batch_size=batch_size,
        class_mode='categorical',
        shuffle=False               # Không shuffle để đánh giá ổn định
    )
    test_gen = test_datagen.flow_from_directory(
        test_dir,
        target_size=img_size,
        batch_size=batch_size,
        class_mode='categorical',
        shuffle=False
    )

    return train_gen, val_gen, test_gen


# Xây dựng mô hình transfer learning
# Dùng MobileNetV2 hoặc ResNet50 làm backbone
# Ban đầu đóng băng toàn bộ backbone, chỉ train phần head
def build_model(num_classes, img_size=IMG_SIZE, backbone="MobileNetV2"):
    # Chọn backbone
    if backbone == "MobileNetV2":
        base = tf.keras.applications.MobileNetV2(
            input_shape=img_size + (3,),
            include_top=False,      # Không lấy fully-connected layers cuối
            weights='imagenet'      # Dùng trọng số đã train sẵn
        )
    else:
        base = tf.keras.applications.ResNet50(
            input_shape=img_size + (3,),
            include_top=False,
            weights='imagenet'
        )

    base.trainable = False  # Đóng băng backbone khi train head

    # Xây phần head (classifier) mới
    inputs = layers.Input(shape=img_size + (3,))
    x = base(inputs, training=False)            # Feature extraction
    x = layers.GlobalAveragePooling2D()(x)      # Giảm chiều từ (7,7,1280) → 1280
    x = layers.Dropout(0.3)(x)                  # Giảm overfit
    x = layers.Dense(256, activation='relu')(x) # Fully-connected layer trung gian
    x = layers.Dropout(0.3)(x)
    outputs = layers.Dense(num_classes, activation='softmax')(x)  # Output layer

    model = models.Model(inputs, outputs)
    return model, base  # Trả về cả model và base để sau này unfreeze

#Vẽ và lưu đồ thị loss + accuracy qua các epoch
def plot_history(history, out_prefix="history"):
    if history is None:
        return

    # Loss curve
    plt.figure(figsize=(8,4))
    plt.plot(history.history['loss'], label='train_loss')
    plt.plot(history.history['val_loss'], label='val_loss')
    plt.legend()
    plt.title("Loss")
    plt.savefig(f"{out_prefix}_loss.png")
    plt.close()

    # Accuracy curve
    plt.figure(figsize=(8,4))
    plt.plot(history.history.get('accuracy', history.history.get('acc', [])), label='train_acc')
    plt.plot(history.history.get('val_accuracy', history.history.get('val_acc', [])), label='val_acc')
    plt.legend()
    plt.title("Accuracy")
    plt.savefig(f"{out_prefix}_acc.png")
    plt.close()

# Vẽ ma trận nhầm lẫn (có/không chuẩn hóa)
def plot_confusion_matrix(cm, classes, normalize=False, title='Confusion matrix', cmap=plt.cm.Blues, out_file=None):
    if normalize:
        cm = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]

    plt.figure(figsize=(6,6))
    plt.imshow(cm, interpolation='nearest', cmap=cmap)
    plt.title(title)
    tick_marks = np.arange(len(classes))
    plt.xticks(tick_marks, classes, rotation=45)
    plt.yticks(tick_marks, classes)

    fmt = '.2f' if normalize else 'd'
    thresh = cm.max() / 2.
    for i, j in itertools.product(range(cm.shape[0]), range(cm.shape[1])):
        plt.text(j, i, format(cm[i, j], fmt),
                 horizontalalignment="center",
                 color="white" if cm[i, j] > thresh else "black")

    plt.ylabel('True label')
    plt.xlabel('Predicted label')
    plt.tight_layout()
    if out_file:
        plt.savefig(out_file)
    plt.close()


# Quy trình huấn luyện

def train_pipeline():
    # 1. Tạo generators
    train_gen, val_gen, test_gen = get_generators()
    class_indices = train_gen.class_indices
    classes = list(class_indices.keys())
    num_classes = len(classes)
    print("Các lớp (classes):", class_indices)

    # 2. Xây mô hình
    model, base = build_model(num_classes)
    model.summary()

    # 3. Train chỉ phần head (backbone bị đóng băng)
    model.compile(optimizer=optimizers.Adam(learning_rate=1e-3),
                  loss='categorical_crossentropy',
                  metrics=['accuracy'])

    callbacks_head = [
        callbacks.ModelCheckpoint("best_head.h5", monitor='val_accuracy', save_best_only=True, verbose=1),
        callbacks.EarlyStopping(monitor='val_loss', patience=6, restore_best_weights=True, verbose=1),
        callbacks.ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=3, verbose=1)
    ]

    print(">>> BƯỚC 1: Train head (backbone bị đóng băng)...")
    history_head = model.fit(
        train_gen,
        validation_data=val_gen,
        epochs=EPOCHS_HEAD,
        callbacks=callbacks_head,
        verbose=VERBOSE
    )
    plot_history(history_head, out_prefix="head")

    # 4. Fine-tune: mở khóa backbone và train toàn mạng với learning rate nhỏ hơn
    print(">>> BƯỚC 2: Fine-tuning - mở khóa backbone...")
    base.trainable = True  # Mở toàn bộ layers của MobileNetV2

    model.compile(optimizer=optimizers.Adam(learning_rate=1e-4),  # LR nhỏ hơn rất nhiều
                  loss='categorical_crossentropy',
                  metrics=['accuracy'])

    callbacks_finetune = [
        callbacks.ModelCheckpoint("best_finetune.h5", monitor='val_accuracy', save_best_only=True, verbose=1),
        callbacks.EarlyStopping(monitor='val_loss', patience=8, restore_best_weights=True, verbose=1),
        callbacks.ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=4, verbose=1)
    ]

    history_ft = model.fit(
        train_gen,
        validation_data=val_gen,
        epochs=EPOCHS_FINETUNE,
        callbacks=callbacks_finetune,
        verbose=VERBOSE
    )
    plot_history(history_ft, out_prefix="finetune")

    # 5. Lưu model cuối cùng
    model.save(OUT_MODEL)
    print(f"Đã lưu model cuối cùng: {OUT_MODEL}")

    # 6. Đánh giá trên tập test
    print(">>> Đánh giá trên tập test...")
    test_steps = test_gen.samples // test_gen.batch_size + (test_gen.samples % test_gen.batch_size > 0)
    preds = model.predict(test_gen, steps=test_steps, verbose=1)
    y_pred = np.argmax(preds, axis=1)
    y_true = test_gen.classes

    print("Báo cáo chi tiết (Classification Report):")
    print(classification_report(y_true, y_pred, target_names=classes))

    # Vẽ confusion matrix
    cm = confusion_matrix(y_true, y_pred)
    plot_confusion_matrix(cm, classes, normalize=True,  out_file="confusion_matrix_norm.png")
    plot_confusion_matrix(cm, classes, normalize=False, out_file="confusion_matrix.png")
    print("Đã lưu 2 file confusion matrix (có và không chuẩn hóa).")

if __name__ == "__main__":
    train_pipeline()