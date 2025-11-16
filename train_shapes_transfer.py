
import os
import numpy as np
import matplotlib.pyplot as plt
import itertools
import argparse
import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras import layers, models, callbacks, optimizers
from sklearn.metrics import classification_report, confusion_matrix


# Config

DATA_DIR = "datasets/shapes"
IMG_SIZE = (224, 224)
BATCH_SIZE = 32
EPOCHS_HEAD = 12
EPOCHS_FINETUNE = 25
OUT_MODEL = "shapes_mobilenetv2.h5"
SEED = 42
VERBOSE = 1


# Helpers

def get_generators(data_dir=DATA_DIR, img_size=IMG_SIZE, batch_size=BATCH_SIZE, seed=SEED):
    train_datagen = ImageDataGenerator(
        rescale=1./255,
        rotation_range=30,
        width_shift_range=0.15,
        height_shift_range=0.15,
        shear_range=0.15,
        zoom_range=0.2,
        horizontal_flip=True,
        brightness_range=(0.7, 1.3),
        fill_mode='nearest'
    )

    val_datagen = ImageDataGenerator(rescale=1./255)
    test_datagen = ImageDataGenerator(rescale=1./255)

    train_dir = os.path.join(data_dir, "train")
    val_dir = os.path.join(data_dir, "val")
    test_dir = os.path.join(data_dir, "test")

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
        shuffle=False
    )
    test_gen = test_datagen.flow_from_directory(
        test_dir,
        target_size=img_size,
        batch_size=batch_size,
        class_mode='categorical',
        shuffle=False
    )

    return train_gen, val_gen, test_gen

def build_model(num_classes, img_size=IMG_SIZE, backbone="MobileNetV2"):
    if backbone == "MobileNetV2":
        base = tf.keras.applications.MobileNetV2(
            input_shape=img_size + (3,), include_top=False, weights='imagenet'
        )
    else:
        base = tf.keras.applications.ResNet50(
            input_shape=img_size + (3,), include_top=False, weights='imagenet'
        )

    base.trainable = False  # freeze base for head training

    inputs = layers.Input(shape=img_size + (3,))
    x = base(inputs, training=False)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(0.3)(x)
    x = layers.Dense(256, activation='relu')(x)
    x = layers.Dropout(0.3)(x)
    outputs = layers.Dense(num_classes, activation='softmax')(x)

    model = models.Model(inputs, outputs)
    return model, base

def plot_history(history, out_prefix="history"):
    if history is None:
        return
    plt.figure(figsize=(8,4))
    plt.plot(history.history['loss'], label='train_loss')
    plt.plot(history.history['val_loss'], label='val_loss')
    plt.legend(); plt.title("Loss")
    plt.savefig(out_prefix + "_loss.png")
    plt.close()

    plt.figure(figsize=(8,4))
    plt.plot(history.history.get('accuracy', history.history.get('acc', [])), label='train_acc')
    plt.plot(history.history.get('val_accuracy', history.history.get('val_acc', [])), label='val_acc')
    plt.legend(); plt.title("Accuracy")
    plt.savefig(out_prefix + "_acc.png")
    plt.close()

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
        plt.text(j, i, format(cm[i, j], fmt), horizontalalignment="center",
                 color="white" if cm[i, j] > thresh else "black")
    plt.ylabel('True label')
    plt.xlabel('Predicted label')
    plt.tight_layout()
    if out_file:
        plt.savefig(out_file)
    plt.close()


# Main training pipeline

def train_pipeline():
    # 1) Generators
    train_gen, val_gen, test_gen = get_generators()
    class_indices = train_gen.class_indices
    classes = list(class_indices.keys())
    num_classes = len(classes)
    print("Classes:", class_indices)

    # 2) Build model
    model, base = build_model(num_classes)
    model.summary()

    # 3) Compile & train head (only head trainable)
    model.compile(optimizer=optimizers.Adam(learning_rate=1e-3),
                  loss='categorical_crossentropy', metrics=['accuracy'])
    cb = [
        callbacks.ModelCheckpoint("best_head.h5", monitor='val_accuracy', save_best_only=True, verbose=1),
        callbacks.EarlyStopping(monitor='val_loss', patience=6, restore_best_weights=True, verbose=1),
        callbacks.ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=3, verbose=1)
    ]
    print(">>> Training head (base frozen) ...")
    history_head = model.fit(
        train_gen,
        validation_data=val_gen,
        epochs=EPOCHS_HEAD,
        callbacks=cb,
        verbose=VERBOSE
    )
    plot_history(history_head, out_prefix="head")

    # 4) Fine-tune: unfreeze some layers of base
    print(">>> Fine-tuning: unfreezing base ...")
    # Option 1: unfreeze entire base
    base.trainable = True
    model.compile(optimizer=optimizers.Adam(learning_rate=1e-4),
                  loss='categorical_crossentropy', metrics=['accuracy'])
    cb_ft = [
        callbacks.ModelCheckpoint("best_finetune.h5", monitor='val_accuracy', save_best_only=True, verbose=1),
        callbacks.EarlyStopping(monitor='val_loss', patience=8, restore_best_weights=True, verbose=1),
        callbacks.ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=4, verbose=1)
    ]
    history_ft = model.fit(
        train_gen,
        validation_data=val_gen,
        epochs=EPOCHS_FINETUNE,
        callbacks=cb_ft,
        verbose=VERBOSE
    )
    plot_history(history_ft, out_prefix="finetune")

    # 5) Save final model
    model.save(OUT_MODEL)
    print("Saved final model to:", OUT_MODEL)

    # 6) Evaluate on test set
    print(">>> Evaluating on test set ...")
    test_steps = test_gen.samples // test_gen.batch_size + int(test_gen.samples % test_gen.batch_size != 0)
    preds = model.predict(test_gen, steps=test_steps, verbose=1)
    y_pred = np.argmax(preds, axis=1)
    y_true = test_gen.classes

    print("Classification report:")
    print(classification_report(y_true, y_pred, target_names=classes))

    cm = confusion_matrix(y_true, y_pred)
    plot_confusion_matrix(cm, classes, normalize=True, out_file="confusion_matrix_norm.png")
    plot_confusion_matrix(cm, classes, normalize=False, out_file="confusion_matrix.png")
    print("Saved confusion matrices.")

# Entry point

if __name__ == "__main__":
    train_pipeline()
