import glob
import cv2
import Augmentor
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import confusion_matrix
import seaborn as sns

import tensorflow as tf


def load_globs(dir_path):
    return glob.glob(dir_path + '/**/*.png', recursive=True)


def load_images(images_globs):
    images = []
    labels = []

    for i in images_globs:
        if i.endswith('.png'):
            label = i[-5]
            img = cv2.cvtColor(cv2.imread(i), cv2.COLOR_BGR2RGB)
            images.append(img)
            labels.append(label)

    return images, labels


def resize_images(images, new_size=(150, 150)):
    return [cv2.resize(img, new_size) for img in images]


def delete_wrong_size_images(images, labels, size=(50, 50, 3)):
    idx_delete = [i for i, arr in enumerate(images) if arr.shape != size]

    images = [arr for arr in images if arr.shape == size]

    for index in sorted(idx_delete, reverse=True):
        del labels[index]

    return images, labels


def normalize_images(images):
    for img in images:
        img /= 255.0

    return images


def augment_images(images, num_samples):

    pipeline = Augmentor.DataPipeline(images)
    
    pipeline.flip_left_right(probability=0.5)
    pipeline.flip_top_bottom(probability=0.5)
    pipeline.zoom(probability=0.2, min_factor=1.01, max_factor=1.2)
    pipeline.rotate90(probability=0.1)
    pipeline.rotate270(probability=0.1)

    return pipeline.sample(num_samples)


def plot_evaluation(training_values, validation_values, title):
    x = range(0, len(validation_values) + 1)

    training_values.insert(0, 0)
    validation_values.insert(0, 0)

    plt.figure()
    plt.plot(x, training_values, label=f'Training {title.split(" ")[-1]}')
    plt.plot(x, validation_values, label=f'Validation {title.split(" ")[-1]}')
    plt.xlabel('Epochs')
    plt.ylabel(f'{title.split(" ")[-1]}')
    plt.legend()
    plt.grid()
    plt.title(title)
    plt.savefig(title.replace(" ", "_") + '.png')


def plot_loss(training_values, validation_values, title):
    x = range(0, len(validation_values) + 1)

    training_values.insert(0, 1)
    validation_values.insert(0, 1)

    plt.figure()
    plt.plot(x, training_values, label=f'Training {title.split(" ")[-1]}')
    plt.plot(x, validation_values, label=f'Validation {title.split(" ")[-1]}')
    plt.xlabel('Epochs')
    plt.ylabel(f'{title.split(" ")[-1]}')
    plt.legend()
    plt.grid()
    plt.title(title)
    plt.savefig(title.replace(" ", "_") + '.png')


def plot_conf_matrix(y_pred, y_test, model_name):
    y_pred_classes = np.argmax(y_pred, axis=1)
    y_true_classes = np.argmax(y_test, axis=1)

    conf_matrix = confusion_matrix(y_true_classes, y_pred_classes)
    class_names = ['IDC', 'non-IDC']
    plt.figure()
    sns.heatmap(conf_matrix, annot=True, fmt='d', cmap='Blues', xticklabels=class_names, yticklabels=class_names)
    plt.title(f'{model_name} Confusion Matrix')
    plt.xlabel('Predicted')
    plt.ylabel('True')
    plt.savefig(f'{model_name}_confusion_matrix.png')


def custom_loss(y_true, y_pred):
    categorical_crossentropy_loss = tf.keras.losses.categorical_crossentropy(y_true, y_pred)
    hinge_loss = tf.keras.losses.hinge(y_true, y_pred)

    average_loss = (categorical_crossentropy_loss + hinge_loss) / 2.0

    return tf.reduce_mean(average_loss)

# def custom_loss(y_true, y_pred):
#     # Define weights
#     false_positive_weight = 1.0
#     false_negative_weight = 2.0
#
#     # Calculate binary cross entropy
#     bce = tf.keras.losses.CategoricalCrossentropy()
#
#     loss = bce(y_true, y_pred)
#     weighted_loss = tf.where(tf.greater(y_true, y_pred), false_negative_weight * loss, false_positive_weight * loss)
#
#     return tf.reduce_mean(weighted_loss)

