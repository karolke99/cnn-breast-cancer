import utils
import os
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
from keras.utils import to_categorical
from sklearn.model_selection import train_test_split

from keras.applications.resnet import ResNet50
from keras.applications import VGG16, Xception

from keras.models import Sequential, load_model
from keras.layers import Input, Dense, Flatten, BatchNormalization, Dropout
from keras.callbacks import EarlyStopping

import tensorflow as tf

import pandas as pd

import logging

from sklearn.metrics import confusion_matrix, classification_report, roc_auc_score, f1_score, precision_score, recall_score

logging.basicConfig(format='%(asctime)s - %(levelname)s - %(message)s', level=logging.INFO)

BASE_PATH = 'IDC_regular_ps50_idx5'
EPOCHS = 30
EARLY_STOPPING_PATIENCE = 5
BATCH_SIZE = 128

LR_DECAY = True
LR_DECAY_POWER = 0.5
CUSTOM_LOSS = True

img_width, img_height = 50, 50

base_models = [
    # 'ResNet50',
    # 'VGG16'
    'Xception'
]

print('Total number of patients (number of directories):', len(os.listdir(BASE_PATH)))

logging.info('Loading images...')
globs = utils.load_globs(BASE_PATH)
images, labels = utils.load_images(globs)
logging.info('Loading images...Done')

logging.info('Deleting wrong size images...')
images, labels = utils.delete_wrong_size_images(
    images,
    labels,
    (img_width, img_height, 3))

logging.info('Deleting wrong size images...Done')

if 'Xception' in base_models:
    logging.info('Resizing images...')
    images = utils.resize_images(images, new_size=(150, 150))
    logging.info('Resizing images...Done')

non_idc_len = labels.count('0')
idc_len = labels.count('1')

logging.info('Normalizing images...')
images = utils.normalize_images(images)
logging.info('Normalizing images...Done')

logging.info('Augmenting images...')
augmented_images = utils.augment_images(
    [img for img, label in zip(images, labels) if label == '1'],
    np.abs(non_idc_len - idc_len))

augmented_images = [np.array(i) for i in augmented_images]
images += augmented_images

labels.extend(['1'] * np.abs(non_idc_len - idc_len))
del augmented_images
logging.info('Augmenting images...Done')

logging.info('Preparing dataset...')



X = np.stack(images)
y = to_categorical(labels)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)




del images
del labels
del globs
del X
del y
logging.info('Preparing dataset...Done')

for model_name in base_models:

    logging.info(f'Preparing model {model_name}...')

    if model_name == 'ResNet50':
        base_model = ResNet50(weights='imagenet', include_top=False, input_shape=(img_width, img_height, 3))
    elif model_name == 'VGG16':
        base_model = VGG16(weights='imagenet', include_top=False, input_shape=(img_width, img_height, 3))
    elif model_name == 'Xception':
        base_model = Xception(weights='imagenet', include_top=False, input_shape=(150, 150, 3))

    for layer in base_model.layers:
        layer.trainable = False

    model = Sequential()
    model.add(base_model)
    model.add(Flatten())
    model.add(Dense(1024, activation='relu'))
    model.add(BatchNormalization())
    model.add(Dropout(0.5))
    model.add(Dense(128, activation='relu'))
    model.add(Dense(2, activation='softmax'))

    if LR_DECAY:
        learning_rate_fn = tf.keras.optimizers.schedules.PolynomialDecay(
            initial_learning_rate=0.01,
            decay_steps=EPOCHS,
            end_learning_rate=0.0001,
            power=LR_DECAY_POWER,
            cycle=False,
            name='PolynomialDecay'
        )

        optimizer = tf.keras.optimizers.Adam(learning_rate=learning_rate_fn)

        if CUSTOM_LOSS:
            model.compile(loss=utils.custom_loss, optimizer=optimizer, metrics=['accuracy'])
        else:
            model.compile(loss='categorical_crossentropy', optimizer=optimizer, metrics=['accuracy'])

    else:
        if CUSTOM_LOSS:
            model.compile(loss=utils.custom_loss, optimizer='adam', metrics=['accuracy'])
        else:
            model.compile(loss='categorical_crossentropy', optimizer='adam', metrics=['accuracy'])

    # early_stopping = EarlyStopping(monitor='val_loss', patience=EARLY_STOPPING_PATIENCE, restore_best_weights=True)

    logging.info(f'Preparing model {model_name}...Done')

    logging.info(f'Training model {model_name}...')
    history = model.fit(
        X_train, y_train,
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        validation_data=(X_test, y_test),
        # callbacks=[early_stopping],
        shuffle=True
    )
    logging.info(f'Training model {model_name}...Done')

    logging.info(f'Evaluating model {model_name}...')
    accuracy = history.history['accuracy']
    loss = history.history['loss']

    val_accuracy = history.history['val_accuracy']
    val_loss = history.history['val_loss']

    df_data = {
        'Epoch': range(1, len(accuracy) + 1),
        'Loss': loss,
        'Accuracy': accuracy,
        'Val_Loss': val_loss,
        'Val_Accuracy': val_accuracy,
    }

    df = pd.DataFrame(df_data)
    df.to_csv(f'./{model_name}/{model_name}_batch{BATCH_SIZE}_lr_decay{LR_DECAY}_lr_power{LR_DECAY_POWER}.csv',
              index=False)

    y_pred = model.predict(X_test)
    score = model.evaluate(X_test, y_test)
    print(f'Loss, Accuracy: {score}')

    utils.plot_evaluation(accuracy, val_accuracy, f'{model_name} model accuracy')
    utils.plot_loss(loss, val_loss, f'{model_name} model loss')

    utils.plot_conf_matrix(y_pred, y_test, model_name)

    y_pred_classes = np.argmax(y_pred, axis=1)
    y_true_classes = np.argmax(y_test, axis=1)
    f1 = f1_score(y_true_classes, y_pred_classes)
    precision = precision_score(y_true_classes, y_pred_classes)
    recall = recall_score(y_true_classes, y_pred_classes)
    roc_auc = roc_auc_score(y_true_classes, y_pred_classes)

    metrics_data = {
        'Metric': ['F1_Score', 'Precision', 'Recall', 'ROC_AUC'],
        'Value': [f1, precision, recall, roc_auc]
    }

    metrics_df = pd.DataFrame(metrics_data)
    metrics_df.to_csv(
        f'./{model_name}/{model_name}_batch{BATCH_SIZE}_lr_decay{LR_DECAY}_lr_power{LR_DECAY_POWER}_metrics.csv',
        index=False)
    logging.info(f'Evaluating model {model_name}...Done')

    # logging.info(f'Saving model {model_name}...')
    # model.save(f'./{model_name}/{model_name}_batch{BATCH_SIZE}_lr_decay{LR_DECAY}_lr_power{LR_DECAY_POWER}.h5')
    # model.save(f'./{model_name}/{model_name}_batch{BATCH_SIZE}_lr_decay{LR_DECAY}_lr_power{LR_DECAY_POWER}.keras')
    # logging.info(f'Saving model {model_name}...Done')
