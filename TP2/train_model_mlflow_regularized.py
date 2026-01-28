import tensorflow as tf
from tensorflow import keras
import numpy as np
import mlflow
import mlflow.tensorflow

# Variables pour les paramètres
EPOCHS = 5
BATCH_SIZE = 128
DROPOUT_RATE = 0.2
L2_REGULARIZATION = 0.001

# Lancement de la session de suivi MLflow
with mlflow.start_run():
    # Enregistrement des paramètres
    mlflow.log_param("epochs", EPOCHS)
    mlflow.log_param("batch_size", BATCH_SIZE)
    mlflow.log_param("dropout_rate", DROPOUT_RATE)
    mlflow.log_param("l2_regularization", L2_REGULARIZATION)
    mlflow.log_param("model_type", "with_regularization")
    
    # Chargement des données MNIST
    (x_train, y_train), (x_test, y_test) = keras.datasets.mnist.load_data()

    # Création des ensembles train/validation/test
    x_val = x_train[54000:]
    y_val = y_train[54000:]
    x_train = x_train[:54000]
    y_train = y_train[:54000]

    # Normalisation des données
    x_train = x_train.astype("float32") / 255.0
    x_test = x_test.astype("float32") / 255.0
    x_val = x_val.astype("float32") / 255.0

    # Vectorisation : aplatissement des images 28x28 en vecteurs 784-D
    x_train = x_train.reshape(54000, 784)
    x_test = x_test.reshape(10000, 784)
    x_val = x_val.reshape(6000, 784)

    # Construction du modèle avec L2 regularization et Dropout
    model = keras.Sequential([
        keras.layers.Dense(512, activation='relu', input_shape=(784,),
                          kernel_regularizer=keras.regularizers.l2(L2_REGULARIZATION)),
        keras.layers.Dropout(DROPOUT_RATE),
        keras.layers.Dense(10, activation='softmax',
                          kernel_regularizer=keras.regularizers.l2(L2_REGULARIZATION))
    ])

    # Compilation du modèle
    model.compile(
        optimizer='adam',
        loss='sparse_categorical_crossentropy',
        metrics=['accuracy'],
    )

    # Entraînement du modèle avec données de validation explicites
    history = model.fit(
        x_train,
        y_train,
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        validation_data=(x_val, y_val)
    )

    # Évaluation sur les données de test
    test_loss, test_acc = model.evaluate(x_test, y_test)
    print(f"Precision sur les donnees de test: {test_acc:.4f}")

    # Enregistrement des métriques
    mlflow.log_metric("test_accuracy", test_acc)
    mlflow.log_metric("test_loss", test_loss)
    
    # Enregistrement des historiques d'entraînement
    for epoch, acc in enumerate(history.history['accuracy']):
        mlflow.log_metric("train_accuracy", acc, step=epoch)
    for epoch, loss in enumerate(history.history['loss']):
        mlflow.log_metric("train_loss", loss, step=epoch)
    for epoch, val_acc in enumerate(history.history['val_accuracy']):
        mlflow.log_metric("val_accuracy", val_acc, step=epoch)
    for epoch, val_loss in enumerate(history.history['val_loss']):
        mlflow.log_metric("val_loss", val_loss, step=epoch)

    # Sauvegarde du modèle localement
    model.save("mnist_model_regularized.h5")
    print("Modele regularise sauvegarde sous mnist_model_regularized.h5")
    
    # Enregistrement du modèle complet dans MLflow
    mlflow.keras.log_model(model, "mnist-model-regularized")
    print("Modele regularise enregistre dans MLflow")
