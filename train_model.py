import tensorflow as tf
from tensorflow import keras
import numpy as np
import mlflow ### MLFLOW ### : Importer mlflow
import mlflow.tensorflow ### MLFLOW ### : Importer l'intégration tensorflow

### MLFLOW ### : Définir les paramètres en tant que variables
EPOCHS = 5
BATCH_SIZE = 128
DROPOUT_RATE = 0.5

# Chargement du jeu de données MNIST
(x_train, y_train), (x_test, y_test) = keras.datasets.mnist.load_data()

# Normalisation des données
x_train = x_train.astype("float32") / 255.0
x_test = x_test.astype("float32") / 255.0

# Redimensionnement des images pour les réseaux fully-connected
x_train = x_train.reshape(60000, 784)
x_test = x_test.reshape(10000, 784)

### MLFLOW ### : Démarrer une session de suivi MLflow
with mlflow.start_run():
    # Construction du modèle
    # ### MLFLOW ### : Utiliser la variable pour le dropout
    model = keras.Sequential([
        keras.layers.Dense(512, activation='relu', input_shape=(784,)),
        keras.layers.Dropout(DROPOUT_RATE),
        keras.layers.Dense(10, activation='softmax')
    ])

    # Compilation du modèle
    model.compile(
        optimizer='adam',
        loss='sparse_categorical_crossentropy',
        metrics=['accuracy']
    )

    # ### MLFLOW ### : Enregistrer les paramètres
    mlflow.log_param("epochs", EPOCHS)
    mlflow.log_param("batch_size", BATCH_SIZE)
    mlflow.log_param("dropout_rate", DROPOUT_RATE)

    # Entrainement du modèle
    # ### MLFLOW ### : Utiliser les variables pour l'entraînement
    history = model.fit(
        x_train,
        y_train,
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        validation_split=0.1
    )

    # Évaluation du modèle
    test_loss, test_acc = model.evaluate(x_test, y_test)
    print(f"Précision sur les données de test: {test_acc:.4f}")

    # ### MLFLOW ### : Enregistrer la métrique de test
    mlflow.log_metric("test_accuracy", test_acc)
    mlflow.log_metric("test_loss", test_loss)

    # ### MLFLOW ### : Enregistrer le modèle complet
    mlflow.keras.log_model(model, "mnist-model")

    print("Modèle enregistré avec MLflow.")

# Note: La ligne model.save("mnist_model.h5") n'est plus nécessaire car MLflow s'en charge.
