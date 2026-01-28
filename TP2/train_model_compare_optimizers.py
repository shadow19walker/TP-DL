import tensorflow as tf
from tensorflow import keras
import numpy as np
import mlflow
import mlflow.tensorflow
import matplotlib.pyplot as plt

# Variables pour les paramètres généraux
EPOCHS = 5
BATCH_SIZE = 128

# Définition des optimiseurs à tester
optimizers = {
    'SGD_with_momentum': keras.optimizers.SGD(learning_rate=0.01, momentum=0.9),
    'RMSprop': keras.optimizers.RMSprop(learning_rate=0.001),
    'Adam': keras.optimizers.Adam(learning_rate=0.001)
}

# Chargement des données MNIST une seule fois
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

# Stockage des historiques pour comparaison
all_histories = {}
all_results = {}

# Boucle sur les optimiseurs
for opt_name, optimizer in optimizers.items():
    print(f"\n{'='*60}")
    print(f"Training with {opt_name}")
    print(f"{'='*60}")
    
    # Démarrage de la session MLflow
    with mlflow.start_run(run_name=f"Optimizer_Comparison_{opt_name}"):
        
        # Enregistrement des paramètres
        mlflow.log_param("optimizer", opt_name)
        mlflow.log_param("epochs", EPOCHS)
        mlflow.log_param("batch_size", BATCH_SIZE)
        
        # Log optimizer-specific parameters
        if opt_name == 'SGD_with_momentum':
            mlflow.log_param("learning_rate", 0.01)
            mlflow.log_param("momentum", 0.9)
        elif opt_name == 'RMSprop':
            mlflow.log_param("learning_rate", 0.001)
        elif opt_name == 'Adam':
            mlflow.log_param("learning_rate", 0.001)
        
        # Création du modèle
        model = keras.Sequential([
            keras.layers.Dense(512, activation='relu', input_shape=(784,)),
            keras.layers.Dropout(0.2),
            keras.layers.Dense(10, activation='softmax')
        ])
        
        # Compilation du modèle avec l'optimiseur actuel
        model.compile(
            optimizer=optimizer,
            loss='sparse_categorical_crossentropy',
            metrics=['accuracy']
        )
        
        # Entraînement du modèle
        history = model.fit(
            x_train,
            y_train,
            epochs=EPOCHS,
            batch_size=BATCH_SIZE,
            validation_data=(x_val, y_val),
            verbose=1
        )
        
        # Évaluation sur les données de test
        test_loss, test_acc = model.evaluate(x_test, y_test, verbose=0)
        print(f"\nTest Accuracy: {test_acc:.4f}")
        print(f"Test Loss: {test_loss:.4f}")
        
        # Enregistrement des métriques finales
        mlflow.log_metric("final_test_accuracy", test_acc)
        mlflow.log_metric("final_test_loss", test_loss)
        mlflow.log_metric("final_train_accuracy", history.history['accuracy'][-1])
        mlflow.log_metric("final_val_accuracy", history.history['val_accuracy'][-1])
        mlflow.log_metric("final_train_loss", history.history['loss'][-1])
        mlflow.log_metric("final_val_loss", history.history['val_loss'][-1])
        
        # Enregistrement des historiques epoch par epoch
        for epoch in range(EPOCHS):
            mlflow.log_metric("train_accuracy", history.history['accuracy'][epoch], step=epoch)
            mlflow.log_metric("train_loss", history.history['loss'][epoch], step=epoch)
            mlflow.log_metric("val_accuracy", history.history['val_accuracy'][epoch], step=epoch)
            mlflow.log_metric("val_loss", history.history['val_loss'][epoch], step=epoch)
        
        # Stockage pour comparaison locale
        all_histories[opt_name] = history
        all_results[opt_name] = {
            'test_accuracy': test_acc,
            'test_loss': test_loss,
            'final_train_acc': history.history['accuracy'][-1],
            'final_val_acc': history.history['val_accuracy'][-1],
            'final_train_loss': history.history['loss'][-1],
            'final_val_loss': history.history['val_loss'][-1]
        }
        
        # Sauvegarde du modèle
        model.save(f"mnist_model_{opt_name}.h5")
        print(f"Model saved as mnist_model_{opt_name}.h5")
        
        # Enregistrement du modèle dans MLflow
        mlflow.keras.log_model(model, f"mnist-model-{opt_name}")
        print(f"Model logged in MLflow")

print("\n" + "="*60)
print("COMPARISON SUMMARY")
print("="*60)

# Affichage du résumé comparatif
print(f"\n{'Optimizer':<20} {'Test Acc':<12} {'Test Loss':<12} {'Val Acc':<12}")
print("-" * 60)
for opt_name, results in all_results.items():
    print(f"{opt_name:<20} {results['test_accuracy']:.4f}      {results['test_loss']:.4f}      {results['final_val_acc']:.4f}")

# Création de figures de comparaison
fig, axes = plt.subplots(2, 2, figsize=(14, 10))
fig.suptitle('Optimizers Comparison', fontsize=16, fontweight='bold')

# Plot 1: Training Accuracy
ax = axes[0, 0]
for opt_name, history in all_histories.items():
    ax.plot(history.history['accuracy'], marker='o', label=opt_name)
ax.set_xlabel('Epoch')
ax.set_ylabel('Training Accuracy')
ax.set_title('Training Accuracy per Epoch')
ax.legend()
ax.grid(True)

# Plot 2: Validation Accuracy
ax = axes[0, 1]
for opt_name, history in all_histories.items():
    ax.plot(history.history['val_accuracy'], marker='s', label=opt_name)
ax.set_xlabel('Epoch')
ax.set_ylabel('Validation Accuracy')
ax.set_title('Validation Accuracy per Epoch')
ax.legend()
ax.grid(True)

# Plot 3: Training Loss
ax = axes[1, 0]
for opt_name, history in all_histories.items():
    ax.plot(history.history['loss'], marker='o', label=opt_name)
ax.set_xlabel('Epoch')
ax.set_ylabel('Training Loss')
ax.set_title('Training Loss per Epoch')
ax.legend()
ax.grid(True)

# Plot 4: Validation Loss
ax = axes[1, 1]
for opt_name, history in all_histories.items():
    ax.plot(history.history['val_loss'], marker='s', label=opt_name)
ax.set_xlabel('Epoch')
ax.set_ylabel('Validation Loss')
ax.set_title('Validation Loss per Epoch')
ax.legend()
ax.grid(True)

plt.tight_layout()
plt.savefig('optimizers_comparison.png', dpi=300, bbox_inches='tight')
print("\nComparison plot saved as 'optimizers_comparison.png'")
plt.close()

print("\nAll experiments completed! Check MLflow UI for detailed results.")
