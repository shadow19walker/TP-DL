# MLflow — Intégration au projet MNIST

## Qu'est-ce que MLflow ?

MLflow est une plateforme open-source pour gérer le cycle de vie complet du machine learning :
- **Tracking** : enregistrement des paramètres, métriques et artefacts d'expériences
- **Projects** : empaquetage et exécution reproductible de code ML
- **Models** : gestion centralisée des modèles entraînés
- **Registry** : suivi des versions et déploiement des modèles

## Modifications apportées à `train_model.py`

### 1. Imports
```python
import mlflow
import mlflow.tensorflow
```
Permet d'accéder aux fonctionnalités de MLflow et au support spécifique Keras/TensorFlow.

### 2. Variables paramétrées
```python
EPOCHS = 5
BATCH_SIZE = 128
DROPOUT_RATE = 0.2
```
Les hyperparamètres sont définis comme variables au lieu d'être codés en dur, facilitant les expériences et le suivi.

### 3. Session MLflow
```python
with mlflow.start_run():
    # Code d'entraînement
```
Ouvre une "run" (exécution) MLflow. Chaque run est un enregistrement isolé d'une expérience unique.

### 4. Enregistrement des paramètres
```python
mlflow.log_param("epochs", EPOCHS)
mlflow.log_param("batch_size", BATCH_SIZE)
mlflow.log_param("dropout_rate", DROPOUT_RATE)
```
Sauvegarde les hyperparamètres utilisés. Permet de comparer différentes configurations.

### 5. Enregistrement des métriques
```python
mlflow.log_metric("test_accuracy", test_acc)
mlflow.log_metric("test_loss", test_loss)

for epoch, acc in enumerate(history.history['accuracy']):
    mlflow.log_metric("train_accuracy", acc, step=epoch)
```
Enregistre les performances du modèle et l'évolution de la perte/précision à chaque époque.

### 6. Enregistrement du modèle
```python
mlflow.keras.log_model(model, "mnist-model")
```
Sauvegarde le modèle entièrement (architecture + poids) dans MLflow pour reproduction future ou déploiement.

## Avantages de cette approche

1. **Reproductibilité** : tous les paramètres et résultats sont enregistrés centralement
2. **Comparaison** : facile de tester différentes architectures et hyperparamètres côte à côte
3. **Traçabilité** : historique complet des expériences, auteur, timestamps, etc.
4. **Déploiement** : modèles versionnés et prêts à être déployés en production
5. **Collaboration** : équipes peuvent accéder au même registre central d'expériences

## Installation et utilisation

### Installation de MLflow
```bash
pip install mlflow
```

### Lancer l'interface de suivi MLflow
```bash
mlflow ui
```
Accédez à `http://localhost:5000` pour visualiser toutes vos expériences.

### Exécuter le script amélioré
```bash
python train_model_mlflow.py
```

## Interface MLflow

Une fois `mlflow ui` lancée, vous verrez :
- Liste de toutes les "runs" avec leurs paramètres
- Graphiques de métriques en temps réel
- Comparaison des performances entre différentes runs
- Détails du modèle enregistré (poids, architecture, etc.)

## Différences entre `train_model.py` et `train_model_mlflow.py`

| Aspect | Original | Avec MLflow |
|--------|----------|------------|
| Paramètres | Codés en dur | Variables paramétrées + loggés |
| Suivi des résultats | Console uniquement | Console + MLflow UI |
| Sauvegarde du modèle | H5 local | H5 local + MLflow Registry |
| Reproductibilité | Manuelle | Automatisée |
| Comparaison d'expériences | Impossible | Directe dans l'UI |

