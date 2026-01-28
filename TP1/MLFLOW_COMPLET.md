# MLflow — Guide Complet

## Qu'est-ce que MLflow ?

MLflow est une **plateforme open-source** conçue pour gérer le **cycle de vie complet du machine learning**. C'est un outil qui résout un problème majeur en ML : le chaos expérimental.

### Le problème qu'il résout

Imaginez que vous entraînez un modèle de reconnaissance d'images :
- ❌ Vous testez différentes architectures (512 neurones, 256 neurones, etc.)
- ❌ Vous changez les hyperparamètres (learning rate, dropout, batch size)
- ❌ À chaque fois, vous devez noter manuellement : les résultats, les paramètres utilisés, le code
- ❌ Vous perdez vite la trace : "Quel modèle avait 97% d'accuracy ? Avec quels paramètres ?"
- ❌ Impossible de reproduire une expérience ancienne

**MLflow résout ce problème automatiquement !**

---

## Les 4 piliers de MLflow

### 1️⃣ **MLflow Tracking** — Suivi des expériences

**C'est quoi ?** Enregistrement automatique de tous les détails d'une expérience :
- Paramètres (hyperparamètres utilisés)
- Métriques (précision, loss, etc.)
- Artefacts (fichiers générés : modèles, graphiques, données)
- Code source et environnement

**Exemple de votre projet :**
```python
with mlflow.start_run():
    mlflow.log_param("epochs", 5)           # Paramètre
    mlflow.log_param("batch_size", 128)
    mlflow.log_metric("test_accuracy", 0.9792)  # Métrique
    mlflow.keras.log_model(model, "mnist-model")  # Artefact
```

**Avantages :**
- ✅ Chaque expérience est documentée automatiquement
- ✅ Facile de comparer 10 expériences différentes
- ✅ Impossible d'oublier les détails
- ✅ Reproductibilité garantie

---

### 2️⃣ **MLflow Projects** — Empaquetage du code

**C'est quoi ?** Standardiser la façon de packager et exécuter du code ML

**Exemple :**
```yaml
# MLproject (fichier YAML)
name: mnist-training
python_env: python_env.yaml

entry_points:
  main:
    parameters:
      epochs: {type: int, default: 5}
      batch_size: {type: int, default: 128}
    command: "python train_model_mlflow.py"
```

**Avantages :**
- ✅ Exécution reproductible sur n'importe quelle machine
- ✅ Versionnage du code et dépendances
- ✅ Passage facile de paramètres en ligne de commande

---

### 3️⃣ **MLflow Models** — Gestion des modèles

**C'est quoi ?** Format standardisé pour sauvegarder et charger les modèles

**Avantages :**
- ✅ Sauvegarde du modèle + métadonnées (architecture, dépendances)
- ✅ Peut être chargé dans n'importe quel environnement
- ✅ Support de Keras, PyTorch, scikit-learn, etc.

**Exemple :**
```python
mlflow.keras.log_model(model, "mnist-model")
# Enregistre : architecture + poids + dependances (requirements.txt, conda.yaml)
```

---

### 4️⃣ **MLflow Registry** — Registre des modèles

**C'est quoi ?** Registre centralisé pour gérer les versions des modèles en production

**Workflow :**
```
Expérimentation → Staging → Production
(développement)  (tests)    (en ligne)
```

**Exemple :**
- Version 1.0 : accuracy 97.92% ✅ → Production
- Version 1.1 : accuracy 97.50% ❌ → Rejeter
- Version 1.2 : accuracy 98.5% ✅ → Staging (test avant production)

---

## Comment MLflow fonctionne concrètement ?

### Structure des données

```
mlruns/
├── 0/                          # Expérience 0
│   └── <run_id>/               # Run 1
│       ├── params/
│       │   ├── epochs: "5"
│       │   ├── batch_size: "128"
│       │   └── dropout_rate: "0.2"
│       ├── metrics/
│       │   ├── test_accuracy: 0.9792
│       │   └── test_loss: 0.0644
│       ├── artifacts/
│       │   ├── mnist-model/    # Modèle complet
│       │   └── plots/          # Graphiques
│       └── metadata.yaml       # Informations sur la run
```

### Cycle d'une expérience

```
1. Lancer une run
   ↓
2. Enregistrer paramètres → mlflow.log_param()
   ↓
3. Entraîner le modèle
   ↓
4. Enregistrer métriques → mlflow.log_metric()
   ↓
5. Sauvegarder modèle → mlflow.log_model()
   ↓
6. Run terminée (base de données mise à jour)
```

---

## Votre cas d'usage : MNIST

### Ce que vous avez fait
```python
with mlflow.start_run():
    # Run 1 : Test avec batch_size=128, dropout=0.2
    mlflow.log_param("batch_size", 128)
    mlflow.log_param("dropout_rate", 0.2)
    # ... entraînement ...
    mlflow.log_metric("test_accuracy", 0.9792)
    mlflow.keras.log_model(model, "mnist-model")
```

### Maintenant vous pouvez faire
```python
# Test : batch_size=256 vs batch_size=64 vs batch_size=128
# Dropout : 0.1 vs 0.2 vs 0.3
# Résultat : MLflow compare automatiquement les 9 combinations !

# Via MLflow UI à http://localhost:5000
```

---

## Avantages concrets pour vous

### ✅ **Avant MLflow (chaos)**
```
Expérience 1: 97.92% accuracy
  - Paramètres ? 📝 Notés dans un fichier texte
  - Modèle ? 💾 Sauvegardé sous mnist_model.h5 (quel numéro ?)
  - Code ? 📄 Modifié manuellement, pas de version
  - Reproductible ? ❌ Impossible, trop de détails oubliés
```

### ✅ **Après MLflow (ordre)**
```
Expérience 1: 97.92% accuracy
  - Paramètres ? ✅ Enregistrés automatiquement
  - Modèle ? ✅ Versionnés avec run ID unique
  - Code ? ✅ Environnement Python sauvegardé (requirements.txt)
  - Reproductible ? ✅ Tout est documenté, incluant dépendances
```

---

## Cas d'usage réels

### 1. **Comparaison rapide d'architectures**
```
Architecture 1 : 2 couches Dense    → 97.5%
Architecture 2 : 3 couches Dense    → 98.1%
Architecture 3 : 4 couches Dense    → 97.8%

✅ Conclusion : 3 couches est optimal
```

### 2. **Hyperparameter tuning**
```
Learning rate: 0.001 vs 0.01 vs 0.1
Dropout: 0.1 vs 0.2 vs 0.3
Batch size: 64 vs 128 vs 256

✅ MLflow teste 27 combinaisons → graphique de comparaison
```

### 3. **Déploiement en production**
```
Meilleur modèle (98.5%) → Enregistré en "Production"
Modèle en test (98.2%) → Enregistré en "Staging"
Ancien modèle (97.5%) → Archivé

✅ Production utilise le meilleur automatiquement
```

### 4. **Collaboration en équipe**
```
Alice entraîne : 97%
Bob entraîne : 98%
Carol entraîne : 97.5%

✅ Tous les résultats dans un registre central
✅ Facile de reproduire le travail de Bob
✅ Historique complet des changements
```

---

## Interface MLflow UI

### Accès
```bash
python -m mlflow ui
# Puis ouvrir : http://localhost:5000
```

### Ce que vous verrez
```
📊 Dashboard principal
├── Liste de toutes les "runs"
├── Comparaison des paramètres
├── Graphiques des métriques
├── Détails de chaque run
│   ├── Paramètres exacts utilisés
│   ├── Métriques finales
│   ├── Modèle enregistré
│   └── Artefacts (plots, données, etc.)
└── Registre des modèles (versions en prod/staging)
```

---

## Résumé

| Aspect | Sans MLflow | Avec MLflow |
|--------|------------|-----------|
| **Suivi des expériences** | Manuel (fichiers texte) | Automatique |
| **Comparaison** | Difficile | Interface graphique |
| **Reproductibilité** | Faible | Garantie |
| **Versionnage des modèles** | Noms confus (model_v1_final_real.h5) | Versionnage clair |
| **Collaboration** | Cauchemar | Centralisé |
| **Temps pour retrouver une expérience** | 30 minutes | 10 secondes |

---

## Prochaines étapes

### Pour votre projet MNIST
```bash
# 1. Lancer l'interface
python -m mlflow ui

# 2. Ouvrir http://localhost:5000 dans le navigateur
# 3. Voir votre première expérience (97.92%)

# 4. Modifier les paramètres dans train_model_mlflow.py
# 5. Relancer le script
# 6. Comparer les deux runs dans MLflow UI
```

### Idées d'expériences
```python
# Tester différentes architectures
HIDDEN_UNITS = 256  # vs 512, 1024, 128

# Tester différents dropout rates
DROPOUT_RATE = 0.1  # vs 0.2, 0.3, 0.5

# Tester différents optimizers
optimizer = 'rmsprop'  # vs 'adam', 'sgd'

# Chaque changement = une nouvelle run automatiquement documentée ✅
```

---

**MLflow = Votre laboratoire de ML organisé et reproductible ! 🚀**

