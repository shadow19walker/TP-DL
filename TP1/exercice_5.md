# Exercice 5 : Déploiement et CI/CD

## Question 1 : Pipeline CI/CD pour l'automatisation du déploiement

### Comment fonctionne un pipeline CI/CD avec GitHub Actions

Un pipeline CI/CD avec GitHub Actions peut automatiser la construction et le déploiement de votre image Docker sur des services cloud comme Google Cloud Run ou Amazon Elastic Container Service (ECS). Voici le processus complet :

#### 1. **Déclenchement automatique**
- À chaque push ou pull request sur la branche principale, GitHub Actions déclenche automatiquement le workflow
- Le code est extrait du repository et exécuté dans un environnement virtuel

#### 2. **Étapes du pipeline CI/CD**

**Phase Continuous Integration (CI) :**
- **Checkout du code** : Récupération du code source
- **Tests unitaires** : Exécution des tests pour valider le code
- **Lint et code quality** : Vérification des standards de qualité
- **Construction de l'image Docker** : Build de l'image avec les dépendances (requirements.txt)
- **Push vers un registre** : Envoi de l'image vers Docker Hub, GitHub Container Registry, ou Google Container Registry

**Phase Continuous Deployment (CD) :**
- **Déploiement sur Google Cloud Run** :
  - Authentification avec les credentials Google Cloud
  - Push de l'image vers Google Container Registry
  - Déploiement automatique sur Cloud Run avec mise à jour du service
  
- **Déploiement sur Amazon ECS** :
  - Authentification avec les credentials AWS
  - Push vers Amazon ECR (Elastic Container Registry)
  - Mise à jour de la tâche ECS et du service pour utiliser la nouvelle image

#### 3. **Exemple de fichier GitHub Actions (.github/workflows/deploy.yml)**

```yaml
name: CI/CD Pipeline

on:
  push:
    branches: [ main ]
  pull_request:
    branches: [ main ]

jobs:
  build-and-deploy:
    runs-on: ubuntu-latest

    steps:
    - uses: actions/checkout@v2
    
    - name: Set up Python
      uses: actions/setup-python@v2
      with:
        python-version: 3.9
    
    - name: Install dependencies
      run: |
        pip install -r requirements.txt
    
    - name: Run tests
      run: |
        python -m pytest
    
    - name: Build Docker image
      run: |
        docker build -t my-app-dl:${{ github.sha }} .
        docker tag my-app-dl:${{ github.sha }} my-app-dl:latest
    
    - name: Login to Google Container Registry
      uses: docker/login-action@v1
      with:
        registry: gcr.io
        username: _json_key
        password: ${{ secrets.GCP_SA_KEY }}
    
    - name: Push image to Google Container Registry
      run: |
        docker tag my-app-dl:latest gcr.io/${{ secrets.GCP_PROJECT_ID }}/my-app-dl:latest
        docker push gcr.io/${{ secrets.GCP_PROJECT_ID }}/my-app-dl:latest
    
    - name: Deploy to Google Cloud Run
      run: |
        gcloud run deploy my-app-dl \
          --image gcr.io/${{ secrets.GCP_PROJECT_ID }}/my-app-dl:latest \
          --platform managed \
          --region us-central1 \
          --allow-unauthenticated
```

#### 4. **Avantages du CI/CD**
- **Automatisation** : Déploiement automatique sans intervention manuelle
- **Rapidité** : Mise à jour en production en quelques minutes
- **Fiabilité** : Tests automatisés avant le déploiement
- **Traçabilité** : Historique complet des déploiements
- **Réduction des erreurs** : Elimination des manipulations manuelles

---

## Question 2 : Indicateurs clés pour le monitoring et débogage en production

Une fois le modèle déployé en production, il est crucial de mettre en place un monitoring robuste. Voici au moins trois types d'indicateurs essentiels :

### 1. **Indicateurs de Performance du Modèle**

- **Accuracy/Précision** : Mesure la qualité des prédictions du modèle en production
- **Latence d'inférence** : Temps moyen pour générer une prédiction (cible : < 500ms)
- **Throughput** : Nombre de prédictions par seconde
- **Dérive du modèle (Model Drift)** : Détecte quand les données d'entrée diffèrent significativement des données d'entraînement
- **Confidence score** : Score de confiance moyen des prédictions

**Exemple de métrique** :
```python
# Monitoring de la latence d'inférence
inference_time = time.time() - start_time
if inference_time > 0.5:  # 500ms
    logger.warning(f"Slow inference detected: {inference_time}s")
```

### 2. **Indicateurs d'Infrastructure et de Disponibilité**

- **Uptime/Disponibilité** : Pourcentage de temps où le service est fonctionnel (cible : 99.9%)
- **CPU et Mémoire** : Utilisation des ressources de la container
- **Erreurs HTTP** : Taux d'erreurs 4xx et 5xx
- **Nombre de requêtes** : Traffic vers l'application
- **Temps de réponse (P95, P99)** : Percentiles de latence pour identifier les ralentissements

**Exemple de métrique** :
```python
# Monitoring du taux d'erreur
error_rate = (num_errors / total_requests) * 100
if error_rate > 1:  # Alerte si > 1% d'erreurs
    send_alert("High error rate detected")
```

### 3. **Indicateurs de Qualité des Données et d'Anomalies**

- **Data Quality** : Complétude, validité et cohérence des données d'entrée
- **Distribution des features** : Détection de changements dans la distribution des données
- **Anomalies détectées** : Nombre de prédictions pour des données anormales
- **Taux de rejet** : Pourcentage de requêtes rejetées (ex: données invalides)
- **Feedback utilisateur** : Nombre de corrections manuelles / prédictions contestées

**Exemple de métrique** :
```python
# Monitoring de la qualité des données
missing_values = df.isnull().sum().sum()
if missing_values > threshold:
    logger.warning(f"High missing values detected: {missing_values}")
```

### 4. **Indicateurs métier (Bonus)**

- **ROI du modèle** : Impact financier des prédictions
- **Taux d'adoption** : Utilisation réelle du modèle par les utilisateurs
- **Satisfaction utilisateur** : Retours des utilisateurs sur les prédictions

### **Outils de monitoring recommandés**

| Outil | Fonction |
|-------|----------|
| **Prometheus** | Collecte des métriques de performance |
| **Grafana** | Visualisation et dashboards |
| **ELK Stack** | Logs centralisés et recherche |
| **Datadog** | Monitoring complet infrastructure + applications |
| **Weights & Biases** | Monitoring spécifique au ML |
| **Cloud Trace** | Tracing distribué (Google Cloud) |

### **Architecture de monitoring recommandée**

```
Application (Flask)
        ↓
Prometheus (scrape metrics)
        ↓
Grafana (visualize)
        ↓
Alert Manager (notifications)
```

Cette approche permet de détecter rapidement les problèmes en production et d'assurer la fiabilité du modèle de deep learning en deployment.
