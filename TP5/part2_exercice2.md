# Part 2 – Exercice 2 : Seq2Seq avec Cross-Attention

## Rappels théoriques

**Cross-Attention (Additive Attention)** : Contrairement à la self-attention où Q, K, V proviennent du même flux, la cross-attention aligne une séquence de requêtes (du décodeur) avec les clés et valeurs (de l'encodeur).

Formule (Bahdanau, 2014) :
$$\text{score}_t = v^\top \tanh(W_{\text{enc}} h_t + W_{\text{dec}} s)$$
$$\text{weights} = \operatorname{softmax}(\text{scores})$$
$$\text{context} = \sum_t \text{weights}_t \cdot h_t$$

où $h_t$ sont les sorties de l'encodeur et $s$ est l'état du décodeur.

**Architecture Seq2Seq** :
1. **Encodeur** : Bidirectional LSTM(32) sur la séquence source (60 pas)
   - Sortie : états (forward + backward) concaténés → (64 dim)
2. **Décodeur** : LSTM(64) initialisé avec les états encodeur
   - Prend une séquence de début (5 pas) et produit une requête
3. **Cross-Attention** : aligne la requête du décodeur sur les états encodeur
   - Couche additive (dims: 1→32→1)
4. **Fusion & Prédiction** : contexte + état décodeur → Dense(64, ReLU) → Dense(1)

## Implémentation

- **Données synthétiques** : Combinaison de deux ondes sinusoïdales + tendance linéaire + bruit (σ=0.05)
- **Train/Val split** : 80/20 (192 / 48 échantillons)
- **Tâche** : Prédire le prochain point après une séquence de 60 pas

## Logs d'exécution (26/01/2026)

### Modèle Summary
```
Total params: 38,081 (148.75 KB)
  - Encoder BiLSTM: 8,704 params
  - Decoder LSTM: 16,896 params
  - Cross-Attention: 4,160 params
  - Dense layers: 8,256 + 65 params
```

### Entraînement (8 époques, batch=32)

| Epoch | Train Loss | Train MAE | Val Loss | Val MAE |
|-------|-----------|-----------|----------|---------|
| 1     | 0.3248    | 0.4794    | 0.4282   | 0.5697  |
| 2     | 0.2538    | 0.4034    | 0.2495   | 0.4198  |
| 3     | 0.1260    | 0.2764    | 0.1282   | 0.2879  |
| 4     | 0.1065    | 0.2584    | 0.0825   | 0.2433  |
| 5     | 0.0750    | 0.2265    | 0.0758   | 0.2411  |
| 6     | 0.0552    | 0.1909    | 0.0361   | 0.1536  |
| 7     | 0.0447    | 0.1769    | 0.0240   | 0.1235  |
| 8     | 0.0288    | 0.1350    | 0.0250   | 0.1304  |

### Résultats finaux
- **Validation Loss (MSE)** : 0.0250
- **Validation MAE** : 0.1304
- **Attention Span** (threshold=0.01) : 60 positions / 60 total
  - → L'attention couvre toute la séquence encodeur, ce qui indique que le modèle apprend à regarder loin en arrière pour les prédictions à long terme.

## Notes

- **Convergence rapide** : La perte diminue drastiquement après l'époque 2, suggérant une bonne initialisation et un apprentissage efficace.
- **Attention span maximal** : Tous les 60 positions de l'encodeur ont des poids > 0.01, confirmant que le modèle utilise la full memory pour les dépendances long-terme.
- **MLflow** : Non installé, mais le code supporte son intégration (essai avec fallback gracieux).
- **Code source** : [part2.py](part2.py)
