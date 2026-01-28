# Part 1 – Exercice 1 : Simple Attention avec GRU

## Rappels théoriques
- Formule Scaled Dot-Product Attention : $\operatorname{Attention}(Q,K,V)=\operatorname{softmax}\left(\frac{QK^\top}{\sqrt{d_k}}\right)V$.
- Rôle du facteur $1/\sqrt{d_k}$ : il limite l’amplitude des produits scalaires lorsque $d_k$ augmente, évite des logits trop grands et stabilise le softmax et les gradients.
- Self-Attention : $Q,K,V$ proviennent du même flux (séquence source). Cross-Attention : $Q$ vient du décodeur (cible) tandis que $K,V$ proviennent de l’encodeur (source), permettant d’aligner cible et source.

## Implémentation
- Modèle : Input (50×1) → GRU(32, return_sequences=True) → `SimpleAttention` (contexte + poids) → Dense(1).
- Données synthétiques : sinusoïdes bruitées, prédiction du prochain point.
- Fichiers générés :
  - Courbes d’entraînement : [part1_training_history.png](part1_training_history.png)
  - Poids d’attention et signal : [part1_attention_analysis.png](part1_attention_analysis.png)

## Logs d’exécution (run du 26/01/2026)
- Entraînement (10 époques, batch=32, split val=0.2) :
  - Dernière époque : val_loss ≈ 0.5497, val_mae ≈ 0.6684
- Test set (20 échantillons) :
  - Test Loss (MSE) ≈ 0.476778
  - Test MAE ≈ 0.633513
- Attention (échantillon 0) :
  - Shapes : input (1, 50, 1), GRU output (1, 50, 32), contexte (1, 32), poids (1, 50)
  - Somme des poids ≈ 1.000000

## Notes
- Les warnings cuDNN/cuBLAS/cufft indiquent des enregistrements multiples de plugins mais n’ont pas bloqué l’exécution.
- Le code source principal se trouve dans [part1.py](part1.py).
