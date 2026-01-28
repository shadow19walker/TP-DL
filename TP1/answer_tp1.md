# TP1 — Réponses

## Question 1 — Couches Dense et Dropout ; pourquoi softmax en sortie

- Dense (couche entièrement connectée) : chaque neurone calcule une combinaison linéaire des entrées z = W x + b puis applique une fonction d'activation. Les couches Dense permettent d'apprendre des représentations et des combinaisons de caractéristiques utiles pour la tâche de classification.

- Dropout : technique de régularisation où, pendant l'entraînement, on met aléatoirement à zéro une fraction des neurones (ici 20%) afin d'éviter la co-adaptation des unités et le surapprentissage. À chaque itération d'entraînement, un sous-ensemble différent de neurones est désactivé ; à l'inférence, on utilise la totalité des neurones (avec une mise à l'échelle appropriée).

- Softmax en sortie : le problème est une classification à 10 classes (chiffres 0–9). La fonction softmax convertit les logits en probabilités positives qui somment à 1. Cela permet d'interpréter la sortie comme une distribution de probabilité sur les classes et d'utiliser la cross-entropy (ici sparse_categorical_crossentropy) comme critère d'entraînement.

## Question 2 — Pourquoi Adam améliore SGD

Adam (Adaptive Moment Estimation) combine deux idées clés :

- un terme de moment d'ordre 1 (moyenne mobile des gradients, similaire au "momentum"),
- un terme de moment d'ordre 2 (moyenne mobile des carrés des gradients, similaire à RMSProp),

avec des corrections de biais au démarrage. Par rapport à la SGD simple (descente de gradient stochastique avec taux d'apprentissage fixe), Adam présente plusieurs améliorations pratiques :

- pas besoin d'un seul taux d'apprentissage global : Adam adapte individuellement les pas pour chaque paramètre, ce qui aide quand les échelles des gradients diffèrent,
- convergence généralement plus rapide et plus robuste sans réglages fins du learning rate,
- mieux adapté aux gradients clairsemés et aux problèmes non stationnaires,
- fréquemment utilisé par défaut car il réduit le nombre d'hyperparamètres à explorer.

Cela dit, pour certaines tâches la SGD avec momentum peut aboutir à une meilleure généralisation ; le choix dépend du problème et des réglages.

## Question 3 — Vectorisation et calculs par lots dans le code

- Vectorisation : les images MNIST (28×28) sont mises à l'échelle puis "aplaties" en vecteurs de 784 dimensions via `reshape(60000, 784)` (et `reshape(10000, 784)` pour le test). Plutôt que de boucler image par image, les opérations des couches Dense sont effectuées comme des multiplications matricielles entre matrices (batch × features) et les poids (features × units). Ces opérations sont vectorisées et exécutées efficacement sur CPU/GPU par des bibliothèques optimisées (BLAS/cuBLAS).

- Calculs par lots (batching) : l'appel `model.fit(..., batch_size=128, ...)` indique d'effectuer la propagation avant et arrière sur des mini-lots de 128 exemples. On calcule les gradients sur chaque mini-batch puis on met à jour les paramètres (mini-batch gradient descent). Le batching offre un bon compromis entre bruit du gradient (stochastic) et coût mémoire/temps (full-batch), permet un parallélisme efficace et accélère l'entraînement en exploitant le matériel (vectorisation, opérations matricielles sur blocs).


