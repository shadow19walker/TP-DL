# Part 1 - Exercice 2

## Convention de nommage MLflow
Proposition (snake-case, champs fixes) :
`unet-{enc_blocks}x{filters0}_decTconv_opt-{opt}-lr{lr}_loss-{loss}_aug-{aug}_seed-{seed}_data-{dataset}`
Exemples :
- `unet-4x32_decTconv_opt-adam-lr1e-3_loss-bce+dice_aug-basic_seed-42_data-cells`
- `unet-5x16_decTconv_opt-sgd-lr5e-3_loss-focal_aug-none_seed-1_data-ct`

Raisons : identifie architecture, optimizer, hyperparams clefs, strategie de loss, augmentation, seed et dataset.

## Logging de metriques custom (Dice/IoU)
1) Definir les metriques en Keras (exemple Dice) :
```python
def dice_coeff(y_true, y_pred, smooth=1.0):
    y_true_f = tf.keras.backend.flatten(y_true)
    y_pred_f = tf.keras.backend.flatten(y_pred)
    intersection = tf.reduce_sum(y_true_f * y_pred_f)
    return (2.0 * intersection + smooth) / (tf.reduce_sum(y_true_f) + tf.reduce_sum(y_pred_f) + smooth)
```
2) Les passer a `model.compile(metrics=[dice_coeff, iou_metric])` pour qu'elles apparaissent dans l'history.
3) Utiliser `MLflowCallback` (si dispo) ou un callback custom qui, en `on_epoch_end`, lit `logs['val_dice_coeff']`, `logs['val_iou_metric']` et appelle `mlflow.log_metric` pour chaque epoch.
4) Eventuellement logger la meilleure valeur et l'epoch correspondante en fin de run pour faciliter la comparaison.
