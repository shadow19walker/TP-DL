# Part 1 - Exercice 1

## Semantic segmentation output
- Output tensor is pixel-wise: shape (H, W, C). Each spatial location stores class scores or probabilities. For binary tasks: (H, W, 1) with sigmoid; for multi-class: (H, W, K) with softmax.
- The tensor preserves spatial resolution so that every pixel has a predicted label.

## U-Net decoder and skip connections
- Decoder path upsamples coarse encoder features back to the input resolution, recovering spatial detail while keeping high-level context.
- U-Net skip connections concatenate encoder feature maps with decoder features at matching resolutions, injecting fine localization cues before decoding each stage.
- Unlike ResNet, where skips are additive identity shortcuts to ease optimization, U-Net skips are concatenative merges of encoder and decoder features to blend localization (encoder) with context (decoder).

## Loss choice under strong class imbalance
- Plain categorical/binary cross-entropy over-weights the dominant background when the foreground is tiny (typical in medical masks), yielding poor foreground recall.
- Alternatives better aligned with overlap: Dice loss (1 - Dice), BCE + Dice (balance between calibration and overlap), or focal loss (down-weights easy negatives). These emphasize the scarce positive pixels and improve small-structure segmentation.
