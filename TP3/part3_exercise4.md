# Part 3: Exercise 4 - Neural Style Transfer

## VGG16 Loading
- Model: `keras.applications.VGG16(include_top=False, weights='imagenet')`
- Fully connected head removed; convolutional trunk kept for feature extraction.
- Model frozen (`trainable = False`) to use pretrained filters as fixed feature extractors.

## Content vs Style Losses
Let the generated image be $G$, the content image $C$, and the style image $S$.

### Content Loss (preserves structure)
- Compares feature maps of $G$ and $C$ at content layers (here: `block5_conv2`).
- Measures how well $G$ keeps the spatial layout/details of $C$.
- Formula: $\text{L}_{content} = \frac{1}{N}\sum (F^G - F^C)^2$ where $F$ are activations at the content layer.

### Style Loss (preserves appearance)
- Uses Gram matrices of feature maps at style layers (`block1_conv1` ... `block5_conv1`) to capture texture/color correlations independent of spatial position.
- Measures how well $G$ matches the global texture/statistics of $S$.
- Gram matrix: $G^l = \frac{1}{N} F^l (F^l)^T$
- Style loss per layer: $\text{L}_{style}^l = \frac{1}{N}\sum (G^l_G - G^l_S)^2$

### Total Loss (optimization objective)
- $\text{L}_{total} = \alpha \cdot \text{L}_{style} + \beta \cdot \text{L}_{content}$
- In the code: `style_weight = 1e-2`, `content_weight = 1e4` (favoring content preservation while still applying style).
- Optimizing $G$ minimizes both losses so the output keeps the structure of $C$ and the appearance of $S$.

## Pipeline Summary
1. Load/preprocess content & style images (demo uses random tensors; replace with real images for meaningful results).
2. Load VGG16 (pretrained, frozen) and build an extractor returning style + content activations.
3. Compute target style Gram matrices and content features.
4. Initialize the optimizable image (content image copy).
5. Optimize pixels with Adam over 10 epochs × 100 steps using the total loss above.
6. Deprocess and save the generated image (`style_transfer_result.png`).

## Observations from Run
- Training completed: 10 epochs, 100 steps/epoch, progress bar per epoch.
- Loss dominated by style term (very large due to random demo images); use real images for sensible scales and visuals.

## Tips for Better Results
- Use real content/style images of similar resolution (e.g., 512×512) instead of random noise.
- Lower learning rate (e.g., 0.02–0.1) to stabilize optimization if losses explode.
- Adjust weights: increase `style_weight` for stronger stylization, increase `content_weight` to preserve structure.
- Reduce steps/epochs for faster previews; add total variation loss to smooth noise if needed.
