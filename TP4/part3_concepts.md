# Part 3 - Exercise 1: Conv3D Concepts

## Conv3D Operation vs Conv2D

### Conv2D (Standard 2D Convolution)
- **Kernel dimensions**: (kernel_height, kernel_width, in_channels) → output channels
- **Movement**: Slides across H and W dimensions only
- **Receptive field**: 2D spatial patch extracted at each location
- **Input shape**: (batch, H, W, C)
- **Output shape**: (batch, H_out, W_out, C_out)
- **Use case**: Single images, 2D maps, photos

### Conv3D (3D Convolution for Volumetric Data)
- **Kernel dimensions**: (kernel_depth, kernel_height, kernel_width, in_channels) → output channels
- **Movement**: Slides across D, H, AND W dimensions simultaneously (3D spatial sweep)
- **Receptive field**: 3D cubic patch capturing temporal/volumetric context
- **Input shape**: (batch, D, H, W, C)
- **Output shape**: (batch, D_out, H_out, W_out, C_out)
- **Use case**: Medical volumes (CT, MRI, 3D ultrasound), video, temporal sequences

### Why Conv3D is Necessary for Volumetric Data

1. **Spatial Context**: Medical volumes (e.g., CT scans with 100+ slices) contain rich 3D structural information
   - Conv2D ignores slice-to-slice relationships, treating each layer independently
   - Conv3D captures inter-slice dependencies (tumor infiltration across layers)

2. **Feature Learning**: 3D kernels learn volumetric patterns
   - Example: tumor morphology extends in all three dimensions
   - Conv3D naturally captures this; Conv2D + post-processing is suboptimal

3. **Anatomical Coherence**: Biological structures are inherently 3D
   - Applying 2D Conv separately per slice loses continuity
   - Conv3D preserves anatomical continuity across the volume

### Example
```python
# Conv2D: process each slice independently (loses inter-slice info)
for slice_idx in range(D):
    output[slice_idx] = conv2d_layer(input[slice_idx])  # Only spatial neighbors

# Conv3D: process all slices together (captures volumetric context)
output = conv3d_layer(input)  # Neighbors in D, H, W dimensions
```

---

## Memory Challenge: Engineering Trade-offs

Conv3D is significantly more expensive than Conv2D. For a 3×3×3 kernel with C_in channels:
- **Conv2D (3×3)**: 9 × C_in × C_out parameters per layer
- **Conv3D (3×3×3)**: 27 × C_in × C_out parameters per layer (3× more!)

### Computational Cost
- **Memory**: $O(D \times H \times W \times K_d \times K_h \times K_w \times C_{in} \times C_{out})$
- **FLOPs**: Proportional to output size × kernel size

### Trade-offs to Consider

#### 1. **Kernel Size**
| Trade-off | Impact |
|-----------|--------|
| Smaller kernels (1×1×1, 3×3×3) | ✅ Faster, less memory | ❌ Limited receptive field |
| Larger kernels (5×5×5, 7×7×7) | ✅ Larger context | ❌ Exponential memory increase |

**Recommendation**: Start with 3×3×3; avoid >5×5×5 without special justification

#### 2. **Number of Filters**
| Strategy | Impact |
|----------|--------|
| Fewer filters (16, 32) | ✅ Memory-efficient | ❌ Limited capacity |
| Many filters (256, 512) | ✅ Rich representations | ❌ GPU OOM |

**Recommendation**: Scale gradually; use early stopping to prevent overfitting

#### 3. **Input Depth (D)**
| Strategy | Implication |
|----------|-------------|
| Full volume (128×128×128) | ✅ Complete context | ❌ Prohibitive memory (~2-4 GB per sample) |
| Patches (32×32×32) | ✅ Memory feasible | ❌ Loses global context |
| Slices (128×128×8) | ✅ Balanced | ❌ Limited volumetric modeling |

**Recommendation**: Use patch-based approach or reduce spatial resolution

#### 4. **Stride and Pooling**
```python
# Aggressive downsampling reduces spatial dimensions
Conv3D(..., strides=(2, 2, 2))      # Reduces D, H, W by 2×
MaxPool3D((2, 2, 2))                # Further reduces spatial size
# Result: Early layers process large volumes; later layers work on small feature maps
```

**Recommendation**: Use strides/pooling aggressively to reduce memory early

#### 5. **Precision & Mixed Precision**
- **float32** (standard): ~4 bytes/value → memory-heavy
- **float16** (half precision): ~2 bytes/value → 50% memory savings, faster computation
- **int8** (quantization): ~1 byte/value → extreme compression but accuracy loss

**Recommendation**: Use mixed precision training (float16 for forward pass, float32 for loss)

### Practical Guidelines

**For a 128×128×128 volume:**
- ❌ Full Conv3D: Infeasible without >24GB GPU
- ✅ 32×32×32 patches: Feasible on 8GB GPU
- ✅ 128×128×8 slabs: Trade-off between context and memory

**Typical Architecture:**
```python
# Memory-efficient 3D U-Net design
Input: (32, 32, 32, 1)
Conv3D(16, kernel=3) → (32, 32, 32, 16)
MaxPool3D((2,2,2))   → (16, 16, 16, 16)
Conv3D(32, kernel=3) → (16, 16, 16, 32)
MaxPool3D((2,2,2))   → (8, 8, 8, 32)
# ... bottleneck ...
# Decoder upsamples back to original resolution
```

**Memory Estimate**: ~150MB for forward pass, ~450MB with gradients (typical training)

### Conclusion
Conv3D power comes at a computational cost. Success requires:
1. **Aggressive downsampling** (stride, pooling)
2. **Patch-based processing** (vs. full volumes)
3. **Moderate kernel/filter sizes** (3×3×3, 16-64 filters)
4. **Mixed precision training** (if hardware supports)
5. **Careful batch sizing** (often batch=1 or 2 for 3D)
