# Assumptions and Limitations

## Assumptions

### Architecture
1. **V-JEPA encoder**: Paper uses vit_large_rope with D=1024. We implement a
   lightweight ViT-style encoder as a stand-in. The real system would load
   V-JEPA-L pretrained weights.

2. **Predictor depth**: The paper does not specify the exact number of transformer
   blocks in the predictor. We default to 6 blocks based on standard V-JEPA
   configurations, with D_p=384 as specified.

3. **VLM layers**: The paper extracts from layers L={0,4,8,12,16,20,24,27}.
   We implement extraction at configurable layer indices.

4. **Spatial tokens P**: Not explicitly specified. We default to P=196 (14x14 patches
   from 224x224 input with patch size 16).

5. **FiLM parameter generation**: The paper states VLM features are "projected to D_p,
   pooled, and mapped to per-layer FiLM parameters using lightweight MLP adapters."
   We implement this as: pool -> project to D_p -> MLP -> (gamma, beta).

### Trajectory Head
6. **Attention pooling**: Uses a learnable query to aggregate spatial tokens per frame.
   We implement standard cross-attention with a single learnable query.

7. **Temporal MLP blocks**: The paper mentions "temporal MLP blocks" for cross-frame
   dependencies. We implement this as a sequence of MLP-Mixer-style temporal mixing.

8. **Output shape**: Paper specifies 32 x 52 x 3 (32 future frames, 52 joints, 3D).
   We make this configurable. 52 joints = 21 hand joints x 2 hands + 10 finger tips.

### Training
9. **Loss function**: Not explicitly stated. We implement SmoothL1 loss on trajectories
   as the primary training objective, consistent with the evaluation metrics.

10. **Learning rates**: 10^-3 main, 10^-4 predictor. Batch size 14 train, 6 eval.

## Known Limitations

1. **No pretrained backbones**: V-JEPA-L and Qwen3-VL weights unavailable.
   Architecture verified via shape tests only.

2. **No real video data**: EgoDex and EgoExo4D datasets not included.
   Demo uses synthetic random tensors.

3. **Simplified encoder**: Real V-JEPA uses a ViT-Large with RoPE positional
   encoding. Our stand-in is a minimal ViT.

4. **No thinking/reasoning**: The VLM "thinking" capability requires Qwen3-VL
   inference. We simulate the feature extraction pipeline.

5. **Trajectory head approximation**: The exact architecture of the attention
   pooling and temporal MLP is inferred from the description.
