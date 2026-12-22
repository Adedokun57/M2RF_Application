# Release notes — v0.5.0

## Added
- Optional pretrained EfficientNet-B0 feature extractor using CPU-only PyTorch/torchvision.
- Statement-level frame embedding aggregation: 1,280-dimensional mean and 1,280-dimensional standard deviation.
- Separate `efficientnet_features.csv` storage and combined feature alignment.
- Grouped speaker-independent training variants for EfficientNet alone and combined with AU and/or LIWC.
- `INSTALL_EFFICIENTNET_CPU.bat` installer.

## Research limitations
- Full frames are currently sampled; face crops are not guaranteed. Visual embeddings may capture scene and background context.
- The ImageNet backbone is frozen; study-specific fine-tuning is not implemented.
- EfficientNet embeddings are not deception labels or evidence of intent.
- All claims of performance require evaluation on adequate independent speakers and held-out sources.
