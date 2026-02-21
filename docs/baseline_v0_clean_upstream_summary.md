# SPGNet2 Baseline (v0_clean_upstream) Code Summary

## Scope
- Read source only from `D:\Courseworks\SPGNet2_baseline`.
- This summary describes the baseline code structure, core modules, and training flow.

## Repository Structure
```text
SPGNet2_baseline/
  train.py
  evaluate.py
  Active_shape_model.py
  requirements.txt
  dataset/
    LMK_dataset.py
    genLmks.py
    split_masks.py
    read_write_pts.py
  utils/
    data_loading.py
    cluster.py
    read_write_pts.py
    dice_score.py
    ramps.py
  fusion_net/
    net.py
    ASM_Transformation/
      layer/
        shape_layer.py
        homogeneous_transform_layer.py
        homogeneous_shape_layer.py
      networks/
        feature_extractors.py
        abstract_network.py
        single_shape/shape_network.py
    SGFC_block/
      SGFC.py
      get_roi.py
      interpolation.py
      Non_local.py
      Transformer.py
```

## Core Module Responsibilities

### 1. Data preparation and landmark generation
- `dataset/split_masks.py`
  - Optional preprocessing for datasets with two connected components (for example, left/right lungs).
- `dataset/genLmks.py`
  - Extracts mask contour with OpenCV.
  - Uniformly samples `set_num_points` contour points.
  - Rotates point order to start from topmost point for consistent ordering.
- `dataset/LMK_dataset.py`
  - Batch script that converts each mask in `dataset/train/masks` into a `.pts` landmark file in `dataset/train/lmks`.

### 2. Dataset loading
- `utils/data_loading.py` (`BasicDataset`)
  - Reads image, mask, and landmark (`*.pts`) for each sample id.
  - Resizes image/mask to `256x256`.
  - Normalizes landmark coordinates to `[0,1]` by original width/height.
  - Returns training dict:
    - `image`, `mask`, `lmk`, `id`, `id_number`, `height`, `width`.

### 3. Shape prior construction (before model training)
- `train.py`
  - `load_landmarks(...)`: loads all `.pts` and keeps original width/height as extra values.
  - `select_best_k(...)`: uses agglomerative clustering on Procrustes distance matrix and picks cluster count `k` with max inter-cluster variance.
  - `generate_shapes(...)`: per cluster:
    1. align landmarks,
    2. build ASM,
    3. produce mean shape + PCA eigen-shapes,
    4. pad to common mode count,
    5. output shape prior bank and shape-id groups.
- `utils/cluster.py`
  - `custom_distance`: Procrustes disparity distance.
  - `total_procrustes_analysis`: standardizes landmarks in each cluster.
- `Active_shape_model.py`
  - ASM implementation: Procrustes alignment, covariance eigendecomposition, principal modes.

### 4. Model architecture (`fusion_net/net.py`)
`SPGNet` has 4 coupled parts:

1. Shape class predictor:
- `resnet18(num_classes=shape_nclasses)` predicts shape-cluster probabilities.

2. Coarse shape predictor (`SingleShapeNetwork`):
- Implemented in `fusion_net/ASM_Transformation/networks/single_shape/shape_network.py`.
- Backbone `DCM` in `feature_extractors.py` outputs:
  - global shape parameters,
  - multi-scale encoder features,
  - segmentation neck feature.
- `HomogeneousShapeLayer` combines:
  - `ShapeLayer`: ASM mean + weighted eigen-components,
  - `HomogeneousTransformationLayer`: global scale/rotation/translation.

3. Coarse-to-fine landmark refinement (`SGFC_block/SGFC.py`):
- 3 refinement stages on feature maps at `64x64`, `128x128`, `256x256`.
- For each landmark:
  - build local ROI grid,
  - bilinear feature interpolation,
  - local offset + transformer-based non-local offset,
  - update landmark position.

4. Segmentation decoder (`Decoder` in `fusion_net/net.py`):
- U-Net style upsampling with skip connections.
- Produces 2-class segmentation logits/probabilities map.

### 5. Evaluation
- `evaluate.py`
  - `evaluate1`: used during training for validation.
  - Computes Dice for:
    - segmentation head output (`segmap`),
    - final refined landmarks converted to polygon mask.
  - Training checkpoint selection uses `fine_mean_dice_score`.

## End-to-End Training Flow (`train.py`)

1. Set paths and hyperparameters
- Data directories default to `dataset/train/...`.
- Key defaults in `train(...)`:
  - `batch_size=16`, `epochs=150`, `lr=1e-4`.

2. Build datasets/dataloaders
- `BasicDataset` for train and val.
- Loader args:
  - train: `batch_size=16`,
  - val: `batch_size=1`.

3. Build shape priors from training landmarks
- Load all landmarks from `.pts`.
- Compute pairwise Procrustes distance matrix.
- Select best cluster number `k`.
- Generate clustered ASM priors:
  - `shapes`: shape prior tensor bank,
  - `shapes_id`: sample-id groups for each prior class.

4. Initialize SPGNet with prior bank
- `shape_prior` is passed into model and used in forward pass.
- Model outputs:
  - `shape_class_pred`,
  - `lmks_pred` (coarse),
  - `fine_lmks` (3-stage refined),
  - `segmap`.

5. Per-batch forward and loss
- Build target shape class from `id_number` membership in `shapes_id`.
- Loss terms (all weight=1 by default):
  - `BCELoss` for shape class,
  - `L1` for coarse landmarks,
  - `L1` for three refined landmark stages,
  - segmentation `CrossEntropy + Dice`.
- Total loss = sum of all 6 terms.

6. Optimization and scheduling
- Optimizer: `AdamW`.
- Scheduler: `StepLR(step_size=15, gamma=0.9)`.

7. Validation and checkpointing
- Runs `evaluate1(...)` once per epoch (through global step condition).
- Saves checkpoint when `fine_mean_dice_score` improves.

## Output Artifacts During Training
- Checkpoints saved to `./checkpoint/checkpoint_epoch{epoch}.pth`.

## Quick Notes
- Baseline `train.py` sets both train and val dirs to `dataset/train/...` by default.
- Landmark coordinates are normalized in dataloader and denormalized for mask rendering in evaluation.
