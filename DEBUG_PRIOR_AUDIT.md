# DEBUG_PRIOR_AUDIT

## 1. Environment and Version

- Date/time: 2026-03-04 11:07:31 +08:00
- Repo: `D:/Courseworks/SPGNet2`
- Python: `D:/Miniconda3/envs/spgnet310/python.exe`
- Torch: `1.13.1` (CUDA)
- Git branch: `feature/prior-roadmap-20260304`
- Git commit: `3eba7ec270f9260865210c82f4aa59e5964734a6`
- Note: console prints `RequestsDependencyWarning` for urllib3/chardet mismatch; unrelated to this logic fix.

## 2. Discovered Issues (with code evidence)

### Issue P0: logits contract bug in `seg_only=0` path

- Pre-fix evidence (`fusion_net/net.py`, pre-fix around line ~103-112):
```python
lmks,features_encoder,segneck = self.shapenet(x,mean,component)
corse2fine_lmks = self.corse2fine(features_encoder,lmks)
segmap = torch.sigmoid(self.decoder(segneck,features_encoder))
return shape_class,lmks,corse2fine_lmks,segmap
```
- Training side evidence (`train.py`, pre-fix around line ~792):
```python
shape_class_pred, lmks_pred, fine_lmks, segmap = net(images)
seg_ce = criterion_segmap(segmap, true_masks)  # CrossEntropyLoss
seg_prob = F.softmax(segmap, dim=1).float()     # Dice should use probs
```
- Why this is a mechanism bug: `CrossEntropyLoss` expects raw logits, not pre-sigmoid probabilities.

### Issue P1: no mechanism switch to bypass prior forward cleanly

- Pre-fix evidence (`fusion_net/net.py`, pre-fix around line ~111-113):
```python
shapes = self.shape_prior
if shapes is None:
    raise ValueError("shape_prior is None. Please provide a valid shape_prior tensor.")
```
- Effect: cannot run `seg_only=0` while disabling prior path for clean ablation.

### Issue P2: initial `seg_loss_only=1` integration broke prior build

- Runtime error during first test:
```text
RuntimeError: Landmarks are not loaded in this dataset (require_lmks=False).
```
- Root cause: landmark loading gate was tied to `seg_loss_only` instead of `prior_forward`.

## 3. Fix Steps (motivation -> change -> diff snippet -> risk)

### Fix-1: correct logits contract and add `prior_forward` in model forward

- File: `fusion_net/net.py`
- Motivation: ensure CE receives logits and allow prior bypass.
- Key patch:
```python
def forward(self, x, seg_only: bool = False, prior_forward: bool = True):
    if seg_only or (not prior_forward):
        _, features_encoder, segneck = self.shapenet._model(x)
        seg_logits = self.decoder(segneck, features_encoder)
        return seg_logits
    ...
    seg_logits = self.decoder(segneck,features_encoder)
    return shape_class,lmks,corse2fine_lmks,seg_logits
```
- Risk: scripts expecting probability output from full forward must be updated (done below).

### Fix-2: add `--prior_forward` and `--seg_loss_only` into smoke training path

- File: `train.py`
- Motivation: separate prior effect vs multitask loss interference.
- Key patch:
```python
ap.add_argument("--prior_forward", type=int, default=1, ...)
ap.add_argument("--seg_loss_only", type=int, default=0, ...)

elif seg_loss_only:
    segmap = extract_seg_logits(net(images, prior_forward=prior_forward))
    seg_ce = criterion_segmap(segmap, true_masks)
else:
    shape_class_pred, lmks_pred, fine_lmks, segmap = net(images, prior_forward=prior_forward)
    # full multitask losses
```
- Added explicit runtime evidence line:
```python
log_line("Segmentation contract: CrossEntropyLoss consumes raw decoder logits ...")
```
- Added invalid combo guard:
```python
if (not seg_only) and (not prior_forward) and (not seg_loss_only):
    raise ValueError(...)
```
- Risk: more runtime branches; mitigated by running branch-level sanity tests.

### Fix-3: align landmark loading with `prior_forward`

- File: `train.py`
- Motivation: when prior is enabled, prior construction needs landmarks even with seg-only loss.
- Key patch:
```python
require_lmks = (not seg_only) and prior_forward
if not prior_forward:
    shape_prior = torch.zeros((2, number_points, 2, 1), dtype=torch.float32)
```
- Risk: none for target ablation; this is the intended behavior.

### Fix-4: export script supports the same prior switch

- File: `scripts/export_triptych_val_auto.py`
- Key patch:
```python
ap.add_argument("--prior_forward", type=int, default=1, ...)
...
out = model(x, prior_forward=prior_forward)  # when seg_only=0
```

## 4. Commands and Results

Note: this run focused on fix + minimal branch validation. Full 40e ablations are prepared as exact commands below.

### Step-0 required quick validation (executed)

```powershell
& "D:\Miniconda3\envs\spgnet310\python.exe" train.py --smoke --seg_only 0 --data_root ".\_tmp\pitsurg_fold1_full" --out_dir "_tmp\audit_logits_fix" --epochs 1 --max_steps 1 --max_val_batches 1 --batch_size 2 --num_workers 0 --img_size 256 --n_classes 3 --mask_map "0:0,120:1,240:2" --best_metric hmean_iou --lr 1e-4 --scheduler none
```

- Evidence in log: `Segmentation contract: CrossEntropyLoss consumes raw decoder logits (no sigmoid/softmax before CE).`
- Output dir: `_tmp/audit_logits_fix` (summary exists: `True`)

### Step-1 core mechanism ablations (sanity runs executed)

| Case | out_dir | prior_forward | seg_loss_only | best_hmean_iou | best_i1 | best_i2 | best_epoch |
|---|---|---:|---:|---:|---:|---:|---:|
| audit_ablation1_pureSegInSPG_sanity | `_tmp/audit_ablation1_pureSegInSPG_sanity` | 0 | 1 | 0.000000 | 0.000000 | 0.000000 | 1 |
| audit_ablation1_priorOnlySegLoss_sanity | `_tmp/audit_ablation1_priorOnlySegLoss_sanity` | 1 | 1 | 0.000000 | 0.053696 | 0.000000 | 1 |
| audit_ablation1_fullSPG_sanity | `_tmp/audit_ablation1_fullSPG_sanity` | 1 | 0 | 0.000000 | 0.000000 | 0.021057 | 1 |

Step-1 full 40e commands (ready):
```powershell
$DST = ".\_tmp\pitsurg_fold1_full"
& "D:\Miniconda3\envs\spgnet310\python.exe" train.py --smoke --seg_only 0 --prior_forward 0 --seg_loss_only 1 --data_root "$DST" --out_dir "runs\audit_a1_pureSegInSPG_40e" --epochs 40 --n_classes 3 --mask_map "0:0,120:1,240:2" --batch_size 4 --num_workers 0 --img_size 256 --ce_weights "0.2,1.0,2.5" --use_dice_loss 1 --dice_include_background 0 --dice_lambda 1.25 --sampler_mode has2 --sampler_alpha 3 --sampler_target 2 --best_metric hmean_iou --lr 1e-4 --scheduler none --number_point 128
& "D:\Miniconda3\envs\spgnet310\python.exe" train.py --smoke --seg_only 0 --prior_forward 1 --seg_loss_only 1 --data_root "$DST" --out_dir "runs\audit_a1_priorOnlySegLoss_40e" --epochs 40 --n_classes 3 --mask_map "0:0,120:1,240:2" --batch_size 4 --num_workers 0 --img_size 256 --ce_weights "0.2,1.0,2.5" --use_dice_loss 1 --dice_include_background 0 --dice_lambda 1.25 --sampler_mode has2 --sampler_alpha 3 --sampler_target 2 --best_metric hmean_iou --lr 1e-4 --scheduler none --number_point 128
& "D:\Miniconda3\envs\spgnet310\python.exe" train.py --smoke --seg_only 0 --prior_forward 1 --seg_loss_only 0 --data_root "$DST" --out_dir "runs\audit_a1_fullSPG_40e" --epochs 40 --n_classes 3 --mask_map "0:0,120:1,240:2" --batch_size 4 --num_workers 0 --img_size 256 --ce_weights "0.2,1.0,2.5" --use_dice_loss 1 --dice_include_background 0 --dice_lambda 1.25 --sampler_mode has2 --sampler_alpha 3 --sampler_target 2 --best_metric hmean_iou --lr 1e-4 --scheduler none --number_point 128
```

### Step-2 fixed-k prior comparison (sanity runs executed)

| Case | out_dir | prior_mode | prior_k | best_hmean_iou | best_i1 | best_i2 | best_epoch |
|---|---|---|---:|---:|---:|---:|---:|
| audit_ablation2_priork5_sanity | `_tmp/audit_ablation2_priork5_sanity` | cluster | 5 | 0.000000 | 0.053696 | 0.000000 | 1 |
| audit_ablation2_priork8_sanity | `_tmp/audit_ablation2_priork8_sanity` | cluster | 8 | 0.000000 | 0.000000 | 0.000000 | 1 |

Step-2 full 40e commands (ready):
```powershell
$DST = ".\_tmp\pitsurg_fold1_full"
& "D:\Miniconda3\envs\spgnet310\python.exe" train.py --smoke --seg_only 0 --prior_forward 1 --seg_loss_only 0 --prior_mode cluster --shape_class_target auto --prior_k 5 --data_root "$DST" --out_dir "runs\audit_a2_priork5_40e" --epochs 40 --n_classes 3 --mask_map "0:0,120:1,240:2" --batch_size 4 --num_workers 0 --img_size 256 --ce_weights "0.2,1.0,2.5" --use_dice_loss 1 --dice_include_background 0 --dice_lambda 1.25 --sampler_mode has2 --sampler_alpha 3 --sampler_target 2 --best_metric hmean_iou --lr 1e-4 --scheduler none --number_point 128
& "D:\Miniconda3\envs\spgnet310\python.exe" train.py --smoke --seg_only 0 --prior_forward 1 --seg_loss_only 0 --prior_mode cluster --shape_class_target auto --prior_k 8 --data_root "$DST" --out_dir "runs\audit_a2_priork8_40e" --epochs 40 --n_classes 3 --mask_map "0:0,120:1,240:2" --batch_size 4 --num_workers 0 --img_size 256 --ce_weights "0.2,1.0,2.5" --use_dice_loss 1 --dice_include_background 0 --dice_lambda 1.25 --sampler_mode has2 --sampler_alpha 3 --sampler_target 2 --best_metric hmean_iou --lr 1e-4 --scheduler none --number_point 128
```

## 5. Conclusion (current evidence)

1. Step-0 objective is completed: CE now receives raw logits in seg_only=0 path.
2. Mechanism switches are implemented and validated by execution in all requested path combinations.
3. Based on sanity-only (1-step) runs, no final statistical conclusion can be made for i2 root cause. Full 40e runs are required.
4. The framework is now ready to answer your decision rule after full runs:
   - if (b) > (a): prior has potential, multitask interference is the main issue
   - if (b) <= (a): prior itself / cluster selection is the main issue

## 6. Next-step Route Recommendation

- Main route: **multitask decoupling first**
  - Run full Step-1 40e and decide using the rule above.
  - If prior is useful without multitask losses, keep prior_forward and redesign task coupling before tuning hyperparameters.
- Fallback route: if prior-only still underperforms, switch to prior mechanism redesign (soft mixture or class-specific prior) before any LR/epoch tuning.

---
### Actual command log used in this audit
```text
python -m py_compile train.py fusion_net/net.py scripts/export_triptych_val_auto.py
python train.py --help
python scripts/export_triptych_val_auto.py --help
python train.py --smoke --seg_only 0 --data_root .\_tmp\pitsurg_fold1_full --out_dir _tmp\audit_logits_fix --epochs 1 --max_steps 1 --max_val_batches 1 --batch_size 2 --num_workers 0 --img_size 256 --n_classes 3 --mask_map 0:0,120:1,240:2 --best_metric hmean_iou --lr 1e-4 --scheduler none
python train.py --smoke --seg_only 0 --prior_forward 0 --seg_loss_only 1 ... --out_dir _tmp\audit_ablation1_pureSegInSPG_sanity --epochs 1 --max_steps 1 --max_val_batches 1
python train.py --smoke --seg_only 0 --prior_forward 1 --seg_loss_only 1 ... --out_dir _tmp\audit_ablation1_priorOnlySegLoss_sanity --epochs 1 --max_steps 1 --max_val_batches 1
python train.py --smoke --seg_only 0 --prior_forward 1 --seg_loss_only 0 ... --out_dir _tmp\audit_ablation1_fullSPG_sanity --epochs 1 --max_steps 1 --max_val_batches 1
python train.py --smoke --seg_only 0 --prior_forward 1 --seg_loss_only 0 --prior_mode cluster --prior_k 5 ... --out_dir _tmp\audit_ablation2_priork5_sanity --epochs 1 --max_steps 1 --max_val_batches 1
python train.py --smoke --seg_only 0 --prior_forward 1 --seg_loss_only 0 --prior_mode cluster --prior_k 8 ... --out_dir _tmp\audit_ablation2_priork8_sanity --epochs 1 --max_steps 1 --max_val_batches 1
```

---

## 7. 2026-03-05 Addendum: Prior Mix Stabilization (Step-1)

### 7.1 Code-level confirmation (current implementation)

- `fusion_net/net.py` currently computes `shape_class = sigmoid(classifier_logits)` and mixes priors by matrix multiplication.
- In this addendum, forward prior mixing is now explicitly switchable via `prior_mix_mode`:
  - `sigmoid`: legacy independent sigmoid gates (no sum-to-1 normalization)
  - `softmax`: softmax-normalized weights
  - `uniform`: fixed `1/K` mixture

Evidence in code:
- `fusion_net/net.py` around lines 118-151:
  - `shape_logits = self.extrator_classification(x)`
  - `shape_class = torch.sigmoid(shape_logits)`
  - `mix_weights = ...` selected by `prior_mix_mode`
  - `shapes = torch.matmul(shapes.float(), extrator.float()).permute(3, 0, 1, 2)`

### 7.2 Implemented patch set

1) `fusion_net/net.py`
- Added forward argument `prior_mix_mode: str = "sigmoid"`.
- Added mode switch for prior mixing:
  - `softmax`: `torch.softmax(shape_logits, dim=1)`
  - `uniform`: constant `1/K`
  - `sigmoid`: `sigmoid(logits)` then normalize by row sum
- Kept `shape_class` output for compatibility with existing BCE-based training code and logs.

2) `train.py`
- Added CLI switch:
```bash
--prior_mix_mode {sigmoid,softmax,uniform}
```
- Parsed/validated at runtime.
- Threaded `prior_mix_mode` into:
  - training forward calls
  - validation forward calls (`evaluate_smoke`)
  - run log line (`Smoke mode: ... prior_mix_mode=...`)
  - `summary.json` and W&B config payload

3) `scripts/export_triptych_val_auto.py`
- Added CLI switch `--prior_mix_mode`.
- Forward calls now pass `prior_mix_mode` so export behavior matches training/eval behavior.
- Added `prior_mix_mode` into W&B export config payload.

### 7.3 Compatibility/risk assessment

- Minimal API impact:
  - Existing calls remain valid because new arg defaults to `sigmoid`.
- Training/export compatibility:
  - No checkpoint format change required.
  - No change to segmentation logits contract (CE still consumes raw logits).
- Loss coupling:
  - BCE-based class supervision can be kept unchanged in this phase.
  - Optional migration BCE->CE is not required for Step-1 execution.

### 7.4 Executed sanity verification (this round)

Environment note:
- Using `D:\Miniconda3\envs\spgnet310\python.exe` (same env as prior controlled runs).
- A first attempt with system `python` failed due sklearn API mismatch (`affinity` arg removed); rerun in `spgnet310` passed.

Executed commands:
```powershell
python -m py_compile fusion_net\net.py train.py scripts\export_triptych_val_auto.py

& "D:\Miniconda3\envs\spgnet310\python.exe" train.py --smoke --seg_only 0 --prior_forward 1 --seg_loss_only 1 --prior_mode cluster --prior_k 5 --shape_class_target ones --prior_mix_mode sigmoid --data_root .\_tmp\pitsurg_fold1_full --out_dir _tmp\audit_prior_mix_sigmoid_sanity_v2 --epochs 1 --max_steps 1 --max_val_batches 1 --batch_size 2 --num_workers 0 --img_size 256 --n_classes 3 --mask_map "0:0,120:1,240:2" --best_metric hmean_iou --lr 1e-4 --scheduler none --seed 2 --deterministic 1

& "D:\Miniconda3\envs\spgnet310\python.exe" train.py --smoke --seg_only 0 --prior_forward 1 --seg_loss_only 1 --prior_mode cluster --prior_k 5 --shape_class_target ones --prior_mix_mode softmax --data_root .\_tmp\pitsurg_fold1_full --out_dir _tmp\audit_prior_mix_softmax_sanity_v2 --epochs 1 --max_steps 1 --max_val_batches 1 --batch_size 2 --num_workers 0 --img_size 256 --n_classes 3 --mask_map "0:0,120:1,240:2" --best_metric hmean_iou --lr 1e-4 --scheduler none --seed 2 --deterministic 1

& "D:\Miniconda3\envs\spgnet310\python.exe" scripts\export_triptych_val_auto.py --data_root .\_tmp\pitsurg_fold1_full --split val --seg_only 0 --prior_forward 1 --prior_mix_mode softmax --ckpt _tmp\audit_prior_mix_softmax_sanity_v2\last.pth --out_dir _tmp\audit_prior_mix_softmax_export --mask_map "0:0,120:1,240:2" --img_size 256 --num_best 1 --num_worst 1 --num_rand 1 --use_wandb 0
```

Observed results:
- `py_compile`: passed.
- `train.py --help` and `scripts/export_triptych_val_auto.py --help` both expose `--prior_mix_mode {sigmoid,softmax,uniform}`.
- Sigmoid sanity run: completed; summary saved to `_tmp/audit_prior_mix_sigmoid_sanity_v2/summary.json`.
- Softmax sanity run: completed; summary saved to `_tmp/audit_prior_mix_softmax_sanity_v2/summary.json`.
- Export sanity (softmax): completed; triptychs + CSV generated in `_tmp/audit_prior_mix_softmax_export`.
- Log evidence includes `prior_mix_mode=...` in smoke mode header.

### 7.5 Full acceptance runs (recommended, pending execution)

Goal requested by collaboration:
- Stress test `(b, seed2)` with sigmoid vs softmax (20e or 40e).
- Regression check on `(b, seed1)` at 20e to avoid hurting seed1.

Suggested exact commands (20e):
```powershell
$DST = ".\_tmp\pitsurg_fold1_full"

& "D:\Miniconda3\envs\spgnet310\python.exe" train.py --smoke --seg_only 0 --prior_forward 1 --seg_loss_only 1 --prior_mode cluster --prior_k 5 --shape_class_target ones --prior_mix_mode sigmoid --data_root "$DST" --out_dir "runs\ablation_prior_mix_20e\spg3_20e_b_sigmoid_seed2" --epochs 20 --n_classes 3 --mask_map "0:0,120:1,240:2" --batch_size 4 --num_workers 0 --img_size 256 --ce_weights "0.2,1.0,2.5" --use_dice_loss 1 --dice_include_background 0 --dice_lambda 1.25 --sampler_mode has2 --sampler_alpha 3 --sampler_target 2 --best_metric hmean_iou --lr 1e-4 --scheduler none --number_point 128 --seed 2 --deterministic 1

& "D:\Miniconda3\envs\spgnet310\python.exe" train.py --smoke --seg_only 0 --prior_forward 1 --seg_loss_only 1 --prior_mode cluster --prior_k 5 --shape_class_target ones --prior_mix_mode softmax --data_root "$DST" --out_dir "runs\ablation_prior_mix_20e\spg3_20e_b_softmax_seed2" --epochs 20 --n_classes 3 --mask_map "0:0,120:1,240:2" --batch_size 4 --num_workers 0 --img_size 256 --ce_weights "0.2,1.0,2.5" --use_dice_loss 1 --dice_include_background 0 --dice_lambda 1.25 --sampler_mode has2 --sampler_alpha 3 --sampler_target 2 --best_metric hmean_iou --lr 1e-4 --scheduler none --number_point 128 --seed 2 --deterministic 1

& "D:\Miniconda3\envs\spgnet310\python.exe" train.py --smoke --seg_only 0 --prior_forward 1 --seg_loss_only 1 --prior_mode cluster --prior_k 5 --shape_class_target ones --prior_mix_mode softmax --data_root "$DST" --out_dir "runs\ablation_prior_mix_20e\spg3_20e_b_softmax_seed1" --epochs 20 --n_classes 3 --mask_map "0:0,120:1,240:2" --batch_size 4 --num_workers 0 --img_size 256 --ce_weights "0.2,1.0,2.5" --use_dice_loss 1 --dice_include_background 0 --dice_lambda 1.25 --sampler_mode has2 --sampler_alpha 3 --sampler_target 2 --best_metric hmean_iou --lr 1e-4 --scheduler none --number_point 128 --seed 1 --deterministic 1
```

Optional 40e stress extension:
- Replace `--epochs 20` with `--epochs 40` for the two seed2 runs.

### 7.6 Current recommendation status

- Step-1 mechanism switch is implemented and ready for full seed-level acceptance.
- Next hard evidence needed:
  - compare `best_hmean_iou` and especially `best_i2` for seed2: softmax vs sigmoid
  - confirm seed1 does not regress materially

---

## 8. 2026-03-06 Addendum: Forward-Coupling Prior Injection (No Long Runs Yet)

### 8.1 Code-path confirmation (why b softmax/sigmoid was identical)

Confirmed from code:

1) In `SPGNet.forward`, segmentation logits are produced by:
```python
seg_logits = self.decoder(segneck, features_encoder)
```
while prior mixture is used to build `mean/components -> lmks`.

2) In `ShapeNetwork.forward`, `features_encoder` and `seg_neck` come from:
```python
out_params, features_encoder, seg_neck = self._model(input_images)
```
and `mean/components` are only used in `_out_layer(...)` to produce landmarks.

Therefore, in `b` setting (`seg_loss_only=1`), prior branch did forward compute but had no explicit forward-coupling into `seg_logits`.

### 8.2 Implemented mechanism (Scheme A)

Implemented explicit forward coupling:

```python
seg_logits' = seg_logits + prior_bias
prior_bias = concat([0_bg, alpha_fg * rendered_prior_maps])
```

where:
- prior maps are rendered from landmark points (per-foreground-class split with smoothing)
- `alpha_fg` are learnable per-foreground-class scalars (`prior_alpha`), initialized by `--alpha_init`
- `prior_inject` is switchable at runtime (`--prior_inject 0/1`)

### 8.3 Files changed (this addendum)

- `fusion_net/net.py`
  - Added constructor args: `prior_inject`, `alpha_init`
  - Added forward arg override: `prior_inject`
  - Added prior map rendering and logit-bias injection
  - Added debug stats buffers:
    - `_last_prior_bias_abs_mean`
    - `_last_prior_bias_abs_max`

- `train.py`
  - Added CLI:
    - `--prior_inject`
    - `--alpha_init`
  - Threaded into train/val forward calls
  - Logged `prior_inject`, `alpha_init`, per-epoch `prior_bias_abs_*`, and `prior_alpha_fg*`
  - Saved to `summary.json`:
    - `prior_inject`, `alpha_init`, `final_prior_alpha`

- `scripts/export_triptych_val_auto.py`
  - Added CLI:
    - `--prior_inject`
    - `--alpha_init`
  - Threaded `prior_inject` into model forward for export consistency

### 8.4 Validation in this addendum

- Executed:
```powershell
& "D:\Miniconda3\envs\spgnet310\python.exe" -m py_compile fusion_net\net.py train.py scripts\export_triptych_val_auto.py
& "D:\Miniconda3\envs\spgnet310\python.exe" train.py --help
& "D:\Miniconda3\envs\spgnet310\python.exe" scripts\export_triptych_val_auto.py --help
```

- Result:
  - compile passed
  - new CLI flags are visible in both scripts

No long training runs were executed in this addendum by request.

### 8.5 Minimal acceptance commands (requested 3 runs)

> IMPORTANT: ensure enough disk space before running (checkpoint files are large).

```powershell
$DST = ".\_tmp\pitsurg_fold1_full"

# Run1: seed2 A baseline (inject OFF)
& "D:\Miniconda3\envs\spgnet310\python.exe" train.py --smoke --seg_only 0 --prior_forward 1 --seg_loss_only 1 --prior_mode cluster --prior_k 5 --shape_class_target ones --prior_mix_mode softmax --prior_inject 0 --alpha_init 0 --data_root "$DST" --out_dir "runs\step2_prior_inject_mincheck\b_seed2_softmax20_inj0" --epochs 20 --n_classes 3 --mask_map "0:0,120:1,240:2" --batch_size 4 --num_workers 0 --img_size 256 --ce_weights "0.2,1.0,2.5" --use_dice_loss 1 --dice_include_background 0 --dice_lambda 1.25 --sampler_mode has2 --sampler_alpha 3 --sampler_target 2 --best_metric hmean_iou --lr 1e-4 --scheduler none --number_point 128 --seed 2 --deterministic 1

# Run2: seed2 B treatment (inject ON)
& "D:\Miniconda3\envs\spgnet310\python.exe" train.py --smoke --seg_only 0 --prior_forward 1 --seg_loss_only 1 --prior_mode cluster --prior_k 5 --shape_class_target ones --prior_mix_mode softmax --prior_inject 1 --alpha_init 0 --data_root "$DST" --out_dir "runs\step2_prior_inject_mincheck\b_seed2_softmax20_inj1" --epochs 20 --n_classes 3 --mask_map "0:0,120:1,240:2" --batch_size 4 --num_workers 0 --img_size 256 --ce_weights "0.2,1.0,2.5" --use_dice_loss 1 --dice_include_background 0 --dice_lambda 1.25 --sampler_mode has2 --sampler_alpha 3 --sampler_target 2 --best_metric hmean_iou --lr 1e-4 --scheduler none --number_point 128 --seed 2 --deterministic 1

# Run3: seed1 regression (inject ON)
& "D:\Miniconda3\envs\spgnet310\python.exe" train.py --smoke --seg_only 0 --prior_forward 1 --seg_loss_only 1 --prior_mode cluster --prior_k 5 --shape_class_target ones --prior_mix_mode softmax --prior_inject 1 --alpha_init 0 --data_root "$DST" --out_dir "runs\step2_prior_inject_mincheck\b_seed1_softmax20_inj1" --epochs 20 --n_classes 3 --mask_map "0:0,120:1,240:2" --batch_size 4 --num_workers 0 --img_size 256 --ce_weights "0.2,1.0,2.5" --use_dice_loss 1 --dice_include_background 0 --dice_lambda 1.25 --sampler_mode has2 --sampler_alpha 3 --sampler_target 2 --best_metric hmean_iou --lr 1e-4 --scheduler none --number_point 128 --seed 1 --deterministic 1
```

### 8.6 Expected pass criteria (for this step)

- `seed2`: `inj1` should improve or at least not harm `best_i2`/`best_hmean_iou` versus `inj0`
- `seed1`: `inj1` should avoid clear regression versus existing softmax baseline
- Inspect logged diagnostics:
  - `train/prior_bias_abs_mean`, `train/prior_bias_abs_max`
  - `model/prior_alpha_fg1`, `model/prior_alpha_fg2`

---

## 9. 2026-03-06 Addendum: Step2A (`all_fg_shared` + refined lmks)

### 9.1 Scope

This addendum implements Step2A requested mechanism updates:

- Add `prior_bias_mode` with choices:
  - `split_halves` (legacy)
  - `all_fg_shared` (new)
- Add `prior_bias_use_refined` to select refined landmarks (`corse2fine_lmks[-1]`) for injection.
- Enforce `all_fg_shared` semantics: one shared foreground map is injected to **all** foreground class channels.

### 9.2 Code changes

1) `fusion_net/net.py`

- `SPGNet.forward(...)` new args:
  - `prior_bias_mode: str = "split_halves"`
  - `prior_bias_use_refined: bool = True`
- Injection lmks selection:
  - when `prior_bias_use_refined=1`, use `corse2fine_lmks[-1]` when available; else fallback to `lmks`
  - clamp to `[0,1]` before rendering
- `_build_prior_bias(...)` now supports mode branch:
  - `split_halves`: legacy `torch.chunk(..., fg_classes, dim=1)`
  - `all_fg_shared`: `fg_map = _splat_landmarks(all_lmks)` then `repeat` to all foreground channels
- Injection remains on logits:
  - `seg_logits = seg_logits + prior_bias`
- Prior-bias stats remain:
  - `_last_prior_bias_abs_mean`
  - `_last_prior_bias_abs_max`

2) `train.py`

- New CLI args:
  - `--prior_bias_mode {split_halves,all_fg_shared}`
  - `--prior_bias_use_refined {0,1}`
- Forward call threading (both `seg_loss_only` and full branch):
  - pass `prior_bias_mode`, `prior_bias_use_refined`
- Validation threading (`evaluate_smoke`) updated with same params.
- Epoch summary line now appends:
  - `prior_bias_mode`
  - `prior_bias_use_refined`
- `summary.json` now includes:
  - `prior_bias_mode`
  - `prior_bias_use_refined`
- W&B config includes same two fields.
- `SmokeFallbackNet.forward(...)` updated to accept and honor same mode/use_refined args.

3) `scripts/export_triptych_val_auto.py`

- New CLI args:
  - `--prior_bias_mode {split_halves,all_fg_shared}`
  - `--prior_bias_use_refined {0,1}`
- Export forward calls now pass:
  - `prior_bias_mode=...`
  - `prior_bias_use_refined=...`
- W&B export config includes these fields.

### 9.3 Static check

Executed:

```powershell
python -m py_compile fusion_net/net.py train.py scripts/export_triptych_val_auto.py
```

Result: passed.

### 9.4 1-step sanity (required)

Executed:

```powershell
& "D:\Miniconda3\envs\spgnet310\python.exe" train.py --smoke --seg_only 0 --prior_forward 1 --seg_loss_only 1 --prior_mode cluster --prior_k 5 --shape_class_target ones --prior_mix_mode softmax --prior_inject 1 --alpha_init 0.05 --prior_bias_mode all_fg_shared --prior_bias_use_refined 1 --data_root "_tmp\pitsurg_fold1_full" --out_dir "runs\step2a_prior_bias_mode_sanity\b_seed2_softmax_inj_allfg_refined_1e1s" --epochs 1 --max_steps 1 --max_val_batches 1 --n_classes 3 --mask_map "0:0,120:1,240:2" --batch_size 4 --num_workers 0 --img_size 256 --ce_weights "0.2,1.0,2.5" --use_dice_loss 1 --dice_include_background 0 --dice_lambda 1.25 --sampler_mode has2 --sampler_alpha 3 --sampler_target 2 --best_metric hmean_iou --lr 1e-4 --scheduler none --number_point 128 --seed 2 --deterministic 1 --use_wandb 0 --no_pbar
```

Result: passed, injection active.

Key log evidence:

- `prior_bias_abs_mean=0.000058` (>0)
- `prior_bias_abs_max=0.050000`
- `alpha=[0.04990000277757645, 0.04990000277757645]`
- `prior_bias_mode=all_fg_shared prior_bias_use_refined=1`

### 9.5 Step2A acceptance commands (20e)

```powershell
$DST = ".\_tmp\pitsurg_fold1_full"

# (1) required: seed2
& "D:\Miniconda3\envs\spgnet310\python.exe" train.py --smoke --seg_only 0 --prior_forward 1 --seg_loss_only 1 --prior_mode cluster --prior_k 5 --shape_class_target ones --prior_mix_mode softmax --prior_inject 1 --alpha_init 0.05 --prior_bias_mode all_fg_shared --prior_bias_use_refined 1 --data_root "$DST" --out_dir "runs\step2a_prior_bias_mode_20e\b_seed2_softmax_inj_allfg_refined" --epochs 20 --n_classes 3 --mask_map "0:0,120:1,240:2" --batch_size 4 --num_workers 0 --img_size 256 --ce_weights "0.2,1.0,2.5" --use_dice_loss 1 --dice_include_background 0 --dice_lambda 1.25 --sampler_mode has2 --sampler_alpha 3 --sampler_target 2 --best_metric hmean_iou --lr 1e-4 --scheduler none --number_point 128 --seed 2 --deterministic 1 --use_wandb 1 --wandb_project spgnet3 --wandb_name "spg3_step2a_b_seed2_softmax20_inj_allfg_refined"

# (2) required: seed1 regression check
& "D:\Miniconda3\envs\spgnet310\python.exe" train.py --smoke --seg_only 0 --prior_forward 1 --seg_loss_only 1 --prior_mode cluster --prior_k 5 --shape_class_target ones --prior_mix_mode softmax --prior_inject 1 --alpha_init 0.05 --prior_bias_mode all_fg_shared --prior_bias_use_refined 1 --data_root "$DST" --out_dir "runs\step2a_prior_bias_mode_20e\b_seed1_softmax_inj_allfg_refined" --epochs 20 --n_classes 3 --mask_map "0:0,120:1,240:2" --batch_size 4 --num_workers 0 --img_size 256 --ce_weights "0.2,1.0,2.5" --use_dice_loss 1 --dice_include_background 0 --dice_lambda 1.25 --sampler_mode has2 --sampler_alpha 3 --sampler_target 2 --best_metric hmean_iou --lr 1e-4 --scheduler none --number_point 128 --seed 1 --deterministic 1 --use_wandb 1 --wandb_project spgnet3 --wandb_name "spg3_step2a_b_seed1_softmax20_inj_allfg_refined"

# (3) optional control: seed1 split_halves
& "D:\Miniconda3\envs\spgnet310\python.exe" train.py --smoke --seg_only 0 --prior_forward 1 --seg_loss_only 1 --prior_mode cluster --prior_k 5 --shape_class_target ones --prior_mix_mode softmax --prior_inject 1 --alpha_init 0.05 --prior_bias_mode split_halves --prior_bias_use_refined 1 --data_root "$DST" --out_dir "runs\step2a_prior_bias_mode_20e\b_seed1_softmax_inj_splithalves_refined" --epochs 20 --n_classes 3 --mask_map "0:0,120:1,240:2" --batch_size 4 --num_workers 0 --img_size 256 --ce_weights "0.2,1.0,2.5" --use_dice_loss 1 --dice_include_background 0 --dice_lambda 1.25 --sampler_mode has2 --sampler_alpha 3 --sampler_target 2 --best_metric hmean_iou --lr 1e-4 --scheduler none --number_point 128 --seed 1 --deterministic 1 --use_wandb 1 --wandb_project spgnet3 --wandb_name "spg3_step2a_b_seed1_softmax20_inj_splithalves_refined"
```

---

## 10. 2026-03-06 Addendum: Step2B Inject Warmup (train-only)

### 10.1 Goal

Introduce train-time warmup scale for prior injection to avoid early noisy negative feedback:

- `seg_logits += inject_scale(epoch) * prior_bias`
- active only in smoke training path (`train.py`), export remains unchanged.

### 10.2 Code changes

1) `train.py` CLI

Added:

- `--inject_warmup_epochs` (int, default `0`)
- `--inject_warmup_start` (float, default `0.0`)
- `--inject_warmup_mode` (`linear`)

2) `train.py` epoch schedule

Per-epoch `inject_scale` computation (`epoch` starts at 1):

- if `inject_warmup_epochs<=0`: `inject_scale=1.0`
- else (linear):
  - `t = clamp(epoch / inject_warmup_epochs, 0, 1)`
  - `inject_scale = inject_warmup_start + (1-inject_warmup_start)*t`

`inject_scale` is passed into both smoke train branches:

- `seg_loss_only` forward call
- full multitask forward call

3) `fusion_net/net.py`

`SPGNet.forward(...)` added:

- `inject_scale: float = 1.0`

Injection updated to:

- `seg_logits = seg_logits + float(inject_scale) * prior_bias`

Prior-bias stats remain unchanged (`prior_bias` body stats).

4) `train.py` audit/logging

- epoch summary appends `inject_scale=...`
- `summary.json` adds:
  - `inject_warmup_epochs`
  - `inject_warmup_start`
  - `inject_warmup_mode`
- W&B epoch log adds `train/inject_scale`.

### 10.3 Static check

Executed:

```powershell
& "D:\Miniconda3\envs\spgnet310\python.exe" -m py_compile fusion_net/net.py train.py
```

Result: passed.

### 10.4 1-step sanity (required)

Executed:

```powershell
& "D:\Miniconda3\envs\spgnet310\python.exe" train.py --smoke --seg_only 0 --prior_forward 1 --seg_loss_only 1 --prior_mode cluster --prior_k 5 --shape_class_target ones --prior_mix_mode softmax --prior_inject 1 --alpha_init 0.05 --prior_bias_mode all_fg_shared --prior_bias_use_refined 1 --inject_warmup_epochs 5 --inject_warmup_start 0.0 --inject_warmup_mode linear --data_root "_tmp\pitsurg_fold1_full" --out_dir "runs\step2b_inject_warmup_sanity\b_seed2_softmax_inj_allfg_refined_warm5_1e1s" --epochs 1 --max_steps 1 --max_val_batches 1 --n_classes 3 --mask_map "0:0,120:1,240:2" --batch_size 4 --num_workers 0 --img_size 256 --ce_weights "0.2,1.0,2.5" --use_dice_loss 1 --dice_include_background 0 --dice_lambda 1.25 --sampler_mode has2 --sampler_alpha 3 --sampler_target 2 --best_metric hmean_iou --lr 1e-4 --scheduler none --number_point 128 --seed 2 --deterministic 1 --use_wandb 0 --no_pbar
```

Result: passed.

Key epoch summary line confirms warmup and active bias stats:

- `inject_scale=0.200000`
- `prior_bias_abs_mean=0.000058`
- `prior_bias_abs_max=0.050000`
- `alpha=[0.04990001395344734, 0.04990001767873764]`

### 10.5 Step2B contrast experiment commands

```powershell
$PY = "D:\Miniconda3\envs\spgnet310\python.exe"
$DST = ".\_tmp\pitsurg_fold1_full"

# seed2: warmup OFF (baseline)
& $PY train.py --smoke --seg_only 0 --prior_forward 1 --seg_loss_only 1 --prior_mode cluster --prior_k 5 --shape_class_target ones --prior_mix_mode softmax --prior_inject 1 --alpha_init 0.05 --prior_bias_mode all_fg_shared --prior_bias_use_refined 1 --inject_warmup_epochs 0 --inject_warmup_start 0.0 --inject_warmup_mode linear --data_root "$DST" --out_dir "runs\step2b_warmup_20e\b_seed2_softmax_allfg_refined_nowarm" --epochs 20 --n_classes 3 --mask_map "0:0,120:1,240:2" --batch_size 4 --num_workers 0 --img_size 256 --ce_weights "0.2,1.0,2.5" --use_dice_loss 1 --dice_include_background 0 --dice_lambda 1.25 --sampler_mode has2 --sampler_alpha 3 --sampler_target 2 --best_metric hmean_iou --lr 1e-4 --scheduler none --number_point 128 --seed 2 --deterministic 1 --use_wandb 1 --wandb_project spgnet3 --wandb_name "spg3_step2b_b_seed2_nowarm"

# seed2: warmup ON
& $PY train.py --smoke --seg_only 0 --prior_forward 1 --seg_loss_only 1 --prior_mode cluster --prior_k 5 --shape_class_target ones --prior_mix_mode softmax --prior_inject 1 --alpha_init 0.05 --prior_bias_mode all_fg_shared --prior_bias_use_refined 1 --inject_warmup_epochs 5 --inject_warmup_start 0.0 --inject_warmup_mode linear --data_root "$DST" --out_dir "runs\step2b_warmup_20e\b_seed2_softmax_allfg_refined_warm5" --epochs 20 --n_classes 3 --mask_map "0:0,120:1,240:2" --batch_size 4 --num_workers 0 --img_size 256 --ce_weights "0.2,1.0,2.5" --use_dice_loss 1 --dice_include_background 0 --dice_lambda 1.25 --sampler_mode has2 --sampler_alpha 3 --sampler_target 2 --best_metric hmean_iou --lr 1e-4 --scheduler none --number_point 128 --seed 2 --deterministic 1 --use_wandb 1 --wandb_project spgnet3 --wandb_name "spg3_step2b_b_seed2_warm5"

# seed1: warmup ON regression check
& $PY train.py --smoke --seg_only 0 --prior_forward 1 --seg_loss_only 1 --prior_mode cluster --prior_k 5 --shape_class_target ones --prior_mix_mode softmax --prior_inject 1 --alpha_init 0.05 --prior_bias_mode all_fg_shared --prior_bias_use_refined 1 --inject_warmup_epochs 5 --inject_warmup_start 0.0 --inject_warmup_mode linear --data_root "$DST" --out_dir "runs\step2b_warmup_20e\b_seed1_softmax_allfg_refined_warm5" --epochs 20 --n_classes 3 --mask_map "0:0,120:1,240:2" --batch_size 4 --num_workers 0 --img_size 256 --ce_weights "0.2,1.0,2.5" --use_dice_loss 1 --dice_include_background 0 --dice_lambda 1.25 --sampler_mode has2 --sampler_alpha 3 --sampler_target 2 --best_metric hmean_iou --lr 1e-4 --scheduler none --number_point 128 --seed 1 --deterministic 1 --use_wandb 1 --wandb_project spgnet3 --wandb_name "spg3_step2b_b_seed1_warm5"
```
