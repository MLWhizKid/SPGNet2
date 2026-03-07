$repo = "D:\Courseworks\SPGNet2"
$py = "D:\Miniconda3\envs\spgnet310\python.exe"
$dst = ".\_tmp\pitsurg_fold1_full"
$outRoot = "runs\ablation_prior_forward_40e"

Set-Location $repo
New-Item -ItemType Directory -Path $outRoot -Force | Out-Null

# (a) PureSeg-in-SPG: seg_only=0, prior_forward=0, seg_loss_only=1
$outDir = Join-Path $outRoot "abl_a_pureSegInSPG_40e"
& $py train.py --smoke `
  --seg_only 0 --prior_forward 0 --seg_loss_only 1 `
  --data_root "$dst" --out_dir "$outDir" `
  --epochs 40 --n_classes 3 --mask_map "0:0,120:1,240:2" `
  --batch_size 4 --num_workers 0 --img_size 256 `
  --ce_weights "0.2,1.0,2.5" --use_dice_loss 1 --dice_include_background 0 --dice_lambda 1.25 `
  --sampler_mode has2 --sampler_alpha 3.0 --sampler_target 2 `
  --best_metric hmean_iou --lr 1e-4 --scheduler none --number_point 128 `
  --use_wandb 1 --wandb_project "spgnet2" --wandb_mode "online" --wandb_name "abl_a_pureSegInSPG_40e"
if ($LASTEXITCODE -ne 0) { throw "Run (a) failed." }
& $py -c "import json, pathlib; p=pathlib.Path(r'$outDir')/'summary.json'; d=json.loads(p.read_text(encoding='utf-8')); print('run_name={0} best_epoch={1} best_hmean_iou={2} best_i1={3} best_i2={4}'.format(d.get('run_name'), d.get('best_epoch'), d.get('best_hmean_iou'), d.get('best_i1'), d.get('best_i2')))"

# (b) PriorOnly+SegLoss: seg_only=0, prior_forward=1, seg_loss_only=1
$outDir = Join-Path $outRoot "abl_b_priorOnlySegLoss_k5_40e"
& $py train.py --smoke `
  --seg_only 0 --prior_forward 1 --seg_loss_only 1 `
  --data_root "$dst" --out_dir "$outDir" `
  --epochs 40 --n_classes 3 --mask_map "0:0,120:1,240:2" `
  --batch_size 4 --num_workers 0 --img_size 256 `
  --ce_weights "0.2,1.0,2.5" --use_dice_loss 1 --dice_include_background 0 --dice_lambda 1.25 `
  --sampler_mode has2 --sampler_alpha 3.0 --sampler_target 2 `
  --best_metric hmean_iou --lr 1e-4 --scheduler none --number_point 128 `
  --prior_mode cluster --prior_k 5 --shape_class_target ones `
  --use_wandb 1 --wandb_project "spgnet2" --wandb_mode "online" --wandb_name "abl_b_priorOnlySegLoss_k5_40e"
if ($LASTEXITCODE -ne 0) { throw "Run (b) failed." }
& $py -c "import json, pathlib; p=pathlib.Path(r'$outDir')/'summary.json'; d=json.loads(p.read_text(encoding='utf-8')); print('run_name={0} best_epoch={1} best_hmean_iou={2} best_i1={3} best_i2={4}'.format(d.get('run_name'), d.get('best_epoch'), d.get('best_hmean_iou'), d.get('best_i1'), d.get('best_i2')))"

# (c) FullSPG+Prior: seg_only=0, prior_forward=1, seg_loss_only=0
$outDir = Join-Path $outRoot "abl_c_fullSPGPrior_k5_40e"
& $py train.py --smoke `
  --seg_only 0 --prior_forward 1 --seg_loss_only 0 `
  --data_root "$dst" --out_dir "$outDir" `
  --epochs 40 --n_classes 3 --mask_map "0:0,120:1,240:2" `
  --batch_size 4 --num_workers 0 --img_size 256 `
  --ce_weights "0.2,1.0,2.5" --use_dice_loss 1 --dice_include_background 0 --dice_lambda 1.25 `
  --sampler_mode has2 --sampler_alpha 3.0 --sampler_target 2 `
  --best_metric hmean_iou --lr 1e-4 --scheduler none --number_point 128 `
  --prior_mode cluster --prior_k 5 --shape_class_target ones `
  --use_wandb 1 --wandb_project "spgnet2" --wandb_mode "online" --wandb_name "abl_c_fullSPGPrior_k5_40e"
if ($LASTEXITCODE -ne 0) { throw "Run (c) failed." }
& $py -c "import json, pathlib; p=pathlib.Path(r'$outDir')/'summary.json'; d=json.loads(p.read_text(encoding='utf-8')); print('run_name={0} best_epoch={1} best_hmean_iou={2} best_i1={3} best_i2={4}'.format(d.get('run_name'), d.get('best_epoch'), d.get('best_hmean_iou'), d.get('best_i1'), d.get('best_i2')))"
