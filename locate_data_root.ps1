$ErrorActionPreference = 'Stop'

# Optional switch: set to 1 if you want to auto-generate lmks after resolving DATA_ROOT.
$GENERATE_LMKS = 0

$MAX_HISTORY_COMMANDS = 50
$MAX_MASK_SAMPLES = 20
$repoRoot = (Get-Location).Path
$IMG_EXTS = @('.png', '.jpg', '.jpeg', '.bmp', '.tif', '.tiff')

function Get-ImageFileItems {
    param([string]$DirPath)
    if (-not (Test-Path -LiteralPath $DirPath -PathType Container)) { return @() }
    $extSet = @{}
    foreach ($e in $IMG_EXTS) { $extSet[$e.ToLowerInvariant()] = $true }
    return @(Get-ChildItem -LiteralPath $DirPath -File -ErrorAction SilentlyContinue | Where-Object {
        $extSet.ContainsKey($_.Extension.ToLowerInvariant())
    })
}

function Get-ImageCount {
    param([string]$DirPath)
    return (Get-ImageFileItems -DirPath $DirPath).Count
}

function Get-CountByPattern {
    param([string]$DirPath, [string]$Pattern)
    if (-not (Test-Path -LiteralPath $DirPath -PathType Container)) { return 0 }
    return @(Get-ChildItem -LiteralPath $DirPath -File -Filter $Pattern -ErrorAction SilentlyContinue).Count
}

function Format-IntArray {
    param($Arr)
    if ($null -eq $Arr -or @($Arr).Count -eq 0) { return "[]" }
    $vals = @($Arr | ForEach-Object { [int]$_ } | Sort-Object -Unique)
    return "[" + ($vals -join ",") + "]"
}

function Get-LayoutInfo {
    param([string]$RootPath)

    if (-not (Test-Path -LiteralPath $RootPath -PathType Container)) {
        return [pscustomobject]@{
            IsValid = $false; RootMode = ""; RootPath = $RootPath
            TrainImgCount = 0; ValImgCount = 0; SplitImgCount = 0; Score = -1
        }
    }

    $fullRoot = [System.IO.Path]::GetFullPath($RootPath)

    $trainImgs  = Join-Path $fullRoot "train\imgs"
    $trainMasks = Join-Path $fullRoot "train\masks"
    $valImgs    = Join-Path $fullRoot "val\imgs"
    $valMasks   = Join-Path $fullRoot "val\masks"

    $splitImgs  = Join-Path $fullRoot "imgs"
    $splitMasks = Join-Path $fullRoot "masks"

    $hasDataset = (Test-Path -LiteralPath $trainImgs -PathType Container) -and
                  (Test-Path -LiteralPath $trainMasks -PathType Container) -and
                  (Test-Path -LiteralPath $valImgs -PathType Container) -and
                  (Test-Path -LiteralPath $valMasks -PathType Container)

    $hasSplit = (Test-Path -LiteralPath $splitImgs -PathType Container) -and
                (Test-Path -LiteralPath $splitMasks -PathType Container)

    if ($hasDataset) {
        $nTrain = Get-ImageCount -DirPath $trainImgs
        $nVal = Get-ImageCount -DirPath $valImgs
        $score = 200000 + $nTrain + $nVal
        return [pscustomobject]@{
            IsValid = $true
            RootMode = "dataset_root"
            RootPath = $fullRoot
            TrainImgCount = $nTrain
            ValImgCount = $nVal
            SplitImgCount = 0
            Score = $score
        }
    }

    if ($hasSplit) {
        $nSplit = Get-ImageCount -DirPath $splitImgs
        $score = 100000 + $nSplit
        return [pscustomobject]@{
            IsValid = $true
            RootMode = "split_root"
            RootPath = $fullRoot
            TrainImgCount = $nSplit
            ValImgCount = $nSplit
            SplitImgCount = $nSplit
            Score = $score
        }
    }

    return [pscustomobject]@{
        IsValid = $false
        RootMode = ""
        RootPath = $fullRoot
        TrainImgCount = 0
        ValImgCount = 0
        SplitImgCount = 0
        Score = -1
    }
}

function Extract-DataRootsFromCommand {
    param([string]$CommandLine, [string]$RepoRoot)

    $results = New-Object System.Collections.Generic.List[string]
    $regex = [regex]'--data_root(?:\s+|=)(?:"([^"]+)"|''([^'']+)''|([^\s]+))'
    $matches = $regex.Matches($CommandLine)
    foreach ($m in $matches) {
        $raw = $null
        if (-not [string]::IsNullOrWhiteSpace($m.Groups[1].Value)) { $raw = $m.Groups[1].Value }
        elseif (-not [string]::IsNullOrWhiteSpace($m.Groups[2].Value)) { $raw = $m.Groups[2].Value }
        elseif (-not [string]::IsNullOrWhiteSpace($m.Groups[3].Value)) { $raw = $m.Groups[3].Value }

        if ([string]::IsNullOrWhiteSpace($raw)) { continue }
        $raw = $raw.Trim()

        if ([System.IO.Path]::IsPathRooted($raw)) { $cand = $raw }
        else { $cand = Join-Path $RepoRoot $raw }

        try {
            $full = [System.IO.Path]::GetFullPath($cand)
            $results.Add($full)
        } catch {}
    }
    return @($results)
}

function Get-HistoryDataRootCandidates {
    param([int]$Take = 50, [string]$RepoRoot)

    $all = New-Object System.Collections.Generic.List[string]
    $lines = @()

    $hasPSReadLine = Get-Command Get-PSReadLineOption -ErrorAction SilentlyContinue
    if ($hasPSReadLine) {
        try {
            $histPath = (Get-PSReadLineOption).HistorySavePath
            if ($histPath -and (Test-Path -LiteralPath $histPath)) {
                $lines = @(Get-Content -LiteralPath $histPath -ErrorAction SilentlyContinue)
            }
        } catch {}
    }

    if ($lines.Count -eq 0) {
        try { $lines = @(Get-History | Select-Object -ExpandProperty CommandLine) } catch {}
    }

    $recent = @($lines | Where-Object { $_ -match '--data_root' } | Select-Object -Last $Take)
    for ($i = $recent.Count - 1; $i -ge 0; $i--) {
        $cmd = $recent[$i]
        $paths = Extract-DataRootsFromCommand -CommandLine $cmd -RepoRoot $RepoRoot
        foreach ($p in $paths) { $all.Add($p) }
    }

    return @($all)
}

function Get-DirsLimited {
    param(
        [string]$BaseDir,
        [int]$MaxDepth = 3,
        [int]$MaxNodes = 3000
    )

    if (-not (Test-Path -LiteralPath $BaseDir -PathType Container)) { return @() }

    $root = [System.IO.Path]::GetFullPath($BaseDir)
    $results = New-Object System.Collections.Generic.List[string]
    $visited = New-Object 'System.Collections.Generic.HashSet[string]'
    $q = New-Object System.Collections.Queue
    $q.Enqueue([pscustomobject]@{ Dir = $root; Depth = 0 })

    while ($q.Count -gt 0 -and $results.Count -lt $MaxNodes) {
        $node = $q.Dequeue()
        $dir = $node.Dir
        $depth = [int]$node.Depth

        if (-not $visited.Add($dir)) { continue }
        $results.Add($dir)

        if ($depth -ge $MaxDepth) { continue }

        $children = @()
        try {
            $children = @(Get-ChildItem -LiteralPath $dir -Directory -Force -ErrorAction SilentlyContinue | Select-Object -ExpandProperty FullName)
        } catch {}

        foreach ($c in $children) {
            if (-not $visited.Contains($c)) {
                $q.Enqueue([pscustomobject]@{ Dir = $c; Depth = $depth + 1 })
            }
        }
    }

    return @($results)
}

function Get-ScanDataRootCandidates {
    param([string]$RepoRoot)

    $baseSpecs = @(
        @{ Path = (Join-Path $RepoRoot "dataset"); Depth = 4 },
        @{ Path = (Join-Path $RepoRoot "_tmp"); Depth = 4 },
        @{ Path = $RepoRoot; Depth = 3 },
        @{ Path = (Join-Path $RepoRoot ".."); Depth = 3 },
        @{ Path = "D:\data"; Depth = 3 },
        @{ Path = "D:\datasets"; Depth = 3 }
    )

    $dirs = New-Object System.Collections.Generic.List[string]
    $seen = @{}

    foreach ($b in $baseSpecs) {
        $bp = $b.Path
        try { $bp = [System.IO.Path]::GetFullPath($bp) } catch {}
        if (-not (Test-Path -LiteralPath $bp -PathType Container)) { continue }

        $found = Get-DirsLimited -BaseDir $bp -MaxDepth ([int]$b.Depth) -MaxNodes 4000
        foreach ($d in $found) {
            $k = $d.ToLowerInvariant()
            if (-not $seen.ContainsKey($k)) {
                $seen[$k] = $true
                $dirs.Add($d)
            }
        }
    }

    return @($dirs)
}

function Get-MaskUniqueValues {
    param([string]$MaskDir, [int]$MaxSamples = 20)

    $files = @(Get-ImageFileItems -DirPath $MaskDir | Sort-Object Name | Select-Object -First $MaxSamples)
    if ($files.Count -eq 0) { return @() }

    $pyCmd = Get-Command python -ErrorAction SilentlyContinue
    if (-not $pyCmd) { return @() }

    $py = @'
import json, sys
try:
    import numpy as np
    from PIL import Image
except Exception:
    print("[]")
    raise SystemExit(0)

vals = set()
for p in sys.argv[1:]:
    try:
        arr = np.asarray(Image.open(p).convert("L"))
        vals.update(int(x) for x in np.unique(arr).tolist())
    except Exception:
        pass
print(json.dumps(sorted(vals)))
'@

    $args = @("-c", $py) + @($files | Select-Object -ExpandProperty FullName)
    $out = & python @args 2>$null
    if ($LASTEXITCODE -ne 0 -or -not $out) { return @() }

    $last = ($out | Select-Object -Last 1)
    try {
        $arr = $last | ConvertFrom-Json
        return @($arr)
    } catch {
        return @()
    }
}

function Get-FirstNpyRange {
    param([string]$LmkDir)

    if (-not (Test-Path -LiteralPath $LmkDir -PathType Container)) { return "NA" }
    $first = Get-ChildItem -LiteralPath $LmkDir -File -Filter *.npy -ErrorAction SilentlyContinue | Sort-Object Name | Select-Object -First 1
    if (-not $first) { return "NA" }

    $pyCmd = Get-Command python -ErrorAction SilentlyContinue
    if (-not $pyCmd) { return "NA" }

    $py = @'
import json, sys
try:
    import numpy as np
except Exception:
    print("{}")
    raise SystemExit(0)

p = sys.argv[1]
a = np.load(p)
print(json.dumps({"min": float(a.min()), "max": float(a.max()), "shape": list(a.shape)}))
'@

    $out = & python -c $py $first.FullName 2>$null
    if ($LASTEXITCODE -ne 0 -or -not $out) { return "NA" }

    $last = ($out | Select-Object -Last 1)
    try {
        $obj = $last | ConvertFrom-Json
        if ($null -eq $obj.min -or $null -eq $obj.max -or $null -eq $obj.shape) { return "NA" }
        $shapeTxt = "[" + (@($obj.shape) -join ",") + "]"
        return ("min={0}, max={1}, shape={2}" -f ([string]$obj.min), ([string]$obj.max), $shapeTxt)
    } catch {
        return "NA"
    }
}

try {
    Write-Host "=== DATA_ROOT AUTO LOCATOR ==="
    Write-Host "REPO_ROOT=$repoRoot"
    Write-Host ""

    $candidateMap = @{}

    # 1) High-confidence: history --data_root
    $histPaths = Get-HistoryDataRootCandidates -Take $MAX_HISTORY_COMMANDS -RepoRoot $repoRoot
    foreach ($p in $histPaths) {
        $k = $p.ToLowerInvariant()
        if ($candidateMap.ContainsKey($k)) { continue }
        $li = Get-LayoutInfo -RootPath $p
        if ($li.IsValid) {
            $candidateMap[$k] = [pscustomobject]@{
                Path = $li.RootPath
                Source = "history"
                RootMode = $li.RootMode
                Score = $li.Score
                TrainImgCount = $li.TrainImgCount
                ValImgCount = $li.ValImgCount
                SplitImgCount = $li.SplitImgCount
            }
        }
    }

    $candidates = @($candidateMap.Values)

    # 2) Fallback: local scan
    if ($candidates.Count -eq 0) {
        Write-Host "No valid history-based data_root found. Starting local scan..."
        $scanDirs = Get-ScanDataRootCandidates -RepoRoot $repoRoot
        foreach ($d in $scanDirs) {
            $k = $d.ToLowerInvariant()
            if ($candidateMap.ContainsKey($k)) { continue }
            $li = Get-LayoutInfo -RootPath $d
            if ($li.IsValid) {
                $candidateMap[$k] = [pscustomobject]@{
                    Path = $li.RootPath
                    Source = "scan"
                    RootMode = $li.RootMode
                    Score = $li.Score
                    TrainImgCount = $li.TrainImgCount
                    ValImgCount = $li.ValImgCount
                    SplitImgCount = $li.SplitImgCount
                }
            }
        }
        $candidates = @($candidateMap.Values)
    }

    if ($candidates.Count -eq 0) {
        throw "No candidate data_root found with required layout."
    }

    $best = $candidates |
        Sort-Object `
            @{ Expression = { $_.Score }; Descending = $true }, `
            @{ Expression = { $_.TrainImgCount }; Descending = $true }, `
            @{ Expression = { $_.ValImgCount }; Descending = $true } |
        Select-Object -First 1

    $DATA_ROOT = $best.Path
    $ROOT_MODE = $best.RootMode

    if ($ROOT_MODE -eq "dataset_root") {
        $trainRoot = Join-Path $DATA_ROOT "train"
        $valRoot = Join-Path $DATA_ROOT "val"
    } else {
        $trainRoot = $DATA_ROOT
        $valRoot = $DATA_ROOT
    }

    $TRAIN_IMGS  = Join-Path $trainRoot "imgs"
    $TRAIN_MASKS = Join-Path $trainRoot "masks"
    $TRAIN_LMKS  = Join-Path $trainRoot "lmks"

    $VAL_IMGS  = Join-Path $valRoot "imgs"
    $VAL_MASKS = Join-Path $valRoot "masks"
    $VAL_LMKS  = Join-Path $valRoot "lmks"

    $N_TRAIN_IMGS      = Get-ImageCount -DirPath $TRAIN_IMGS
    $N_TRAIN_MASKS     = Get-ImageCount -DirPath $TRAIN_MASKS
    $N_TRAIN_LMKS_NPY  = Get-CountByPattern -DirPath $TRAIN_LMKS -Pattern "*.npy"
    $N_TRAIN_LMKS_PTS  = Get-CountByPattern -DirPath $TRAIN_LMKS -Pattern "*.pts"

    $N_VAL_IMGS        = Get-ImageCount -DirPath $VAL_IMGS
    $N_VAL_MASKS       = Get-ImageCount -DirPath $VAL_MASKS
    $N_VAL_LMKS_NPY    = Get-CountByPattern -DirPath $VAL_LMKS -Pattern "*.npy"
    $N_VAL_LMKS_PTS    = Get-CountByPattern -DirPath $VAL_LMKS -Pattern "*.pts"

    $MASK_UNIQUE_TRAIN = Format-IntArray (Get-MaskUniqueValues -MaskDir $TRAIN_MASKS -MaxSamples $MAX_MASK_SAMPLES)
    $MASK_UNIQUE_VAL   = Format-IntArray (Get-MaskUniqueValues -MaskDir $VAL_MASKS -MaxSamples $MAX_MASK_SAMPLES)

    $LMK_NPY_RANGE_TRAIN = Get-FirstNpyRange -LmkDir $TRAIN_LMKS
    $LMK_NPY_RANGE_VAL   = Get-FirstNpyRange -LmkDir $VAL_LMKS

    Write-Host ""
    Write-Host "SELECTED_SOURCE=$($best.Source)"
    Write-Host "SELECTED_SCORE=$($best.Score)"
    Write-Host "DATA_ROOT=$DATA_ROOT"
    Write-Host "ROOT_MODE=$ROOT_MODE"
    if ($ROOT_MODE -eq "split_root") {
        Write-Host "NOTE=split_root detected; TRAIN_* and VAL_* point to the same split root."
    }
    Write-Host ""

    Write-Host "TRAIN_IMGS=$TRAIN_IMGS"
    Write-Host "TRAIN_MASKS=$TRAIN_MASKS"
    Write-Host "TRAIN_LMKS=$TRAIN_LMKS"
    Write-Host "VAL_IMGS=$VAL_IMGS"
    Write-Host "VAL_MASKS=$VAL_MASKS"
    Write-Host "VAL_LMKS=$VAL_LMKS"
    Write-Host ""

    Write-Host "EXISTS_TRAIN_IMGS=$([bool](Test-Path -LiteralPath $TRAIN_IMGS -PathType Container))"
    Write-Host "EXISTS_TRAIN_MASKS=$([bool](Test-Path -LiteralPath $TRAIN_MASKS -PathType Container))"
    Write-Host "EXISTS_TRAIN_LMKS=$([bool](Test-Path -LiteralPath $TRAIN_LMKS -PathType Container))"
    Write-Host "EXISTS_VAL_IMGS=$([bool](Test-Path -LiteralPath $VAL_IMGS -PathType Container))"
    Write-Host "EXISTS_VAL_MASKS=$([bool](Test-Path -LiteralPath $VAL_MASKS -PathType Container))"
    Write-Host "EXISTS_VAL_LMKS=$([bool](Test-Path -LiteralPath $VAL_LMKS -PathType Container))"
    Write-Host ""

    Write-Host "N_TRAIN_IMGS=$N_TRAIN_IMGS"
    Write-Host "N_TRAIN_MASKS=$N_TRAIN_MASKS"
    Write-Host "N_TRAIN_LMKS_NPY=$N_TRAIN_LMKS_NPY"
    Write-Host "N_TRAIN_LMKS_PTS=$N_TRAIN_LMKS_PTS"
    Write-Host "N_VAL_IMGS=$N_VAL_IMGS"
    Write-Host "N_VAL_MASKS=$N_VAL_MASKS"
    Write-Host "N_VAL_LMKS_NPY=$N_VAL_LMKS_NPY"
    Write-Host "N_VAL_LMKS_PTS=$N_VAL_LMKS_PTS"
    Write-Host ""

    Write-Host "MASK_UNIQUE_TRAIN=$MASK_UNIQUE_TRAIN"
    Write-Host "MASK_UNIQUE_VAL=$MASK_UNIQUE_VAL"
    Write-Host "LMK_NPY_RANGE_TRAIN=$LMK_NPY_RANGE_TRAIN"
    Write-Host "LMK_NPY_RANGE_VAL=$LMK_NPY_RANGE_VAL"
    Write-Host ""

    if ($GENERATE_LMKS -eq 1) {
        Write-Host "GENERATE_LMKS=1 -> Running landmark generation..."
        $pyCmd = Get-Command python -ErrorAction SilentlyContinue
        if (-not $pyCmd) {
            Write-Host "python not found; skip lmks generation."
        } else {
            & python "scripts/gen_lmks_from_masks.py" --data_root "$DATA_ROOT" --split train --n_points 128 --lmk_ext .npy
            & python "scripts/gen_lmks_from_masks.py" --data_root "$DATA_ROOT" --split val   --n_points 128 --lmk_ext .npy

            $N_TRAIN_LMKS_NPY  = Get-CountByPattern -DirPath $TRAIN_LMKS -Pattern "*.npy"
            $N_TRAIN_LMKS_PTS  = Get-CountByPattern -DirPath $TRAIN_LMKS -Pattern "*.pts"
            $N_VAL_LMKS_NPY    = Get-CountByPattern -DirPath $VAL_LMKS -Pattern "*.npy"
            $N_VAL_LMKS_PTS    = Get-CountByPattern -DirPath $VAL_LMKS -Pattern "*.pts"

            $LMK_NPY_RANGE_TRAIN = Get-FirstNpyRange -LmkDir $TRAIN_LMKS
            $LMK_NPY_RANGE_VAL   = Get-FirstNpyRange -LmkDir $VAL_LMKS

            Write-Host ""
            Write-Host "AFTER_GENERATE_N_TRAIN_LMKS_NPY=$N_TRAIN_LMKS_NPY"
            Write-Host "AFTER_GENERATE_N_TRAIN_LMKS_PTS=$N_TRAIN_LMKS_PTS"
            Write-Host "AFTER_GENERATE_N_VAL_LMKS_NPY=$N_VAL_LMKS_NPY"
            Write-Host "AFTER_GENERATE_N_VAL_LMKS_PTS=$N_VAL_LMKS_PTS"
            Write-Host "AFTER_GENERATE_LMK_NPY_RANGE_TRAIN=$LMK_NPY_RANGE_TRAIN"
            Write-Host "AFTER_GENERATE_LMK_NPY_RANGE_VAL=$LMK_NPY_RANGE_VAL"
            Write-Host ""
        }
    }

    Write-Host "SUMMARY:"
    Write-Host "DATA_ROOT=$DATA_ROOT"
    Write-Host "ROOT_MODE=$ROOT_MODE"
    Write-Host "TRAIN_IMGS=$TRAIN_IMGS"
    Write-Host "TRAIN_MASKS=$TRAIN_MASKS"
    Write-Host "TRAIN_LMKS=$TRAIN_LMKS"
    Write-Host "VAL_IMGS=$VAL_IMGS"
    Write-Host "VAL_MASKS=$VAL_MASKS"
    Write-Host "VAL_LMKS=$VAL_LMKS"
    Write-Host "N_TRAIN_IMGS=$N_TRAIN_IMGS"
    Write-Host "N_TRAIN_MASKS=$N_TRAIN_MASKS"
    Write-Host "N_TRAIN_LMKS_NPY=$N_TRAIN_LMKS_NPY"
    Write-Host "N_TRAIN_LMKS_PTS=$N_TRAIN_LMKS_PTS"
    Write-Host "N_VAL_IMGS=$N_VAL_IMGS"
    Write-Host "N_VAL_MASKS=$N_VAL_MASKS"
    Write-Host "N_VAL_LMKS_NPY=$N_VAL_LMKS_NPY"
    Write-Host "N_VAL_LMKS_PTS=$N_VAL_LMKS_PTS"
    Write-Host "MASK_UNIQUE_TRAIN=$MASK_UNIQUE_TRAIN"
    Write-Host "MASK_UNIQUE_VAL=$MASK_UNIQUE_VAL"
    Write-Host "LMK_NPY_RANGE_TRAIN=$LMK_NPY_RANGE_TRAIN"
    Write-Host "LMK_NPY_RANGE_VAL=$LMK_NPY_RANGE_VAL"
}
catch {
    Write-Host ("ERROR: " + $_.Exception.Message)
    exit 1
}
