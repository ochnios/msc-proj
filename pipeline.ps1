# Common
$overwrite = $false
$inputPath = ".\final\input"
$outputPath = ".\final\output"

# Segmentation
$device = "cpu"
$robustSegmentation = $true
$segTask = "total"
$roiSubset = @("adrenal_gland_right", "adrenal_gland_left")
$useMl = $true
$labelBySide = @{ right = 8; left = 9 }

# Radiomics
$binWidths = @(25)          # PyRadiomics default
$kernelRadii = @(1, 2, 3)   # Analyze 3 different kernels
$featureNames = @("rootmeansquared", "sumentropy", "glrlm_glnu")
$force2D = $true
$maskedKernel = $true
$voxelBatch = -1
# First-order features are independent of bin width and use binNd filenames.
$firstOrderFeatures = @("rootmeansquared")
$unknownFirstOrderFeatures = $firstOrderFeatures | Where-Object { $_ -notin $featureNames }
if ($unknownFirstOrderFeatures) {
    throw "First-order features must also be listed in `$featureNames: $($unknownFirstOrderFeatures -join ', ')"
}

# Contrast evaluation
$manualInputDir = "$inputPath\manual"
$contrastCsvPath = "$outputPath\contrast_eval_results.csv"
$contrastCsvHeader = "caseId;side;feature;binWidth;kernelRadius;cnr_hu;cnr_feature;rcnr_hu;rcnr_feature;foreground_voxels;background_voxels;n_slices_used;n_slices_skipped;delta_cnr;delta_rcnr"
$minSliceVoxels = 2

# Visualization
$huVmin = -135
$huVmax = 215
$featureNormPLow = 0.5
$featureNormPHigh = 99.5

# Cases: category = left/right, type = suspicious/control
$cases = @(
    [pscustomobject]@{ caseId = "train_1345_a_2"; category = "left"; type = "suspicious" }
    [pscustomobject]@{ caseId = "train_2344_a_2"; category = "left"; type = "suspicious" }
    [pscustomobject]@{ caseId = "train_3798_a_2"; category = "right"; type = "suspicious" }
    [pscustomobject]@{ caseId = "train_4783_a_2"; category = "right"; type = "suspicious" }
    [pscustomobject]@{ caseId = "train_5260_a_2"; category = "left"; type = "suspicious" }
    [pscustomobject]@{ caseId = "train_7928_a_2"; category = "left"; type = "suspicious" }
    [pscustomobject]@{ caseId = "train_8173_a_1"; category = "right"; type = "suspicious" }
    [pscustomobject]@{ caseId = "train_9278_c_2"; category = "left"; type = "suspicious" }
    [pscustomobject]@{ caseId = "train_10112_a_2"; category = "left"; type = "suspicious" }
    [pscustomobject]@{ caseId = "train_19401_a_1"; category = "right"; type = "suspicious" }
    # within-subject analysis
    [pscustomobject]@{ caseId = "train_1345_a_2"; category = "right"; type = "control" }
    [pscustomobject]@{ caseId = "train_2344_a_2"; category = "right"; type = "control" }
    [pscustomobject]@{ caseId = "train_3798_a_2"; category = "left"; type = "control" }
    [pscustomobject]@{ caseId = "train_4783_a_2"; category = "left"; type = "control" }
    [pscustomobject]@{ caseId = "train_5260_a_2"; category = "right"; type = "control" }
    [pscustomobject]@{ caseId = "train_7928_a_2"; category = "right"; type = "control" }
    [pscustomobject]@{ caseId = "train_8173_a_1"; category = "left"; type = "control" }
    [pscustomobject]@{ caseId = "train_9278_a_2"; category = "right"; type = "control" }
    [pscustomobject]@{ caseId = "train_10112_a_2"; category = "right"; type = "control" }
    [pscustomobject]@{ caseId = "train_19401_a_1"; category = "left"; type = "control" }
    # external analysis
    [pscustomobject]@{ caseId = "train_2240_a_2"; category = "right"; type = "control" }
    [pscustomobject]@{ caseId = "train_2240_a_2"; category = "left"; type = "control" }
    [pscustomobject]@{ caseId = "train_8275_a_1"; category = "right"; type = "control" }
    [pscustomobject]@{ caseId = "train_8275_a_1"; category = "left"; type = "control" }
)

function Get-FeaturePaths {
    param(
        [string]$CaseId,
        [string]$Side,
        [int]$Label,
        [string]$FeatureName,
        [string]$BinWidth,
        [int]$KernelRadius
    )

    $outputDir = "$outputPath\$CaseId\$Side"
    $featureSuffix = "_bin${BinWidth}_kernel${KernelRadius}"

    [pscustomobject]@{
        OutputDir = $outputDir
        HuImagePath = "$outputDir\$CaseId" + "_${Label}_intensity_raw.nii.gz"
        FeatureMapPath = "$outputDir\$CaseId" + "_${Label}_${FeatureName}${featureSuffix}_raw.nii.gz"
        NormalizedFeatureMapPath = "$outputDir\$CaseId" + "_${Label}_${FeatureName}${featureSuffix}_norm01.nii.gz"
        AdrenalMaskPath = "$outputDir\$CaseId" + "_${Label}_roi_mask.nii.gz"
        CandidateRoiPath = "$manualInputDir\$CaseId" + "_${Label}_seg_suspicious_candidate.nii.gz"
    }
}

$pipelineErrors = [System.Collections.Generic.List[string]]::new()

function Write-PipelineError {
    param([Parameter(Mandatory)][string]$Message)

    Write-Warning $Message
    $script:pipelineErrors.Add($Message)
}

function Write-PipelineSummary {
    if ($pipelineErrors.Count -eq 0) {
        Write-Host "Pipeline finished with no errors."
        return
    }

    Write-Host ""
    Write-Warning ("Pipeline finished with {0} error(s):" -f $pipelineErrors.Count)
    foreach ($pipelineError in $pipelineErrors) {
        Write-Warning "  $pipelineError"
    }
}

function Get-PipelineExitCode {
    if ($pipelineErrors.Count -gt 0) { return 1 }
    return 0
}

# Stage 1: segmentation, once per unique case.
& .venv/Scripts/Activate.ps1

$caseIds = $cases | Select-Object -ExpandProperty caseId -Unique
foreach ($caseId in $caseIds) {
    $segDir = "$outputPath\$caseId"
    $segPath = "$segDir\$caseId-seg.nii.gz"

    if ((-not $overwrite) -and (Test-Path $segPath)) {
        Write-Host "Segmentation already exists for case $caseId, skipping: $segPath"
        continue
    }

    $imagePath = "$inputPath\$caseId.nii.gz"
    if (-not (Test-Path $imagePath)) {
        Write-PipelineError "Skipping segmentation for case ${caseId}: missing image $imagePath"
        continue
    }

    python total_seg.py `
        --image $imagePath `
        --output-dir $segDir `
        --task $segTask `
        --roi-subset $roiSubset `
        $(if ($useMl) { "--ml" } else { "--no-ml" }) `
        --device $device `
        $(if ($robustSegmentation) { "--robust-segmentation" } else { "--no-robust-segmentation" })

    if ($LASTEXITCODE -ne 0) {
        Write-PipelineError "Segmentation failed for case $caseId (exit code $LASTEXITCODE)"
        continue
    }
}

# Reset aggregate CSV only on an explicit overwrite; otherwise reject stale schemas.
if (Test-Path $contrastCsvPath) {
    $existingCsvHeader = Get-Content -Path $contrastCsvPath -TotalCount 1
    if ($overwrite) {
        Remove-Item $contrastCsvPath
    }
    elseif ($existingCsvHeader -ne $contrastCsvHeader) {
        throw "Contrast CSV schema differs from the current evaluation output. Set `$overwrite to `$true to regenerate it."
    }
}
if (-not (Test-Path $contrastCsvPath)) {
    Set-Content -Path $contrastCsvPath -Value $contrastCsvHeader
}

# Stage 2: feature maps (PyRadiomics requires Python 3.9).
& .venv-pyradiomics/Scripts/Activate.ps1

foreach ($case in $cases) {
    $caseId = $case.caseId
    $side = $case.category
    $type = $case.type
    $label = $labelBySide[$side]
    if ($null -eq $label) {
        Write-PipelineError "Skipping feature extraction for case $caseId ($side): unknown side, expected one of: $($labelBySide.Keys -join ', ')"
        continue
    }
    $segPath = "$outputPath\$caseId\$caseId-seg.nii.gz"
    $outputDir = "$outputPath\$caseId\$side"
    $imagePath = "$inputPath\$caseId.nii.gz"

    if (-not (Test-Path $imagePath)) {
        Write-PipelineError "Skipping feature extraction for case $caseId ($side): missing image $imagePath"
        continue
    }
    if (-not (Test-Path $segPath)) {
        Write-PipelineError "Skipping feature extraction for case $caseId ($side): missing segmentation $segPath"
        continue
    }

    foreach ($binWidth in $binWidths) {
        foreach ($kernelRadius in $kernelRadii) {
            $featurePathsByName = @{}
            foreach ($featureName in $featureNames) {
                $isFirstOrderFeature = $featureName -in $firstOrderFeatures
                # Generate first-order features once per kernel radius, rather than once per bin width.
                if (
                    $isFirstOrderFeature -and
                    $binWidth -ne $binWidths[0]
                ) {
                    continue
                }
                # First-order maps use binNd in filenames; texture maps retain their actual bin width.
                $featureBinWidth = if ($isFirstOrderFeature) { "Nd" } else { $binWidth }
                $featurePaths = Get-FeaturePaths `
                    -CaseId $caseId `
                    -Side $side `
                    -Label $label `
                    -FeatureName $featureName `
                    -BinWidth $featureBinWidth `
                    -KernelRadius $kernelRadius
                $expectedFeatureOutputs = @(
                    $featurePaths.HuImagePath
                    $featurePaths.NormalizedFeatureMapPath
                    $featurePaths.FeatureMapPath
                    $featurePaths.AdrenalMaskPath
                )

                $missingFeatureOutputs = $expectedFeatureOutputs | Where-Object { -not (Test-Path $_) }
                if ($overwrite -or $missingFeatureOutputs.Count -gt 0) {
                    python seg_enhance.py `
                        --image $imagePath `
                        --segmentation $segPath `
                        --output-dir $outputDir `
                        --labels $label `
                        --features intensity $featureName `
                        --bin-width $binWidth `
                        --kernel-radius $kernelRadius `
                        --voxel-batch=$voxelBatch `
                        $(if ($force2D) { "--force-2d" } else { "--no-force-2d" }) `
                        $(if ($maskedKernel) { "--masked-kernel" } else { "--no-masked-kernel" }) `
                        --raw

                    if ($LASTEXITCODE -ne 0) {
                        Write-PipelineError "Feature extraction failed for case $caseId ($side, $featureName, bin=$binWidth, kernel=$kernelRadius) (exit code $LASTEXITCODE)"
                        continue
                    }
                }
                else {
                    Write-Host "Feature maps already exist for case $caseId ($side, $featureName, bin=$binWidth, kernel=$kernelRadius), skipping: $outputDir"
                }
            }
        }
    }
}

# Stage 3: contrast evaluation and visualization (under Python 3.14).
& .venv/Scripts/Activate.ps1

foreach ($case in $cases) {
    $caseId = $case.caseId
    $side = $case.category
    $type = $case.type
    $label = $labelBySide[$side]
    if ($null -eq $label) {
        Write-PipelineError "Skipping contrast eval and visualization for case $caseId ($side): unknown side, expected one of: $($labelBySide.Keys -join ', ')"
        continue
    }
    $candidateRoiPath = "$manualInputDir\$caseId" + "_${label}_seg_suspicious_candidate.nii.gz"

    if ($type -eq "suspicious" -and -not (Test-Path $candidateRoiPath)) {
        Write-PipelineError "Skipping contrast eval and visualization for case $caseId ($side): missing candidate ROI $candidateRoiPath"
        continue
    }

    foreach ($binWidth in $binWidths) {
        foreach ($kernelRadius in $kernelRadii) {
            $featurePathsByName = @{}
            foreach ($featureName in $featureNames) {
                $isFirstOrderFeature = $featureName -in $firstOrderFeatures
                # Each visual board reuses the bin-independent RMS map with bin-specific texture maps.
                $featurePaths = Get-FeaturePaths `
                    -CaseId $caseId `
                    -Side $side `
                    -Label $label `
                    -FeatureName $featureName `
                    -BinWidth $(if ($isFirstOrderFeature) { "Nd" } else { $binWidth }) `
                    -KernelRadius $kernelRadius
                $featurePathsByName[$featureName] = $featurePaths

                if (
                    $type -eq "suspicious" -and
                    (-not $isFirstOrderFeature -or $binWidth -eq $binWidths[0])
                ) {
                    # Record first-order contrast once per kernel radius, with nd in the CSV binWidth column.
                    $csvBinWidth = if ($isFirstOrderFeature) { "nd" } else { $binWidth }
                    $csvRowPattern = "^$([regex]::Escape($caseId));$([regex]::Escape($side));$([regex]::Escape($featureName));$csvBinWidth;$kernelRadius;"
                    $contrastRowExists = (Test-Path $contrastCsvPath) -and (Select-String -Path $contrastCsvPath -Pattern $csvRowPattern -Quiet)

                    if ((-not $overwrite) -and $contrastRowExists) {
                        Write-Host "Contrast eval row already exists for case $caseId ($side, $featureName, bin=$binWidth, kernel=$kernelRadius), skipping CSV append."
                        continue
                    }

                    $contrastOutput = python .\contrast_eval.py `
                        --hu-image $featurePaths.HuImagePath `
                        --feature-map $featurePaths.FeatureMapPath `
                        --adrenal-mask $featurePaths.AdrenalMaskPath `
                        --candidate-roi $featurePaths.CandidateRoiPath `
                        --min-slice-voxels $minSliceVoxels `
                        --csv-output 2>&1

                    $contrastOutput | ForEach-Object { Write-Host $_ }

                    if ($LASTEXITCODE -ne 0) {
                        Write-PipelineError "Contrast evaluation failed for case $caseId ($side, $featureName, bin=$binWidth, kernel=$kernelRadius) (exit code $LASTEXITCODE)"
                        continue
                    }

                    $metricsLine = $contrastOutput | Where-Object { $_ -and $_.ToString().Trim() } | Select-Object -Last 1
                    $metricValues = $metricsLine.ToString().Split(",")
                    if ($metricValues.Count -ne 10) {
                        Write-PipelineError "Unexpected contrast_eval CSV row format for case $caseId ($side, $featureName, bin=$binWidth, kernel=$kernelRadius): $metricsLine"
                        continue
                    }

                    $metricValues = $metricValues | ForEach-Object { $_ -replace "\.", "," }
                    $csvRowValues = @($caseId, $side, $featureName, $csvBinWidth, $kernelRadius) + $metricValues
                    Add-Content -Path $contrastCsvPath -Value (($csvRowValues | ForEach-Object { $_.ToString() }) -join ";")
                }
            }
            $rmsPaths = $featurePathsByName["rootmeansquared"]
            $sumEntropyPaths = $featurePathsByName["sumentropy"]
            $glrlmGlnuPaths = $featurePathsByName["glrlm_glnu"]
            $boardPath = "$outputPath\visual_eval\$type\$caseId" + "_${side}_visual_eval_bin${binWidth}_kernel${kernelRadius}.pdf"

            $requiredPaths = @(
                $rmsPaths.HuImagePath
                $rmsPaths.AdrenalMaskPath
                $rmsPaths.FeatureMapPath
                $sumEntropyPaths.FeatureMapPath
                $glrlmGlnuPaths.FeatureMapPath
            )
            if ($type -eq "suspicious") {
                $requiredPaths += $rmsPaths.CandidateRoiPath
            }
            $missingPaths = $requiredPaths | Where-Object { -not (Test-Path $_) }
            if ($missingPaths.Count -gt 0) {
                Write-PipelineError "Skipping visualization for case $caseId ($side, bin=$binWidth, kernel=$kernelRadius): missing $($missingPaths -join ', ')"
                continue
            }

            if ((-not $overwrite) -and (Test-Path $boardPath)) {
                Write-Host "Visualization board already exists for case $caseId ($side, bin=$binWidth, kernel=$kernelRadius), skipping: $boardPath"
                continue
            }

            if ($type -eq "control") {
                python .\visual_eval.py `
                    --hu-image $rmsPaths.HuImagePath `
                    --adrenal-mask $rmsPaths.AdrenalMaskPath `
                    --rms-map $rmsPaths.FeatureMapPath `
                    --sumentropy-map $sumEntropyPaths.FeatureMapPath `
                    --glrlm-glnu-map $glrlmGlnuPaths.FeatureMapPath `
                    --hu-vmin=$huVmin `
                    --hu-vmax=$huVmax `
                    --feature-norm-p-low $featureNormPLow `
                    --feature-norm-p-high $featureNormPHigh `
                    --output $boardPath `
                    --control
            }
            else {
                python .\visual_eval.py `
                    --hu-image $rmsPaths.HuImagePath `
                    --adrenal-mask $rmsPaths.AdrenalMaskPath `
                    --candidate-roi $rmsPaths.CandidateRoiPath `
                    --rms-map $rmsPaths.FeatureMapPath `
                    --sumentropy-map $sumEntropyPaths.FeatureMapPath `
                    --glrlm-glnu-map $glrlmGlnuPaths.FeatureMapPath `
                    --hu-vmin=$huVmin `
                    --hu-vmax=$huVmax `
                    --feature-norm-p-low $featureNormPLow `
                    --feature-norm-p-high $featureNormPHigh `
                    --output $boardPath
            }

            if ($LASTEXITCODE -ne 0) {
                Write-PipelineError "Visualization failed for case $caseId ($side, bin=$binWidth, kernel=$kernelRadius) (exit code $LASTEXITCODE)"
                continue
            }
        }
    }
}

Write-PipelineSummary
exit (Get-PipelineExitCode)
