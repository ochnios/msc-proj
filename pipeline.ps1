$binWidths = @(25)
$kernelRadii = @(2)
$featureNames = @("rootmeansquared", "sumentropy", "glrlm_glnu")
$device = "cpu"
$overwrite = $true
$inputPath = ".\data"
$outputPath = ".\outputs"
$manualInputDir = "$inputPath\manual"
$contrastCsvPath = "$outputPath\contrast_eval_results.csv"
$contrastCsvHeader = "caseId;side;type;label;feature;binWidth;kernelRadius;mean_fg_hu;mean_bg_hu;std_bg_hu;cnr_hu;signed_mean_difference_hu;mean_fg_feature;mean_bg_feature;std_bg_feature;cnr_feature;signed_mean_difference_feature;median_fg_hu;median_bg_hu;iqr_bg_hu;rcnr_hu;signed_median_difference_hu;median_fg_feature;median_bg_feature;iqr_bg_feature;rcnr_feature;signed_median_difference_feature;foreground_voxels;background_voxels;delta_cnr;delta_rcnr"

# category: left/right, type: suspicious/control
$cases = @(
    [pscustomobject]@{ caseId = "amos_0290"; category = "left"; type = "suspicious" }
    [pscustomobject]@{ caseId = "amos_0323"; category = "right"; type = "suspicious" }    
    [pscustomobject]@{ caseId = "amos_5113"; category = "left"; type = "suspicious" }
    [pscustomobject]@{ caseId = "amos_5569"; category = "left"; type = "suspicious" }
    [pscustomobject]@{ caseId = "amos_5808"; category = "left"; type = "suspicious" }    
    [pscustomobject]@{ caseId = "amos_5854"; category = "left"; type = "suspicious" }
    [pscustomobject]@{ caseId = "amos_6146"; category = "left"; type = "suspicious" }
    [pscustomobject]@{ caseId = "amos_6188"; category = "left"; type = "suspicious" }
    [pscustomobject]@{ caseId = "amos_6407"; category = "left"; type = "suspicious" }
    ## within-subjects analysis
    [pscustomobject]@{ caseId = "amos_0290"; category = "right"; type = "control" }
    [pscustomobject]@{ caseId = "amos_0323"; category = "left"; type = "control" }
    [pscustomobject]@{ caseId = "amos_5113"; category = "right"; type = "control" }
    [pscustomobject]@{ caseId = "amos_5569"; category = "right"; type = "control" }
    [pscustomobject]@{ caseId = "amos_5808"; category = "right"; type = "control" }
    [pscustomobject]@{ caseId = "amos_5854"; category = "right"; type = "control" }
    [pscustomobject]@{ caseId = "amos_6146"; category = "right"; type = "control" }
    [pscustomobject]@{ caseId = "amos_6188"; category = "right"; type = "control" }
    [pscustomobject]@{ caseId = "amos_6407"; category = "right"; type = "control" }
    ## external analysis
    [pscustomobject]@{ caseId = "amos_6747"; category = "left"; type = "control" }
    [pscustomobject]@{ caseId = "amos_6747"; category = "right"; type = "control" }
    [pscustomobject]@{ caseId = "amos_6781"; category = "left"; type = "control" }
    [pscustomobject]@{ caseId = "amos_6781"; category = "right"; type = "control" }
)

function Get-FeaturePaths {
    param(
        [string]$CaseId,
        [string]$Side,
        [int]$Label,
        [string]$FeatureName,
        [int]$BinWidth,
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

    python total_seg.py `
        --image "$inputPath\$caseId.nii.gz" `
        --output-dir $segDir `
        --task total `
        --roi-subset adrenal_gland_right adrenal_gland_left `
        --ml `
        --device $device

    if ($LASTEXITCODE -ne 0) {
        throw "Segmentation failed for case $caseId"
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
    $label = if ($side -eq "right") { 8 } else { 9 }
    $segPath = "$outputPath\$caseId\$caseId-seg.nii.gz"
    $outputDir = "$outputPath\$caseId\$side"

    foreach ($binWidth in $binWidths) {
        foreach ($kernelRadius in $kernelRadii) {
            $featurePathsByName = @{}
            foreach ($featureName in $featureNames) {
                $featurePaths = Get-FeaturePaths `
                    -CaseId $caseId `
                    -Side $side `
                    -Label $label `
                    -FeatureName $featureName `
                    -BinWidth $binWidth `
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
                        --image "$inputPath\$caseId.nii.gz" `
                        --segmentation $segPath `
                        --output-dir $outputDir `
                        --labels $label `
                        --features intensity $featureName `
                        --bin-width $binWidth `
                        --kernel-radius $kernelRadius `
                        --raw

                    if ($LASTEXITCODE -ne 0) {
                        throw "Feature extraction failed for case $caseId ($side, $featureName, bin=$binWidth, kernel=$kernelRadius)"
                    }
                }
                else {
                    Write-Host "Feature maps already exist for case $caseId ($side, $featureName, bin=$binWidth, kernel=$kernelRadius), skipping: $outputDir"
                }
            }
        }
    }
}

Exit

# Stage 3: contrast evaluation and visualization (under Python 3.14).
& .venv/Scripts/Activate.ps1

foreach ($case in $cases) {
    $caseId = $case.caseId
    $side = $case.category
    $type = $case.type
    $label = if ($side -eq "right") { 8 } else { 9 }

    foreach ($binWidth in $binWidths) {
        foreach ($kernelRadius in $kernelRadii) {
            $featurePathsByName = @{}
            foreach ($featureName in $featureNames) {
                $featurePaths = Get-FeaturePaths `
                    -CaseId $caseId `
                    -Side $side `
                    -Label $label `
                    -FeatureName $featureName `
                    -BinWidth $binWidth `
                    -KernelRadius $kernelRadius
                $featurePathsByName[$featureName] = $featurePaths

                if ($type -eq "suspicious") {
                    if (-not (Test-Path $featurePaths.CandidateRoiPath)) {
                        throw "Manual suspicious candidate ROI not found: $($featurePaths.CandidateRoiPath)"
                    }

                    $csvRowPattern = "^$([regex]::Escape($caseId));$([regex]::Escape($side));suspicious;$label;$([regex]::Escape($featureName));$binWidth;$kernelRadius;"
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
                        --csv-output 2>&1

                    $contrastOutput | ForEach-Object { Write-Host $_ }

                    if ($LASTEXITCODE -ne 0) {
                        throw "Contrast evaluation failed for case $caseId ($side, $featureName, bin=$binWidth, kernel=$kernelRadius)"
                    }

                    $metricsLine = $contrastOutput | Where-Object { $_ -and $_.ToString().Trim() } | Select-Object -Last 1
                    $metricValues = $metricsLine.ToString().Split(",")
                    if ($metricValues.Count -ne 24) {
                        throw "Unexpected contrast_eval CSV row format for case $caseId ($side, $featureName, bin=$binWidth, kernel=$kernelRadius): $metricsLine"
                    }

                    $metricValues = $metricValues | ForEach-Object { $_ -replace "\.", "," }
                    $csvRowValues = @($caseId, $side, $type, $label, $featureName, $binWidth, $kernelRadius) + $metricValues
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
                throw "Visualization input missing for case $caseId ($side, bin=$binWidth, kernel=$kernelRadius): $($missingPaths -join ', ')"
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
                    --output $boardPath
            }

            if ($LASTEXITCODE -ne 0) {
                throw "Visualization failed for case $caseId ($side, bin=$binWidth, kernel=$kernelRadius)"
            }
        }
    }
}
