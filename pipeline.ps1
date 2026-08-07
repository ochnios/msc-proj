$binWidths = @(10, 25)
$kernelRadii = @(1, 2, 3)
$featureNames = @("rootmeansquared", "sumentropy", "glrlm_glnu")
$device = "cpu"
$overwrite = $false
$contrastCsvPath = ".\outputs\contrast_eval_results.csv"
$contrastCsvHeader = "caseId;side;type;label;feature;binWidth;kernelRadius;mean_fg_hu;mean_bg_hu;std_bg_hu;cnr_hu;mean_fg_feature;mean_bg_feature;std_bg_feature;cnr_feature;median_fg_hu;median_bg_hu;iqr_bg_hu;rcnr_hu;median_fg_feature;median_bg_feature;iqr_bg_feature;rcnr_feature;delta_cnr;delta_rcnr"
$manualOutputsDir = ".\outputs\manual"

# category: left/right, type: suspicious/control
$cases = @(
    [pscustomobject]@{ caseId = "AC423ed22"; category = "right"; type = "suspicious" }
    [pscustomobject]@{ caseId = "AC423fc4b"; category = "left"; type = "suspicious" }    
    [pscustomobject]@{ caseId = "AC4244c66"; category = "left"; type = "suspicious" }
    [pscustomobject]@{ caseId = "AC42436d5"; category = "left"; type = "suspicious" }
    [pscustomobject]@{ caseId = "AC424012c"; category = "left"; type = "suspicious" }    
    [pscustomobject]@{ caseId = "AC4243363"; category = "left"; type = "suspicious" }
    [pscustomobject]@{ caseId = "AC4245546"; category = "right"; type = "suspicious" }
    ## within-subjects analysis
    #[pscustomobject]@{ caseId = "AC423ed22"; category = "left"; type = "control" } - segmentation fails
    [pscustomobject]@{ caseId = "AC423fc4b"; category = "right"; type = "control" }
    [pscustomobject]@{ caseId = "AC4244c66"; category = "right"; type = "control" }
    [pscustomobject]@{ caseId = "AC42436d5"; category = "right"; type = "control" }
    [pscustomobject]@{ caseId = "AC424012c"; category = "right"; type = "control" }
    [pscustomobject]@{ caseId = "AC4243363"; category = "right"; type = "control" }
    [pscustomobject]@{ caseId = "AC4245546"; category = "left"; type = "control" }
    ## external analysis
    [pscustomobject]@{ caseId = "AC4244c73"; category = "left"; type = "control" }
    [pscustomobject]@{ caseId = "AC4244c73"; category = "right"; type = "control" }
)

# Stage 1: segmentation, once per unique case.
& .venv314/Scripts/Activate.ps1

$caseIds = $cases | Select-Object -ExpandProperty caseId -Unique
foreach ($caseId in $caseIds) {
    $segDir = ".\outputs\$caseId"
    $segPath = "$segDir\$caseId-seg.nii.gz"

    if ((-not $overwrite) -and (Test-Path $segPath)) {
        Write-Host "Segmentation already exists for case $caseId, skipping: $segPath"
        continue
    }

    python total_seg.py `
        --image ".\data\$caseId.nii.gz" `
        --output-dir $segDir `
        --task total `
        --roi-subset adrenal_gland_right adrenal_gland_left `
        --ml `
        --device $device

    if ($LASTEXITCODE -ne 0) {
        throw "Segmentation failed for case $caseId"
    }
}

# Reset aggregate CSV only when a full overwrite run is requested.
if ($overwrite -and (Test-Path $contrastCsvPath)) {
    Remove-Item $contrastCsvPath
}
if (-not (Test-Path $contrastCsvPath)) {
    Set-Content -Path $contrastCsvPath -Value $contrastCsvHeader
}

# Stage 2: feature maps + suspicious-case contrast evaluation
& .venv39/Scripts/Activate.ps1

foreach ($case in $cases) {
    $caseId = $case.caseId
    $side = $case.category
    $type = $case.type
    $label = if ($side -eq "right") { 8 } else { 9 }
    $segPath = ".\outputs\$caseId\$caseId-seg.nii.gz"
    $outputDir = ".\outputs\$caseId\$side"

    foreach ($binWidth in $binWidths) {
        foreach ($kernelRadius in $kernelRadii) {
            foreach ($featureName in $featureNames) {
                $featureSuffix = "_bin${binWidth}_kernel${kernelRadius}"
                $huImagePath = "$outputDir\$caseId" + "_${label}_intensity_raw.nii.gz"
                $featureMapPath = "$outputDir\$caseId" + "_${label}_${featureName}${featureSuffix}_raw.nii.gz"
                $adrenalMaskPath = "$outputDir\$caseId" + "_${label}_roi_mask.nii.gz"
                $candidateRoiPath = "$manualOutputsDir\$caseId" + "_${label}_seg_suspicious_candidate.nii.gz"
                $expectedFeatureOutputs = @(
                    $huImagePath
                    "$outputDir\$caseId" + "_${label}_${featureName}${featureSuffix}_norm01.nii.gz"
                    $featureMapPath
                    $adrenalMaskPath
                )

                $missingFeatureOutputs = $expectedFeatureOutputs | Where-Object { -not (Test-Path $_) }
                if ($overwrite -or $missingFeatureOutputs.Count -gt 0) {
                    python seg_enhance.py `
                        --image ".\data\$caseId.nii.gz" `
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

                if ($type -ne "suspicious") {
                    continue
                }

                if (-not (Test-Path $candidateRoiPath)) {
                    throw "Manual suspicious candidate ROI not found: $candidateRoiPath"
                }

                $csvRowPattern = "^$([regex]::Escape($caseId));$([regex]::Escape($side));suspicious;$label;$([regex]::Escape($featureName));$binWidth;$kernelRadius;"
                $contrastRowExists = (Test-Path $contrastCsvPath) -and (Select-String -Path $contrastCsvPath -Pattern $csvRowPattern -Quiet)

                if ((-not $overwrite) -and $contrastRowExists) {
                    Write-Host "Contrast eval row already exists for case $caseId ($side, $featureName, bin=$binWidth, kernel=$kernelRadius), skipping CSV append."
                    continue
                }

                $contrastOutput = python .\contrast_eval.py `
                    --hu-image $huImagePath `
                    --feature-map $featureMapPath `
                    --adrenal-mask $adrenalMaskPath `
                    --candidate-roi $candidateRoiPath `
                    --csv-output 2>&1

                $contrastOutput | ForEach-Object { Write-Host $_ }

                if ($LASTEXITCODE -ne 0) {
                    throw "Contrast evaluation failed for case $caseId ($side, $featureName, bin=$binWidth, kernel=$kernelRadius)"
                }

                $metricsLine = $contrastOutput | Where-Object { $_ -and $_.ToString().Trim() } | Select-Object -Last 1
                $metricValues = $metricsLine.ToString().Split(",")
                if ($metricValues.Count -ne 18) {
                    throw "Unexpected contrast_eval CSV row format for case $caseId ($side, $featureName, bin=$binWidth, kernel=$kernelRadius): $metricsLine"
                }

                $metricValues = $metricValues | ForEach-Object { $_ -replace "\.", "," }
                $csvRowValues = @($caseId, $side, $type, $label, $featureName, $binWidth, $kernelRadius) + $metricValues
                Add-Content -Path $contrastCsvPath -Value (($csvRowValues | ForEach-Object { $_.ToString() }) -join ";")
            }
        }
    }
}