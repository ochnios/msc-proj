$binWidth = 25
$kernelRadius = 2
$featureName = "rootmeansquared"
$device = "cpu"
$overwrite = $false

# category: left/right, type: suspicious/control
$cases = @(
    [pscustomobject]@{ caseId = "AC42436d5"; category = "left"; type = "suspicious" }
    [pscustomobject]@{ caseId = "AC4244c66"; category = "left"; type = "suspicious" }
    [pscustomobject]@{ caseId = "AC4243363"; category = "left"; type = "suspicious" }
    [pscustomobject]@{ caseId = "AC4241ddd"; category = "right"; type = "suspicious" }
    [pscustomobject]@{ caseId = "AC423e8c2"; category = "right"; type = "suspicious" }    
    # within-subjects analysis
    [pscustomobject]@{ caseId = "AC42436d5"; category = "right"; type = "control" }
    [pscustomobject]@{ caseId = "AC4244c66"; category = "right"; type = "control" }
    [pscustomobject]@{ caseId = "AC4243363"; category = "right"; type = "control" }
    [pscustomobject]@{ caseId = "AC4241ddd"; category = "left"; type = "control" }
    [pscustomobject]@{ caseId = "AC423e8c2"; category = "left"; type = "control" }
    # external analysis
    [pscustomobject]@{ caseId = "AC4244c73"; category = "left"; type = "control" }
    [pscustomobject]@{ caseId = "AC4244c73"; category = "right"; type = "control" }
)

# Stage 1: segmentation, once per unique case.
& .venv312/Scripts/Activate.ps1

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

# Stage 2: feature maps
& .venv39/Scripts/Activate.ps1

foreach ($case in $cases) {
    $caseId = $case.caseId
    $side = $case.category
    $type = $case.type
    $label = if ($side -eq "right") { 8 } else { 9 }

    $segPath = ".\outputs\$caseId\$caseId-seg.nii.gz"
    $outputDir = ".\outputs\$caseId\$side"
    $expectedFeatureOutputs = @(
        "$outputDir\$caseId" + "_${label}_${featureName}_norm01.nii.gz"
    )

    if ((-not $overwrite) -and (($expectedFeatureOutputs | Where-Object { -not (Test-Path $_) }).Count -eq 0)) {
        Write-Host "Feature maps already exist for case $caseId ($side), skipping: $outputDir"
        continue
    }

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
        throw "Feature extraction failed for case $caseId ($side)"
    }
}

# Stage 3: evaluation - TODO
