$caseId = "AC4244c66"

# Python 3.12 for segmentation
& .venv312/Scripts/Activate.ps1

python total_seg.py `
    --image ".\data\$caseId.nii.gz" `
    --output-dir ".\outputs\$caseId" `
    --task total `
    --roi adrenal_gland_right adrenal_gland_left `
    --ml `
    --device cpu

# Python 3.9 for feature map creation (pyradiomics not compatible with newer Python)
& .venv39/Scripts/Activate.ps1

# feature maps
python seg_enhance.py `
    --image ".\data\$caseId.nii.gz" `
    --segmentation ".\outputs\$caseId\$caseId-seg.nii.gz" `
    --output-dir ".\outputs\$caseId\features" `
    --labels 8 9 `
    --features intensity sumentropy rootmeansquared gldm_glnu glrlm_glnu `
    --bin-width 25 `
    --kernel-radius 2 `
    --voxel-batch 10000
