from monai.transforms import LoadImage, EnsureChannelFirst, Orientation, Compose

# Path to DICOM folder
data_folder = "D:/git/msc-proj/data/2_2"

# Define transforms pipeline
transforms = Compose([
    LoadImage(reader="ITKReader", image_only=True),
    EnsureChannelFirst(),
    Orientation(axcodes="RAS"),
])

# Load and transform data
print(f"Loading data from: {data_folder}")
volume = transforms(data_folder)

print(f"✓ Success! Shape: {volume.shape}")
print(f"  Format: (Channels, Height, Width, Depth)")

if hasattr(volume, 'meta'):
    spacing = volume.meta.get('spacing')
    if spacing is not None:
        print(f"  Spacing: {spacing}")
