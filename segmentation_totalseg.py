from totalsegmentator.python_api import totalsegmentator
import numpy as np
import nibabel as nib
from pathlib import Path
import SimpleITK as sitk
import pydicom
from datetime import datetime


def save_mask_as_dicom(mask_nifti_path, output_dicom_folder, reference_dicom_folder, 
                       series_description="Segmentation Mask", series_number=1000):
    """
    Konwertuje maskę NIfTI do serii DICOM z metadanymi z oryginalnego badania.
    
    Args:
        mask_nifti_path: Ścieżka do pliku NIfTI z maską
        output_dicom_folder: Folder wyjściowy dla plików DICOM
        reference_dicom_folder: Folder z oryginalnymi plikami DICOM (do metadanych)
        series_description: Opis serii DICOM
        series_number: Numer serii DICOM
    """
    # Załaduj maskę NIfTI jako SimpleITK Image
    mask_image = sitk.ReadImage(str(mask_nifti_path))
    
    # Znajdź pierwszy plik DICOM w folderze referencyjnym (do metadanych)
    reference_dicom_files = sorted(Path(reference_dicom_folder).glob("*"))
    if not reference_dicom_files:
        print(f"  ⚠️  Nie znaleziono plików DICOM w {reference_dicom_folder}")
        return False
    
    # Wczytaj pierwszy plik DICOM jako referencję dla metadanych
    reference_ds = pydicom.dcmread(str(reference_dicom_files[0]))
    
    # Konwertuj maskę na typ uint16 (lepszy dla DICOM)
    mask_array = sitk.GetArrayFromImage(mask_image)
    mask_array = (mask_array > 0).astype(np.uint16) * 255  # Binarna maska: 0 lub 255
    mask_image_uint = sitk.GetImageFromArray(mask_array)
    mask_image_uint.CopyInformation(mask_image)
    
    # Utwórz folder wyjściowy
    Path(output_dicom_folder).mkdir(parents=True, exist_ok=True)
    
    # Parametry zapisu DICOM
    writer = sitk.ImageFileWriter()
    writer.KeepOriginalImageUIDOn()
    
    # Modyfikuj metadane dla każdego slice'a
    modification_time = datetime.now().strftime("%H%M%S")
    modification_date = datetime.now().strftime("%Y%m%d")
    
    # Ustawienia wspólne dla całej serii
    series_tag_values = [
        ("0008|0031", modification_time),  # Series Time
        ("0008|0021", modification_date),  # Series Date
        ("0008|0008", "DERIVED\\SECONDARY"),  # Image Type
        ("0020|000e", pydicom.uid.generate_uid()),  # Series Instance UID
        ("0020|0011", str(series_number)),  # Series Number
        ("0008|103e", series_description),  # Series Description
    ]
    
    # Zapisz każdy slice jako osobny plik DICOM
    for i in range(mask_image_uint.GetDepth()):
        image_slice = mask_image_uint[:, :, i]
        
        # Ustawienia specyficzne dla slice'a
        for tag, value in series_tag_values:
            image_slice.SetMetaData(tag, value)
        
        # Kopiuj ważne metadane z oryginalnego DICOM
        if hasattr(reference_ds, 'PatientName'):
            image_slice.SetMetaData("0010|0010", str(reference_ds.PatientName))
        if hasattr(reference_ds, 'PatientID'):
            image_slice.SetMetaData("0010|0020", str(reference_ds.PatientID))
        if hasattr(reference_ds, 'StudyInstanceUID'):
            image_slice.SetMetaData("0020|000d", str(reference_ds.StudyInstanceUID))
        if hasattr(reference_ds, 'StudyID'):
            image_slice.SetMetaData("0020|0010", str(reference_ds.StudyID))
        
        # SOP Instance UID (unikalny dla każdego pliku)
        image_slice.SetMetaData("0008|0018", pydicom.uid.generate_uid())
        
        # Instance Number
        image_slice.SetMetaData("0020|0013", str(i + 1))
        
        # Image Position Patient (pozycja w przestrzeni 3D)
        image_position = mask_image_uint.TransformIndexToPhysicalPoint((0, 0, i))
        image_slice.SetMetaData("0020|0032", "\\".join(map(str, image_position)))
        
        # Zapisz plik
        output_filename = Path(output_dicom_folder) / f"seg_{i:04d}.dcm"
        writer.SetFileName(str(output_filename))
        writer.Execute(image_slice)
    
    num_slices = mask_image_uint.GetDepth()
    print(f"  ✓ Zapisano {num_slices} plików DICOM w: {output_dicom_folder}")
    return True


if __name__ == "__main__":
    # Ścieżki
    data_folder = "D:/git/msc-proj/data/3_2"
    output_folder = "D:/git/msc-proj/outputs/totalseg/3_2"
    
    # Utwórz katalog wyjściowy
    Path(output_folder).mkdir(parents=True, exist_ok=True)
    
    print(f"Dane wejściowe: {data_folder}")
    print(f"Wyniki: {output_folder}")
    print(f"\nUruchamiam TotalSegmentator...")
    
    try:
        totalsegmentator(
            input=data_folder,
            output=output_folder,
            task="total",
            roi_subset=["adrenal_gland_left", "adrenal_gland_right"],
            fast=False,
        )
        
        print(f"\n✓ Segmentacja zakończona!")
        
        # Załaduj wyniki i pokaż statystyki
        left_path = Path(output_folder) / "adrenal_gland_left.nii.gz"
        right_path = Path(output_folder) / "adrenal_gland_right.nii.gz"
        
        if left_path.exists() and right_path.exists():
            left_img = nib.load(str(left_path))
            right_img = nib.load(str(right_path))
            
            left_data = left_img.get_fdata()
            right_data = right_img.get_fdata()
            
            left_voxels = np.sum(left_data > 0)
            right_voxels = np.sum(right_data > 0)
            
            # Oblicz objętość jeśli mamy spacing
            spacing = left_img.header.get_zooms()
            voxel_volume = np.prod(spacing[:3])  # mm³
            left_volume = left_voxels * voxel_volume / 1000  # cm³
            right_volume = right_voxels * voxel_volume / 1000  # cm³
            
            print(f"\nStatystyki:")
            print(f"  Lewa nadnercze:  {left_voxels:,} vokseli ({left_volume:.2f} cm³)")
            print(f"  Prawa nadnercze: {right_voxels:,} vokseli ({right_volume:.2f} cm³)")
            print(f"  Razem: {left_volume + right_volume:.2f} cm³")
            
            print(f"\nZapisano (NIfTI):")
            print(f"  {left_path}")
            print(f"  {right_path}")
            
            # Zapisz również jako DICOM
            print(f"\nKonwersja do DICOM...")
            dicom_output_base = Path(output_folder) / "dicom"
            
            left_dicom_folder = dicom_output_base / "adrenal_gland_left"
            right_dicom_folder = dicom_output_base / "adrenal_gland_right"
            
            save_mask_as_dicom(
                left_path, 
                left_dicom_folder, 
                data_folder,
                series_description="Left Adrenal Gland Segmentation",
                series_number=1001
            )
            
            save_mask_as_dicom(
                right_path, 
                right_dicom_folder, 
                data_folder,
                series_description="Right Adrenal Gland Segmentation",
                series_number=1002
            )
        else:
            print(f"\n⚠️  Nie znaleziono plików wynikowych")
            
    except Exception as e:
        print(f"\n✗ Błąd: {e}")
        print(f"\nUpewnij się że TotalSegmentator jest zainstalowany:")
        print(f"  pip install TotalSegmentator")
        raise

