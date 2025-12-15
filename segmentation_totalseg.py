from totalsegmentator.python_api import totalsegmentator
import numpy as np
import nibabel as nib
from pathlib import Path
import SimpleITK as sitk
import pydicom
from datetime import datetime
from scipy import ndimage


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
    
    # WAŻNE: Standaryzuj orientację do LPS (DICOM standard)
    # TotalSegmentator zwraca w RAS, więc konwertujemy na LPS
    mask_image = sitk.DICOMOrient(mask_image, 'LPS')
    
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


def save_original_with_contours(original_dicom_folder, mask_paths, output_dicom_folder,
                                series_description="Original with Contours", series_number=2000,
                                contour_value=None):
    """
    Nakłada obrysy segmentacji na oryginalne obrazy DICOM i zapisuje jako nową serię.
    Zachowuje oryginalne wartości pikseli i metadane DICOM.
    
    Args:
        original_dicom_folder: Folder z oryginalnymi plikami DICOM
        mask_paths: Lista ścieżek do plików NIfTI z maskami (np. [left_path, right_path])
        output_dicom_folder: Folder wyjściowy dla plików DICOM z obrysami
        series_description: Opis serii DICOM
        series_number: Numer serii DICOM
        contour_value: Wartość pikseli dla konturów (None = maksymalna wartość obrazu)
    """
    # Wczytaj oryginalną serię DICOM
    print(f"  Wczytuję oryginalne obrazy DICOM...")
    reader = sitk.ImageSeriesReader()
    dicom_names = reader.GetGDCMSeriesFileNames(str(original_dicom_folder))
    
    if not dicom_names:
        print(f"  ⚠️  Nie znaleziono serii DICOM w {original_dicom_folder}")
        return False
    
    reader.SetFileNames(dicom_names)
    reader.MetaDataDictionaryArrayUpdateOn()
    reader.LoadPrivateTagsOn()
    original_image = reader.Execute()
    
    # WAŻNE: Standaryzuj orientację do LPS (DICOM standard)
    # To zapewni zgodność z maskami NIfTI z TotalSegmentator
    original_image = sitk.DICOMOrient(original_image, 'LPS')
    
    # Konwertuj do numpy array - zachowaj oryginalne wartości!
    original_array = sitk.GetArrayFromImage(original_image).copy()  # shape: (Z, Y, X)
    
    orig_min = original_array.min()
    orig_max = original_array.max()
    
    # Określ wartość dla konturów - użyj maksymalnej wartości z obrazu
    # aby kontury były najbardziej widoczne (jak kość w CT)
    if contour_value is None:
        contour_value = int(orig_max)
    
    print(f"  Zakres wartości oryginalnego obrazu: {orig_min:.0f} do {orig_max:.0f} HU")
    print(f"  Nakładam obrysy z {len(mask_paths)} masek...")
    print(f"  Wartość konturów: {contour_value} HU (maksymalna wartość z obrazu)")
    
    # Wczytaj i nałóż kontury z każdej maski
    total_contour_pixels = 0
    for mask_idx, mask_path in enumerate(mask_paths):
        if not Path(mask_path).exists():
            print(f"  ⚠️  Nie znaleziono maski: {mask_path}")
            continue
        
        mask_name = Path(mask_path).stem
        print(f"  Przetwarzam maskę: {mask_name}")
            
        # Wczytaj maskę
        mask_image = sitk.ReadImage(str(mask_path))
        
        # WAŻNE: Standaryzuj orientację maski do LPS (jak oryginał DICOM)
        # TotalSegmentator zwraca maski w orientacji RAS, która jest lustrzana względem LPS
        mask_image = sitk.DICOMOrient(mask_image, 'LPS')
        
        # Resampleuj maskę do przestrzeni oryginalnego obrazu (jeśli potrzebne)
        if mask_image.GetSize() != original_image.GetSize():
            print(f"    Resampluję maskę: {mask_image.GetSize()} -> {original_image.GetSize()}")
            resampler = sitk.ResampleImageFilter()
            resampler.SetReferenceImage(original_image)
            resampler.SetInterpolator(sitk.sitkNearestNeighbor)
            mask_image = resampler.Execute(mask_image)
        
        mask_array = sitk.GetArrayFromImage(mask_image)  # shape: (Z, Y, X)
        mask_contour_pixels = 0
        
        # Dla każdego slice'a znajdź kontury i nałóż na oryginalny obraz
        for z in range(mask_array.shape[0]):
            mask_slice = (mask_array[z] > 0).astype(np.uint8)
            
            if mask_slice.sum() == 0:  # Brak maski na tym slice'ie
                continue
            
            # Znajdź kontur używając erozji - kontur to różnica między maską a jej erozją
            # Użyj większej struktury dla grubszych konturów (lepiej widoczne)
            eroded = ndimage.binary_erosion(mask_slice, structure=np.ones((3, 3)))
            contour = mask_slice.astype(bool) & ~eroded
            
            # Nałóż kontur na oryginalny obraz (nadpisz wartości pikseli)
            contour_pixels = np.sum(contour)
            if contour_pixels > 0:
                original_array[z][contour] = contour_value
                mask_contour_pixels += contour_pixels
        
        total_contour_pixels += mask_contour_pixels
        print(f"    Dodano {mask_contour_pixels:,} pikseli konturu")
    
    if total_contour_pixels == 0:
        print(f"  ⚠️  UWAGA: Nie znaleziono żadnych konturów!")
    else:
        print(f"  ✓ Łącznie dodano {total_contour_pixels:,} pikseli konturów")
    
    print(f"  Zapisuję serię DICOM z obrysami...")
    
    # Utwórz folder wyjściowy
    Path(output_dicom_folder).mkdir(parents=True, exist_ok=True)
    
    # Generuj nowy Series Instance UID dla całej serii
    new_series_uid = pydicom.uid.generate_uid()
    modification_time = datetime.now().strftime("%H%M%S")
    modification_date = datetime.now().strftime("%Y%m%d")
    
    # Zapisz każdy slice z zachowaniem oryginalnych metadanych
    for i, dicom_file in enumerate(dicom_names):
        # Wczytaj oryginalny DICOM
        ds = pydicom.dcmread(dicom_file)
        
        # Diagnostyka dla pierwszego pliku
        if i == 0:
            print(f"  Info o oryginalnym DICOM:")
            print(f"    Rozmiar: {ds.Rows}x{ds.Columns}")
            print(f"    Window Center: {getattr(ds, 'WindowCenter', 'brak')}")
            print(f"    Window Width: {getattr(ds, 'WindowWidth', 'brak')}")
            print(f"    Rescale Slope: {getattr(ds, 'RescaleSlope', 'brak')}")
            print(f"    Rescale Intercept: {getattr(ds, 'RescaleIntercept', 'brak')}")
            print(f"    Typ danych pikseli: {ds.pixel_array.dtype}")
            orig_pixel_range = f"{ds.pixel_array.min()} do {ds.pixel_array.max()}"
            print(f"    Zakres surowych pikseli: {orig_pixel_range}")
        
        # KLUCZOWE: Konwertuj wartości HU z powrotem na surowe wartości pikseli
        # SimpleITK zwraca dane w HU, ale DICOM PixelData potrzebuje surowych wartości
        slope = float(getattr(ds, 'RescaleSlope', 1))
        intercept = float(getattr(ds, 'RescaleIntercept', 0))
        
        # Formuła: HU = slope * raw + intercept
        # Więc: raw = (HU - intercept) / slope
        raw_pixel_data = ((original_array[i] - intercept) / slope).astype(ds.pixel_array.dtype)
        
        # Zamień dane pikseli na obraz z konturami
        ds.PixelData = raw_pixel_data.tobytes()
        
        # Zaktualizuj metadane serii (aby Weasis rozpoznał jako jedną serię)
        ds.SeriesInstanceUID = new_series_uid
        ds.SeriesNumber = series_number
        ds.SeriesDescription = series_description
        ds.SeriesDate = modification_date
        ds.SeriesTime = modification_time
        
        # Oznacz jako obraz pochodny
        ds.ImageType = ['DERIVED', 'SECONDARY']
        
        # Wygeneruj nowy SOP Instance UID (unikalny dla każdego pliku)
        ds.SOPInstanceUID = pydicom.uid.generate_uid()
        
        # Instance Number (kolejność w serii)
        ds.InstanceNumber = i + 1
        
        # WAŻNE: Zachowaj wszystkie tagi związane z wyświetlaniem i konwersją wartości
        # Window Center i Window Width dla prawidłowego wyświetlania
        if not hasattr(ds, 'WindowCenter'):
            ds.WindowCenter = 40  # Typowe dla brzucha
        if not hasattr(ds, 'WindowWidth'):
            ds.WindowWidth = 400  # Typowe dla brzucha
        
        # Rescale Slope i Intercept są KLUCZOWE dla konwersji do HU
        # Bez nich wartości pikseli nie są poprawnie interpretowane
        if not hasattr(ds, 'RescaleSlope'):
            ds.RescaleSlope = 1
        if not hasattr(ds, 'RescaleIntercept'):
            ds.RescaleIntercept = -1024  # Typowe dla CT
        
        # Zapisz plik
        output_filename = Path(output_dicom_folder) / f"contour_{i:04d}.dcm"
        ds.save_as(str(output_filename), write_like_original=True)
    
    print(f"  ✓ Zapisano {len(dicom_names)} plików DICOM z obrysami w: {output_dicom_folder}")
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
            
            # Zapisz oryginalne obrazy z nałożonymi obrysami
            print(f"\nTworzenie kopii oryginalnych obrazów z obrysami...")
            contours_dicom_folder = dicom_output_base / "original_with_contours"
            
            save_original_with_contours(
                original_dicom_folder=data_folder,
                mask_paths=[left_path, right_path],
                output_dicom_folder=contours_dicom_folder,
                series_description="CT with Adrenal Gland Contours",
                series_number=2000
            )
        else:
            print(f"\n⚠️  Nie znaleziono plików wynikowych")
            
    except Exception as e:
        print(f"\n✗ Błąd: {e}")
        print(f"\nUpewnij się że TotalSegmentator jest zainstalowany:")
        print(f"  pip install TotalSegmentator")
        raise

