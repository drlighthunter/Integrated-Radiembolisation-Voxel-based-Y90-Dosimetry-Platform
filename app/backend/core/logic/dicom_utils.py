import pydicom
from pydicom.dataset import Dataset
from pydicom.uid import ExplicitVRLittleEndian, generate_uid
import datetime
import numpy as np
import SimpleITK as sitk


def _get(ds, name, default=""):
    return getattr(ds, name, default)


def create_rt_dose(dose_image: sitk.Image, reference_dataset: pydicom.dataset.Dataset) -> pydicom.dataset.Dataset:
    """
    Creates a DICOM RTDOSE object from a SimpleITK dose image.
    Uses reference dataset for patient/study/frame-of-reference metadata.
    """
    file_meta = Dataset()
    file_meta.MediaStorageSOPClassUID = "1.2.840.10008.5.1.4.1.1.481.2"  # RT Dose Storage
    file_meta.MediaStorageSOPInstanceUID = generate_uid()
    file_meta.ImplementationClassUID = generate_uid()
    file_meta.TransferSyntaxUID = ExplicitVRLittleEndian

    ds = Dataset()
    ds.file_meta = file_meta
    ds.is_little_endian = True
    ds.is_implicit_VR = False

    # Patient / study metadata from reference
    ds.PatientName = _get(reference_dataset, "PatientName", "DOSIMETRY^PATIENT")
    ds.PatientID = _get(reference_dataset, "PatientID", "DOSIMETRY")
    ds.PatientBirthDate = _get(reference_dataset, "PatientBirthDate", "")
    ds.PatientSex = _get(reference_dataset, "PatientSex", "")

    ds.StudyInstanceUID = _get(reference_dataset, "StudyInstanceUID", generate_uid())
    ds.StudyDate = _get(reference_dataset, "StudyDate", "")
    ds.StudyTime = _get(reference_dataset, "StudyTime", "")
    ds.StudyID = _get(reference_dataset, "StudyID", "")
    ds.StudyDescription = _get(reference_dataset, "StudyDescription", "")
    ds.AccessionNumber = _get(reference_dataset, "AccessionNumber", "")

    ds.FrameOfReferenceUID = _get(reference_dataset, "FrameOfReferenceUID", generate_uid())

    ds.SeriesInstanceUID = generate_uid()
    ds.SeriesNumber = "999"
    ds.SOPClassUID = file_meta.MediaStorageSOPClassUID
    ds.SOPInstanceUID = file_meta.MediaStorageSOPInstanceUID

    now = datetime.datetime.now()
    ds.ContentDate = now.strftime("%Y%m%d")
    ds.ContentTime = now.strftime("%H%M%S.%f")
    ds.InstanceCreationDate = ds.ContentDate
    ds.InstanceCreationTime = ds.ContentTime

    ds.Modality = "RTDOSE"
    ds.Manufacturer = "DrLighthunter Dosimetry"
    ds.SeriesDescription = "Y90 Voxel Dose Map (Gy)"
    ds.SeriesDate = ds.ContentDate
    ds.SeriesTime = ds.ContentTime

    # Image / dose data
    dose_array = sitk.GetArrayFromImage(dose_image).astype(np.float32)  # (z, y, x)
    max_dose = float(np.max(dose_array)) if dose_array.size else 0.0
    if max_dose > 0:
        scaling_factor = max_dose / 65535.0
        pixel_data = np.clip(np.round(dose_array / scaling_factor), 0, 65535).astype(np.uint16)
    else:
        scaling_factor = 1.0
        pixel_data = np.zeros_like(dose_array, dtype=np.uint16)

    ds.SamplesPerPixel = 1
    ds.PhotometricInterpretation = "MONOCHROME2"
    ds.NumberOfFrames = int(dose_image.GetSize()[2])
    ds.Rows = int(dose_image.GetSize()[1])
    ds.Columns = int(dose_image.GetSize()[0])
    ds.BitsAllocated = 16
    ds.BitsStored = 16
    ds.HighBit = 15
    ds.PixelRepresentation = 0  # unsigned
    ds.DoseUnits = "GY"
    ds.DoseType = "PHYSICAL"
    ds.DoseSummationType = "PLAN"
    ds.DoseGridScaling = float(scaling_factor)

    origin = dose_image.GetOrigin()   # (x, y, z)
    spacing = dose_image.GetSpacing() # (x, y, z)

    ds.ImagePositionPatient = [float(origin[0]), float(origin[1]), float(origin[2])]
    # Assume axial orientation; preserve direction if it's identity-like.
    direction = dose_image.GetDirection()
    # SITK direction is column-major 3x3; DICOM wants row/col direction cosines.
    row_cosines = [float(direction[0]), float(direction[3]), float(direction[6])]
    col_cosines = [float(direction[1]), float(direction[4]), float(direction[7])]
    ds.ImageOrientationPatient = row_cosines + col_cosines

    # DICOM PixelSpacing is [row spacing, column spacing] = [y, x]
    ds.PixelSpacing = [float(spacing[1]), float(spacing[0])]
    ds.SliceThickness = float(spacing[2])

    # Grid Frame Offset Vector: offsets in mm from ImagePositionPatient along slice normal.
    # For simple axial identity direction this is z * spacing.
    z_offsets = [float(i * spacing[2]) for i in range(dose_image.GetSize()[2])]
    ds.GridFrameOffsetVector = z_offsets

    ds.PixelData = pixel_data.tobytes()
    return ds
