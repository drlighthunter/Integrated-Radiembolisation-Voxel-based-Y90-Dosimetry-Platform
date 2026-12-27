import io
import os
import shutil
import tempfile
import zipfile
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
import SimpleITK as sitk


SUPPORTED_VOLUME_EXTS = (".nrrd", ".nii", ".nii.gz", ".mha", ".mhd")


def _is_dicom_file(path: str) -> bool:
    try:
        with open(path, "rb") as f:
            f.read(128)
            sig = f.read(4)
        return sig == b"DICM"
    except Exception:
        return False


def extract_zip_to_temp(uploaded_bytes: bytes) -> str:
    tmpdir = tempfile.mkdtemp(prefix="y90_dicom_")
    with zipfile.ZipFile(io.BytesIO(uploaded_bytes)) as z:
        z.extractall(tmpdir)
    return tmpdir


def list_dicom_series(root_dir: str) -> List[Dict]:
    reader = sitk.ImageSeriesReader()
    # Search recursively (DICOM zips often contain nested folders)
    dirs = [root_dir]
    for dp, dn, _ in os.walk(root_dir):
        for d in dn:
            dirs.append(os.path.join(dp, d))
    seen = set()
    out = []
    for d in dirs:
        try:
            series_ids = reader.GetGDCMSeriesIDs(d) or []
        except Exception:
            continue
        for sid in series_ids:
            key = (d, sid)
            if key in seen:
                continue
            seen.add(key)
            try:
                files = reader.GetGDCMSeriesFileNames(d, sid)
            except Exception:
                continue
            if not files:
                continue
            desc = ""
            modality = ""
            try:
                freader = sitk.ImageFileReader()
                freader.SetFileName(files[0])
                freader.LoadPrivateTagsOn()
                freader.ReadImageInformation()
                if freader.HasMetaDataKey("0008|0060"):
                    modality = freader.GetMetaData("0008|0060").strip()
                if freader.HasMetaDataKey("0008|103e"):
                    desc = freader.GetMetaData("0008|103e").strip()
            except Exception:
                pass
            out.append({
                "series_id": sid,
                "n_files": len(files),
                "files": files,
                "modality": modality,
                "description": desc,
                "directory": d,
            })
    # Sort by modality then size desc
    out.sort(key=lambda x: (x.get("modality", ""), -x["n_files"]))
    return out


def read_dicom_series(files: List[str]) -> sitk.Image:
    reader = sitk.ImageSeriesReader()
    reader.SetFileNames(files)
    reader.MetaDataDictionaryArrayUpdateOn()
    reader.LoadPrivateTagsOn()
    img = reader.Execute()
    return img


def read_volume_file(uploaded_name: str, uploaded_bytes: bytes) -> sitk.Image:
    name = (uploaded_name or "volume").lower()
    suffix = ".nrrd"
    for ext in [".nii.gz", ".nii", ".nrrd", ".mha", ".mhd"]:
        if name.endswith(ext):
            suffix = ext
            break
    fd, path = tempfile.mkstemp(suffix=suffix)
    os.close(fd)
    try:
        with open(path, "wb") as f:
            f.write(uploaded_bytes)
        return sitk.ReadImage(path)
    finally:
        try:
            os.unlink(path)
        except OSError:
            pass


def _totalseg_available() -> bool:
    try:
        import totalsegmentator  # noqa: F401
        return True
    except Exception:
        return False


def run_totalsegmentator_liver(ct_img: sitk.Image, include_tumor: bool = True, fast: bool = True, device: str = "cpu") -> sitk.Image:
    """Run TotalSegmentator liver (and optionally liver tumor) segmentation.
    Returns a label mask in the original CT geometry: 1=liver/normal liver, 2=tumor (if requested/found).
    Requires: pip install totalsegmentator (and a working torch install). Models download on first run.
    """
    try:
        from totalsegmentator.python_api import totalsegmentator
    except Exception as e:
        raise RuntimeError(
            "TotalSegmentator is not installed. Install with: pip install totalsegmentator"
        ) from e

    tmpdir = tempfile.mkdtemp(prefix="ts_")
    try:
        in_path = os.path.join(tmpdir, "ct.nii.gz")
        out_liver = os.path.join(tmpdir, "liver")
        os.makedirs(out_liver, exist_ok=True)
        sitk.WriteImage(ct_img, in_path)

        # Liver mask
        totalsegmentator(in_path, out_liver, task="total", roi_subset=["liver"], fast=fast, device=device)
        liver_path = os.path.join(out_liver, "liver.nii.gz")
        if not os.path.exists(liver_path):
            cand = [os.path.join(out_liver, f) for f in os.listdir(out_liver) if f.endswith('.nii') or f.endswith('.nii.gz')]
            if not cand:
                raise RuntimeError("TotalSegmentator did not produce a liver mask.")
            liver_path = cand[0]
        liver_img = sitk.ReadImage(liver_path)
        liver_arr = sitk.GetArrayFromImage(sitk.Resample(liver_img, ct_img, sitk.Transform(), sitk.sitkNearestNeighbor, 0, liver_img.GetPixelID()))
        out = (liver_arr > 0).astype(np.uint8)

        if include_tumor:
            out_tumor = os.path.join(tmpdir, "tumor")
            os.makedirs(out_tumor, exist_ok=True)
            tumor_ok = False
            for task, roi in [("liver_vessels_tumor", None), ("total", ["liver_tumour"])]:
                try:
                    if roi is None:
                        totalsegmentator(in_path, out_tumor, task=task, fast=fast, device=device)
                    else:
                        totalsegmentator(in_path, out_tumor, task="total", roi_subset=roi, fast=fast, device=device)
                    for fn in os.listdir(out_tumor):
                        if "tumor" in fn.lower() or "tumour" in fn.lower():
                            timg = sitk.ReadImage(os.path.join(out_tumor, fn))
                            tarr = sitk.GetArrayFromImage(sitk.Resample(timg, ct_img, sitk.Transform(), sitk.sitkNearestNeighbor, 0, timg.GetPixelID()))
                            out[(tarr > 0) & (out == 1)] = 2
                            out[(tarr > 0) & (out == 0)] = 2
                            tumor_ok = True
                            break
                    if tumor_ok:
                        break
                except Exception:
                    continue

        out_img = sitk.GetImageFromArray(out)
        out_img.CopyInformation(ct_img)
        return out_img
    finally:
        shutil.rmtree(tmpdir, ignore_errors=True)


def image_to_bytes(img: sitk.Image, ext: str = ".nrrd") -> bytes:
    suffix = ext if ext.startswith(".") else "." + ext
    fd, path = tempfile.mkstemp(suffix=suffix)
    os.close(fd)
    try:
        sitk.WriteImage(img, path)
        with open(path, "rb") as f:
            return f.read()
    finally:
        try:
            os.unlink(path)
        except OSError:
            pass


def get_array(img: sitk.Image) -> np.ndarray:
    return sitk.GetArrayFromImage(img)


def mask_volume_ml(mask_img: sitk.Image, label: int) -> float:
    arr = sitk.GetArrayFromImage(mask_img)
    spacing = mask_img.GetSpacing()
    voxel_ml = float(spacing[0] * spacing[1] * spacing[2]) / 1000.0
    return float(np.sum(arr == int(label)) * voxel_ml)


def mask_volumes_ml(mask_img: sitk.Image) -> Dict[int, float]:
    arr = sitk.GetArrayFromImage(mask_img)
    spacing = mask_img.GetSpacing()
    voxel_ml = float(spacing[0] * spacing[1] * spacing[2]) / 1000.0
    out = {}
    for v in np.unique(arr):
        vi = int(v)
        if vi == 0:
            continue
        out[vi] = float(np.sum(arr == vi) * voxel_ml)
    return out


def resample_to_reference(moving: sitk.Image, reference: sitk.Image, is_label: bool) -> sitk.Image:
    same = (
        moving.GetSize() == reference.GetSize()
        and np.allclose(moving.GetSpacing(), reference.GetSpacing(), atol=1e-4)
        and np.allclose(moving.GetOrigin(), reference.GetOrigin(), atol=1e-4)
        and np.allclose(moving.GetDirection(), reference.GetDirection(), atol=1e-4)
    )
    if same:
        return moving
    resampler = sitk.ResampleImageFilter()
    resampler.SetReferenceImage(reference)
    resampler.SetInterpolator(sitk.sitkNearestNeighbor if is_label else sitk.sitkLinear)
    resampler.SetDefaultPixelValue(0)
    resampler.SetTransform(sitk.Transform())
    out = resampler.Execute(moving)
    if is_label:
        out = sitk.Cast(out, moving.GetPixelID())
    return out


def threshold_liver_ct(ct_img: sitk.Image, lower_hu: int = -20, upper_hu: int = 180,
                       seed_point_zyx: Optional[Tuple[int, int, int]] = None,
                       closing_radius_mm: float = 6.0,
                       min_component_ml: float = 200.0) -> sitk.Image:
    """Simple assistive liver segmentation for contrast-enhanced CT.
    NOT clinical-grade; must be reviewed/edited by user.
    """
    arr = sitk.GetArrayFromImage(ct_img).astype(np.float32)
    # HU threshold
    binary = ((arr >= lower_hu) & (arr <= upper_hu)).astype(np.uint8)
    bin_img = sitk.GetImageFromArray(binary)
    bin_img.CopyInformation(ct_img)

    # Morphological closing to fill vessels/holes
    radius = [max(1, int(round(closing_radius_mm / s))) for s in ct_img.GetSpacing()]
    # SITK uses x,y,z order for radius
    rad_xyz = [radius[0], radius[1], radius[2]]
    bin_img = sitk.BinaryMorphologicalClosing(bin_img, rad_xyz)
    bin_img = sitk.BinaryFillhole(bin_img)

    # Connected components: keep largest or the one containing seed
    cc = sitk.ConnectedComponent(bin_img)
    stats = sitk.LabelShapeStatisticsImageFilter()
    stats.Execute(cc)
    labels = list(stats.GetLabels())
    if not labels:
        return sitk.Cast(bin_img, sitk.sitkUInt8)

    spacing = ct_img.GetSpacing()
    voxel_ml = float(spacing[0] * spacing[1] * spacing[2]) / 1000.0

    chosen = None
    if seed_point_zyx is not None:
        z, y, x = seed_point_zyx
        z = max(0, min(arr.shape[0] - 1, int(z)))
        y = max(0, min(arr.shape[1] - 1, int(y)))
        x = max(0, min(arr.shape[2] - 1, int(x)))
        seed_label = int(sitk.GetArrayFromImage(cc)[z, y, x])
        if seed_label != 0:
            chosen = seed_label

    if chosen is None:
        # pick largest component above min size
        candidates = [(l, stats.GetPhysicalSize(l)) for l in labels]
        candidates.sort(key=lambda t: t[1], reverse=True)
        for l, size in candidates:
            vol_ml = stats.GetNumberOfPixels(l) * voxel_ml
            if vol_ml >= min_component_ml:
                chosen = l
                break
        if chosen is None and candidates:
            chosen = candidates[0][0]

    out = sitk.Cast(cc == chosen, sitk.sitkUInt8) if chosen is not None else sitk.Cast(bin_img, sitk.sitkUInt8)
    return out


def make_tumor_mask_inside_liver(base_mask_img: sitk.Image, liver_label: int, source_img: sitk.Image,
                                 mode: str = "threshold", threshold: float = 0.0,
                                 upper_threshold: Optional[float] = None) -> sitk.Image:
    """Create/derive tumor mask (label 2) within liver (label 1) by thresholding a source image.
    mode: 'threshold' means source >= threshold (and optionally <= upper) within liver.
    Returns mask in source image space.
    """
    # Resample base mask to source geometry
    base_r = sitk.GetArrayFromImage(resample_to_reference(base_mask_img, source_img, is_label=True))
    src_r = sitk.GetArrayFromImage(source_img).astype(np.float32)

    liver = base_r == int(liver_label)
    tumor = liver & (src_r >= float(threshold))
    if upper_threshold is not None:
        tumor = tumor & (src_r <= float(upper_threshold))

    out = np.zeros_like(base_r, dtype=np.uint8)
    out[liver] = 1
    out[tumor] = 2
    out_img = sitk.GetImageFromArray(out)
    out_img.CopyInformation(source_img)
    return out_img


def compute_lung_shunt_and_tn(
    spect_img: sitk.Image,
    liver_mask_img: sitk.Image,
    liver_label: int = 1,
    tumor_label: Optional[int] = 2,
    lung_mask_img: Optional[sitk.Image] = None,
    lung_label: int = 1,
) -> Dict:
    """Compute lung shunt fraction and tumor-to-normal ratio from SPECT counts.

    LSF (%) = lung_counts / (lung_counts + liver_counts) * 100
    T:N = mean tumor counts / mean normal-liver counts
    Normal liver is liver label minus tumor label (if present).
    """
    spect = sitk.GetArrayFromImage(spect_img).astype(np.float32)
    liver_mask = sitk.GetArrayFromImage(resample_to_reference(liver_mask_img, spect_img, is_label=True))

    liver_region = liver_mask == int(liver_label)
    # tumor may be stored as separate label in same mask
    tumor_region = (liver_mask == int(tumor_label)) if tumor_label is not None else np.zeros_like(liver_region)
    if tumor_label is not None and not np.any(tumor_region):
        # also support case where tumor is labeled but user passed liver_label only; ignore
        tumor_region = np.zeros_like(liver_region)

    normal_region = liver_region & (~tumor_region)
    # If mask uses 1 for liver and 2 for tumor (tumor inside liver conceptually), treat 1 as normal+tumor depending;
    # better: normal = label==liver_label OR (liver_label region excluding tumor_label). 
    # Common convention: 1=liver/normal, 2=tumor. Handle that:
    if tumor_label is not None and np.any(liver_mask == int(tumor_label)):
        normal_region = liver_mask == int(liver_label)
        tumor_region = liver_mask == int(tumor_label)
        liver_total_region = normal_region | tumor_region
    else:
        liver_total_region = liver_region
        normal_region = liver_region
        tumor_region = np.zeros_like(liver_region)

    liver_counts = float(np.sum(spect[liver_total_region]))
    tumor_counts = float(np.sum(spect[tumor_region])) if np.any(tumor_region) else 0.0
    normal_counts = float(np.sum(spect[normal_region])) if np.any(normal_region) else 0.0

    lung_counts = 0.0
    lung_voxels = 0
    if lung_mask_img is not None:
        lung_mask = sitk.GetArrayFromImage(resample_to_reference(lung_mask_img, spect_img, is_label=True))
        lung_region = lung_mask == int(lung_label)
        lung_counts = float(np.sum(spect[lung_region]))
        lung_voxels = int(np.sum(lung_region))

    total_counts = liver_counts + lung_counts
    lsf_percent = (lung_counts / total_counts * 100.0) if total_counts > 0 else 0.0

    tumor_mean = float(np.mean(spect[tumor_region])) if np.any(tumor_region) else None
    normal_mean = float(np.mean(spect[normal_region])) if np.any(normal_region) else None
    tn_ratio = (tumor_mean / normal_mean) if (tumor_mean is not None and normal_mean and normal_mean > 0) else None

    # Also geometric mean-like info not available; this is voxel-count based.
    return {
        "liver_counts": liver_counts,
        "lung_counts": lung_counts,
        "lung_voxels": lung_voxels,
        "total_counts": total_counts,
        "lung_shunt_percent": float(lsf_percent),
        "tumor_mean_counts": tumor_mean,
        "normal_mean_counts": normal_mean,
        "tn_ratio": float(tn_ratio) if tn_ratio is not None else None,
        "has_tumor": bool(np.any(tumor_region)),
        "has_lung_mask": lung_mask_img is not None,
    }


def partition_dose(activity_mbq: float, lung_shunt_percent: float,
                   liver_volume_ml: float, tumor_volume_ml: float,
                   tn_ratio: Optional[float],
                   liver_density_g_ml: float = 1.05,
                   lung_mass_g: float = 1000.0) -> Dict:
    """Medical Internal Radiation Dose (MIRD) / partition model.

    For Y-90 local deposition: D(Gy) = 49.67 * A(MBq) / mass(g)
    Partition: net activity distributed between tumor and normal liver by T:N and masses.
    """
    cf = 49.67  # Gy*g/MBq
    if activity_mbq <= 0:
        raise ValueError("Activity must be > 0")
    if liver_volume_ml <= 0:
        raise ValueError("Liver volume must be > 0")
    if tumor_volume_ml < 0 or tumor_volume_ml > liver_volume_ml:
        raise ValueError("Tumor volume must be between 0 and liver volume")
    if lung_shunt_percent < 0 or lung_shunt_percent >= 100:
        raise ValueError("Lung shunt must be in [0,100)")

    normal_volume_ml = max(liver_volume_ml - tumor_volume_ml, 0.0)
    liver_mass_g = liver_volume_ml * liver_density_g_ml
    tumor_mass_g = tumor_volume_ml * liver_density_g_ml
    normal_mass_g = normal_volume_ml * liver_density_g_ml

    net_activity_mbq = activity_mbq * (1.0 - lung_shunt_percent / 100.0)
    lung_dose_gy = (activity_mbq * (lung_shunt_percent / 100.0) * cf) / lung_mass_g

    mean_liver_dose_gy = (net_activity_mbq * cf / liver_mass_g) if liver_mass_g > 0 else 0.0

    tumor_dose_gy = None
    normal_dose_gy = None
    tumor_activity_mbq = None
    normal_activity_mbq = None

    if tumor_volume_ml > 0 and tn_ratio is not None and tn_ratio > 0 and normal_mass_g > 0:
        # A_tumor / A_normal = T:N * (M_tumor / M_normal)
        # A_tumor + A_normal = A_net
        ratio = float(tn_ratio) * (tumor_mass_g / normal_mass_g)
        normal_activity_mbq = net_activity_mbq / (1.0 + ratio)
        tumor_activity_mbq = net_activity_mbq - normal_activity_mbq
        tumor_dose_gy = (tumor_activity_mbq * cf) / tumor_mass_g
        normal_dose_gy = (normal_activity_mbq * cf) / normal_mass_g
    elif tumor_volume_ml == 0:
        normal_activity_mbq = net_activity_mbq
        tumor_activity_mbq = 0.0
        normal_dose_gy = mean_liver_dose_gy

    return {
        "administered_activity_mbq": float(activity_mbq),
        "net_activity_mbq": float(net_activity_mbq),
        "lung_shunt_percent": float(lung_shunt_percent),
        "liver_volume_ml": float(liver_volume_ml),
        "tumor_volume_ml": float(tumor_volume_ml),
        "normal_liver_volume_ml": float(normal_volume_ml),
        "liver_mass_g": float(liver_mass_g),
        "tumor_mass_g": float(tumor_mass_g),
        "normal_liver_mass_g": float(normal_mass_g),
        "tn_ratio": float(tn_ratio) if tn_ratio is not None else None,
        "mean_liver_dose_gy": float(mean_liver_dose_gy),
        "tumor_dose_gy": float(tumor_dose_gy) if tumor_dose_gy is not None else None,
        "normal_liver_dose_gy": float(normal_dose_gy) if normal_dose_gy is not None else None,
        "lung_dose_gy": float(lung_dose_gy),
        "tumor_activity_mbq": float(tumor_activity_mbq) if tumor_activity_mbq is not None else None,
        "normal_liver_activity_mbq": float(normal_activity_mbq) if normal_activity_mbq is not None else None,
    }


# --- Product ordering / activity planning ---

Y90_HALF_LIFE_HOURS = 64.1

PRODUCTS = {
    "SIR-Spheres (Sirtex)": {
        "manufacturer": "Sirtex",
        "unit": "GBq",
        "ordering_unit": "GBq",
        "type": "resin",
        "notes": "Resin microspheres. Order by activity (GBq). FLEXdose Select: patient-specific/flexible dosing; confirm calibration day and available delivery options per current Sirtex IFU.",
        "supports_flex_dose": True,
        "supports_week_planning": False,
        "standard_vial_gbq": 3.0,
    },
    "TheraSphere (Boston Scientific)": {
        "manufacturer": "Boston Scientific",
        "unit": "GBq",
        "ordering_unit": "GBq",
        "type": "glass",
        "notes": "Glass microspheres. Dose vials typically 3–20 GBq in 0.5 GBq increments (per IFU). Confirm Any Day Dosing / calibration and treatment-day activity per current Boston Scientific IFU.",
        "supports_flex_dose": False,
        "supports_week_planning": True,
        "vial_min_gbq": 3.0,
        "vial_max_gbq": 20.0,
        "vial_step_gbq": 0.5,
    },
    "BhabhaSpheres (BRIT)": {
        "manufacturer": "BRIT - Bhabha Atomic Research Centre, India",
        "unit": "mCi",
        "ordering_unit": "mCi",
        "type": "glass",
        "notes": "Order by activity (mCi) as specified by BRIT/local supplier. Confirm vial sizes and calibration schedule per local IFU.",
        "supports_flex_dose": False,
        "supports_week_planning": False,
    },
}

THERASPHERE_WEEK_PRESETS = {
    "Week 1 - Wednesday (Day 3, 72h post-calibration)": 72.0,
    "Week 1 - Thursday (Day 4, 96h post-calibration)": 96.0,
    "Week 1 - Friday (Day 5, 120h post-calibration)": 120.0,
    "Week 2 - Monday (Day 8, 192h post-calibration)": 192.0,
    "Week 2 - Tuesday (Day 9, 216h post-calibration)": 216.0,
    "Week 2 - Wednesday (Day 10, 240h post-calibration)": 240.0,
    "Custom (enter hours)": None,
}


def gbq_to_mci(gbq: float) -> float:
    return float(gbq) * 27.027027027


def mci_to_gbq(mci: float) -> float:
    return float(mci) / 27.027027027


def recommend_activity_for_target_dose(target_dose_gy: float, target_mass_g: float,
                                        lung_shunt_percent: float, cf: float = 49.67) -> Dict:
    """Compute required administered activity to achieve target mean dose to a target mass."""
    if target_dose_gy <= 0 or target_mass_g <= 0:
        raise ValueError("Target dose and mass must be > 0")
    if lung_shunt_percent < 0 or lung_shunt_percent >= 100:
        raise ValueError("Lung shunt must be in [0,100)")
    net_activity_mbq = (target_dose_gy * target_mass_g) / cf
    admin_activity_mbq = net_activity_mbq / (1.0 - lung_shunt_percent / 100.0)
    return {
        "target_dose_gy": float(target_dose_gy),
        "target_mass_g": float(target_mass_g),
        "lung_shunt_percent": float(lung_shunt_percent),
        "required_net_activity_mbq": float(net_activity_mbq),
        "required_admin_activity_mbq": float(admin_activity_mbq),
        "required_admin_activity_gbq": float(admin_activity_mbq / 1000.0),
        "required_admin_activity_mci": float(gbq_to_mci(admin_activity_mbq / 1000.0)),
    }


def decay_factor(hours: float, half_life_hours: float = Y90_HALF_LIFE_HOURS) -> float:
    if hours < 0:
        raise ValueError("Hours must be >= 0")
    return float(2 ** (-float(hours) / float(half_life_hours)))


def activity_after_decay(activity: float, hours: float, half_life_hours: float = Y90_HALF_LIFE_HOURS) -> float:
    return float(activity) * decay_factor(hours, half_life_hours)


def activity_at_calibration(activity_at_treatment: float, hours_from_calibration: float,
                            half_life_hours: float = Y90_HALF_LIFE_HOURS) -> float:
    """How much activity must be present at calibration so that `activity_at_treatment` remains after decay."""
    f = decay_factor(hours_from_calibration, half_life_hours)
    if f <= 0:
        raise ValueError("Invalid decay factor")
    return float(activity_at_treatment) / f


def therasphere_vial_suggestion(required_gbq_at_calibration: float) -> Dict:
    """Suggest TheraSphere vial size (3-20 GBq in 0.5 GBq increments per IFU)."""
    min_g = 3.0
    max_g = 20.0
    step = 0.5
    req = float(required_gbq_at_calibration)
    import math
    suggested = math.ceil(req / step) * step
    suggested = max(min_g, min(max_g, suggested))
    within_range = (min_g <= req <= max_g)
    return {
        "required_gbq_at_calibration": req,
        "suggested_vial_gbq": float(suggested),
        "min_vial_gbq": min_g,
        "max_vial_gbq": max_g,
        "step_gbq": step,
        "within_standard_range": within_range,
        "note": "Standard TheraSphere dose vial range 3–20 GBq in 0.5 GBq increments (verify current IFU/availability).",
    }


def sirtex_flex_plan(required_admin_gbq: float, calibration_gbq: float = 3.0) -> Dict:
    """SIR-Spheres FLEXdose planning helper."""
    req = float(required_admin_gbq)
    cal = float(calibration_gbq) if calibration_gbq and calibration_gbq > 0 else 3.0
    fraction = (req / cal) * 100.0
    return {
        "required_admin_gbq": req,
        "calibration_vial_gbq": cal,
        "fraction_of_vial_percent": float(fraction),
        "within_single_vial": req <= cal + 1e-9,
        "note": "FLEXdose Select allows patient-specific drawn/administered activity from a vial per Sirtex program/IFU; confirm residual/waste handling and ordering details.",
    }


def plan_multi_angiosome(targets: List[Dict], default_lung_shunt_percent: float = 0.0,
                         cf: float = 49.67, liver_density_g_ml: float = 1.05) -> Dict:
    """Plan doses for multiple angiosomes/targets."""
    plans = []
    total_net = 0.0
    total_admin = 0.0
    for t in targets:
        name = t.get("name") or "Target"
        vol = float(t.get("volume_ml", 0.0))
        dose = float(t.get("target_dose_gy", 0.0))
        lsf = float(t.get("lung_shunt_percent", default_lung_shunt_percent))
        tn = t.get("tn_ratio")
        tumor_vol = float(t.get("tumor_volume_ml", 0.0) or 0.0)
        if vol <= 0 or dose <= 0:
            continue
        mass = vol * float(liver_density_g_ml)
        rec = recommend_activity_for_target_dose(dose, mass, lsf, cf=cf)
        part = None
        if tumor_vol > 0 and tn:
            part = partition_dose(rec["required_admin_activity_mbq"], lsf, vol, tumor_vol, float(tn), liver_density_g_ml=liver_density_g_ml)
        plans.append({
            "name": name,
            "volume_ml": vol,
            "mass_g": mass,
            "target_dose_gy": dose,
            "lung_shunt_percent": lsf,
            "tn_ratio": float(tn) if tn else None,
            "tumor_volume_ml": tumor_vol,
            "required_net_activity_mbq": rec["required_net_activity_mbq"],
            "required_admin_activity_mbq": rec["required_admin_activity_mbq"],
            "required_admin_activity_gbq": rec["required_admin_activity_gbq"],
            "required_admin_activity_mci": rec["required_admin_activity_mci"],
            "partition": part,
        })
        total_net += rec["required_net_activity_mbq"]
        total_admin += rec["required_admin_activity_mbq"]
    return {
        "targets": plans,
        "total_net_activity_mbq": float(total_net),
        "total_admin_activity_mbq": float(total_admin),
        "total_admin_activity_gbq": float(total_admin / 1000.0),
        "total_admin_activity_mci": float(gbq_to_mci(total_admin / 1000.0)),
    }
