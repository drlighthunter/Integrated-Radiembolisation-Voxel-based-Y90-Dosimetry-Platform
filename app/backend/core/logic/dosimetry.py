import numpy as np
import SimpleITK as sitk
import logging

logger = logging.getLogger(__name__)


class DosimetryEngine:
    """
    Voxel-based Y-90 radioembolization dosimetry.

    Uses local deposition / partition-style voxel scaling:
      D_voxel(Gy) = I_voxel * (A_net_MBq / (V_liver_ml * rho_g_ml)) * CF
    where CF is 49.67 Gy*g/MBq (equivalent to 49.67 J/GBq).
    """

    def __init__(self, conversion_factor=49.67, liver_density=1.05, lung_mass=1000.0):
        self.conversion_factor = float(conversion_factor)  # Gy*g/MBq
        self.liver_density = float(liver_density)          # g/mL
        self.lung_mass = float(lung_mass)                  # g

    def _resample_mask_to_reference(self, mask: sitk.Image, reference: sitk.Image) -> sitk.Image:
        """Resample mask to spect geometry (nearest neighbor) if needed."""
        same = (
            mask.GetSize() == reference.GetSize()
            and np.allclose(mask.GetSpacing(), reference.GetSpacing(), atol=1e-4)
            and np.allclose(mask.GetOrigin(), reference.GetOrigin(), atol=1e-4)
            and np.allclose(mask.GetDirection(), reference.GetDirection(), atol=1e-4)
        )
        if same:
            return mask

        logger.warning("Mask geometry differs from SPECT; resampling mask to SPECT space.")
        resampler = sitk.ResampleImageFilter()
        resampler.SetReferenceImage(reference)
        resampler.SetInterpolator(sitk.sitkNearestNeighbor)
        resampler.SetDefaultPixelValue(0)
        resampler.SetTransform(sitk.Transform())
        return resampler.Execute(mask)

    def calculate_dose(
        self,
        spect_volume: sitk.Image,
        segmentation_mask: sitk.Image,
        liver_label_value,
        activity_mbq: float,
        lung_shunt_fraction_percent: float,
        tumor_label_value=None,
    ):
        if activity_mbq <= 0:
            raise ValueError("Activity must be greater than 0 MBq.")
        if not (0 <= lung_shunt_fraction_percent < 100):
            raise ValueError("Lung shunt fraction must be between 0 and <100 percent.")

        # Accept int or iterable of labels for target (treated) volume
        if isinstance(liver_label_value, (list, tuple, set)):
            target_labels = [int(v) for v in liver_label_value]
        else:
            target_labels = [int(liver_label_value)]
        if any(v <= 0 for v in target_labels):
            raise ValueError("Target/liver label(s) must be positive integers.")

        segmentation_mask = self._resample_mask_to_reference(segmentation_mask, spect_volume)

        mask_arr = sitk.GetArrayFromImage(segmentation_mask)
        spect_arr = sitk.GetArrayFromImage(spect_volume).astype(np.float32)

        liver_mask = np.isin(mask_arr, target_labels)
        liver_voxel_count = int(np.sum(liver_mask))
        if liver_voxel_count == 0:
            available = sorted([int(v) for v in np.unique(mask_arr) if int(v) != 0])
            hint = f" Available labels: {available}." if available else " Mask contains no non-zero labels."
            raise ValueError(
                f"Selected target label(s) {target_labels} not found in the mask.{hint}"
            )

        spacing = spect_volume.GetSpacing()  # (x, y, z)
        voxel_volume_ml = float(spacing[0] * spacing[1] * spacing[2]) / 1000.0
        if voxel_volume_ml <= 0:
            raise ValueError("Invalid SPECT voxel spacing.")

        total_volume_ml = liver_voxel_count * voxel_volume_ml
        liver_mass_g = total_volume_ml * self.liver_density
        if liver_mass_g <= 0:
            raise ValueError("Computed liver mass is zero.")

        lung_shunt_fraction = float(lung_shunt_fraction_percent) / 100.0
        net_activity_mbq = float(activity_mbq) * (1.0 - lung_shunt_fraction)

        liver_intensities = spect_arr[liver_mask]
        sum_intensity = float(np.sum(liver_intensities))
        mean_input_value = sum_intensity / liver_voxel_count
        max_input_value = float(np.max(liver_intensities))

        mean_output_dose_gy = (net_activity_mbq / liver_mass_g) * self.conversion_factor
        if mean_input_value == 0:
            rescale_factor = 0.0
        else:
            rescale_factor = mean_output_dose_gy / mean_input_value

        dose_array = np.zeros_like(spect_arr, dtype=np.float32)
        dose_array[liver_mask] = liver_intensities * rescale_factor

        dose_image = sitk.GetImageFromArray(dose_array)
        dose_image.CopyInformation(spect_volume)

        liver_doses = dose_array[liver_mask]
        max_dose_gy = float(np.max(liver_doses)) if liver_doses.size else 0.0
        min_dose_gy = float(np.min(liver_doses)) if liver_doses.size else 0.0
        p95_dose_gy = float(np.percentile(liver_doses, 95)) if liver_doses.size else 0.0
        median_dose_gy = float(np.median(liver_doses)) if liver_doses.size else 0.0

        # Simple threshold volumes (useful for quick QA)
        v120 = float(np.sum(liver_doses >= 120.0) * voxel_volume_ml)
        v100 = float(np.sum(liver_doses >= 100.0) * voxel_volume_ml)

        lung_dose_gy = (float(activity_mbq) * lung_shunt_fraction * self.conversion_factor) / self.lung_mass

        # Optional tumor/normal breakdown (labels must be inside target mask)
        tumor_stats = None
        normal_stats = None
        if tumor_label_value is not None:
            tlabel = int(tumor_label_value)
            tumor_mask = mask_arr == tlabel
            normal_mask = liver_mask & (~tumor_mask)
            if np.any(tumor_mask):
                t_doses = dose_array[tumor_mask]
                tumor_mass_g = float(np.sum(tumor_mask) * voxel_volume_ml * self.liver_density)
                tumor_stats = {
                    "label": tlabel,
                    "volume_ml": float(np.sum(tumor_mask) * voxel_volume_ml),
                    "mass_g": tumor_mass_g,
                    "mean_dose_gy": float(np.mean(t_doses)),
                    "max_dose_gy": float(np.max(t_doses)),
                    "min_dose_gy": float(np.min(t_doses)),
                    "p95_dose_gy": float(np.percentile(t_doses, 95)),
                    "activity_mbq": float(np.mean(t_doses) * tumor_mass_g / self.conversion_factor) if self.conversion_factor > 0 else 0.0,
                }
            if np.any(normal_mask):
                n_doses = dose_array[normal_mask]
                normal_mass_g = float(np.sum(normal_mask) * voxel_volume_ml * self.liver_density)
                normal_stats = {
                    "volume_ml": float(np.sum(normal_mask) * voxel_volume_ml),
                    "mass_g": normal_mass_g,
                    "mean_dose_gy": float(np.mean(n_doses)),
                    "max_dose_gy": float(np.max(n_doses)),
                    "min_dose_gy": float(np.min(n_doses)),
                    "p95_dose_gy": float(np.percentile(n_doses, 95)),
                    "activity_mbq": float(np.mean(n_doses) * normal_mass_g / self.conversion_factor) if self.conversion_factor > 0 else 0.0,
                }

        tn_ratio_voxel = None
        if tumor_stats and normal_stats and normal_stats["mean_dose_gy"] > 0:
            tn_ratio_voxel = float(tumor_stats["mean_dose_gy"] / normal_stats["mean_dose_gy"])

        return {
            "dose_image": dose_image,
            "dose_array": dose_array,
            "mean_liver_dose_gy": float(mean_output_dose_gy),
            "median_liver_dose_gy": median_dose_gy,
            "max_liver_dose_gy": max_dose_gy,
            "min_liver_dose_gy": min_dose_gy,
            "p95_liver_dose_gy": p95_dose_gy,
            "lung_dose_gy": float(lung_dose_gy),
            "liver_volume_ml": float(total_volume_ml),
            "liver_mass_g": float(liver_mass_g),
            "net_activity_mbq": float(net_activity_mbq),
            "administered_activity_mbq": float(activity_mbq),
            "lung_shunt_percent": float(lung_shunt_fraction_percent),
            "rescale_factor": float(rescale_factor),
            "voxel_volume_ml": float(voxel_volume_ml),
            "v100_ml": v100,
            "v120_ml": v120,
            "max_input_value": max_input_value,
            "mean_input_value": float(mean_input_value),
            "target_labels": target_labels,
            "tumor_stats": tumor_stats,
            "normal_liver_stats": normal_stats,
            "tn_ratio_voxel": tn_ratio_voxel,
        }
