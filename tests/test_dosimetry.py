import os
import tempfile
import unittest
import numpy as np
import SimpleITK as sitk

from app.backend.core.logic.dosimetry import DosimetryEngine


def make_sphere_spect(shape=(16, 32, 32), spacing=(4.0, 4.0, 4.0), radius=6, value=100.0):
    arr = np.zeros(shape, dtype=np.float32)
    zc, yc, xc = shape[0] // 2, shape[1] // 2, shape[2] // 2
    for z in range(shape[0]):
        for y in range(shape[1]):
            for x in range(shape[2]):
                if (z - zc) ** 2 + (y - yc) ** 2 + (x - xc) ** 2 < radius ** 2:
                    arr[z, y, x] = value
    img = sitk.GetImageFromArray(arr)
    img.SetSpacing(spacing)
    img.SetOrigin((0.0, 0.0, 0.0))
    return img, arr


class DosimetryEngineTests(unittest.TestCase):
    def test_uniform_sphere_dose(self):
        spect_img, spect_arr = make_sphere_spect()
        mask_arr = (spect_arr > 0).astype(np.uint8)
        mask_img = sitk.GetImageFromArray(mask_arr)
        mask_img.CopyInformation(spect_img)

        engine = DosimetryEngine()
        res = engine.calculate_dose(spect_img, mask_img, 1, 1500.0, 5.0)

        self.assertAlmostEqual(res['lung_dose_gy'], 3.72525, places=4)
        self.assertGreater(res['mean_liver_dose_gy'], 0)
        self.assertAlmostEqual(res['mean_liver_dose_gy'], res['max_liver_dose_gy'], places=3)
        self.assertAlmostEqual(res['mean_liver_dose_gy'], res['min_liver_dose_gy'], places=3)
        self.assertEqual(res['liver_volume_ml'], res['v100_ml'])
        self.assertEqual(res['net_activity_mbq'], 1425.0)

    def test_resamples_mismatched_mask(self):
        spect_img, spect_arr = make_sphere_spect(spacing=(4.0, 4.0, 4.0))
        mask_arr = (spect_arr > 0).astype(np.uint8)
        # Same physical extent but different sampling
        mask_img = sitk.GetImageFromArray(mask_arr)
        mask_img.SetSpacing((2.0, 2.0, 2.0))  # different spacing
        mask_img.SetOrigin((0.0, 0.0, 0.0))
        # Downsample mask array to match physical extent would be complex; instead
        # create a mask with same physical extent as spect but different voxel size
        phys_shape = (8, 16, 16)  # half voxels at half spacing = same physical size
        small = np.zeros(phys_shape, dtype=np.uint8)
        zc, yc, xc = phys_shape[0] // 2, phys_shape[1] // 2, phys_shape[2] // 2
        for z in range(phys_shape[0]):
            for y in range(phys_shape[1]):
                for x in range(phys_shape[2]):
                    if (z - zc) ** 2 + (y - yc) ** 2 + (x - xc) ** 2 < 3 ** 2:
                        small[z, y, x] = 1
        mask_img2 = sitk.GetImageFromArray(small)
        mask_img2.SetSpacing((8.0, 8.0, 8.0))  # coarser but same physical extent
        mask_img2.SetOrigin((0.0, 0.0, 0.0))

        engine = DosimetryEngine()
        res = engine.calculate_dose(spect_img, mask_img2, 1, 1500.0, 5.0)
        self.assertGreater(res['liver_volume_ml'], 0)
        self.assertGreater(res['mean_liver_dose_gy'], 0)

    def test_missing_label_raises(self):
        spect_img, spect_arr = make_sphere_spect()
        mask_arr = (spect_arr > 0).astype(np.uint8)
        mask_img = sitk.GetImageFromArray(mask_arr)
        mask_img.CopyInformation(spect_img)
        engine = DosimetryEngine()
        with self.assertRaises(ValueError) as ctx:
            engine.calculate_dose(spect_img, mask_img, 99, 1500.0, 5.0)
        self.assertIn('Available labels', str(ctx.exception))

    def test_zero_activity_raises(self):
        spect_img, spect_arr = make_sphere_spect()
        mask_arr = (spect_arr > 0).astype(np.uint8)
        mask_img = sitk.GetImageFromArray(mask_arr)
        mask_img.CopyInformation(spect_img)
        engine = DosimetryEngine()
        with self.assertRaises(ValueError):
            engine.calculate_dose(spect_img, mask_img, 1, 0.0, 5.0)

    def test_bad_shunt_raises(self):
        spect_img, spect_arr = make_sphere_spect()
        mask_arr = (spect_arr > 0).astype(np.uint8)
        mask_img = sitk.GetImageFromArray(mask_arr)
        mask_img.CopyInformation(spect_img)
        engine = DosimetryEngine()
        with self.assertRaises(ValueError):
            engine.calculate_dose(spect_img, mask_img, 1, 1500.0, 100.0)


if __name__ == '__main__':
    unittest.main()
