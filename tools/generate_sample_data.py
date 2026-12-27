"""Generate a small synthetic SPECT+mask NRRD pair for demo/testing."""
import numpy as np
import SimpleITK as sitk
from pathlib import Path

out = Path(__file__).resolve().parent.parent / "sample_data"
out.mkdir(exist_ok=True)

shape = (24, 64, 64)  # z,y,x
spacing = (4.0, 4.0, 4.0)
origin = (0.0, 0.0, 0.0)

# Synthetic "SPECT": background + hot liver-like sphere
spect = np.random.default_rng(42).normal(5, 2, size=shape).astype(np.float32)
spect = np.clip(spect, 0, None)
zc, yc, xc = 12, 32, 32
for z in range(shape[0]):
    for y in range(shape[1]):
        for x in range(shape[2]):
            d = ((z-zc)**2 + (y-yc)**2 + (x-xc)**2) ** 0.5
            if d < 10:
                spect[z, y, x] += 120.0 * (1 - d/10)
            # a small hotter lesion
            d2 = ((z-12)**2 + (y-28)**2 + (x-38)**2) ** 0.5
            if d2 < 4:
                spect[z, y, x] += 80.0

spect_img = sitk.GetImageFromArray(spect)
spect_img.SetSpacing(spacing)
spect_img.SetOrigin(origin)

# Mask: liver label=1, tumor label=2
mask = np.zeros(shape, dtype=np.uint8)
for z in range(shape[0]):
    for y in range(shape[1]):
        for x in range(shape[2]):
            d = ((z-zc)**2 + (y-yc)**2 + (x-xc)**2) ** 0.5
            if d < 10:
                mask[z, y, x] = 1
            d2 = ((z-12)**2 + (y-28)**2 + (x-38)**2) ** 0.5
            if d2 < 4:
                mask[z, y, x] = 2

mask_img = sitk.GetImageFromArray(mask)
mask_img.CopyInformation(spect_img)

sitk.WriteImage(spect_img, str(out / "sample_spect.nrrd"))
sitk.WriteImage(mask_img, str(out / "sample_mask.nrrd"))
print("wrote", out / "sample_spect.nrrd")
print("wrote", out / "sample_mask.nrrd")
