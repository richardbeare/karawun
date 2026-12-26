"""Make tests/Data/Tractography/rgb24_coronal.nii.gz, a tiny RGB24
Colour image for the RGB24 regression test.

Run once by hand: python tests/Data/make_rgb24_fixture.py
It needs nibabel, which is not a karawun dependency. SimpleITK can't
write RGB24 nifti files (it writes Colour images as vector niftis).

The image is 4 x 3 x 5 voxels (i, j, k) with spacing 1.5 x 2.0 x 1.5 mm,
so j is the odd one out and Karawun slices it coronally, along j.
The affine is axis aligned in RAS with the origin at (10, 20, 30) mm.
Each voxel's colour records its index: (10*i + 1, 10*j + 2, 10*k + 3).
"""
import os

import nibabel as nib
import numpy as np

RGB24 = np.dtype([('R', 'u1'), ('G', 'u1'), ('B', 'u1')])


def main():
    shape = (4, 3, 5)
    voxels = np.zeros(shape, dtype=RGB24)
    for i, j, k in np.ndindex(shape):
        voxels[i, j, k] = (10 * i + 1, 10 * j + 2, 10 * k + 3)

    affine = np.diag([1.5, 2.0, 1.5, 1.0])
    affine[0:3, 3] = [10.0, 20.0, 30.0]

    img = nib.Nifti1Image(voxels, affine)
    img.set_qform(affine, code=1)
    img.set_sform(affine, code=1)
    assert img.header.get_data_dtype() == RGB24

    out = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                       "Tractography", "rgb24_coronal.nii.gz")
    nib.save(img, out)
    print("Wrote " + out)


if __name__ == "__main__":
    main()
