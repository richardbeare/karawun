# Copyright 2019 Murdoch Children's Research Institute,
# Melbourne, Australia
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#    http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import pytest
import uuid

from unittest import mock
import karawun
import time
import os
import hashlib
import json
import shutil
import subprocess
import sys
import numpy as np
import pydicom
import SimpleITK as sitk

import karawun.karawun
from pathlib import Path, PurePosixPath

# pytest tests/

# SHA-512 baselines (tests/Baseline/*.json) record the output of the
# test conversions, made with patched UID generation and local time.
# The test_create_baseline_sha* tests regenerate them: they are marked
# createbaseline and skipped unless --runcreatebaseline is given.
# To regenerate all the baselines:
# pytest --runcreatebaseline -k test_create_baseline tests/
# or one of them, e.g. the colour baseline:
# pytest --runcreatebaseline -k test_create_baseline_shaC tests/

# Patched timestamp and uuid functions
# for testing


def patchLocalTime(seconds=None):
    return time.struct_time((2019, 8, 1, 12, 5, 20, 0, 0, 0))


class UUIDClass:
    _uuidNum = 0

    def patchdcm_uuid(self):
        roottestuuid = uuid.UUID('8e35875e-b40c-11e9-b0fb-a4c3f0b51dd7')
        thisuuid = uuid.uuid5(roottestuuid, str(self._uuidNum))
        self._uuidNum = self._uuidNum + 1

        uid = '2.25.' + str(thisuuid.int)
        return uid


# sha512 generation tools
def get_sha512(file_path, blocksize=512*16):
    sha = hashlib.sha512()
    with open(file_path, "rb") as f:
        while True:
            chunk = f.read(blocksize)
            if not chunk:
                break
            sha.update(chunk)
    return sha.hexdigest()


def get_all_sha512(location):
    shadict = {}
    for root, subdirs, files in os.walk(location):
        if len(files) > 0:
            thesefiles = [os.path.join(root, f) for f in files]
            shalist = [get_sha512(f) for f in thesefiles]
            # Remove the location component
            relfiles = [os.path.relpath(f, location) for f in thesefiles]
            relfiles = [str(PurePosixPath(Path(f))) for f in relfiles]
            z = zip(relfiles, shalist)
            shadict.update(dict(z))

    return shadict


# test routines
def converter(targetd):
    test_data = os.path.join(
        os.path.dirname(os.path.abspath(__file__)), 'Data')
    t1dcm = os.path.join(test_data, "Dicom",
                         ("1.3.12.2.1107.5.2.43."
                          "167031.2019040213095021814319052.dcm"))
    MR = ['T1brain.nii.gz', 'FLAIRbrain.nii.gz',
          'FAbrain.nii.gz', 'FAbrain_reoriented.nii.gz']
    MR = [os.path.join(test_data, "Tractography", nii) for nii in MR]
    TCK = ['Left_PT_final.tck', 'Right_PT_final.tck']
    TCK = [os.path.join(test_data, "Tractography", tck) for tck in TCK]
    karawun.import_tractography_study(origdcm=t1dcm,
                                      niftifiles=MR,
                                      tckfiles=TCK,
                                      labelfiles=None,
                                      destdir=targetd)


# test routines
def label_converter(targetd):
    test_data = os.path.join(
        os.path.dirname(os.path.abspath(__file__)), 'Data')
    t1dcm = os.path.join(test_data, "Dicom",
                         ("1.3.12.2.1107.5.2.43."
                          "167031.2019040213095021814319052.dcm"))
    MR = ['T1brain.nii.gz', 'FLAIRbrain.nii.gz',
          'FAbrain.nii.gz']
    MR = [os.path.join(test_data, "Tractography", nii) for nii in MR]
    MR_LAB = ['words.nii.gz', 'globes.nii.gz']
    MR_LAB = [os.path.join(test_data, "Tractography", nii) for nii in MR_LAB]

    TCK = ['Left_PT_final.tck', 'Right_PT_final.tck']
    TCK = [os.path.join(test_data, "Tractography", tck) for tck in TCK]
    karawun.import_tractography_study(origdcm=t1dcm,
                                      niftifiles=MR,
                                      tckfiles=TCK,
                                      labelfiles=MR_LAB,
                                      destdir=targetd)


def label_converter_fail(targetd):
    # This should fail as there is no
    # image in the same space as the segmentation
    test_data = os.path.join(
        os.path.dirname(os.path.abspath(__file__)), 'Data')
    t1dcm = os.path.join(test_data, "Dicom",
                         ("1.3.12.2.1107.5.2.43."
                          "167031.2019040213095021814319052.dcm"))
    MR = ['FAbrain.nii.gz']
    MR = [os.path.join(test_data, "Tractography", nii) for nii in MR]
    MR_LAB = ['words.nii.gz', 'globes.nii.gz']
    MR_LAB = [os.path.join(test_data, "Tractography", nii) for nii in MR_LAB]

    TCK = ['Left_PT_final.tck', 'Right_PT_final.tck']
    TCK = [os.path.join(test_data, "Tractography", tck) for tck in TCK]
    karawun.import_tractography_study(origdcm=t1dcm,
                                      niftifiles=MR,
                                      tckfiles=TCK,
                                      labelfiles=MR_LAB,
                                      destdir=targetd)


@mock.patch('time.localtime', side_effect=patchLocalTime)
@mock.patch('karawun.karawun.dcm_uuid', side_effect=UUIDClass().patchdcm_uuid)
def test_conv1(dcm_uuid, localtime, tmp_path):
    baselineshaf = os.path.join(
        os.path.dirname(os.path.abspath(__file__)), 'Baseline',
        "image_sha512.json")

    assert os.path.exists(baselineshaf), \
        ("Missing json file - run pytest --runcreatebaseline"
         "-k 'not test_conv1'")
    print("Destination folder = " + str(tmp_path))
    converter(tmp_path)
    this_sha512 = get_all_sha512(tmp_path)
    f = open(baselineshaf)
    baselinesha = json.loads(f.read())
    f.close()
    assert baselinesha == this_sha512


@mock.patch('time.localtime', side_effect=patchLocalTime)
@mock.patch('karawun.karawun.dcm_uuid', side_effect=UUIDClass().patchdcm_uuid)
def test_conv2(dcm_uuid, localtime, tmp_path):
    baselineshaf = os.path.join(
        os.path.dirname(os.path.abspath(__file__)), 'Baseline',
        "seg_sha512.json")

    assert os.path.exists(baselineshaf), \
        ("Missing json file - run pytest --runcreatebaseline"
         "-k 'not test_conv1'")
    print("Destination folder = " + str(tmp_path))
    label_converter(tmp_path)
    this_sha512 = get_all_sha512(tmp_path)
    f = open(baselineshaf)
    baselinesha = json.loads(f.read())
    f.close()
    assert baselinesha == this_sha512


def test_conv3(tmp_path):
    with pytest.raises(Exception):
        label_converter_fail(tmp_path)


def mkSha(pth, jso):
    baselined = os.path.join(
        os.path.dirname(os.path.abspath(__file__)), 'Baseline')
    baseline_sha = get_all_sha512(pth)
    # save it (json to play more nicely with git)
    json_sha = json.dumps(baseline_sha)
    f = open(os.path.join(baselined, jso), "w")
    f.write(json_sha)
    f.close()


@pytest.mark.createbaseline
@mock.patch('time.localtime', side_effect=patchLocalTime)
@mock.patch('karawun.karawun.dcm_uuid', side_effect=UUIDClass().patchdcm_uuid)
def test_create_baseline_shaA(dcm_uuid, localtime, tmp_path):
    print("Creating baseline checksums for images+tractography")
    converter(tmp_path)
    mkSha(tmp_path, "image_sha512.json")


@pytest.mark.createbaseline
@mock.patch('time.localtime', side_effect=patchLocalTime)
@mock.patch('karawun.karawun.dcm_uuid', side_effect=UUIDClass().patchdcm_uuid)
def test_create_baseline_shaB(dcm_uuid, localtime, tmp_path):
    label_converter(tmp_path)
    mkSha(tmp_path, "seg_sha512.json")


# Colour images
TEMPLATE_DCM = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), 'Data', "Dicom",
    "1.3.12.2.1107.5.2.43.167031.2019040213095021814319052.dcm")
TRACTOGRAPHY = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), 'Data', "Tractography")
IMPORT_TRACTOGRAPHY_CLI = (
    "import sys; from karawun.commandline import "
    "import_tractography_cl; sys.exit(import_tractography_cl())")


def run_import_tractography_cli(args, timeout=None):
    """Run the importTractography command line in a subprocess"""
    return subprocess.run(
        [sys.executable, "-c", IMPORT_TRACTOGRAPHY_CLI] + args,
        capture_output=True, text=True, timeout=timeout)


def assert_no_output(outdir):
    assert not outdir.exists() or list(outdir.iterdir()) == []


@pytest.fixture
def vector_image_file(tmp_path):
    """A 3 component float image, such as a DEC map: not a Colour image"""
    vector = sitk.Image([8, 8, 8], sitk.sitkVectorFloat32, 3)
    vector_file = str(tmp_path / "dec_map.nii.gz")
    sitk.WriteImage(vector, vector_file)
    return vector_file


def colour_converter(targetd):
    MR = ['T1brain.nii.gz', 'T1brain_words.nii.gz']
    MR = [os.path.join(TRACTOGRAPHY, nii) for nii in MR]
    karawun.import_tractography_study(origdcm=TEMPLATE_DCM,
                                      niftifiles=MR,
                                      tckfiles=None,
                                      labelfiles=None,
                                      destdir=targetd)
    return MR


def read_series(folder):
    files = sorted(os.listdir(folder))
    return [pydicom.dcmread(os.path.join(folder, f)) for f in files]


def test_colour_image_becomes_colour_dicom_series(tmp_path):
    MR = colour_converter(tmp_path)
    reference = read_series(os.path.join(tmp_path, "T1brain"))
    colour = read_series(os.path.join(tmp_path, "T1brain_words"))

    assert len(colour) == len(reference)

    # Colour pixel encoding, as required for RGB dicom
    for ds in colour:
        assert ds.SamplesPerPixel == 3
        assert ds.PhotometricInterpretation == "RGB"
        assert ds.PlanarConfiguration == 0
        assert ds.BitsAllocated == 8
        assert ds.BitsStored == 8
        assert ds.HighBit == 7
        assert ds.PixelRepresentation == 0
        for absent in ["RescaleSlope", "RescaleIntercept", "RescaleType",
                       "WindowCenter", "WindowWidth",
                       "SmallestImagePixelValue",
                       "LargestImagePixelValue"]:
            assert absent not in ds, absent

    # Same study, frame of reference and geometry as the Reference image.
    # The two nifti files share voxel geometry, but their headers differ
    # in float precision, so compare within karawun's geometry matching
    # tolerance (as used to match label images to images)
    def same_geometry(a, b):
        np.testing.assert_allclose(np.array(a, dtype=float),
                                   np.array(b, dtype=float),
                                   rtol=0, atol=1e-4)

    for ref, col in zip(reference, colour):
        assert col.StudyInstanceUID == ref.StudyInstanceUID
        assert col.FrameOfReferenceUID == ref.FrameOfReferenceUID
        assert col.SeriesInstanceUID != ref.SeriesInstanceUID
        same_geometry(col.ImagePositionPatient, ref.ImagePositionPatient)
        same_geometry(col.ImageOrientationPatient,
                      ref.ImageOrientationPatient)
        same_geometry(col.PixelSpacing, ref.PixelSpacing)
        same_geometry([col.SliceThickness], [ref.SliceThickness])
        assert (col.Rows, col.Columns) == (ref.Rows, ref.Columns)

    # Pixel values are the unscaled RGB voxels of the nifti.
    # The test image is isotropic, so slices run along the smallest
    # dimension (x, sagittal): voxel array is indexed [z, y, x, rgb]
    voxels = sitk.GetArrayFromImage(sitk.ReadImage(MR[1]))
    assert voxels.shape[0:3] == (189, 282, 176)
    for idx in [0, 60, 88, 120, 175]:
        np.testing.assert_array_equal(colour[idx].pixel_array,
                                      voxels[:, :, idx, :])


@mock.patch('time.localtime', side_effect=patchLocalTime)
@mock.patch('karawun.karawun.dcm_uuid', side_effect=UUIDClass().patchdcm_uuid)
def test_conv_colour(dcm_uuid, localtime, tmp_path):
    baselineshaf = os.path.join(
        os.path.dirname(os.path.abspath(__file__)), 'Baseline',
        "colour_sha512.json")

    assert os.path.exists(baselineshaf), \
        ("Missing json file - run pytest --runcreatebaseline "
         "-k test_create_baseline_shaC")
    colour_converter(tmp_path)
    this_sha512 = get_all_sha512(tmp_path)
    with open(baselineshaf) as f:
        baselinesha = json.loads(f.read())
    assert baselinesha == this_sha512


@pytest.mark.createbaseline
@mock.patch('time.localtime', side_effect=patchLocalTime)
@mock.patch('karawun.karawun.dcm_uuid', side_effect=UUIDClass().patchdcm_uuid)
def test_create_baseline_shaC(dcm_uuid, localtime, tmp_path):
    colour_converter(tmp_path)
    mkSha(tmp_path, "colour_sha512.json")


def test_colour_reference_image_is_rejected_before_any_output(tmp_path):
    outdir = tmp_path / "out"
    MR = [os.path.join(TRACTOGRAPHY, nii) for nii in
          ['T1brain_words.nii.gz', 'T1brain.nii.gz']]
    with pytest.raises(karawun.karawun.ColourReferenceImage) as err:
        karawun.import_tractography_study(origdcm=TEMPLATE_DCM,
                                          niftifiles=MR,
                                          tckfiles=None,
                                          labelfiles=None,
                                          destdir=str(outdir))
    assert "T1brain_words.nii.gz" in str(err.value)
    assert_no_output(outdir)


def test_unsupported_multi_component_image_is_rejected_before_any_output(
        tmp_path, vector_image_file):
    outdir = tmp_path / "out"
    MR = [os.path.join(TRACTOGRAPHY, 'T1brain.nii.gz'), vector_image_file]
    with pytest.raises(
            karawun.karawun.UnsupportedMultiComponentImage) as err:
        karawun.import_tractography_study(origdcm=TEMPLATE_DCM,
                                          niftifiles=MR,
                                          tckfiles=None,
                                          labelfiles=None,
                                          destdir=str(outdir))
    message = str(err.value)
    assert "dec_map.nii.gz" in message
    assert "32-bit float" in message
    assert_no_output(outdir)


def test_cli_reports_colour_reference_image_without_traceback(tmp_path):
    MR = [os.path.join(TRACTOGRAPHY, nii) for nii in
          ['T1brain_words.nii.gz', 'T1brain.nii.gz']]
    result = run_import_tractography_cli(
        ["-d", TEMPLATE_DCM, "-o", str(tmp_path / "out"), "-n"] + MR)
    assert result.returncode != 0
    assert "Reference image" in result.stdout
    assert "T1brain_words.nii.gz" in result.stdout
    assert "Traceback" not in result.stdout + result.stderr


def test_label_image_can_match_a_colour_image(tmp_path):
    # words.nii.gz matches only the geometry of T1brain_words;
    # FAbrain (the Reference image) has a different geometry
    MR = [os.path.join(TRACTOGRAPHY, nii) for nii in
          ['FAbrain.nii.gz', 'T1brain_words.nii.gz']]
    LAB = [os.path.join(TRACTOGRAPHY, 'words.nii.gz')]
    karawun.import_tractography_study(origdcm=TEMPLATE_DCM,
                                      niftifiles=MR,
                                      tckfiles=None,
                                      labelfiles=LAB,
                                      destdir=str(tmp_path))
    colour = read_series(os.path.join(tmp_path, "T1brain_words"))
    seg = pydicom.dcmread(os.path.join(tmp_path, "words", "LB.dcm"))

    referenced = seg.ReferencedSeriesSequence[0]
    assert referenced.SeriesInstanceUID == colour[0].SeriesInstanceUID
    assert ([r.ReferencedSOPInstanceUID
             for r in referenced.ReferencedInstanceSequence] ==
            [c.SOPInstanceUID for c in colour])
    assert seg.FrameOfReferenceUID == colour[0].FrameOfReferenceUID
    assert seg.SamplesPerPixel == 1
    assert seg.PhotometricInterpretation == "MONOCHROME2"


def convert_reference_only(outdir):
    karawun.import_tractography_study(
        origdcm=TEMPLATE_DCM,
        niftifiles=[os.path.join(TRACTOGRAPHY, 'T1brain.nii.gz')],
        tckfiles=None, labelfiles=None, destdir=str(outdir))
    return read_series(os.path.join(outdir, "T1brain"))


def test_colour_image_can_be_appended_to_a_study(tmp_path):
    existing = convert_reference_only(tmp_path / "study")
    karawun.karawun.append_imaging_study(
        origdcmfolder=str(tmp_path / "study" / "T1brain"),
        niftifiles=[os.path.join(TRACTOGRAPHY, 'T1brain_words.nii.gz')],
        studystart=5, destdir=str(tmp_path / "appended"))
    colour = read_series(os.path.join(tmp_path, "appended", "T1brain_words"))

    assert len(colour) == len(existing)
    for ds in colour:
        assert ds.SamplesPerPixel == 3
        assert ds.PhotometricInterpretation == "RGB"
        assert ds.BitsAllocated == 8
        assert "RescaleSlope" not in ds
        assert ds.StudyInstanceUID == existing[0].StudyInstanceUID
        assert ds.FrameOfReferenceUID == existing[0].FrameOfReferenceUID
        assert ds.SeriesInstanceUID != existing[0].SeriesInstanceUID


def test_unsupported_multi_component_image_is_not_appended(
        tmp_path, vector_image_file):
    convert_reference_only(tmp_path / "study")

    appended = tmp_path / "appended"
    with pytest.raises(
            karawun.karawun.UnsupportedMultiComponentImage) as err:
        karawun.karawun.append_imaging_study(
            origdcmfolder=str(tmp_path / "study" / "T1brain"),
            niftifiles=[vector_image_file], studystart=5,
            destdir=str(appended))
    assert "dec_map.nii.gz" in str(err.value)
    assert_no_output(appended)


def test_greyscale_image_appended_from_colour_series_stays_greyscale(
        tmp_path):
    colour_converter(tmp_path / "study")
    karawun.karawun.append_imaging_study(
        origdcmfolder=str(tmp_path / "study" / "T1brain_words"),
        niftifiles=[os.path.join(TRACTOGRAPHY, 'FAbrain.nii.gz')],
        studystart=5, destdir=str(tmp_path / "appended"))
    grey = read_series(os.path.join(tmp_path, "appended", "FAbrain"))

    for ds in grey:
        assert ds.SamplesPerPixel == 1
        assert ds.PhotometricInterpretation == "MONOCHROME2"
        assert ds.BitsAllocated == 16
        assert ds.BitsStored == 16
        assert ds.PixelRepresentation == 0
        assert "PlanarConfiguration" not in ds
        assert "RescaleSlope" in ds


def test_cli_help_explains_colour_images_and_reference_image():
    result = run_import_tractography_cli(["--help"])
    assert result.returncode == 0
    help_text = " ".join(result.stdout.split()).lower()
    assert "colour" in help_text
    assert "reference image" in help_text
    assert "greyscale" in help_text


def test_rgb24_colour_image_sliced_coronally_becomes_colour_series(
        tmp_path):
    # rgb24_coronal.nii.gz (see tests/Data/make_rgb24_fixture.py) is a
    # 4 x 3 x 5 RGB24 nifti, spacing 1.5 x 2.0 x 1.5 mm, axis aligned in
    # RAS with origin (10, 20, 30) mm. Voxel (i, j, k) has colour
    # (10i + 1, 10j + 2, 10k + 3). The odd spacing is along j, so the
    # slices are coronal: one per j, with rows along k and columns along i.
    MR = [os.path.join(TRACTOGRAPHY, nii) for nii in
          ['T1brain.nii.gz', 'rgb24_coronal.nii.gz']]
    karawun.import_tractography_study(origdcm=TEMPLATE_DCM,
                                      niftifiles=MR,
                                      tckfiles=None,
                                      labelfiles=None,
                                      destdir=str(tmp_path))
    colour = read_series(os.path.join(tmp_path, "rgb24_coronal"))

    assert len(colour) == 3
    for ds in colour:
        assert ds.SamplesPerPixel == 3
        assert ds.PhotometricInterpretation == "RGB"
        assert ds.PlanarConfiguration == 0
        assert ds.BitsAllocated == 8
        assert ds.BitsStored == 8
        assert "RescaleSlope" not in ds
        assert (ds.Rows, ds.Columns) == (5, 4)
        # LPS: i runs right to left (-x), k runs foot to head (+z)
        np.testing.assert_allclose(ds.ImageOrientationPatient,
                                   [-1, 0, 0, 0, 0, 1])
        np.testing.assert_allclose(ds.PixelSpacing, [1.5, 1.5])
        assert float(ds.SliceThickness) == 2.0

    # Slice j starts at voxel (0, j, 0): RAS (10, 20 + 2j, 30) mm
    for j, ds in enumerate(colour):
        assert ds.InstanceNumber == j + 1
        np.testing.assert_allclose(ds.ImagePositionPatient,
                                   [-10, -20 - 2 * j, 30])

    # pixel_array is indexed [row = k, column = i, rgb]
    np.testing.assert_array_equal(colour[0].pixel_array[4, 0], [1, 2, 43])
    np.testing.assert_array_equal(colour[1].pixel_array[3, 2], [21, 12, 33])
    np.testing.assert_array_equal(colour[2].pixel_array[0, 3], [31, 22, 3])


# workupToDicom: standard DICOM objects
TRACTOGRAPHY_RESULTS_STORAGE = "1.2.840.10008.5.1.4.1.1.66.6"


@pytest.fixture(scope="module")
def workup_output(tmp_path_factory):
    """T1brain and Left_PT_final.tck converted by workup_to_dicom_study"""
    outdir = tmp_path_factory.mktemp("workup")
    karawun.workup_to_dicom_study(
        origdcm=TEMPLATE_DCM,
        niftifiles=[os.path.join(TRACTOGRAPHY, 'T1brain.nii.gz')],
        tckfiles=[os.path.join(TRACTOGRAPHY, 'Left_PT_final.tck')],
        labelfiles=None,
        destdir=str(outdir))
    return outdir


def test_tract_becomes_tractography_results_overlaying_the_images(
        workup_output):
    tract = pydicom.dcmread(
        os.path.join(workup_output, "Left_PT_final", "TR_00.dcm"))
    image = read_series(os.path.join(workup_output, "T1brain"))[0]

    assert tract.SOPClassUID == TRACTOGRAPHY_RESULTS_STORAGE
    assert (tract.file_meta.MediaStorageSOPClassUID ==
            TRACTOGRAPHY_RESULTS_STORAGE)
    assert tract.Modality == "MR"
    assert len(tract.TrackSetSequence) == 1
    assert tract.FrameOfReferenceUID == image.FrameOfReferenceUID
    assert tract.StudyInstanceUID == image.StudyInstanceUID
    assert tract.PatientID == image.PatientID
    assert tract.PatientName == image.PatientName
    assert tract.SeriesInstanceUID != image.SeriesInstanceUID


def test_streamlines_are_stored_in_order_as_lps_points(workup_output):
    tract = pydicom.dcmread(
        os.path.join(workup_output, "Left_PT_final", "TR_00.dcm"))
    tracks = tract.TrackSetSequence[0].TrackSequence
    streamlines = karawun.load_trackfile(
        os.path.join(TRACTOGRAPHY, 'Left_PT_final.tck'))['tracks']

    def points(track):
        return np.frombuffer(track.PointCoordinatesData,
                             dtype='<f4').reshape(-1, 3)

    # The first point of the file, read from its bytes, is
    # RAS (-5.9215746, 14.399589, -58.147938): LPS negates x and y
    np.testing.assert_array_equal(
        points(tracks[0])[0],
        np.array([5.9215746, -14.399589, -58.147938], dtype='<f4'))

    assert len(tracks) == len(streamlines) == 4989
    lps = np.array([-1, -1, 1])
    for track, streamline in zip(tracks, streamlines):
        np.testing.assert_array_equal(
            points(track),
            (streamline.T * lps).astype('<f4'))


def code(item):
    return (item.CodeValue, item.CodingSchemeDesignator, item.CodeMeaning)


def test_ifod2_tract_is_coded_probabilistic_spherical_deconvolution(
        workup_output):
    tract = pydicom.dcmread(
        os.path.join(workup_output, "Left_PT_final", "TR_00.dcm"))
    trackset = tract.TrackSetSequence[0]

    # Left_PT_final.tck header: method iFOD2,
    # mrtrix_version 3.0_RC3-166-gcac05b6f
    algorithm = trackset.TrackingAlgorithmIdentificationSequence
    assert len(algorithm) == 1
    assert ([code(c) for c in algorithm[0].AlgorithmFamilyCodeSequence] ==
            [("113212", "DCM", "Probabilistic")])
    assert algorithm[0].AlgorithmName == "iFOD2"
    assert algorithm[0].AlgorithmVersion == "3.0_RC3-166-gcac05b6f"
    assert ([code(c) for c in trackset.DiffusionModelCodeSequence] ==
            [("113238", "DCM", "Spherical Deconvolution")])

    anatomy = trackset.TrackSetAnatomicalTypeCodeSequence
    assert ([code(c) for c in anatomy] ==
            [("389080008", "SCT",
              "White matter of brain and spinal cord")])
    assert "AnatomicRegionModifierSequence" not in anatomy[0]
    assert "PrimaryAnatomicStructureModifierSequence" not in anatomy[0]


def test_tract_follows_the_images_in_series_order_without_references(
        workup_output):
    tract = pydicom.dcmread(
        os.path.join(workup_output, "Left_PT_final", "TR_00.dcm"))
    image = read_series(os.path.join(workup_output, "T1brain"))[0]

    # As importTractography numbers them: images 1, 2, ... and the
    # n'th Tract (from 0) after k images is 777 + n + k + 10
    assert image.SeriesNumber == 1
    assert tract.SeriesNumber == 788
    assert tract.SeriesDescription == "Left_PT_final"
    # Tracts are made from .tck files, not from dicom images, so the
    # Type 1C Referenced Instance Sequence must be absent
    assert "ReferencedInstanceSequence" not in tract
    assert "ReferencedSeriesSequence" not in tract


def dciodvfy_errors(dcmfile):
    """Error lines dciodvfy reports for a dicom file"""
    result = subprocess.run(["dciodvfy", "-new", str(dcmfile)],
                            capture_output=True, text=True)
    report = (result.stdout + result.stderr).splitlines()
    return [line for line in report if line.startswith("Error")]


@pytest.mark.skipif(shutil.which("dciodvfy") is None,
                    reason="dciodvfy (dicom3tools) is not installed")
def test_tractography_results_conforms_to_the_standard(workup_output):
    tract = os.path.join(workup_output, "Left_PT_final", "TR_00.dcm")
    assert dciodvfy_errors(tract) == []


def test_workup_rejects_colour_reference_image_before_any_output(tmp_path):
    outdir = tmp_path / "out"
    with pytest.raises(karawun.karawun.ColourReferenceImage):
        karawun.workup_to_dicom_study(
            origdcm=TEMPLATE_DCM,
            niftifiles=[os.path.join(TRACTOGRAPHY, nii) for nii in
                        ['T1brain_words.nii.gz', 'T1brain.nii.gz']],
            tckfiles=[os.path.join(TRACTOGRAPHY, 'Left_PT_final.tck')],
            labelfiles=None,
            destdir=str(outdir))
    assert_no_output(outdir)


def test_workup_rejects_unmatched_label_image_before_any_output(tmp_path):
    # words.nii.gz matches T1brain_words' geometry, not FAbrain's
    outdir = tmp_path / "out"
    with pytest.raises(karawun.RawToLabelImMismatch):
        karawun.workup_to_dicom_study(
            origdcm=TEMPLATE_DCM,
            niftifiles=[os.path.join(TRACTOGRAPHY, 'FAbrain.nii.gz')],
            tckfiles=[os.path.join(TRACTOGRAPHY, 'Left_PT_final.tck')],
            labelfiles=[os.path.join(TRACTOGRAPHY, 'words.nii.gz')],
            destdir=str(outdir))
    assert_no_output(outdir)


def test_workup_writes_label_image_matching_a_colour_image(tmp_path):
    karawun.workup_to_dicom_study(
        origdcm=TEMPLATE_DCM,
        niftifiles=[os.path.join(TRACTOGRAPHY, nii) for nii in
                    ['FAbrain.nii.gz', 'T1brain_words.nii.gz']],
        tckfiles=None,
        labelfiles=[os.path.join(TRACTOGRAPHY, 'words.nii.gz')],
        destdir=str(tmp_path))
    colour = read_series(os.path.join(tmp_path, "T1brain_words"))
    seg = pydicom.dcmread(os.path.join(tmp_path, "words", "LB.dcm"))
    assert (seg.ReferencedSeriesSequence[0].SeriesInstanceUID ==
            colour[0].SeriesInstanceUID)


WORKUP_TO_DICOM_CLI = (
    "import sys; from karawun.commandline import "
    "workup_to_dicom_cl; sys.exit(workup_to_dicom_cl())")


def run_workup_to_dicom_cli(args):
    """Run the workupToDicom command line in a subprocess"""
    return subprocess.run(
        [sys.executable, "-c", WORKUP_TO_DICOM_CLI] + args,
        capture_output=True, text=True)


def test_workup_to_dicom_cli_converts_images_and_tracts(tmp_path):
    outdir = tmp_path / "out"
    result = run_workup_to_dicom_cli(
        ["-d", TEMPLATE_DCM, "-o", str(outdir),
         "-n", os.path.join(TRACTOGRAPHY, 'T1brain.nii.gz'),
         "-t", os.path.join(TRACTOGRAPHY, 'Left_PT_final.tck')])
    assert result.returncode == 0, result.stdout + result.stderr
    tract = pydicom.dcmread(outdir / "Left_PT_final" / "TR_00.dcm")
    assert tract.SOPClassUID == TRACTOGRAPHY_RESULTS_STORAGE
    assert len(list((outdir / "T1brain").iterdir())) > 0


def test_workup_to_dicom_cli_reports_errors_without_traceback(tmp_path):
    result = run_workup_to_dicom_cli(
        ["-d", TEMPLATE_DCM, "-o", str(tmp_path / "out"), "-n"] +
        [os.path.join(TRACTOGRAPHY, nii) for nii in
         ['T1brain_words.nii.gz', 'T1brain.nii.gz']])
    assert result.returncode != 0
    assert "Reference image" in result.stdout
    assert len(result.stdout.strip().splitlines()) == 1
    assert "Traceback" not in result.stdout + result.stderr


def write_tck(path, method, mrtrix_version="3.0.4",
              streamlines=([[0, 0, 0], [1, 2, 3]],),
              first_line="mrtrix tracks", datatype="Float32LE",
              file_line=True, end=True, truncate=0):
    """
    Write a tiny mrtrix .tck file byte by byte, following the mrtrix
    format: a text header ending in END, then float32 x, y, z points,
    a NaN triple after each streamline and an Inf triple at the end.
    :param method: the header's method, or None to leave it out
    :param mrtrix_version: the header's mrtrix_version, or None
    :param first_line: the magic first line
    :param datatype: the header's datatype, or None to leave it out
    :param file_line: whether to write the "file: . <offset>" line
    :param end: whether to end the header with END (if not, the file
        stops after the header)
    :param truncate: number of bytes to cut from the end of the file
    """
    header = [first_line]
    if method is not None:
        header.append("method: " + method)
    if mrtrix_version is not None:
        header.append("mrtrix_version: " + mrtrix_version)
    if datatype is not None:
        header.append("datatype: " + datatype)
    header.append("count: " + str(len(streamlines)))
    text = "\n".join(header) + "\n"
    if not end:
        with open(path, "wb") as f:
            f.write(text.encode())
        return str(path)
    # The data starts after "file: . <offset>\nEND\n"; pad to a
    # fixed width so the offset doesn't change its own length
    if file_line:
        offset = len(text) + len("file: . 0000\nEND\n")
        text += "file: . {:04d}\n".format(offset)
    text += "END\n"
    data = []
    for streamline in streamlines:
        data += [p for point in streamline for p in point]
        data += [np.nan] * 3
    data += [np.inf] * 3
    content = text.encode() + np.array(data, dtype='<f4').tobytes()
    with open(path, "wb") as f:
        f.write(content[:len(content) - truncate])
    return str(path)


def convert_workup_tracts(outdir, tckfiles):
    karawun.workup_to_dicom_study(
        origdcm=TEMPLATE_DCM,
        niftifiles=[os.path.join(TRACTOGRAPHY, 'T1brain.nii.gz')],
        tckfiles=tckfiles, labelfiles=None, destdir=str(outdir))


@pytest.mark.parametrize("method, family, model", [
    ("iFOD1", ("113212", "DCM", "Probabilistic"),
     ("113238", "DCM", "Spherical Deconvolution")),
    ("SD_STREAM", ("113211", "DCM", "Deterministic"),
     ("113238", "DCM", "Spherical Deconvolution")),
    ("Tensor_Det", ("113211", "DCM", "Deterministic"),
     ("113231", "DCM", "Single Tensor")),
    ("Tensor_Prob", ("113212", "DCM", "Probabilistic"),
     ("113231", "DCM", "Single Tensor")),
])
def test_tracking_method_is_coded_from_the_tck_header(
        tmp_path, method, family, model):
    tck = write_tck(tmp_path / "tract.tck", method, mrtrix_version="3.0.4")
    convert_workup_tracts(tmp_path / "out", [tck])
    trackset = pydicom.dcmread(
        tmp_path / "out" / "tract" / "TR_00.dcm").TrackSetSequence[0]

    algorithm = trackset.TrackingAlgorithmIdentificationSequence[0]
    assert ([code(c) for c in algorithm.AlgorithmFamilyCodeSequence] ==
            [family])
    assert algorithm.AlgorithmName == method
    assert algorithm.AlgorithmVersion == "3.0.4"
    assert ([code(c) for c in trackset.DiffusionModelCodeSequence] ==
            [model])


@pytest.mark.parametrize("method", ["FACT", None])
def test_unknown_or_missing_tracking_method_is_rejected_before_any_output(
        tmp_path, method):
    good = write_tck(tmp_path / "good.tck", "iFOD2")
    bad = write_tck(tmp_path / "mystery.tck", method)
    outdir = tmp_path / "out"
    with pytest.raises(karawun.UnknownTrackingMethod) as err:
        convert_workup_tracts(outdir, [good, bad])
    assert "mystery.tck" in str(err.value)
    assert_no_output(outdir)


def test_workup_to_dicom_cli_reports_unknown_tracking_method_in_one_line(
        tmp_path):
    bad = write_tck(tmp_path / "mystery.tck", "FACT")
    result = run_workup_to_dicom_cli(
        ["-d", TEMPLATE_DCM, "-o", str(tmp_path / "out"),
         "-n", os.path.join(TRACTOGRAPHY, 'T1brain.nii.gz'), "-t", bad])
    assert result.returncode != 0
    assert len(result.stdout.strip().splitlines()) == 1
    assert "mystery.tck" in result.stdout
    assert "FACT" in result.stdout
    assert "Traceback" not in result.stdout + result.stderr


def test_each_tract_file_becomes_its_own_labelled_object_in_order(tmp_path):
    convert_workup_tracts(
        tmp_path, [os.path.join(TRACTOGRAPHY, tck) for tck in
                   ['Left_PT_final.tck', 'Right_PT_final.tck']])
    tracts = [pydicom.dcmread(tmp_path / name / "TR_00.dcm")
              for name in ["Left_PT_final", "Right_PT_final"]]

    assert [t.TrackSetSequence[0].TrackSetLabel for t in tracts] == \
        ["Left_PT_final", "Right_PT_final"]
    assert [len(t.TrackSetSequence) for t in tracts] == [1, 1]
    # one image, so the tracts are series 777 + 0 + 1 + 10 and 789
    assert [t.SeriesNumber for t in tracts] == [788, 789]
    assert tracts[0].SeriesInstanceUID != tracts[1].SeriesInstanceUID
    assert tracts[0].SOPInstanceUID != tracts[1].SOPInstanceUID


def test_tracts_are_coloured_from_the_palette_in_input_order(tmp_path):
    # 31 tracts: one more than the 30 colours of the palette
    names = ["tract{:02d}".format(n) for n in range(31)]
    tcks = [write_tck(tmp_path / (name + ".tck"), "iFOD2")
            for name in names]
    convert_workup_tracts(tmp_path / "out", tcks)
    colours = [list(pydicom.dcmread(tmp_path / "out" / name / "TR_00.dcm")
                    .TrackSetSequence[0].RecommendedDisplayCIELabValue)
               for name in names]

    # Coloured as label values 1, 2, ... are: the palette's red, then
    # green (DICOM scaled CIELab), never the black background colour
    assert colours[0] == [39787, 48960, 41834]
    assert colours[1] == [53754, 16129, 47467]
    assert [0, 32896, 32896] not in colours
    # The 30th tract takes the palette's last colour, as do later ones
    assert colours[29] == [33569, 43789, 38212]
    assert colours[30] == colours[29]
    assert colours[28] != colours[29]


# Multiframe images
ENHANCED_MR_IMAGE_STORAGE = "1.2.840.10008.5.1.4.1.1.4.1"
# Slices along: x (isotropic, fewest slices), z, and file axis 1
GREYSCALE_IMAGES = ['T1brain', 'FAbrain', 'FAbrain_reoriented']


def convert_workup_images(outdir, multiframe):
    karawun.workup_to_dicom_study(
        origdcm=TEMPLATE_DCM,
        niftifiles=[os.path.join(TRACTOGRAPHY, name + '.nii.gz')
                    for name in GREYSCALE_IMAGES],
        tckfiles=None, labelfiles=None, destdir=str(outdir),
        multiframe=multiframe)
    return outdir


@pytest.fixture(scope="module")
def single_frame_images(tmp_path_factory):
    return convert_workup_images(tmp_path_factory.mktemp("single"), False)


@pytest.fixture(scope="module")
def multiframe_images(tmp_path_factory):
    return convert_workup_images(tmp_path_factory.mktemp("multi"), True)


@pytest.mark.parametrize("name", GREYSCALE_IMAGES)
def test_greyscale_image_becomes_one_enhanced_mr_file(
        single_frame_images, multiframe_images, name):
    assert os.listdir(multiframe_images / name) == ["MF.dcm"]
    mf = pydicom.dcmread(multiframe_images / name / "MF.dcm")
    slices = read_series(single_frame_images / name)

    assert mf.SOPClassUID == ENHANCED_MR_IMAGE_STORAGE
    assert mf.file_meta.MediaStorageSOPClassUID == ENHANCED_MR_IMAGE_STORAGE
    assert mf.Modality == "MR"
    assert mf.ImageType[0] == "DERIVED"
    assert mf.SamplesPerPixel == 1
    assert mf.PhotometricInterpretation == "MONOCHROME2"
    assert (mf.BitsAllocated, mf.BitsStored, mf.HighBit) == (16, 16, 15)
    assert mf.PixelRepresentation == 0
    assert mf.NumberOfFrames == len(slices)
    assert (mf.Rows, mf.Columns) == (slices[0].Rows, slices[0].Columns)
    # Same series and frame of reference as the single-frame form
    assert mf.SeriesNumber == slices[0].SeriesNumber
    assert mf.SeriesDescription == name
    assert mf.FrameOfReferenceUID
    reference = pydicom.dcmread(multiframe_images / "T1brain" / "MF.dcm")
    assert mf.FrameOfReferenceUID == reference.FrameOfReferenceUID
    assert mf.StudyInstanceUID == reference.StudyInstanceUID


def floats(values):
    return [float(v) for v in values]


@pytest.mark.parametrize("name", GREYSCALE_IMAGES)
def test_multiframe_geometry_matches_the_single_frame_slices(
        single_frame_images, multiframe_images, name):
    mf = pydicom.dcmread(multiframe_images / name / "MF.dcm")
    slices = read_series(single_frame_images / name)

    shared = mf.SharedFunctionalGroupsSequence[0]
    orientation = shared.PlaneOrientationSequence[0]
    measures = shared.PixelMeasuresSequence[0]
    for ds in slices:
        assert (floats(orientation.ImageOrientationPatient) ==
                floats(ds.ImageOrientationPatient))
        assert floats(measures.PixelSpacing) == floats(ds.PixelSpacing)
        assert float(measures.SliceThickness) == float(ds.SliceThickness)

    frames = mf.PerFrameFunctionalGroupsSequence
    assert len(frames) == len(slices)
    for frame, ds in zip(frames, slices):
        assert (floats(frame.PlanePositionSequence[0].ImagePositionPatient)
                == floats(ds.ImagePositionPatient))


@pytest.mark.parametrize("name", GREYSCALE_IMAGES)
def test_multiframe_pixels_and_rescale_match_the_single_frame_slices(
        single_frame_images, multiframe_images, name):
    mf = pydicom.dcmread(multiframe_images / name / "MF.dcm")
    slices = read_series(single_frame_images / name)

    frames = mf.pixel_array
    assert frames.shape[0] == len(slices)
    for frame, ds in zip(frames, slices):
        np.testing.assert_array_equal(frame, ds.pixel_array)

    rescale = (mf.SharedFunctionalGroupsSequence[0]
               .PixelValueTransformationSequence[0])
    assert float(rescale.RescaleSlope) == float(slices[0].RescaleSlope)
    assert (float(rescale.RescaleIntercept) ==
            float(slices[0].RescaleIntercept))
    assert rescale.RescaleType == slices[0].RescaleType


def test_multiframe_image_describes_brain_frames(multiframe_images):
    mf = pydicom.dcmread(multiframe_images / "FAbrain" / "MF.dcm")
    shared = mf.SharedFunctionalGroupsSequence[0]

    anatomy = shared.FrameAnatomySequence[0]
    assert ([code(c) for c in anatomy.AnatomicRegionSequence] ==
            [("12738006", "SCT", "Brain")])
    assert anatomy.FrameLaterality == "B"
    frame_type = shared.MRImageFrameTypeSequence[0]
    assert frame_type.FrameType[0] == "DERIVED"
    assert frame_type.PixelPresentation == "MONOCHROME"

    # Frames are ordered by their in-stack position, 1, 2, ...
    contents = [frame.FrameContentSequence[0]
                for frame in mf.PerFrameFunctionalGroupsSequence]
    assert ([c.InStackPositionNumber for c in contents] ==
            list(range(1, mf.NumberOfFrames + 1)))
    assert len(mf.DimensionOrganizationSequence) == 1
    assert len(mf.DimensionIndexSequence) > 0
    assert mf.Manufacturer and mf.ManufacturerModelName
    assert mf.DeviceSerialNumber and mf.SoftwareVersions


@pytest.mark.skipif(shutil.which("dciodvfy") is None,
                    reason="dciodvfy (dicom3tools) is not installed")
@pytest.mark.parametrize("name", GREYSCALE_IMAGES)
def test_enhanced_mr_image_conforms_to_the_standard(multiframe_images, name):
    assert dciodvfy_errors(multiframe_images / name / "MF.dcm") == []


def test_workup_to_dicom_cli_multiframe_flag_writes_multiframe_images(
        tmp_path):
    outdir = tmp_path / "out"
    result = run_workup_to_dicom_cli(
        ["-d", TEMPLATE_DCM, "-o", str(outdir), "--multiframe",
         "-n", os.path.join(TRACTOGRAPHY, 'FAbrain.nii.gz')])
    assert result.returncode == 0, result.stdout + result.stderr
    assert os.listdir(outdir / "FAbrain") == ["MF.dcm"]


ENHANCED_MR_COLOR_IMAGE_STORAGE = "1.2.840.10008.5.1.4.1.1.4.3"
# Greyscale and Colour images mixed, after the greyscale Reference image
MIXED_IMAGES = ['T1brain', 'FAbrain', 'T1brain_words', 'rgb24_coronal']
COLOUR_IMAGES = ['T1brain_words', 'rgb24_coronal']


def convert_mixed_images(outdir, multiframe):
    karawun.workup_to_dicom_study(
        origdcm=TEMPLATE_DCM,
        niftifiles=[os.path.join(TRACTOGRAPHY, name + '.nii.gz')
                    for name in MIXED_IMAGES],
        tckfiles=None, labelfiles=None, destdir=str(outdir),
        multiframe=multiframe)
    return outdir


@pytest.fixture(scope="module")
def single_frame_mixed(tmp_path_factory):
    return convert_mixed_images(tmp_path_factory.mktemp("single_mixed"),
                                False)


@pytest.fixture(scope="module")
def multiframe_mixed(tmp_path_factory):
    return convert_mixed_images(tmp_path_factory.mktemp("multi_mixed"), True)


@pytest.mark.parametrize("name", COLOUR_IMAGES)
def test_colour_image_becomes_one_enhanced_mr_color_file(
        single_frame_mixed, multiframe_mixed, name):
    assert os.listdir(multiframe_mixed / name) == ["MF.dcm"]
    mf = pydicom.dcmread(multiframe_mixed / name / "MF.dcm")
    slices = read_series(single_frame_mixed / name)

    assert mf.SOPClassUID == ENHANCED_MR_COLOR_IMAGE_STORAGE
    assert (mf.file_meta.MediaStorageSOPClassUID ==
            ENHANCED_MR_COLOR_IMAGE_STORAGE)
    assert mf.ImageType[0] == "DERIVED"
    assert mf.SamplesPerPixel == 3
    assert mf.PhotometricInterpretation == "RGB"
    assert mf.PlanarConfiguration == 0
    assert (mf.BitsAllocated, mf.BitsStored, mf.HighBit) == (8, 8, 7)
    assert mf.PixelRepresentation == 0
    shared = mf.SharedFunctionalGroupsSequence[0]
    assert "PixelValueTransformationSequence" not in shared
    # TRUE_COLOR: RGB pixels (COLOR would mean a supplemental palette)
    assert (shared.MRImageFrameTypeSequence[0].PixelPresentation ==
            "TRUE_COLOR")
    assert mf.NumberOfFrames == len(slices)
    assert mf.SeriesNumber == slices[0].SeriesNumber


@pytest.mark.parametrize("name", COLOUR_IMAGES)
def test_colour_multiframe_geometry_matches_the_single_frame_slices(
        single_frame_mixed, multiframe_mixed, name):
    mf = pydicom.dcmread(multiframe_mixed / name / "MF.dcm")
    slices = read_series(single_frame_mixed / name)

    shared = mf.SharedFunctionalGroupsSequence[0]
    assert (floats(shared.PlaneOrientationSequence[0]
                   .ImageOrientationPatient) ==
            floats(slices[0].ImageOrientationPatient))
    assert (floats(shared.PixelMeasuresSequence[0].PixelSpacing) ==
            floats(slices[0].PixelSpacing))
    assert (float(shared.PixelMeasuresSequence[0].SliceThickness) ==
            float(slices[0].SliceThickness))
    frames = mf.PerFrameFunctionalGroupsSequence
    assert len(frames) == len(slices)
    for frame, ds in zip(frames, slices):
        assert (floats(frame.PlanePositionSequence[0].ImagePositionPatient)
                == floats(ds.ImagePositionPatient))
    assert (mf.Rows, mf.Columns) == (slices[0].Rows, slices[0].Columns)


def test_colour_multiframe_pixels_are_the_nifti_voxels(multiframe_mixed):
    # T1brain_words is isotropic, so frames run along x (sagittal):
    # its voxel array is indexed [z, y, x, rgb]
    mf = pydicom.dcmread(multiframe_mixed / "T1brain_words" / "MF.dcm")
    voxels = sitk.GetArrayFromImage(sitk.ReadImage(
        os.path.join(TRACTOGRAPHY, 'T1brain_words.nii.gz')))
    frames = mf.pixel_array
    assert frames.shape == (176, 189, 282, 3)
    for idx in [0, 60, 88, 120, 175]:
        np.testing.assert_array_equal(frames[idx], voxels[:, :, idx, :])

    # rgb24_coronal: frame j holds voxels (i, j, k) at row k, column i,
    # coloured (10i + 1, 10j + 2, 10k + 3)
    rgb24 = pydicom.dcmread(
        multiframe_mixed / "rgb24_coronal" / "MF.dcm").pixel_array
    assert rgb24.shape == (3, 5, 4, 3)
    np.testing.assert_array_equal(rgb24[0, 4, 0], [1, 2, 43])
    np.testing.assert_array_equal(rgb24[1, 3, 2], [21, 12, 33])
    np.testing.assert_array_equal(rgb24[2, 0, 3], [31, 22, 3])


def icc_description(profile):
    """The text of an ICC profile's 'desc' tag (ICC v2 or v4)"""
    count = int.from_bytes(profile[128:132], "big")
    for n in range(count):
        entry = profile[132 + 12 * n:144 + 12 * n]
        if entry[0:4] == b"desc":
            offset = int.from_bytes(entry[4:8], "big")
            tag = profile[offset:]
            if tag[0:4] == b"mluc":
                length = int.from_bytes(tag[20:24], "big")
                start = int.from_bytes(tag[24:28], "big")
                return tag[start:start + length].decode("utf-16-be")
            length = int.from_bytes(tag[8:12], "big")
            return tag[12:12 + length].rstrip(b"\0").decode("latin-1")
    return None


@pytest.mark.parametrize("name", COLOUR_IMAGES)
def test_colour_multiframe_embeds_an_srgb_icc_profile(multiframe_mixed,
                                                      name):
    mf = pydicom.dcmread(multiframe_mixed / name / "MF.dcm")
    profile = bytes(mf.ICCProfile)
    # ICC.1 header: declared size, 'acsp' signature, RGB data in XYZ
    assert int.from_bytes(profile[0:4], "big") <= len(profile)
    assert profile[36:40] == b"acsp"
    assert profile[16:20] == b"RGB "
    assert profile[20:24] == b"XYZ "
    assert "sRGB" in icc_description(profile)


def test_greyscale_and_colour_multiframe_images_share_study_and_frame(
        multiframe_mixed):
    files = {name: pydicom.dcmread(multiframe_mixed / name / "MF.dcm")
             for name in MIXED_IMAGES}
    assert [files[name].SOPClassUID for name in MIXED_IMAGES] == [
        ENHANCED_MR_IMAGE_STORAGE, ENHANCED_MR_IMAGE_STORAGE,
        ENHANCED_MR_COLOR_IMAGE_STORAGE, ENHANCED_MR_COLOR_IMAGE_STORAGE]
    assert len({f.StudyInstanceUID for f in files.values()}) == 1
    assert len({f.FrameOfReferenceUID for f in files.values()}) == 1
    assert len({f.SeriesInstanceUID for f in files.values()}) == 4
    assert [files[name].SeriesNumber for name in MIXED_IMAGES] == [1, 2, 3, 4]


@pytest.mark.skipif(shutil.which("dciodvfy") is None,
                    reason="dciodvfy (dicom3tools) is not installed")
@pytest.mark.parametrize("name", COLOUR_IMAGES)
def test_enhanced_mr_color_image_conforms_to_the_standard(
        multiframe_mixed, name):
    assert dciodvfy_errors(multiframe_mixed / name / "MF.dcm") == []


def convert_label_with_multiframe(outdir, images):
    karawun.workup_to_dicom_study(
        origdcm=TEMPLATE_DCM,
        niftifiles=[os.path.join(TRACTOGRAPHY, name + '.nii.gz')
                    for name in images],
        tckfiles=None,
        labelfiles=[os.path.join(TRACTOGRAPHY, 'words.nii.gz')],
        destdir=str(outdir), multiframe=True)
    return outdir


def assert_label_refers_to_multiframe(outdir, image, sop_class):
    mf = pydicom.dcmread(outdir / image / "MF.dcm")
    seg = pydicom.dcmread(outdir / "words" / "LB.dcm")

    series = seg.ReferencedSeriesSequence
    assert [s.SeriesInstanceUID for s in series] == [mf.SeriesInstanceUID]
    assert ([(r.ReferencedSOPClassUID, r.ReferencedSOPInstanceUID)
             for r in series[0].ReferencedInstanceSequence] ==
            [(sop_class, mf.SOPInstanceUID)])

    derivation = (seg.SharedFunctionalGroupsSequence[0]
                  .DerivationImageSequence[0])
    sources = derivation.SourceImageSequence
    assert len(sources) == 1
    assert sources[0].ReferencedSOPClassUID == sop_class
    assert sources[0].ReferencedSOPInstanceUID == mf.SOPInstanceUID
    assert (list(sources[0].ReferencedFrameNumber) ==
            list(range(1, mf.NumberOfFrames + 1)))
    assert seg.FrameOfReferenceUID == mf.FrameOfReferenceUID


def test_label_image_refers_to_a_greyscale_multiframe_image(tmp_path):
    # words.nii.gz matches the geometry of T1brain
    outdir = convert_label_with_multiframe(tmp_path, ['T1brain'])
    assert_label_refers_to_multiframe(outdir, 'T1brain',
                                      ENHANCED_MR_IMAGE_STORAGE)


def test_label_image_refers_to_a_colour_multiframe_image(tmp_path):
    # words.nii.gz matches T1brain_words, not the Reference image FAbrain
    outdir = convert_label_with_multiframe(tmp_path,
                                           ['FAbrain', 'T1brain_words'])
    assert_label_refers_to_multiframe(outdir, 'T1brain_words',
                                      ENHANCED_MR_COLOR_IMAGE_STORAGE)


@pytest.mark.skipif(shutil.which("dciodvfy") is None,
                    reason="dciodvfy (dicom3tools) is not installed")
@pytest.mark.parametrize("images", [['T1brain'], ['FAbrain', 'T1brain_words']])
def test_segmentation_referring_to_multiframe_conforms_to_the_standard(
        tmp_path, images):
    outdir = convert_label_with_multiframe(tmp_path, images)
    assert dciodvfy_errors(outdir / "words" / "LB.dcm") == []


# workupToDicom SHA-512 baselines
def workup_converter(targetd, multiframe):
    karawun.workup_to_dicom_study(
        origdcm=TEMPLATE_DCM,
        niftifiles=[os.path.join(TRACTOGRAPHY, nii) for nii in
                    ['T1brain.nii.gz', 'FAbrain.nii.gz',
                     'T1brain_words.nii.gz']],
        tckfiles=[os.path.join(TRACTOGRAPHY, tck) for tck in
                  ['Left_PT_final.tck', 'Right_PT_final.tck']],
        labelfiles=[os.path.join(TRACTOGRAPHY, 'words.nii.gz')],
        destdir=targetd, multiframe=multiframe)


def assert_matches_baseline(targetd, baseline):
    baselineshaf = os.path.join(
        os.path.dirname(os.path.abspath(__file__)), 'Baseline', baseline)
    assert os.path.exists(baselineshaf), \
        ("Missing json file - run pytest --runcreatebaseline "
         "-k test_create_baseline tests/")
    with open(baselineshaf) as f:
        assert json.loads(f.read()) == get_all_sha512(targetd)


@mock.patch('time.localtime', side_effect=patchLocalTime)
@mock.patch('karawun.karawun.dcm_uuid', side_effect=UUIDClass().patchdcm_uuid)
def test_conv_workup(dcm_uuid, localtime, tmp_path):
    workup_converter(tmp_path, multiframe=False)
    assert_matches_baseline(tmp_path, "workup_sha512.json")


@mock.patch('time.localtime', side_effect=patchLocalTime)
@mock.patch('karawun.karawun.dcm_uuid', side_effect=UUIDClass().patchdcm_uuid)
def test_conv_workup_multiframe(dcm_uuid, localtime, tmp_path):
    workup_converter(tmp_path, multiframe=True)
    assert_matches_baseline(tmp_path, "workup_multiframe_sha512.json")


@pytest.mark.createbaseline
@mock.patch('time.localtime', side_effect=patchLocalTime)
@mock.patch('karawun.karawun.dcm_uuid', side_effect=UUIDClass().patchdcm_uuid)
def test_create_baseline_shaD(dcm_uuid, localtime, tmp_path):
    workup_converter(tmp_path, multiframe=False)
    mkSha(tmp_path, "workup_sha512.json")


@pytest.mark.createbaseline
@mock.patch('time.localtime', side_effect=patchLocalTime)
@mock.patch('karawun.karawun.dcm_uuid', side_effect=UUIDClass().patchdcm_uuid)
def test_create_baseline_shaE(dcm_uuid, localtime, tmp_path):
    workup_converter(tmp_path, multiframe=True)
    mkSha(tmp_path, "workup_multiframe_sha512.json")


def test_workup_to_dicom_help_explains_the_standard_dicom_output():
    result = run_workup_to_dicom_cli(["--help"])
    assert result.returncode == 0
    help_text = " ".join(result.stdout.split()).lower()
    for phrase in ["standard dicom", "tractography results",
                   "--multiframe", "enhanced mr", "enhanced mr color",
                   "reference image", "greyscale", "colour",
                   # where the output goes
                   "single-frame series", "mf.dcm", "tr_00.dcm",
                   # Brainlab users still need importTractography
                   "importtractography", "brainlab"]:
        assert phrase in help_text, phrase


# Unreadable tract files are rejected before anything is written
UNREADABLE_TRACT_FILES = {
    "not_mrtrix_tracks": dict(first_line="mrtrix image"),
    "header_without_end": dict(end=False),
    "no_datatype": dict(datatype=None),
    "unsupported_datatype": dict(datatype="Int16LE"),
    "unparseable_datatype": dict(datatype="Complex"),
    "no_file_offset": dict(file_line=False),
    "data_cut_short": dict(truncate=2),
    "no_data_after_header": dict(streamlines=(), truncate=12),
    "no_streamlines": dict(streamlines=()),
}


@pytest.mark.parametrize("case", list(UNREADABLE_TRACT_FILES))
def test_unreadable_tract_file_is_rejected_before_any_output(tmp_path, case):
    good = write_tck(tmp_path / "good.tck", "iFOD2")
    bad = write_tck(tmp_path / "broken.tck", "iFOD2",
                    **UNREADABLE_TRACT_FILES[case])
    outdir = tmp_path / "out"
    with pytest.raises(karawun.UnreadableTractFile) as err:
        convert_workup_tracts(outdir, [good, bad])
    assert "broken.tck" in str(err.value)
    assert_no_output(outdir)


@pytest.mark.skipif(shutil.which("dciodvfy") is None,
                    reason="dciodvfy (dicom3tools) not installed")
def test_tract_without_mrtrix_version_has_unknown_algorithm_version(tmp_path):
    tck = write_tck(tmp_path / "tract.tck", "iFOD2", mrtrix_version=None)
    convert_workup_tracts(tmp_path / "out", [tck])
    tract = tmp_path / "out" / "tract" / "TR_00.dcm"
    algorithm = pydicom.dcmread(tract).TrackSetSequence[0]. \
        TrackingAlgorithmIdentificationSequence[0]
    assert algorithm.AlgorithmVersion == "unknown"
    assert dciodvfy_errors(tract) == []


def test_workup_to_dicom_cli_reports_unreadable_tract_file_in_one_line(
        tmp_path):
    bad = write_tck(tmp_path / "broken.tck", "iFOD2", end=False)
    result = run_workup_to_dicom_cli(
        ["-d", TEMPLATE_DCM, "-o", str(tmp_path / "out"),
         "-n", os.path.join(TRACTOGRAPHY, 'T1brain.nii.gz'), "-t", bad])
    assert result.returncode != 0
    assert len(result.stdout.strip().splitlines()) == 1
    assert "broken.tck" in result.stdout
    assert "END" in result.stdout
    assert "Traceback" not in result.stdout + result.stderr


def test_import_tractography_cli_stops_on_tract_header_without_end(tmp_path):
    bad = write_tck(tmp_path / "broken.tck", "iFOD2", end=False)
    result = run_import_tractography_cli(
        ["-d", TEMPLATE_DCM, "-o", str(tmp_path / "out"),
         "-n", os.path.join(TRACTOGRAPHY, 'T1brain.nii.gz'), "-t", bad],
        timeout=60)
    assert result.returncode != 0
    assert "broken.tck" in result.stdout
    assert "Traceback" not in result.stdout + result.stderr
