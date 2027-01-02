#%% Header

"""

test_default_output_threshold.py

Tests that the default confidence threshold for including detections in output files depends
on the detector type, and that a threshold specified by the caller always takes precedence,
for each of the ways we run detectors.  Uses fake model weights, so this doesn't require a
model, a GPU, or the rfdetr package.

"""

#%% Imports

import json
import os
import shutil
import sys

import cv2
import numpy as np
import pytest

from PIL import Image

from megadetector.data_management.annotation_constants import DEFAULT_DETECTOR_LABEL_MAP
from megadetector.detection import process_video
from megadetector.detection import run_detector
from megadetector.detection import run_detector_batch
from megadetector.detection import run_md_and_speciesnet
from megadetector.detection.pytorch_detector import PTDetector
from megadetector.detection.rfdetr_detector import RFDETRDetector
from megadetector.utils.ct_utils import make_test_folder


#%% Support functions

# Every image gets one detection at each of these confidence values
CONFIDENCE_VALUES = [0.5, 0.025, 0.024, 0.005, 0.004]


def _create_fake_detector(detector_class):
    """
    Create an instance of [detector_class] that doesn't load a model, and returns a fixed set
    of detections for every image.
    """

    class _FakeDetector(detector_class):

        def __init__(self):
            self.detection_categories = DEFAULT_DETECTOR_LABEL_MAP

        def preprocess_image(self, image, image_id='unknown', **kwargs):
            return {'file': image_id}

        def generate_detections_one_image(self, image, image_id='unknown', detection_threshold=None, **kwargs):
            return {'file': image_id,
                    'detections': [{'category': '1', 'conf': conf, 'bbox': [0.1, 0.1, 0.2, 0.2]}
                                   for conf in CONFIDENCE_VALUES if conf >= detection_threshold]}

        def generate_detections_one_batch(self, images, image_ids, detection_threshold=None, **kwargs):
            return [self.generate_detections_one_image(None, image_id, detection_threshold)
                    for image_id in image_ids]

    return _FakeDetector()


def _get_confidence_values(results):
    """
    Return the confidence values for each element in [results], in descending order.
    """

    return [sorted([d['conf'] for d in im['detections']], reverse=True) for im in results]


@pytest.fixture
def test_folder():
    """
    Create a folder with two images, one video, and an empty model file.
    """

    folder = make_test_folder(subfolder='default_output_threshold_tests')
    input_folder = os.path.join(folder, 'input')
    os.makedirs(input_folder)

    for i_image in range(0, 2):
        Image.new('RGB', (64, 64), color='green').save(
            os.path.join(input_folder, 'image_{}.jpg'.format(i_image)))

    writer = cv2.VideoWriter(os.path.join(input_folder, 'video.avi'),
                             cv2.VideoWriter_fourcc(*'MJPG'), 5, (64, 64))
    assert writer.isOpened()
    for _ in range(0, 3):
        writer.write(np.zeros((64, 64, 3), dtype=np.uint8))
    writer.release()

    with open(os.path.join(folder, 'model.pt'), 'w') as f:
        f.write('')

    yield folder

    shutil.rmtree(folder, ignore_errors=True)


#%% Tests

@pytest.mark.parametrize('detector_class,confidence_threshold,expected_values', [
    (PTDetector, None, [0.5, 0.025, 0.024, 0.005]),
    (RFDETRDetector, None, [0.5, 0.025]),
    (PTDetector, 0.025, [0.5, 0.025]),
    (RFDETRDetector, 0.005, [0.5, 0.025, 0.024, 0.005]),
    (RFDETRDetector, 0, CONFIDENCE_VALUES)
])
def test_default_output_threshold(detector_class, confidence_threshold, expected_values,
                                  test_folder, monkeypatch):
    """
    Run a fake detector through each inference path, and check which detections we get back.
    """

    detector = _create_fake_detector(detector_class)

    for module in (run_detector, run_detector_batch, process_video):
        monkeypatch.setattr(module, 'load_detector', lambda *args, **kwargs: detector)
        # Otherwise batch sizes are reduced to 1
        monkeypatch.setattr(module, 'is_gpu_available', lambda *args, **kwargs: True)

    # The model file is empty, so we can't read class names from it
    monkeypatch.setattr(run_detector_batch, 'get_detector_category_info', lambda *args, **kwargs:
                        {'detection_categories': DEFAULT_DETECTOR_LABEL_MAP})

    input_folder = os.path.join(test_folder, 'input')
    model_file = os.path.join(test_folder, 'model.pt')
    output_file = os.path.join(test_folder, 'output.json')
    image_files = [os.path.join(input_folder, 'image_{}.jpg'.format(i)) for i in range(0, 2)]


    ## Images, with and without the image queue and batching

    # Omit the argument to get the default, rather than passing None
    threshold_args = {}
    if confidence_threshold is not None:
        threshold_args['confidence_threshold'] = confidence_threshold

    for use_image_queue in (False, True):
        for batch_size in (1, 2):
            results = run_detector_batch.load_and_run_detector_batch(
                model_file,
                image_files,
                **threshold_args,
                use_image_queue=use_image_queue,
                use_threads_for_queue=True,
                batch_size=batch_size,
                quiet=True)
            assert _get_confidence_values(results) == [expected_values] * 2, \
                'Mismatch with use_image_queue={}, batch_size={}'.format(use_image_queue, batch_size)


    ## The function each worker runs for multi-core inference

    results = run_detector_batch._process_images(image_files, detector, confidence_threshold, quiet=True)
    assert _get_confidence_values(results) == [expected_values] * 2


    ## The run_detector_batch command line

    argv = ['run_detector_batch', model_file, input_folder, output_file, '--use_threads_for_queue']
    if confidence_threshold is not None:
        argv.extend(['--threshold', str(confidence_threshold)])
    monkeypatch.setattr(sys, 'argv', argv)
    run_detector_batch.main()
    with open(output_file) as f:
        results = json.load(f)['images']
    assert _get_confidence_values(results) == [expected_values] * 2


    ## Videos, with and without the frame queue

    for use_image_queue in (False, True):
        options = process_video.ProcessVideoOptions()
        options.model_file = model_file
        options.input_video_file = input_folder
        options.output_json_file = output_file
        options.use_image_queue = use_image_queue
        options.use_threads_for_queue = True
        if confidence_threshold is not None:
            options.json_confidence_threshold = confidence_threshold
        process_video.process_videos(options)
        with open(output_file) as f:
            results = json.load(f)['images']
        assert _get_confidence_values(results) == [sorted(expected_values * 3, reverse=True)], \
            'Mismatch for videos with use_image_queue={}'.format(use_image_queue)


    ## The detection step in run_md_and_speciesnet (one video and two images)

    options = run_md_and_speciesnet.RunMDSpeciesNetOptions()
    if confidence_threshold is not None:
        options.detection_confidence_threshold_for_output = confidence_threshold
    run_md_and_speciesnet._run_detection_step(
        input_folder,
        output_file,
        detector_model=model_file,
        detection_confidence_threshold=options.detection_confidence_threshold_for_output,
        worker_type='thread',
        frame_sample=1)
    with open(output_file) as f:
        results = json.load(f)['images']
    assert len(results) == 3
    for im in results:
        assert {d['conf'] for d in im['detections']} == set(expected_values)


@pytest.mark.parametrize('detector_class,expected_threshold', [
    (PTDetector, 0.005),
    (RFDETRDetector, 0.025)
])
def test_single_image_threshold(detector_class, expected_threshold, test_folder, monkeypatch):
    """
    load_and_run_detector() renders images rather than returning detections, so check the
    threshold it passes to the detector.
    """

    detector = _create_fake_detector(detector_class)
    thresholds = []

    def _record_threshold(image, image_id, detection_threshold=None, **kwargs):
        thresholds.append(detection_threshold)
        return {'file': image_id, 'detections': []}

    detector.generate_detections_one_image = _record_threshold
    monkeypatch.setattr(run_detector, 'load_detector', lambda *args, **kwargs: detector)
    monkeypatch.setattr(run_detector, 'is_gpu_available', lambda *args, **kwargs: True)

    run_detector.load_and_run_detector(
        os.path.join(test_folder, 'model.pt'),
        [os.path.join(test_folder, 'input', 'image_0.jpg')],
        output_dir=test_folder)
    assert thresholds == [expected_threshold]
