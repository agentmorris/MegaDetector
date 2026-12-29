#%% Header

"""

test_postprocessing_options_in_output.py

Tests that the postprocessing steps that modify results files (repeat detection elimination
and classification smoothing) record their parameters in the "info" field of the output file.

"""

#%% Imports

import json
import os

import numpy as np

from megadetector.postprocessing.classification_postprocessing import (
    ClassificationSmoothingOptions,
    smooth_classification_results_image_level,
    smooth_classification_results_sequence_level)
from megadetector.postprocessing.repeat_detection_elimination.repeat_detections_core import (
    RepeatDetectionOptions,
    find_repeat_detections)
from megadetector.utils.ct_utils import image_file_to_camera_folder
from megadetector.utils.ct_utils import make_test_folder
from megadetector.utils.ct_utils import object_to_dict
from megadetector.utils.ct_utils import write_json


#%% Support functions

def _create_results(n_images=3):
    """
    Create MD-formatted results in which every image has the same detection.
    """

    images = []
    for i_image in range(0,n_images):
        images.append({
            'file':'camera_0/image_{}.jpg'.format(i_image),
            'detections':[{'category':'1','conf':0.8,'bbox':[0.1,0.1,0.2,0.2],
                           'classifications':[['0',0.9]]}]})

    return {
        'info':{'format_version':'1.5','detector':'test_detector'},
        'detection_categories':{'1':'animal','2':'person','3':'vehicle'},
        'classification_categories':{'0':'deer','1':'elk'},
        'images':images}


#%% Tests

def test_object_to_dict():
    """
    Test the conversion of RDE options objects to .json-friendly dicts.
    """

    options = RepeatDetectionOptions()
    options.customDirNameFunction = image_file_to_camera_folder
    options.iouThreshold = np.float32(0.5)
    options.otherDetectionsColors = [(105,105,105,100)]
    options.pbar = object()

    d = object_to_dict(options,exclude_fields=['pbar'])

    assert 'pbar' not in d
    assert d['iouThreshold'] == 0.5
    assert d['occurrenceThreshold'] == options.occurrenceThreshold
    assert d['customDirNameFunction'].endswith('ct_utils.image_file_to_camera_folder')
    assert json.loads(json.dumps(d)) == d

    # Private fields are left out
    d = object_to_dict(ClassificationSmoothingOptions())
    assert not any(k.startswith('_') for k in d)


def test_smoothing_options_in_output():
    """
    Test that both smoothing functions record their options, and that running one after
    the other keeps both.
    """

    test_folder = make_test_folder(subfolder='smoothing_options_in_output')
    input_file = os.path.join(test_folder,'input.json')
    image_level_file = os.path.join(test_folder,'image_level.json')
    sequence_level_file = os.path.join(test_folder,'sequence_level.json')

    results = _create_results()
    write_json(input_file,results)

    options = ClassificationSmoothingOptions()
    options.min_detections_to_overwrite_secondary = 7
    smooth_classification_results_image_level(input_file,image_level_file,options=options)

    with open(image_level_file,'r') as f:
        info = json.load(f)['info']
    assert info['detector'] == 'test_detector'
    assert info['image_level_smoothing_options']['min_detections_to_overwrite_secondary'] == 7
    assert 'sequence_level_smoothing_options' not in info

    sequence_information = \
        [{'file_name':im['file'],'seq_id':'seq_0','frame_num':i_image} \
         for i_image,im in enumerate(results['images'])]
    options = ClassificationSmoothingOptions()
    options.min_detections_to_overwrite_secondary = 9
    smooth_classification_results_sequence_level(image_level_file,
                                                 sequence_information,
                                                 output_file=sequence_level_file,
                                                 options=options)

    with open(sequence_level_file,'r') as f:
        info = json.load(f)['info']
    assert info['image_level_smoothing_options']['min_detections_to_overwrite_secondary'] == 7
    assert info['sequence_level_smoothing_options']['min_detections_to_overwrite_secondary'] == 9


def test_repeat_detection_options_in_output():
    """
    Test that repeat detection elimination records its options, but not local paths.
    """

    test_folder = make_test_folder(subfolder='rde_options_in_output')
    input_file = os.path.join(test_folder,'input.json')
    output_file = os.path.join(test_folder,'output.json')
    write_json(input_file,_create_results(n_images=5))

    options = RepeatDetectionOptions()
    options.imageBase = 'https://example.com/container?sig=secret'
    options.outputBase = test_folder
    options.occurrenceThreshold = 3
    options.nWorkers = 1
    options.bWriteFilteringFolder = False
    options.customDirNameFunction = image_file_to_camera_folder
    find_repeat_detections(input_file,output_file,options)

    with open(output_file,'r') as f:
        d = json.load(f)

    rde_options = d['info']['repeat_detection_elimination_options']
    assert rde_options['occurrenceThreshold'] == 3
    for field_name in ('pbar','imageBase','outputBase','filterFileToLoad','filteredFileListToLoad'):
        assert field_name not in rde_options

    assert d['info']['detector'] == 'test_detector'
    assert all(im['detections'][0]['conf'] < 0 for im in d['images'])
