"""
test_postprocess_batch_results.py

Check the ground-truth report using synthetic detections.
"""

#%% Constants and imports

import os
import shutil

import numpy as np
import pandas as pd

from megadetector.postprocessing.postprocess_batch_results import PostProcessingOptions, process_batch_results
from megadetector.utils.ct_utils import make_test_folder, write_json


#%% Tests

def test_detection_precision_recall():
    """
    Detections right at the cutoff count in both the preview and the metrics.
    Unlabeled images and those marked both empty and positive don't count in either.
    """

    test_folder = make_test_folder(subfolder='postprocess_batch_results_tests')
    try:
        options = PostProcessingOptions()
        options.output_dir = test_folder
        options.md_results_file = os.path.join(test_folder, 'results.json')
        options.ground_truth_json_file = os.path.join(test_folder, 'ground_truth.json')
        options.confidence_threshold = 0.5
        options.separate_detections_by_category = False
        options.parallelize_rendering = False
        # Count preview images without reading any image files
        options.rendering_bypass_sets = ['tp', 'fp', 'tn', 'fn']

        # Image ID, ground-truth categories, detection confidence
        examples = [('deer', [1], 0.8),
                    ('unlabeled', [], 0.95),
                    ('deer_at_cutoff', [1], 0.5),
                    ('empty_at_cutoff', [0], 0.5),
                    ('conflicting', [0, 1], 0.9),
                    ('empty', [0], 0.49)]

        ground_truth = {'info': {'version': '1.0', 'description': 'Test images'},
                        'categories': [{'id': 0, 'name': 'empty'}, {'id': 1, 'name': 'deer'}],
                        'images': [], 'annotations': []}
        results = {'info': {'format_version': '1.6', 'detector': 'test'},
                   'detection_categories': {'1': 'animal'}, 'images': []}

        for image_id, categories, confidence in examples:
            filename = image_id + '.jpg'
            ground_truth['images'].append({'id': image_id, 'file_name': filename, 'location': 'test'})
            for category in categories:
                ground_truth['annotations'].append({'id': '{}_{}'.format(image_id, category),
                                                    'image_id': image_id, 'category_id': category})
            detection = {'category': '1', 'conf': confidence, 'bbox': [0.1, 0.1, 0.3, 0.3]}
            results['images'].append({'file': filename, 'detections': [detection]})

        write_json(options.ground_truth_json_file, ground_truth)
        write_json(options.md_results_file, results)
        report = process_batch_results(options)

        # Two true positives, one false positive and one true negative
        with open(report.output_html_file, 'r') as f:
            html = f.read()
        assert 'precision=66.7%, recall=100.0%' in html, 'Incorrect precision or recall at the cutoff'
        assert 'A sample of 4 images' in html, 'Expected only the four images with definitive labels'
        assert 'True positives (TP) (2)' in html, 'The deer at the cutoff should be a true positive'
        assert 'False positives (FP) (1)' in html, 'The empty frame at the cutoff should be a false positive'

        curve = pd.read_csv(os.path.join(test_folder, 'prec_recall.csv'), index_col='confidence_threshold')
        at_cutoff = curve.loc[0.5, ['precision', 'recall']]
        np.testing.assert_allclose(at_cutoff, [2 / 3, 1])

    finally:
        shutil.rmtree(test_folder)

# ...def test_detection_precision_recall(...)
