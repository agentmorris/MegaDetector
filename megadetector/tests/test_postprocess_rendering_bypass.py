"""

test_postprocess_rendering_bypass.py

Tests PostProcessingOptions.rendering_bypass_sets: sets whose rendering is bypassed should
still be counted on the index page, but nothing in the report should refer to preview images
or gallery pages that were never written.

"""

#%% Imports

import json
import os
import re
import shutil
import urllib.parse

from PIL import Image

from megadetector.postprocessing.postprocess_batch_results import PostProcessingOptions
from megadetector.postprocessing.postprocess_batch_results import process_batch_results
from megadetector.utils.ct_utils import make_test_folder


#%% Constants

# Detections used to build results files
box = [0.1,0.1,0.5,0.5]
animal = {'category':'1','conf':0.9,'bbox':box}
person = {'category':'2','conf':0.9,'bbox':box}
animal_deer = {'category':'1','conf':0.9,'bbox':box,'classifications':[['0',0.95]]}
person_human = {'category':'2','conf':0.9,'bbox':box,'classifications':[['1',0.95]]}


#%% Support functions

def _create_report(filename_to_detections, bypass_sets, filename_to_gt_class=None):
    """
    Run process_batch_results() on tiny images, and verify that every link and image in every
    page of the report exists.

    Args:
        filename_to_detections (dict): maps image filenames to lists of detections
        bypass_sets (list): value to use for options.rendering_bypass_sets
        filename_to_gt_class (dict, optional): maps image filenames to ground truth class names

    Returns:
        tuple: the text of the index page (str), and a dict mapping the name of each gallery
        page to the number of images on that page
    """

    test_folder = make_test_folder(subfolder='postprocess_rendering_bypass_tests')

    try:

        for fn in filename_to_detections:
            Image.new('RGB',(32,24)).save(os.path.join(test_folder,fn))

        options = PostProcessingOptions()
        options.md_results_file = os.path.join(test_folder,'results.json')
        options.output_dir = os.path.join(test_folder,'preview')
        options.image_base_dir = test_folder
        options.confidence_threshold = 0.2
        options.parallelize_rendering = False
        options.rendering_bypass_sets = bypass_sets

        results = {
            'info':{'format_version':'1.4','detector':'test'},
            'detection_categories':{'1':'animal','2':'person'},
            'classification_categories':{'0':'deer','1':'human'},
            'images':[{'file':fn,'detections':filename_to_detections[fn]} for fn in filename_to_detections]
        }
        with open(options.md_results_file,'w') as f:
            json.dump(results,f)

        if filename_to_gt_class is not None:
            ground_truth = {
                'images':[{'id':fn,'file_name':fn} for fn in filename_to_gt_class],
                'categories':[{'id':c,'name':c} for c in sorted(set(filename_to_gt_class.values()))],
                'annotations':[{'id':fn,'image_id':fn,'category_id':filename_to_gt_class[fn]}
                               for fn in filename_to_gt_class]
            }
            options.ground_truth_json_file = os.path.join(test_folder,'ground_truth.json')
            with open(options.ground_truth_json_file,'w') as f:
                json.dump(ground_truth,f)

        process_batch_results(options)

        page_to_text = {}
        for page in os.listdir(options.output_dir):
            if page.endswith('.html'):
                with open(os.path.join(options.output_dir,page),'r') as f:
                    page_to_text[page] = f.read()
                for target in re.findall(r'(?:href|src)="([^"]*)"',page_to_text[page]):
                    target_path = os.path.join(options.output_dir,urllib.parse.unquote(target))
                    assert os.path.isfile(target_path), '{} refers to missing file {}'.format(page,target)

    finally:

        shutil.rmtree(test_folder,ignore_errors=True)

    index_text = page_to_text.pop('index.html')
    page_to_image_count = {page:page_to_text[page].count('<img ') for page in page_to_text}

    return index_text, page_to_image_count

# ...def _create_report(...)


def _check_index(index_text, expected_strings):
    """
    Verify that the index page contains every string in a list.

    Args:
        index_text (str): the text of the index page
        expected_strings (list): strings that should be present
    """

    for s in expected_strings:
        assert s in index_text, '{} not found in index:\n{}'.format(s,index_text)


#%% Tests

def test_rendering_bypass():
    """
    Test rendering_bypass_sets without ground truth.
    """

    filename_to_detections = {
        'blank_0.jpg':[], 'blank_1.jpg':[], 'blank_2.jpg':[], 'blank_3.jpg':[],
        'deer_0.jpg':[animal_deer], 'deer_1.jpg':[animal_deer],
        'deer_and_person.jpg':[animal_deer,person],
        'person.jpg':[person_human]
    }

    # By default, everything is rendered
    index_text,page_to_image_count = _create_report(filename_to_detections,[])
    _check_index(index_text,[
        '<a href="non_detections.html">Non-detections</a> (4, 50.0%)',
        '<a href="detections_person.html">Detections: person</a> (1, 12.5%)',
        '<a href="class_deer.html">deer</a> (3)',
        '<a href="class_human.html">human</a> (1)'])
    assert page_to_image_count == {
        'non_detections.html':4, 'detections_animal.html':2, 'detections_person.html':1,
        'detections_animal_person.html':1, 'class_deer.html':3, 'class_human.html':1}, \
        'Unexpected galleries: {}'.format(page_to_image_count)

    # Bypass the only "human" image, and one of the three "deer" images
    index_text,page_to_image_count = _create_report(filename_to_detections,
        ['non_detections','detections_person','detections_animal_person'])
    _check_index(index_text,[
        '\nNon-detections (4, 50.0%)',
        '\nDetections: person (1, 12.5%)',
        '\nDetections: animal-person (1, 12.5%)',
        '<a href="detections_animal.html">Detections: animal</a> (2, 25.0%)',
        '<a href="class_deer.html">deer</a> (3)',
        '\nhuman (1)'])
    assert page_to_image_count == {'detections_animal.html':2, 'class_deer.html':2}, \
        'Unexpected galleries: {}'.format(page_to_image_count)

    # Bypass everything
    index_text,page_to_image_count = _create_report({'blank_0.jpg':[],'blank_1.jpg':[]},['non_detections'])
    _check_index(index_text,['\nNon-detections (2, 100.0%)'])
    assert len(page_to_image_count) == 0, 'Unexpected galleries: {}'.format(page_to_image_count)

# ...def test_rendering_bypass()


def test_rendering_bypass_with_ground_truth():
    """
    Test rendering_bypass_sets with ground truth.
    """

    # Three true negatives, then one image for each other result type (fp, fn, tp, tpc, tpi)
    filename_to_detections = {
        'empty_0.jpg':[], 'empty_1.jpg':[], 'empty_2.jpg':[],
        'empty_fp.jpg':[animal],
        'deer_fn.jpg':[],
        'deer_tp.jpg':[animal],
        'deer_tpc.jpg':[animal_deer],
        'fox_tpi.jpg':[animal_deer]
    }
    filename_to_gt_class = {fn:fn.split('_')[0] for fn in filename_to_detections}

    # By default, everything is rendered
    index_text,page_to_image_count = _create_report(filename_to_detections,[],filename_to_gt_class)
    _check_index(index_text,[
        '<a href="tn.html">True negatives (TN)</a> (3) (37.5%)',
        '<a href="class_deer.html">deer</a> (3)',
        '<a href="class_fox.html">fox</a> (1)'])
    assert page_to_image_count == {
        'tn.html':3, 'fp.html':1, 'fn.html':1, 'tp.html':1, 'tpc.html':1, 'tpi.html':1,
        'class_empty.html':4, 'class_deer.html':3, 'class_fox.html':1}, \
        'Unexpected galleries: {}'.format(page_to_image_count)

    # Bypass the only "fox" image, and one of the three "deer" images
    index_text,page_to_image_count = _create_report(filename_to_detections,['tn','tpc','tpi'],
                                                    filename_to_gt_class)
    _check_index(index_text,[
        '<a href="tp.html">True positives (TP)</a> (3) (37.5%)',
        ';with all correct top-1 predictions (TPC) (1)',
        ';with one or more incorrect top-1 prediction (TPI) (1)',
        ' True negatives (TN) (3) (37.5%)',
        '<a href="fp.html">False positives (FP)</a> (1) (12.5%)',
        '<a href="fn.html">False negatives (FN)</a> (1) (12.5%)',
        '<a href="class_deer.html">deer</a> (3)',
        '>fox (1)<'])
    assert page_to_image_count == {
        'fp.html':1, 'fn.html':1, 'tp.html':1, 'class_empty.html':1, 'class_deer.html':2}, \
        'Unexpected galleries: {}'.format(page_to_image_count)

# ...def test_rendering_bypass_with_ground_truth()
