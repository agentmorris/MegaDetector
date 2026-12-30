"""

analyze_classification_results.py

Given a results file in MD format:

http://lila.science/megadetector-output-format

...and a ground truth file in COCO Camera Traps format:

http://lila.science/coco-camera-traps

...both containing classification results, perform various analyses, including:

* Precision/recall analysis
* Confusion matrix with links to visualization pages

Only analyzes image-level correctness, i.e., box locations are ignored in both
the predictions and the ground truth.

"""

#%% Imports and constants

import os
import json
import random
import argparse
import sys

import numpy as np

from collections import defaultdict
from functools import partial
from multiprocessing.pool import ThreadPool
from multiprocessing.pool import Pool
from tqdm import tqdm
from copy import deepcopy

from megadetector.utils.path_utils import flatten_path
from megadetector.utils.write_html_image_list import write_html_image_list
from megadetector.utils.wi_taxonomy_utils import load_md_or_speciesnet_file
from megadetector.detection.run_detector import get_typical_confidence_threshold_from_results
from megadetector.visualization import visualization_utils as vis_utils

# See "detection_category_mapping" below
default_detection_category_mapping = {}
default_detection_category_mapping['person'] = 'human'
default_detection_category_mapping['vehicle'] = 'vehicle'

# Category names treated as "no detections at all" (lowest priority)
# when collapsing category names for a sequence-level analysis.
#
# Any other category bumps these from a sequence's category set.
null_category_names = ['blank', 'empty']

# Category names treated as "detection with no classification" when collapsing
# category names for a sequence-level analysis (bumps null categories, but is
# itself bumped by any non-null, non-unknown category).
unknown_category_names = ['unknown']

# Category names representing a generic "animal" detection when collapsing category
# names for a sequence-level analysis. Bumped by any animal-specific category (i.e.
# any category not in non_animal_category_names and not in null/unknown categories).
generic_animal_category_names = ['animal']

# Category names that are NOT animals.  Used to determine whether a category
# is an animal-specific prediction when collapsing category names for a sequence-level
# analysis (which would bump generic_animal_category_names).
non_animal_category_names = ['person', 'human', 'vehicle']

below_threshold_category_name = 'below-threshold'


#%% Support classes

class ClassificationAnalysisOptions:
    """
    Options used to parameterize analyze_classification_results().
    """

    def __init__(self):

        ### Required inputs

        #: MD-formatted results file to analyze
        self.results_file = None

        #: Ground truth file in COCO Camera Traps format
        self.gt_file = None

        ### Optional inputs

        #: Ignore all detections below this confidence threshold
        #:
        #: If this is None, a confidence threshold is selected based on the detector
        #: version.
        self.detection_threshold = None

        #: Folder where images live; filenames in [results_file] and [gt_file] should
        #: be relative to this path.  Only required if html_output_dir is not None.
        self.image_base_dir = None

        #: Folder to which we should write html output page
        self.html_output_dir = None

        #: Approximate maximum number of total images to render.  May be exceeded slightly if
        #: required to make sure that at least one image is rendered per non-empty cell in the
        #: confusion matrix.  Only relevant if html_output_dir is not None.
        #:
        #: For sequence-level analyses, this is the number of *sequences* to sample; up to
        #: max_images_per_sequence images are rendered for each sampled sequence.
        self.max_total_images = 8000

        #: Try to sample this many images to render per confusion matrix cell.  Only relevant
        #: if html_output_dir is not None.  Total number is still capped by max_total_images.
        #:
        #: For sequence-level analyses, this is the number of *sequences* to sample per cell.
        self.max_images_per_cell = 50

        #: For sequence-level analyses, the maximum number of images to show for each sampled
        #: sequence.  If a sequence has more images than this, we show at least one image for
        #: each non-null predicted category, then other non-null images, then null images.
        #: Selected images are always displayed in frame order.  Only relevant if
        #: html_output_dir is not None.
        self.max_images_per_sequence = 10

        #: Random seed to use if image sampling is necessary
        self.random_seed = 0

        #: Confidence threshold to apply to classification (not detection) results
        self.classification_confidence_threshold = 0.6

        #: A dict mapping detection category names to classification category names, for
        #: categories we want to handle specially.  Any detection in a matching category with
        #: an above-threshold confidence value is treated as if it had a classification
        #: with the corresponding (mapped) classification category, with a confidence of 1.0,
        #: whether or not that category exists in the ground truth.
        #:
        #: For example, by default a detection with category "person" with confidence 0.4
        #: should be treated as a classification of category "human" with confidence 1.0.
        #:
        #: Defaults to detection_category_mapping.
        self.detection_category_mapping = None

        #: When this is True (default), we trust detection categories regardless of
        #: classifications.  I.e., a detection category of "person" with a classification
        #: of "elk" will be treated as a classification of "person".
        #:
        #: When this is False, we trust classifications, if present.  This is generally
        #: used when I'm simulating Wildlife Insights ensemble behavior, where "classifications"
        #: at this point really represent the output of the entire WI ensemble.
        self.apply_detection_category_mapping_when_classifications_are_present = True

        #: If True, the entire analysis will be performed at the *sequence* level, rather
        #: than the image level.
        self.sequence_level_analysis = False

        #: Number of workers to use when rendering images
        self.rendering_workers = 10

        #: Should we use threads ("threads") or processes ("processes") for rendering?
        #:
        #: Only relevant if rendering_workers is > 1.
        self.rendering_pool_type = 'threads'

        #: Should we over-write images that already exist?
        self.overwrite = True

        #: Should we show the "overall metrics" table?
        self.show_overall_metrics = True

        #: Should we include rows/columns in the confusion matrix that are entirely
        #: empty?  Rows and columns are considered separately, so, e.g., a category
        #: that was never predicted (empty column) may still appear as a row.
        #:
        #: Only relevant if html_output_dir is not None; this does not impact the
        #: confusion matrix returned in the AnalysisResults object.
        self.include_empty_rc = False

        #: Width of rendered output images (-1 to preserve original size)
        self.output_image_width = 1000

        #: Number of top misprediction categories to show in the per-category
        #: statistics table (for both "mispredicted as this" and "this was
        #: mispredicted as" columns).
        self.n_mispredictions_for_table = 5

        #: List of category names to completely exclude from the analysis,
        #: whether they appear in ground truth or predictions.  Checked after
        #: detection category remapping (e.g. person -> human).
        self.categories_to_ignore = None

        #: If True, collapse each image's (or sequence's) predictions to a
        #: single category.  The winner is chosen by the *number* of above-
        #: threshold classifications for that category, with max classification
        #: confidence as a tie-breaker.  For sequence-level analyses, collapsing
        #: happens at the sequence level (counts are summed across images in
        #: the sequence), not per-image.
        self.single_prediction_per_image = False

        #: If True, collapse each image's (or sequence's) ground truth to a
        #: single category.  For image-level analyses, ties are broken
        #: alphabetically.  For sequence-level analyses, ties are broken by
        #: count (how many images in the sequence have that category), then
        #: alphabetically.
        self.single_label_per_image = False

        #: Maximum number of images to include in any HTML page, generally only
        #: relevant when calling render_misprediction_pages(...).
        self.max_images_per_html_file = 1000

        #: Before processing, optionally map a subset of predicted classification categories
        #: to alternative names.  Typically used to reconcile category names across predictions/GT.
        #:
        #: If not None, should be a str --> str dict.
        self.predicted_category_name_mappings = None

        #: Before processing, optionally map a subset of GT classification categories
        #: to alternative names.  Typically used to reconcile category names across predictions/GT.
        #:
        #: If not None, should be a str --> str dict.
        self.gt_category_name_mappings = None

        #: Only review this many classifications per detection
        self.max_classifications_per_detection = 1

        #: When an image (or detection) is treated as [below_threshold_category_name]
        #: because none of its classifications were above
        #: classification_confidence_threshold, show up to this many of the actual
        #: (below-threshold) classifications in the caption of rendered example images.
        #: This is display-only and does not affect the analysis.  Set to 0 to disable.
        self.n_below_threshold_classifications_to_display = 3

    # ...def __init__(...)

# ...class ClassificationAnalysisOptions


class AnalysisResults:
    """
    Results returned by analyze_classification_results().
    """

    def __init__(self):

        #: Dictionary mapping category names to dicts, where each item has
        #: at least the keys "precision", "recall", "f1", "n_ground_truth", "n_predicted"
        self.per_category_results = None

        #: Unweighted mean of the per-category F1 scores
        self.macro_f1 = None

        #: F1 score computed from [micro_precision] and [micro_recall]
        self.micro_f1 = None

        #: Precision over all categories combined
        self.micro_precision = None

        #: Recall over all categories combined
        self.micro_recall = None

        #: Fraction of confusion matrix entries that are on the diagonal
        self.accuracy = None

        #: The confusion matrix as a 2D numpy array
        self.confusion_matrix = None

        #: Ordered list of category names corresponding to matrix rows/columns
        self.active_categories = None

        #: Path to the output HTML file (if generated)
        self.html_output_file = None

    # ...def __init__(...)

# ...class AnalysisResults


#%% Support functions

def _collapse_sequence_categories(categories):
    """
    Collapse a set of categories by removing less-specific categories when
    more-specific ones are present, according to the priority hierarchy:

        null (blank/empty) < unknown < generic animal / non-animal specifics

    Also, generic animal categories (e.g. "animal") are bumped by any
    animal-specific category.

    Args:
        categories (set): set of lowercase category name strings

    Returns:
        set: the collapsed category set
    """

    if len(categories) <= 1:
        return categories

    cats = set(categories)

    null_set = set(null_category_names)

    # The synthetic "below-threshold" category (assigned when a detection has
    # classifications but none above threshold) is treated as part of the unknown
    # tier here, so it's bumped by any confident category in the sequence.
    unknown_set = set(unknown_category_names) | {below_threshold_category_name}
    generic_animal_set = set(generic_animal_category_names)
    non_animal_set = set(non_animal_category_names)

    all_special = null_set | unknown_set | generic_animal_set

    # Check what tiers are present
    has_non_null_non_unknown = any(c not in null_set and c not in unknown_set for c in cats)
    has_specific_animal = any(
        c not in all_special and c not in non_animal_set for c in cats)

    # Null categories are bumped by anything else
    if has_non_null_non_unknown or (cats & unknown_set):
        cats -= null_set

    # Unknown categories are bumped by anything that isn't null or unknown
    if has_non_null_non_unknown:
        cats -= unknown_set

    # Generic animal is bumped by any animal-specific category
    if has_specific_animal:
        cats -= generic_animal_set

    return cats

# ...def _collapse_sequence_categories(...)


def _get_image_predicted_categories(im,
                                    detection_category_id_to_name,
                                    classification_category_id_to_name,
                                    detection_category_mapping,
                                    options):
    """
    For a single MD results image entry, returns a tuple of:

    - a dict mapping predicted category names (lowercase) to their max confidence
    - a dict mapping predicted category names (lowercase) to the number of
      above-threshold classifications for that category
    - a dict mapping classification category names (lowercase) to their max
      confidence, for detections whose classifications were all below threshold
      (i.e. detections we treat as [below_threshold_category_name]).  This is
      used only for display when rendering example images; category name mapping
      and ignored-category filtering are applied later, in _prepare_analysis_data.
    """

    predicted_categories = {}
    predicted_counts = defaultdict(int)

    # For detections we treat as [below_threshold_category_name], the actual
    # below-threshold classifications, preserved for display only
    below_threshold_categories = {}

    has_above_threshold_detection = False

    if im.get('detections') is None:
        return {'empty': 1.0}, {'empty': 1}, {}

    for det in im['detections']:

        if (options.detection_threshold is not None) and (det['conf'] < options.detection_threshold):
            continue

        has_above_threshold_detection = True

        det_category_name = detection_category_id_to_name.get(det['category'], None)
        if det_category_name is None:
            continue

        det_category_name_lower = det_category_name.lower()

        # Do we need to look at classifications?  This will be False if we infer the category
        # from detections alone.
        review_classifications = True

        # Determine whether the detection category should be used as the prediction
        # for this object
        if (det_category_name_lower in detection_category_mapping):

            # If we have classifications and we're supposed to use them in
            # this scenario...
            if ('classifications' in det) and \
                (len(det['classifications']) > 0) and \
                (not options.apply_detection_category_mapping_when_classifications_are_present):
                review_classifications = True
            else:
                mapped_name = detection_category_mapping[det_category_name_lower].lower()
                if mapped_name not in predicted_categories or predicted_categories[mapped_name] < 1.0:
                    predicted_categories[mapped_name] = 1.0
                predicted_counts[mapped_name] += 1
                review_classifications = False

        if review_classifications:

            # Look at classifications
            classifications = det.get('classifications', None)
            has_above_threshold_classification = False

            if classifications is not None:

                for i_cls,cls in enumerate(classifications):

                    if i_cls >= options.max_classifications_per_detection:
                        break

                    cls_id = str(cls[0])
                    cls_conf = cls[1]

                    if cls_conf >= options.classification_confidence_threshold:

                        cls_name = classification_category_id_to_name.get(cls_id, None)
                        if cls_name is not None:
                            cls_name_lower = cls_name.lower()
                            has_above_threshold_classification = True
                            if cls_name_lower not in predicted_categories or \
                                    predicted_categories[cls_name_lower] < cls_conf:
                                predicted_categories[cls_name_lower] = cls_conf
                            predicted_counts[cls_name_lower] += 1

                    # ...if this classification is above threshold

                # ...for each classification

            # ...if there are classifications for this detection

            if not has_above_threshold_classification:

                if below_threshold_category_name not in predicted_categories:
                    predicted_categories[below_threshold_category_name] = 1.0
                predicted_counts[below_threshold_category_name] += 1

                # Preserve the actual (below-threshold) classifications for this
                # detection so we can surface them when rendering example images,
                # even though we're treating this object as
                # [below_threshold_category_name] for analysis.  Classifications are
                # assumed to be sorted by descending confidence, so the first N are
                # the top N (and are all below threshold, since none was above).
                if classifications is not None:
                    for cls in classifications[:options.n_below_threshold_classifications_to_display]:
                        cls_name = classification_category_id_to_name.get(str(cls[0]), None)
                        cls_conf = cls[1]
                        if cls_name is None or cls_conf is None:
                            continue
                        cls_name_lower = cls_name.lower()
                        if cls_name_lower not in below_threshold_categories or \
                                below_threshold_categories[cls_name_lower] < cls_conf:
                            below_threshold_categories[cls_name_lower] = cls_conf

        # ...if we're supposed to look at classifications for this object

    # ...for each detection

    if not has_above_threshold_detection:
        return {'empty': 1.0}, {'empty': 1}, {}

    return predicted_categories, dict(predicted_counts), below_threshold_categories

# ...def _get_image_predicted_categories(...)


def _render_single_image(im, render_constants):
    """
    Renders a single image with bounding boxes to the output folder.

    Args:
        im (dict): image entry from MD results, with an added '_output_path' key
        render_constants (dict): rendering parameters

    Returns:
        dict: result with at least the keys 'success', 'output_path', 'file', and
        'error'
    """

    result = {
        'success': False,
        'output_path': None,
        'error': None,
        'file': im['file']
    }

    # Validate inputs
    if ('detections' not in im) or (im['detections'] is None):

        failure_string = ''
        if 'failure' in im:
            failure_string = im['failure']
        print('Warning: skipping rendering for {}: failure string [{}]'.format(
            im['file'],failure_string))
        result['error'] = 'inference failure'
        return result

    # Expand input dict to local variables
    image_base_dir = render_constants['image_base_dir']
    output_dir = render_constants['output_dir']
    detection_label_map = render_constants['detection_label_map']
    classification_label_map = render_constants['classification_label_map']
    detection_threshold = render_constants['detection_threshold']
    classification_confidence_threshold = render_constants['classification_confidence_threshold']
    output_image_width = render_constants['output_image_width']
    overwrite = render_constants['overwrite']
    max_classifications_per_detection = render_constants['max_classifications_per_detection']

    # Build output filename
    fn_clean = flatten_path(im['file']).replace(' ', '_')
    output_path = os.path.join(output_dir, fn_clean)

    # Skip if already rendered
    if os.path.isfile(output_path) and (not overwrite):

        result['success'] = True
        result['output_path'] = output_path
        result['error'] = 'Skipped rendering, image exists'
        return result

    input_path = os.path.join(image_base_dir, im['file'])

    if not os.path.isfile(input_path):
        print('Warning: image not found: {}'.format(input_path))
        result['error'] = 'image not found'
        return result

    image = vis_utils.open_image(input_path)
    image = vis_utils.resize_image(image, output_image_width)

    vis_utils.render_detection_bounding_boxes(
        im['detections'],
        image,
        label_map=detection_label_map,
        classification_label_map=classification_label_map,
        confidence_threshold=detection_threshold,
        classification_confidence_threshold=classification_confidence_threshold,
        max_classifications=max_classifications_per_detection)

    image.save(output_path)
    result['success'] = True
    result['output_path'] = output_path

    return result

# ...def _render_single_image(...)


def _evenly_spaced_subset(items, n):
    """
    Choose up to [n] evenly-spaced items from [items], preserving order.

    Args:
        items (list): items to choose from
        n (int): number of items to choose; if <= 0, returns an empty list

    Returns:
        list: the chosen items, in the same order they appear in [items]
    """

    if n <= 0:
        return []

    if n >= len(items):
        return list(items)

    # Take the center of each of [n] equal-sized bins; since n < len(items), each bin is at
    # least one item wide, so the chosen indices are unique.
    step = len(items) / n
    return [items[int((i_item + 0.5) * step)] for i_item in range(n)]

# ...def _evenly_spaced_subset(...)


def _sort_sequence_filenames(filenames, gt_fn_to_im):
    """
    Sort the filenames in a sequence by the "frame_num" field in the corresponding GT
    image entries, or by filename if any image in the sequence is missing frame_num.

    Args:
        filenames (list): filenames in this sequence
        gt_fn_to_im (dict): maps filenames to GT image dicts

    Returns:
        list: sorted filenames
    """

    if all((gt_fn_to_im[fn].get('frame_num', None) is not None) for fn in filenames):
        return sorted(filenames, key=lambda fn: (gt_fn_to_im[fn]['frame_num'], fn))
    else:
        return sorted(filenames)

# ...def _sort_sequence_filenames(...)


def _select_sequence_filenames(sorted_filenames, fn_to_frame_pred_categories, max_images):
    """
    Choose which images to display for a sequence.  If the sequence has more than
    [max_images] images, images are chosen in this priority order:

    1. At least one image for each non-null predicted category (the image with the
       highest confidence for that category)
    2. Other images with at least one non-null predicted category (evenly spaced)
    3. Remaining (null) images (evenly spaced)

    "Null" categories are those in null_category_names.

    Args:
        sorted_filenames (list): all filenames in this sequence, sorted in frame order
        fn_to_frame_pred_categories (dict): maps each filename to an image-level dict
            mapping predicted category names to max confidence values
        max_images (int): maximum number of images to choose

    Returns:
        list: the chosen filenames, in frame order
    """

    assert (max_images is not None) and (max_images > 0), \
        'max_images_per_sequence must be a positive integer'

    if len(sorted_filenames) <= max_images:
        return list(sorted_filenames)

    null_set = set(null_category_names)

    # Indices (into sorted_filenames) of the images we've chosen
    selected_indices = set()

    ## Choose at least one image for each non-null predicted category

    # Maps each non-null category to a (confidence, index) tuple for the image with the
    # highest confidence for that category; ties go to the earliest image
    category_to_best_image = {}

    for i_image, fn in enumerate(sorted_filenames):
        for category, conf in fn_to_frame_pred_categories[fn].items():
            if category in null_set:
                continue
            if (category not in category_to_best_image) or \
                    (conf > category_to_best_image[category][0]):
                category_to_best_image[category] = (conf, i_image)

    # In the unlikely event that there are more categories than slots, prefer categories
    # with higher confidence values
    categories = sorted(category_to_best_image.keys(),
                        key=lambda c: (-category_to_best_image[c][0], c))

    for category in categories:
        if len(selected_indices) >= max_images:
            break
        selected_indices.add(category_to_best_image[category][1])

    ## Fill remaining slots with other non-null images, then with null images

    non_null_indices = []
    null_indices = []

    for i_image, fn in enumerate(sorted_filenames):
        if i_image in selected_indices:
            continue
        if any((category not in null_set) for category in fn_to_frame_pred_categories[fn]):
            non_null_indices.append(i_image)
        else:
            null_indices.append(i_image)

    selected_indices.update(
        _evenly_spaced_subset(non_null_indices, max_images - len(selected_indices)))
    selected_indices.update(
        _evenly_spaced_subset(null_indices, max_images - len(selected_indices)))

    return [sorted_filenames[i_image] for i_image in sorted(selected_indices)]

# ...def _select_sequence_filenames(...)


def _get_entity_display_filenames(entity_id, analysis_data, options):
    """
    Get the filenames we should display for an entity (an image or a sequence).

    Args:
        entity_id (str): a filename (for image-level analyses) or a sequence ID (for
            sequence-level analyses)
        analysis_data (dict): analysis data returned by _prepare_analysis_data
        options (ClassificationAnalysisOptions): analysis options

    Returns:
        list: filenames to display for this entity, in display order
    """

    if options.sequence_level_analysis:
        return _select_sequence_filenames(analysis_data['seq_id_to_filenames'][entity_id],
                                          analysis_data['fn_to_frame_pred_categories'],
                                          options.max_images_per_sequence)
    else:
        return [entity_id]

# ...def _get_entity_display_filenames(...)


def _build_category_caption_lines(gt_categories,
                                  pred_categories,
                                  below_threshold_categories,
                                  n_below_threshold_to_display):
    """
    Build the lines of an HTML image caption that describe ground truth and predicted
    categories.

    If this entity includes detections we're treating as [below_threshold_category_name]
    (i.e. detections whose classifications were all below threshold), the caption also
    shows the actual top classifications, even though they were below threshold.

    Args:
        gt_categories (set): ground truth category names for this entity
        pred_categories (dict): predicted category name -> max confidence for this entity
        below_threshold_categories (dict): classification category name -> max confidence
            for below-threshold detections in this entity (may be empty)
        n_below_threshold_to_display (int): maximum number of below-threshold classifications
            to show; if <= 0, the below-threshold line is omitted

    Returns:
        list: HTML strings, one per caption line
    """

    gt_cats_str = ', '.join(sorted(gt_categories))
    pred_cats_str = ', '.join(
        ['{} ({:.2f})'.format(c, conf) for c, conf in sorted(pred_categories.items())])

    lines = []
    lines.append('<b>GT</b>: {}'.format(gt_cats_str))
    lines.append('<b>Pred</b>: {}'.format(pred_cats_str))

    if (n_below_threshold_to_display > 0) and (below_threshold_categories is not None) \
            and (len(below_threshold_categories) > 0):
        top_below = sorted(below_threshold_categories.items(),
                           key=lambda x: (-x[1], x[0]))[:n_below_threshold_to_display]
        below_str = ', '.join(['{} ({:.2f})'.format(c, conf) for c, conf in top_below])
        lines.append('<b>Below threshold</b>: {}'.format(below_str))

    return lines

# ...def _build_category_caption_lines(...)


def _build_html_image_info_list(entity_ids, entity_id_to_display_filenames, analysis_data, options):
    """
    Build the list of image entries (in the format expected by write_html_image_list) for
    a single HTML page.

    For image-level analyses, each image gets a caption with its filename, sequence
    information (if available), and categories.

    For sequence-level analyses, the first image in each sequence gets a caption with
    sequence information (with the sequence ID in a larger font, to make boundaries between
    sequences easy to see) and categories, and every image gets a line with its filename.

    Args:
        entity_ids (list): filenames or sequence IDs to include on this page
        entity_id_to_display_filenames (dict): maps each entity ID to the list of filenames
            to display for that entity (see _get_entity_display_filenames)
        analysis_data (dict): analysis data returned by _prepare_analysis_data
        options (ClassificationAnalysisOptions): analysis options

    Returns:
        list: list of dicts with keys 'filename', 'title', and 'textStyle'
    """

    filename_to_gt_categories = analysis_data['filename_to_gt_categories']
    filename_to_pred_categories = analysis_data['filename_to_pred_categories']
    fn_to_below_threshold_classifications = analysis_data['fn_to_below_threshold_classifications']
    gt_fn_to_im = analysis_data['gt_fn_to_im']

    text_style = 'font-family:verdana,arial,calibri;font-size:80%;' \
        'text-align:left;margin-top:20;margin-bottom:5'

    html_image_info_list = []

    for entity_id in entity_ids:

        display_filenames = entity_id_to_display_filenames[entity_id]
        if len(display_filenames) == 0:
            continue

        # Below-threshold classifications are stored per image; for sequences, merge them
        # across all images in the sequence (not just the displayed images).
        if options.sequence_level_analysis:
            below_threshold_categories = {}
            for fn in analysis_data['seq_id_to_filenames'][entity_id]:
                for category, conf in fn_to_below_threshold_classifications.get(fn, {}).items():
                    if (category not in below_threshold_categories) or \
                            (below_threshold_categories[category] < conf):
                        below_threshold_categories[category] = conf
        else:
            below_threshold_categories = fn_to_below_threshold_classifications.get(entity_id, {})

        category_lines = _build_category_caption_lines(
            filename_to_gt_categories.get(entity_id, set()),
            filename_to_pred_categories.get(entity_id, {}),
            below_threshold_categories,
            options.n_below_threshold_classifications_to_display)

        for i_fn, fn in enumerate(display_filenames):

            gt_im = gt_fn_to_im[fn]
            file_line = '<b>File</b>: {}'.format(fn)

            if options.sequence_level_analysis:

                # The first image in each sequence gets the full caption, subsequent images
                # just get their filename
                if i_fn == 0:
                    lines = ['<span style="font-size:150%;"><b>Sequence ID</b>: {}</span>'.format(
                        entity_id)]
                    if gt_im.get('seq_num_frames', None) is not None:
                        n_frames_line = '<b>Number of frames</b>: {}'.format(gt_im['seq_num_frames'])
                        if len(display_filenames) < gt_im['seq_num_frames']:
                            n_frames_line += ' (showing {})'.format(len(display_filenames))
                        lines.append(n_frames_line)
                    lines.extend(category_lines)
                    lines.append(file_line)
                else:
                    lines = [file_line]

            else:

                lines = [file_line]
                if gt_im.get('seq_id', None) is not None:
                    lines.append('<b>Sequence ID</b>: {}'.format(gt_im['seq_id']))
                if gt_im.get('seq_num_frames', None) is not None:
                    lines.append('<b>Number of frames</b>: {}'.format(gt_im['seq_num_frames']))
                lines.extend(category_lines)

            # ...if this is a sequence-level analysis

            fn_clean = flatten_path(fn).replace(' ', '_')

            html_image_info = {
                'filename': 'images/' + fn_clean,
                'title': '<br/>'.join(lines),
                'textStyle': text_style
            }
            html_image_info_list.append(html_image_info)

        # ...for each image we're displaying for this entity

    # ...for each entity

    return html_image_info_list

# ...def _build_html_image_info_list(...)


#%% Core functions

def _prepare_analysis_data(options):
    """
    Load results and ground truth files, build category assignments, apply filtering
    and aggregation options, and return the prepared data needed for analysis and
    rendering.

    Args:
        options (ClassificationAnalysisOptions): options object defining filenames
            and analysis parameters.

    Returns:
        dict: prepared analysis data with keys:
            - filename_to_gt_categories
            - filename_to_pred_categories
            - filename_to_pred_counts
            - fn_to_below_threshold_classifications
            - fn_to_frame_pred_categories (image-level predictions, even for
              sequence-level analyses)
            - seq_id_to_filenames (sequence ID -> filenames in frame order, only
              for sequence-level analyses, otherwise None)
            - active_categories
            - category_to_index
            - results_fn_to_im
            - gt_fn_to_im
            - gt_data
            - detection_category_id_to_name
            - classification_category_id_to_name
            - detection_threshold
            - categories_to_ignore
    """

    ## Setup and defaults

    if options.detection_category_mapping is None:
        detection_category_mapping = {k.lower(): v.lower()
                                      for k, v in default_detection_category_mapping.items()}
    else:
        detection_category_mapping = {k.lower(): v.lower()
                                      for k, v in options.detection_category_mapping.items()}

    ## Load files

    print('Loading results from {}'.format(options.results_file))
    results_data = load_md_or_speciesnet_file(options.results_file)

    detection_threshold = options.detection_threshold

    if detection_threshold is None:

        detection_threshold = get_typical_confidence_threshold_from_results(results_data)
        print('Using auto-detected confidence threshold: {}'.format(detection_threshold))

        # Modify the detection threshold in "options" so it will get used in nested calls,
        # e.g. to _get_image_predicted_categories()
        options.detection_threshold = detection_threshold

    print('Loading ground truth from {}'.format(options.gt_file))
    with open(options.gt_file, 'r') as f:
        gt_data = json.load(f)

    # Build category maps
    detection_category_id_to_name = results_data.get('detection_categories', {})
    classification_category_id_to_name = results_data.get('classification_categories', {})

    gt_category_id_to_name = {}
    for c in gt_data['categories']:
        gt_category_id_to_name[c['id']] = c['name'].lower()

    # Normalize filenames (backslash -> forward slash)
    for im in results_data['images']:
        im['file'] = im['file'].replace('\\', '/')

    for im in gt_data['images']:
        im['file_name'] = im['file_name'].replace('\\', '/')

    ## Validate file compatibility

    results_fn_to_im = {}
    for im in results_data['images']:
        results_fn_to_im[im['file']] = im

    gt_fn_to_im = {}
    for im in gt_data['images']:
        gt_fn_to_im[im['file_name']] = im

    common_filenames = set(results_fn_to_im.keys()) & set(gt_fn_to_im.keys())
    results_only = set(results_fn_to_im.keys()) - set(gt_fn_to_im.keys())
    gt_only = set(gt_fn_to_im.keys()) - set(results_fn_to_im.keys())

    print('{} images in common between results and ground truth'.format(len(common_filenames)))

    if len(results_only) > 0:
        print('Warning: {} images in results but not in ground truth (GT has {}, results have {})'.format(
            len(results_only),len(gt_fn_to_im),len(results_fn_to_im)))
    if len(gt_only) > 0:
        print('Warning: {} images in ground truth but not in results (GT has {}, results have {})'.format(
            len(gt_only),len(gt_fn_to_im),len(results_fn_to_im)))

    assert len(common_filenames) > 0, \
        'No images in common between results and ground truth'

    ## Build GT category assignments

    gt_image_id_to_annotations = defaultdict(list)
    for ann in gt_data['annotations']:
        gt_image_id_to_annotations[ann['image_id']].append(ann)

    filename_to_gt_categories = {}
    n_images_without_annotations = 0

    # Convert ctegory mappings to lowercase
    gt_category_name_mappings = None

    if options.gt_category_name_mappings is not None:
        gt_category_name_mappings = {}
        for k in options.gt_category_name_mappings:
            v = options.gt_category_name_mappings[k]
            gt_category_name_mappings[k.lower()] = v.lower()

    for im in gt_data['images']:

        fn = im['file_name']
        if fn not in common_filenames:
            continue

        annotations = gt_image_id_to_annotations.get(im['id'], [])
        if len(annotations) == 0:
            n_images_without_annotations += 1
            continue

        gt_cats = set()
        for ann in annotations:
            cat_name = gt_category_id_to_name[ann['category_id']].lower()
            if gt_category_name_mappings is not None:
                cat_name = gt_category_name_mappings.get(cat_name, cat_name)
            gt_cats.add(cat_name)

        filename_to_gt_categories[fn] = gt_cats

    # ...for each filename

    if n_images_without_annotations > 0:
        print('Warning: {} images in GT with no annotations (excluded)'.format(
            n_images_without_annotations))

    print('{} images with ground truth annotations'.format(len(filename_to_gt_categories)))

    ## Build predicted category assignments

    filename_to_pred_categories = {}
    filename_to_pred_counts = {}

    # Per-filename below-threshold classifications, preserved for display when
    # rendering example images (see _get_image_predicted_categories).  Keyed by
    # filename (not entity), and used only for captions.
    fn_to_below_threshold_classifications = {}

    for fn in filename_to_gt_categories:

        im = results_fn_to_im[fn]

        pred_cats, pred_counts, below_threshold_cats = _get_image_predicted_categories(
            im,
            detection_category_id_to_name,
            classification_category_id_to_name,
            detection_category_mapping,
            options)

        # Possibly remap predicted category names.  Category name mapping is applied
        # to the below-threshold display categories too, so they behave as if the
        # results file had been remapped before reaching this module.
        if options.predicted_category_name_mappings is not None:

            mapped_cats = {}
            mapped_counts = {}
            for cat_name, conf in pred_cats.items():
                mapped_name = options.predicted_category_name_mappings.get(cat_name, cat_name)
                mapped_cats[mapped_name] = max(conf, mapped_cats.get(mapped_name, 0))
            for cat_name, count in pred_counts.items():
                mapped_name = options.predicted_category_name_mappings.get(cat_name, cat_name)
                mapped_counts[mapped_name] = count + mapped_counts.get(mapped_name, 0)
            pred_cats = mapped_cats
            pred_counts = mapped_counts

            mapped_below = {}
            for cat_name, conf in below_threshold_cats.items():
                mapped_name = options.predicted_category_name_mappings.get(cat_name, cat_name)
                mapped_below[mapped_name] = max(conf, mapped_below.get(mapped_name, 0))
            below_threshold_cats = mapped_below

        filename_to_pred_categories[fn] = pred_cats
        filename_to_pred_counts[fn] = pred_counts
        fn_to_below_threshold_classifications[fn] = below_threshold_cats

    # ...for each filename

    ## Filter ignored categories

    categories_to_ignore = set()
    if options.categories_to_ignore is not None:
        categories_to_ignore = set(c.lower() for c in options.categories_to_ignore)

    if len(categories_to_ignore) > 0:

        print('Ignoring {} categories: {}'.format(
            len(categories_to_ignore), sorted(categories_to_ignore)))

        # Remove ignored categories from GT
        fns_to_remove = []
        for fn in filename_to_gt_categories:
            filename_to_gt_categories[fn] -= categories_to_ignore
            if len(filename_to_gt_categories[fn]) == 0:
                fns_to_remove.append(fn)

        for fn in fns_to_remove:
            del filename_to_gt_categories[fn]
            del filename_to_pred_categories[fn]
            del filename_to_pred_counts[fn]
            del fn_to_below_threshold_classifications[fn]

        if len(fns_to_remove) > 0:
            print('  {} images excluded because all their GT categories were ignored'.format(
                len(fns_to_remove)))

        # Remove ignored categories from predictions.  Ignored categories are also
        # removed from the below-threshold display categories, so they behave as if
        # the results file had been filtered before reaching this module.
        for fn in filename_to_pred_categories:
            for cat in categories_to_ignore:
                filename_to_pred_categories[fn].pop(cat, None)
                filename_to_pred_counts[fn].pop(cat, None)
                fn_to_below_threshold_classifications[fn].pop(cat, None)

        print('{} images remaining after filtering'.format(len(filename_to_gt_categories)))

    # ...if we're supposed to ignore some categories

    # Preserve image-level predictions (used to choose which images to display for
    # each sequence), since the dicts below are replaced for sequence-level analyses
    fn_to_frame_pred_categories = dict(filename_to_pred_categories)

    seq_id_to_filenames = None

    ## Sequence-level aggregation

    if options.sequence_level_analysis:

        # Build filename -> seq_id map from GT
        filename_to_seq_id = {}
        for im in gt_data['images']:
            fn = im['file_name']
            if fn in filename_to_gt_categories:
                assert 'seq_id' in im, \
                    'Image {} has no seq_id; sequence-level analysis requires seq_id'.format(fn)
                filename_to_seq_id[fn] = im['seq_id']

        # Group filenames by seq_id
        seq_id_to_filenames = defaultdict(list)
        for fn, seq_id in filename_to_seq_id.items():
            seq_id_to_filenames[seq_id].append(fn)

        # Sort filenames within each sequence in frame order
        seq_id_to_filenames = {seq_id: _sort_sequence_filenames(filenames, gt_fn_to_im)
                               for seq_id, filenames in seq_id_to_filenames.items()}

        # Aggregate GT and predictions per sequence
        seq_filename_to_gt_categories = {}
        seq_filename_to_pred_categories = {}
        seq_filename_to_pred_counts = {}

        for seq_id, filenames in seq_id_to_filenames.items():

            gt_union = set()
            pred_union = {}
            pred_count_union = defaultdict(int)
            for fn in filenames:
                gt_union |= filename_to_gt_categories[fn]
                for cat, conf in filename_to_pred_categories[fn].items():
                    if cat not in pred_union or pred_union[cat] < conf:
                        pred_union[cat] = conf
                for cat, count in filename_to_pred_counts[fn].items():
                    pred_count_union[cat] += count

            # Collapse category hierarchies for the sequence; e.g. if a sequence
            # has both "empty" and "deer" predictions, remove "empty".
            collapsed_gt = _collapse_sequence_categories(gt_union)
            gt_union = collapsed_gt

            collapsed_pred = _collapse_sequence_categories(set(pred_union.keys()))
            removed_pred_cats = set(pred_union.keys()) - collapsed_pred
            for cat in removed_pred_cats:
                del pred_union[cat]
                pred_count_union.pop(cat, None)

            seq_filename_to_gt_categories[seq_id] = gt_union
            seq_filename_to_pred_categories[seq_id] = pred_union
            seq_filename_to_pred_counts[seq_id] = dict(pred_count_union)

        # ...for each sequence

        # Replace image-level dicts with sequence-level dicts
        filename_to_gt_categories = seq_filename_to_gt_categories
        filename_to_pred_categories = seq_filename_to_pred_categories
        filename_to_pred_counts = seq_filename_to_pred_counts

        print('{} sequences for analysis'.format(len(filename_to_gt_categories)))

    # ...if we're doing a sequence-level analysis

    ## Collapse ground truth to single label per image/sequence

    if options.single_label_per_image:

        for entity_id in filename_to_gt_categories:

            gt_cats = filename_to_gt_categories[entity_id]
            if len(gt_cats) <= 1:
                continue

            if options.sequence_level_analysis:
                # Break ties by count (how many images have this category), then
                # alphabetically.
                seq_id = entity_id
                filenames_in_seq = seq_id_to_filenames[seq_id]
                cat_counts = defaultdict(int)
                for fn in filenames_in_seq:
                    # Use the original per-image GT (before sequence aggregation),
                    # but we already replaced that dict.  We can recount from
                    # gt_image_id_to_annotations.
                    gt_im = gt_fn_to_im[fn]
                    anns = gt_image_id_to_annotations.get(gt_im['id'], [])
                    for ann in anns:
                        cat_name = gt_category_id_to_name[ann['category_id']].lower()
                        if cat_name not in categories_to_ignore:
                            cat_counts[cat_name] += 1
                # Pick by count (descending), then alphabetically
                winner = max(gt_cats, key=lambda c: (cat_counts.get(c, 0), -ord(c[0])))
                # More robust: sort by (-count, name)
                winner = sorted(gt_cats, key=lambda c: (-cat_counts.get(c, 0), c))[0]
            else:
                # Image-level: break ties alphabetically
                winner = sorted(gt_cats)[0]

            filename_to_gt_categories[entity_id] = {winner}

        # ...for each image or sequence

        print('Collapsed ground truth to single label per {}'.format(
            'sequence' if options.sequence_level_analysis else 'image'))

    # ...if we're supposed to collapse ground truth to a single label per image/sequence

    ## Collapse predictions to single label per image/sequence

    if options.single_prediction_per_image:

        for entity_id in filename_to_pred_categories:

            pred_cats = filename_to_pred_categories[entity_id]
            if len(pred_cats) <= 1:
                continue

            counts = filename_to_pred_counts[entity_id]

            # Pick by count (descending), then max confidence (descending),
            # then alphabetically
            winner = sorted(
                pred_cats.keys(),
                key=lambda c: (-counts.get(c, 0), -pred_cats[c], c))[0]

            winner_conf = pred_cats[winner]
            filename_to_pred_categories[entity_id] = {winner: winner_conf}
            filename_to_pred_counts[entity_id] = {winner: counts.get(winner, 1)}

        print('Collapsed predictions to single label per {}'.format(
            'sequence' if options.sequence_level_analysis else 'image'))

        # ...for each image or sequence

    # ...if we are collapsing to a single prediction per image

    ## Determine active categories

    all_gt_categories = set()
    for cats in filename_to_gt_categories.values():
        all_gt_categories |= cats

    all_pred_categories = set()
    for cats in filename_to_pred_categories.values():
        all_pred_categories |= set(cats.keys())

    active_categories = sorted(all_gt_categories | all_pred_categories)

    print('{} active categories'.format(len(active_categories)))

    category_to_index = {cat: i for i, cat in enumerate(active_categories)}

    return {
        'filename_to_gt_categories': filename_to_gt_categories,
        'filename_to_pred_categories': filename_to_pred_categories,
        'filename_to_pred_counts': filename_to_pred_counts,
        'fn_to_below_threshold_classifications': fn_to_below_threshold_classifications,
        'fn_to_frame_pred_categories': fn_to_frame_pred_categories,
        'seq_id_to_filenames': seq_id_to_filenames,
        'active_categories': active_categories,
        'category_to_index': category_to_index,
        'results_fn_to_im': results_fn_to_im,
        'gt_fn_to_im': gt_fn_to_im,
        'gt_data': gt_data,
        'detection_category_id_to_name': detection_category_id_to_name,
        'classification_category_id_to_name': classification_category_id_to_name,
        'detection_threshold': detection_threshold,
        'categories_to_ignore': categories_to_ignore
    }

# ...def _prepare_analysis_data(...)


def analyze_classification_results(options):
    """
    Perform precision-recall analysis on classification results.

    Args:
        options (ClassificationAnalysisOptions): options object defining filenames
            and analysis parameters.

    Returns:
        AnalysisResults: results of the classification analysis
    """

    # We may manipulate some properties within options, e.g. if we may
    # choose a confidence threshold based on the detector version if a
    # threshold was not provided, so copy the options struct first.
    options = deepcopy(options)

    analysis_data = _prepare_analysis_data(options)

    filename_to_gt_categories = analysis_data['filename_to_gt_categories']
    filename_to_pred_categories = analysis_data['filename_to_pred_categories']
    active_categories = analysis_data['active_categories']
    category_to_index = analysis_data['category_to_index']
    results_fn_to_im = analysis_data['results_fn_to_im']
    detection_category_id_to_name = analysis_data['detection_category_id_to_name']
    classification_category_id_to_name = analysis_data['classification_category_id_to_name']
    detection_threshold = analysis_data['detection_threshold']
    categories_to_ignore = analysis_data['categories_to_ignore']

    ## Build confusion matrix

    n_categories = len(active_categories)
    confusion_matrix = np.zeros((n_categories, n_categories), dtype=int)

    # Maps (true_cat, pred_cat) -> list of filenames/seq_ids
    true_pred_to_filenames = defaultdict(list)

    for entity_id in filename_to_gt_categories:

        gt_cats = filename_to_gt_categories[entity_id]
        pred_cats = filename_to_pred_categories[entity_id]

        for true_cat in gt_cats:

            for pred_cat in pred_cats:

                # For off-diagonal entries, skip cases where both categories are
                # correctly present, i.e. the predicted category is in GT and the
                # true category was also predicted.  In this case the cross-product
                # would create a spurious "misprediction" entry.
                if true_cat != pred_cat:
                    if pred_cat in gt_cats and true_cat in pred_cats:
                        continue

                true_idx = category_to_index[true_cat]
                pred_idx = category_to_index[pred_cat]
                confusion_matrix[true_idx, pred_idx] += 1
                true_pred_to_filenames[(true_cat, pred_cat)].append(entity_id)

            # ...for each predicted category

        # ...for each true category

    # ...for each image or sequence

    ## Compute metrics

    # Count entities (images/sequences) per category, independent of the
    # confusion matrix.  N(GT) = number of entities where this category is in
    # the ground truth.  N(Pred) = number of entities where this category was
    # predicted at least once with above-threshold confidence.
    gt_entity_counts = defaultdict(int)
    pred_entity_counts = defaultdict(int)

    for entity_id in filename_to_gt_categories:
        for cat in filename_to_gt_categories[entity_id]:
            gt_entity_counts[cat] += 1
        for cat in filename_to_pred_categories[entity_id]:
            pred_entity_counts[cat] += 1

    per_category_results = {}
    total_tp = 0
    total_predicted = 0
    total_gt = 0

    for cat in active_categories:

        idx = category_to_index[cat]
        tp = confusion_matrix[idx, idx]
        fp = int(confusion_matrix[:, idx].sum()) - tp
        fn = int(confusion_matrix[idx, :].sum()) - tp

        n_gt = gt_entity_counts[cat]
        n_pred = pred_entity_counts[cat]

        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (2 * precision * recall) / (precision + recall) if ((precision + recall) > 0) else 0.0

        per_category_results[cat] = {
            'precision': precision,
            'recall': recall,
            'f1': f1,
            'n_ground_truth': int(n_gt),
            'n_predicted': int(n_pred),
            'tp': int(tp),
            'fp': int(fp),
            'fn': int(fn)
        }

        total_tp += tp
        total_predicted += (tp + fp)
        total_gt += (tp + fn)

    # ...for each category

    # Compute per-image micro precision and recall.
    #
    # When computed from the confusion matrix, micro precision always
    # equals micro recall (because total column sums == total row sums ==
    # total matrix entries).  Instead, we compute per-image set-based metrics:
    #
    #   micro_precision = sum(|GT ∩ pred|) / sum(|pred|)
    #   micro_recall    = sum(|GT ∩ pred|) / sum(|GT|)
    #
    # These can differ when images have multiple GT and/or predicted categories.

    sum_intersection = 0
    sum_gt_size = 0
    sum_pred_size = 0

    for entity_id in filename_to_gt_categories:

        gt_cats = filename_to_gt_categories[entity_id]
        pred_cats_set = set(filename_to_pred_categories[entity_id].keys())
        sum_intersection += len(gt_cats & pred_cats_set)
        sum_gt_size += len(gt_cats)
        sum_pred_size += len(pred_cats_set)

    micro_precision = sum_intersection / sum_pred_size if sum_pred_size > 0 else 0.0
    micro_recall = sum_intersection / sum_gt_size if sum_gt_size > 0 else 0.0
    micro_f1 = (2 * micro_precision * micro_recall) / (micro_precision + micro_recall) \
        if (micro_precision + micro_recall) > 0 else 0.0

    f1_values = [per_category_results[cat]['f1'] for cat in active_categories
                 if per_category_results[cat]['n_ground_truth'] > 0]
    macro_f1 = np.mean(f1_values) if len(f1_values) > 0 else 0.0

    matrix_sum = confusion_matrix.sum()
    diagonal_sum = np.trace(confusion_matrix)
    accuracy = diagonal_sum / matrix_sum if matrix_sum > 0 else 0.0

    print('\nOverall metrics:')
    print('  Accuracy: {:.4f}'.format(accuracy))
    print('  Macro F1: {:.4f}'.format(macro_f1))
    print('  Micro precision: {:.4f}'.format(micro_precision))
    print('  Micro recall: {:.4f}'.format(micro_recall))
    print('  Micro F1: {:.4f}'.format(micro_f1))

    ## Generate HTML output

    html_output_file = None

    if options.html_output_dir is not None:

        assert options.image_base_dir is not None, \
            'image_base_dir is required when html_output_dir is specified'

        os.makedirs(options.html_output_dir, exist_ok=True)
        preview_images_folder = os.path.join(options.html_output_dir, 'images')
        os.makedirs(preview_images_folder, exist_ok=True)

        # Determine which images to render

        # Collect non-empty cells and their filenames
        non_empty_cells = {}
        for (true_cat, pred_cat), entity_ids in true_pred_to_filenames.items():
            if len(entity_ids) > 0:
                non_empty_cells[(true_cat, pred_cat)] = entity_ids

        # Build misprediction data with separate FP and FN perspectives.
        #
        # FP perspective ("mispredicted as this category"): for each predicted
        # category that is NOT in the ground truth, pair with each GT category.
        # mispred_fp[pred_cat][true_cat] -> [entity_ids]
        mispred_fp = defaultdict(lambda: defaultdict(list))
        #
        # FN perspective ("mispredicted as"): for each GT category that is NOT
        # among the predictions, pair with each predicted category.
        # mispred_fn[true_cat][pred_cat] -> [entity_ids]
        mispred_fn = defaultdict(lambda: defaultdict(list))

        for entity_id in filename_to_gt_categories:
            gt_cats = filename_to_gt_categories[entity_id]
            pred_cats = set(filename_to_pred_categories[entity_id].keys())

            # FP: predicted categories not in GT
            wrong_preds = pred_cats - gt_cats
            for pred_cat in wrong_preds:
                for true_cat in gt_cats:
                    mispred_fp[pred_cat][true_cat].append(entity_id)

            # FN: GT categories not in predictions
            missed_gts = gt_cats - pred_cats
            for true_cat in missed_gts:
                for pred_cat in pred_cats:
                    mispred_fn[true_cat][pred_cat].append(entity_id)

        # Build top-N summaries and collect entity lists for per-cell pages
        mispredicted_as_this = {}
        fp_entities = {}  # (pred_cat, true_cat) -> [entity_ids]

        this_was_mispredicted_as = {}
        fn_entities = {}  # (true_cat, pred_cat) -> [entity_ids]

        n_mispred_for_mispred = options.n_mispredictions_for_table

        for cat in active_categories:

            col_entries = []
            for other_cat, entity_ids in mispred_fp.get(cat, {}).items():
                if len(entity_ids) > 0:
                    col_entries.append((other_cat, len(entity_ids)))
                    fp_entities[(cat, other_cat)] = entity_ids
            col_entries.sort(key=lambda x: -x[1])
            mispredicted_as_this[cat] = col_entries[:n_mispred_for_mispred]

            row_entries = []
            for other_cat, entity_ids in mispred_fn.get(cat, {}).items():
                if len(entity_ids) > 0:
                    row_entries.append((other_cat, len(entity_ids)))
                    fn_entities[(cat, other_cat)] = entity_ids
            row_entries.sort(key=lambda x: -x[1])
            this_was_mispredicted_as[cat] = row_entries[:n_mispred_for_mispred]

        # ...for each category

        # Determine which misprediction cells need pages (FP and FN separately)
        fp_non_empty_cells = {}
        for (pred_cat, true_cat), entity_ids in fp_entities.items():
            # Only generate pages for cells that appear in the top-N summaries
            if any(true_cat == other_cat
                   for other_cat, _ in mispredicted_as_this.get(pred_cat, [])):
                fp_non_empty_cells[('fp', pred_cat, true_cat)] = entity_ids

        fn_non_empty_cells = {}
        for (true_cat, pred_cat), entity_ids in fn_entities.items():
            if any(pred_cat == other_cat
                   for other_cat, _ in this_was_mispredicted_as.get(true_cat, [])):
                fn_non_empty_cells[('fn', true_cat, pred_cat)] = entity_ids

        # Determine how many images to sample per cell across regular, FP
        # misprediction, and FN misprediction cells.  First cap each at
        # max_images_per_cell, then scale down proportionally if the combined
        # total exceeds max_total_images.
        cell_desired_counts = {}
        for key, entity_ids in non_empty_cells.items():
            cell_desired_counts[key] = min(len(entity_ids), options.max_images_per_cell)
        for key, entity_ids in fp_non_empty_cells.items():
            cell_desired_counts[key] = min(len(entity_ids), options.max_images_per_cell)
        for key, entity_ids in fn_non_empty_cells.items():
            cell_desired_counts[key] = min(len(entity_ids), options.max_images_per_cell)

        total_desired = sum(cell_desired_counts.values())

        if total_desired > options.max_total_images and total_desired > 0:
            scale = options.max_total_images / total_desired
            for key in cell_desired_counts:
                cell_desired_counts[key] = max(1, int(cell_desired_counts[key] * scale))

        # Sample entities per cell
        rng = random.Random(options.random_seed)
        sampled_cells = {}

        for key, entity_ids in non_empty_cells.items():
            n_sample = cell_desired_counts[key]
            if len(entity_ids) <= n_sample:
                sampled_cells[key] = list(entity_ids)
            else:
                sampled_cells[key] = rng.sample(entity_ids, n_sample)

        sampled_fp_cells = {}
        for key, entity_ids in fp_non_empty_cells.items():
            n_sample = cell_desired_counts[key]
            if len(entity_ids) <= n_sample:
                sampled_fp_cells[(key[1], key[2])] = list(entity_ids)
            else:
                sampled_fp_cells[(key[1], key[2])] = rng.sample(entity_ids, n_sample)

        sampled_fn_cells = {}
        for key, entity_ids in fn_non_empty_cells.items():
            n_sample = cell_desired_counts[key]
            if len(entity_ids) <= n_sample:
                sampled_fn_cells[(key[1], key[2])] = list(entity_ids)
            else:
                sampled_fn_cells[(key[1], key[2])] = rng.sample(entity_ids, n_sample)

        # Choose the images to display for each sampled entity.  For sequence-level
        # analyses, this chooses up to max_images_per_sequence images per sequence.
        entity_id_to_display_filenames = {}

        for sampled_entity_ids in list(sampled_cells.values()) + \
                list(sampled_fp_cells.values()) + list(sampled_fn_cells.values()):
            for entity_id in sampled_entity_ids:
                if entity_id not in entity_id_to_display_filenames:
                    entity_id_to_display_filenames[entity_id] = \
                        _get_entity_display_filenames(entity_id, analysis_data, options)

        # Collect all unique filenames that need rendering
        filenames_to_render = set()
        for display_filenames in entity_id_to_display_filenames.values():
            filenames_to_render.update(display_filenames)

        # Build image entries for rendering
        images_to_render = []
        for fn in filenames_to_render:
            if fn in results_fn_to_im:
                images_to_render.append(results_fn_to_im[fn])

        if options.sequence_level_analysis:
            print('\nRendering {} images from {} sequences...'.format(
                len(images_to_render), len(entity_id_to_display_filenames)))
        else:
            print('\nRendering {} images...'.format(len(images_to_render)))

        # Render images
        render_constants = {
            'image_base_dir': options.image_base_dir,
            'output_dir': preview_images_folder,
            'detection_label_map': detection_category_id_to_name,
            'classification_label_map': classification_category_id_to_name,
            'detection_threshold': detection_threshold,
            'classification_confidence_threshold': options.classification_confidence_threshold,
            'output_image_width': options.output_image_width,
            'overwrite': options.overwrite,
            'max_classifications_per_detection': options.max_classifications_per_detection
        }

        if options.rendering_workers > 1 and len(images_to_render) > 1:

            if options.rendering_pool_type == 'threads':
                pool = ThreadPool(options.rendering_workers)
                worker_string = 'threads'
            else:
                pool = Pool(options.rendering_workers)
                worker_string = 'processes'

            print('Rendering with {} {}'.format(options.rendering_workers, worker_string))

            try:
                rendering_results = list(tqdm(
                    pool.imap(
                        partial(_render_single_image, render_constants=render_constants),
                        images_to_render),
                    total=len(images_to_render)))
            finally:
                pool.close()
                pool.join()
        else:

            rendering_results = []
            for im in tqdm(images_to_render):
                rendering_results.append(_render_single_image(im, render_constants))

        # ...if we are parallelizing rendering

        n_success = sum(1 for r in rendering_results if r['success'])
        print('Successfully rendered {} of {} images'.format(n_success, len(images_to_render)))

        # Generate per-cell HTML pages

        for (true_cat, pred_cat), entity_ids in sampled_cells.items():

            html_image_info_list = _build_html_image_info_list(
                entity_ids, entity_id_to_display_filenames, analysis_data, options)

            cell_html_filename = 'predicted_{}_true_{}.html'.format(
                pred_cat.replace(' ', '_').replace('/', '_'),
                true_cat.replace(' ', '_').replace('/', '_'))
            cell_html_path = os.path.join(options.html_output_dir, cell_html_filename)

            cell_title = 'True: {}, Predicted: {}'.format(true_cat, pred_cat)
            cell_options = {
                'headerHtml': '<h1>{}</h1>'.format(cell_title),
                'maxFiguresPerHtmlFile': options.max_images_per_html_file
            }

            write_html_image_list(
                filename=cell_html_path,
                images=html_image_info_list,
                options=cell_options)

        # ...for each cell

        # Generate per-cell HTML pages for misprediction subsets.
        #
        # FP and FN perspectives have separate pages because they can contain
        # different entity sets for the same (true_cat, pred_cat) pair.

        def _fp_cell_html_filename(pred_cat, true_cat):
            return 'fp_predicted_{}_true_{}.html'.format(
                pred_cat.replace(' ', '_').replace('/', '_'),
                true_cat.replace(' ', '_').replace('/', '_'))

        def _fn_cell_html_filename(true_cat, pred_cat):
            return 'fn_true_{}_predicted_{}.html'.format(
                true_cat.replace(' ', '_').replace('/', '_'),
                pred_cat.replace(' ', '_').replace('/', '_'))

        # FP pages: "mispredicted as this category"
        for (pred_cat, true_cat), entity_ids in sampled_fp_cells.items():

            html_image_info_list = _build_html_image_info_list(
                entity_ids, entity_id_to_display_filenames, analysis_data, options)
            cell_html_path = os.path.join(
                options.html_output_dir,
                _fp_cell_html_filename(pred_cat, true_cat))
            cell_title = 'Mispredicted as: {} (true: {})'.format(pred_cat, true_cat)

            write_html_image_list(
                filename=cell_html_path,
                images=html_image_info_list,
                options={
                    'headerHtml': '<h1>{}</h1>'.format(cell_title),
                    'maxFiguresPerHtmlFile': options.max_images_per_html_file
                })

        # FN pages: "mispredicted as" (this true category was missed)
        for (true_cat, pred_cat), entity_ids in sampled_fn_cells.items():

            html_image_info_list = _build_html_image_info_list(
                entity_ids, entity_id_to_display_filenames, analysis_data, options)
            cell_html_path = os.path.join(
                options.html_output_dir,
                _fn_cell_html_filename(true_cat, pred_cat))
            cell_title = 'True: {}, mispredicted as: {}'.format(true_cat, pred_cat)

            write_html_image_list(
                filename=cell_html_path,
                images=html_image_info_list,
                options={
                    'headerHtml': '<h1>{}</h1>'.format(cell_title),
                    'maxFiguresPerHtmlFile': options.max_images_per_html_file
                })

        # ...for each misprediction cell

        # Generate index.html

        # Helper to build a cell subpage filename
        def _cell_html_filename(pred_cat, true_cat):
            return 'predicted_{}_true_{}.html'.format(
                pred_cat.replace(' ', '_').replace('/', '_'),
                true_cat.replace(' ', '_').replace('/', '_'))

        # Build per-category misprediction summaries (top-N from off-diagonal)
        n_mispred = options.n_mispredictions_for_table

        # "Mispredicted as this category" = FP column: other true categories
        # predicted as this one (off-diagonal entries in this category's column)
        mispredicted_as = {}

        # "This was mispredicted as" = FN row: this true category predicted as
        # other categories (off-diagonal entries in this category's row)
        this_mispredicted_as = {}

        for cat in active_categories:

            idx = category_to_index[cat]

            # Column: which true categories were predicted as this one?
            col_entries = []
            for other_cat in active_categories:
                if other_cat == cat:
                    continue
                other_idx = category_to_index[other_cat]
                count = int(confusion_matrix[other_idx, idx])
                if count > 0:
                    col_entries.append((other_cat, count))
            col_entries.sort(key=lambda x: -x[1])
            mispredicted_as[cat] = col_entries[:n_mispred]

            # Row: what was this true category predicted as?
            row_entries = []
            for other_cat in active_categories:
                if other_cat == cat:
                    continue
                other_idx = category_to_index[other_cat]
                count = int(confusion_matrix[idx, other_idx])
                if count > 0:
                    row_entries.append((other_cat, count))
            row_entries.sort(key=lambda x: -x[1])
            this_mispredicted_as[cat] = row_entries[:n_mispred]

        # ...for each category

        style_header = """<head>
    <style type="text/css">
    a { text-decoration: none; }
    body { font-family: segoe ui, calibri, "trebuchet ms", verdana, arial, sans-serif; }
    div.contentdiv { margin-left: 20px; }
    table.result-table { border:1px solid black; border-collapse: collapse; margin-left:50px;}
    td,th { padding:10px; border:1px solid #ddd; }
    th.sortable { cursor: pointer; user-select: none; }
    th.sortable:hover { background-color: #e8e8e8; }
    th.sortable::after { content: " \\2195"; font-size: 80%; color: #999; }
    .rotate {
      padding:0px;
      writing-mode:vertical-lr;
      -webkit-transform: rotate(-180deg);
      -moz-transform: rotate(-180deg);
      -ms-transform: rotate(-180deg);
      -o-transform: rotate(-180deg);
      transform: rotate(-180deg);
    }
    .metrics-table td { text-align: right; padding: 5px 15px; }
    .metrics-table td:first-child { text-align: left; font-weight: bold; }
    .mispred-cell { font-size: 85%; line-height: 1.6; }
    </style>
    <script>
    function sortTable(tableId, colIdx, type) {
      var table = document.getElementById(tableId);
      var tbody = table.tBodies[0];
      var rows = Array.from(tbody.rows);
      var asc = table.getAttribute('data-sort-col') == colIdx &&
                table.getAttribute('data-sort-dir') == 'asc' ? false : true;
      rows.sort(function(a, b) {
        var va = a.cells[colIdx].getAttribute('data-val') || a.cells[colIdx].textContent;
        var vb = b.cells[colIdx].getAttribute('data-val') || b.cells[colIdx].textContent;
        if (type === 'num') { va = parseFloat(va) || 0; vb = parseFloat(vb) || 0; }
        else { va = va.toLowerCase(); vb = vb.toLowerCase(); }
        if (va < vb) return asc ? -1 : 1;
        if (va > vb) return asc ? 1 : -1;
        return 0;
      });
      rows.forEach(function(r) { tbody.appendChild(r); });
      table.setAttribute('data-sort-col', colIdx);
      table.setAttribute('data-sort-dir', asc ? 'asc' : 'desc');
    }
    </script>
    </head>"""

        html = '<html>\n'
        html += style_header + '\n'
        html += '<body>\n'

        html += '<h1>Classification Analysis Results</h1>\n'

        # Summary / metadata
        html += '<div class="contentdiv">\n'
        html += '<p><b>Results file</b>: {}</p>\n'.format(os.path.basename(options.results_file))
        html += '<p><b>Ground truth file</b>: {}</p>\n'.format(os.path.basename(options.gt_file))
        html += '<p><b>Detection threshold</b>: {}</p>\n'.format(detection_threshold)
        html += '<p><b>Classification confidence threshold</b>: {}</p>\n'.format(
            options.classification_confidence_threshold)

        if options.sequence_level_analysis:
            html += '<p><b>Analysis level</b>: sequence</p>\n'
        else:
            html += '<p><b>Analysis level</b>: image</p>\n'

        analysis_unit = 'sequences' if options.sequence_level_analysis else 'images'
        html += '<p><b>Total {}</b>: {}</p>\n'.format(analysis_unit,
                                                       len(filename_to_gt_categories))

        if len(categories_to_ignore) > 0:
            html += '<p><b>Excluded categories</b>: {}</p>\n'.format(
                ', '.join(sorted(categories_to_ignore)))

        if options.single_label_per_image:
            html += '<p><b>Ground truth collapsed</b>: single label per {}</p>\n'.format(
                analysis_unit.rstrip('s'))

        if options.single_prediction_per_image:
            html += '<p><b>Predictions collapsed</b>: single label per {}</p>\n'.format(
                analysis_unit.rstrip('s'))

        html += '</div>\n'

        # Overall metrics
        if options.show_overall_metrics:

            html += '<h2>Overall metrics</h2>\n'
            html += '<div class="contentdiv">\n'
            html += '<table class="metrics-table">\n'
            html += '<tr><td>Accuracy</td><td>{:.4f}</td></tr>\n'.format(accuracy)
            html += '<tr><td>Macro F1</td><td>{:.4f}</td></tr>\n'.format(macro_f1)
            html += '<tr><td>Micro F1</td><td>{:.4f}</td></tr>\n'.format(micro_f1)
            html += '<tr><td>Micro Precision</td><td>{:.4f}</td></tr>\n'.format(micro_precision)
            html += '<tr><td>Micro Recall</td><td>{:.4f}</td></tr>\n'.format(micro_recall)
            html += '</table>\n'
            html += '</div>\n'

        # Column explanations
        html += '<h2>Column explanations</h2>\n'
        html += '<div class="contentdiv">\n'
        html += '<p><b>Predicted as this category</b>: images where this category was among the predictions, '
        html += 'and some other category was among the true labels. This category may also be a correct true '
        html += 'label for the image; these entries do not necessarily represent errors. For example, if the '
        html += 'ground truth for an image is &ldquo;human,cattle&rdquo; and the prediction is &ldquo;human&rdquo; '
        html += 'or &ldquo;human,cattle&rdquo;, this image would be included in the "human" link in this column in '
        html += 'the &ldquo;cattle&rdquo; row. This column is '
        html += 'generally useful for understanding the distribution of multi-label or multi-prediction images, '
        html += 'but it is not very useful for understanding model errors.</p>\n'
        html += '<p><b>Mispredicted as this category</b>: images where this category was among the predictions, '
        html += 'and it was wrong (not present in the ground truth). This column is useful for understanding '
        html += 'model errors, specifically false positives for this category.</p>\n'
        html += '<p><b>This was predicted as</b>: images with this true label that also received a prediction '
        html += 'of some other category. Other predictions (including the correct one) may also be present. '
        html += 'For example, if the ground truth for an image is &ldquo;cattle&rdquo;, and the prediction is '
        html += '&ldquo;human,cattle&rdquo;, this image would be included in the "human" link in this column in '
        html += 'the &ldquo;cattle&rdquo; row. This column is generally '
        html += 'useful for understanding the distribution of multi-label or multi-prediction images, but it is '
        html += 'not very useful for understanding model errors.</p>\n'
        html += '<p><b>Mispredicted as</b>: images with this true label whose predictions did not include this '
        html += 'label. This column is useful for understanding model errors, specifically false negatives for '
        html += 'this category.</p>\n'
        html += '</div>\n'

        # Per-category statistics table (sortable)
        html += '<h2>Per-category statistics</h2>\n'
        html += '<p style="margin-left:50px;font-size:90%;">Click column headers to sort</p>\n'
        html += '<table class="result-table" id="stats-table">\n'
        html += '<thead><tr>'
        html += '<th class="sortable" onclick="sortTable(\'stats-table\',0,\'str\')">Category</th>'
        html += '<th class="sortable" onclick="sortTable(\'stats-table\',1,\'num\')">N (GT)</th>'
        html += '<th class="sortable" onclick="sortTable(\'stats-table\',2,\'num\')">N (Pred)</th>'
        html += '<th class="sortable" onclick="sortTable(\'stats-table\',3,\'num\')">Precision</th>'
        html += '<th class="sortable" onclick="sortTable(\'stats-table\',4,\'num\')">Recall</th>'
        html += '<th class="sortable" onclick="sortTable(\'stats-table\',5,\'num\')">F1</th>'
        html += '<th>Predicted as this category</th>'
        html += '<th>Mispredicted as this category</th>'
        html += '<th>This was predicted as</th>'
        html += '<th>Mispredicted as</th>'
        html += '</tr></thead>\n'
        html += '<tbody>\n'

        for cat in active_categories:

            r = per_category_results[cat]
            html += '<tr>'
            html += '<td>{}</td>'.format(cat)
            html += '<td data-val="{}">{}</td>'.format(r['n_ground_truth'], r['n_ground_truth'])
            html += '<td data-val="{}">{}</td>'.format(r['n_predicted'], r['n_predicted'])
            html += '<td data-val="{:.6f}">{:.3f}</td>'.format(r['precision'], r['precision'])
            html += '<td data-val="{:.6f}">{:.3f}</td>'.format(r['recall'], r['recall'])
            html += '<td data-val="{:.6f}">{:.3f}</td>'.format(r['f1'], r['f1'])

            # "Mispredicted as this category" column (FP: other things predicted as cat)
            fp_entries = mispredicted_as[cat]
            if len(fp_entries) == 0:
                html += '<td></td>'
            else:
                html += '<td class="mispred-cell">'
                fp_parts = []
                for other_cat, count in fp_entries:
                    link = _cell_html_filename(cat, other_cat)
                    fp_parts.append('<a href="{}">{}</a> ({})'.format(
                        link, other_cat, count))
                html += '<br/>'.join(fp_parts)
                html += '</td>'

            # "Mispredicted as this category" column (FP: this category was
            # predicted but is not in GT)
            mispred_fp_entries = mispredicted_as_this[cat]
            if len(mispred_fp_entries) == 0:
                html += '<td></td>'
            else:
                html += '<td class="mispred-cell">'
                mispred_fp_parts = []
                for other_cat, count in mispred_fp_entries:
                    link = _fp_cell_html_filename(cat, other_cat)
                    mispred_fp_parts.append('<a href="{}">{}</a> ({})'.format(
                        link, other_cat, count))
                html += '<br/>'.join(mispred_fp_parts)
                html += '</td>'

            # "This was predicted as" column (off-diagonal confusion matrix row)
            fn_entries = this_mispredicted_as[cat]
            if len(fn_entries) == 0:
                html += '<td></td>'
            else:
                html += '<td class="mispred-cell">'
                fn_parts = []
                for other_cat, count in fn_entries:
                    link = _cell_html_filename(other_cat, cat)
                    fn_parts.append('<a href="{}">{}</a> ({})'.format(
                        link, other_cat, count))
                html += '<br/>'.join(fn_parts)
                html += '</td>'

            # "Mispredicted as" column (FN: this true category was not predicted)
            mispred_fn_entries = this_was_mispredicted_as[cat]
            if len(mispred_fn_entries) == 0:
                html += '<td></td>'
            else:
                html += '<td class="mispred-cell">'
                mispred_fn_parts = []
                for other_cat, count in mispred_fn_entries:
                    link = _fn_cell_html_filename(cat, other_cat)
                    mispred_fn_parts.append('<a href="{}">{}</a> ({})'.format(
                        link, other_cat, count))
                html += '<br/>'.join(mispred_fn_parts)
                html += '</td>'

            html += '</tr>\n'

        # ...for each category

        html += '</tbody>\n'
        html += '</table>\n'

        # Confusion matrix
        html += '<h2>Confusion matrix</h2>\n'
        html += '<p>Rows = true categories, columns = predicted categories. '
        html += 'On-diagonal elements indicate a category that was both in the ground truth and among '
        html += 'the predictions. An image with multiple correct labels contributes to the diagonal for '
        html += 'each correct category. The off-diagonal elements do not necessarily indicate errors; they '
        html += 'correspond to the &ldquo;predicted as this category&rdquo; and &ldquo;this was predicted '
        html += 'as&rdquo; columns in the table above.</p>\n'

        # Optionally omit categories that never appear as a true label (empty rows)
        # and/or categories that were never predicted (empty columns).  Rows and
        # columns are handled independently, so a category may appear as a row but
        # not as a column, or vice-versa.
        if options.include_empty_rc:
            matrix_row_categories = active_categories
            matrix_column_categories = active_categories
        else:
            matrix_row_categories = \
                [cat for cat in active_categories if
                 confusion_matrix[category_to_index[cat], :].sum() > 0]
            matrix_column_categories = \
                [cat for cat in active_categories if
                 confusion_matrix[:, category_to_index[cat]].sum() > 0]
            if (len(matrix_row_categories) < len(active_categories)) or \
               (len(matrix_column_categories) < len(active_categories)):
                html += '<p>Categories with no entries in the confusion matrix have been omitted; '
                html += 'rows and columns are omitted independently.</p>\n'

        html += '<table class="result-table">\n'

        # Header row with rotated predicted category labels
        html += '<tr><td>&nbsp;</td>\n'
        for cat in matrix_column_categories:
            html += '<td class="rotate"><p style="margin-left:20px;">{}</p></td>\n'.format(cat)
        html += '</tr>\n'

        # Data rows
        for true_cat in matrix_row_categories:

            html += '<tr>\n'
            html += '<td><b>{}</b></td>\n'.format(true_cat)

            for pred_cat in matrix_column_categories:

                true_idx = category_to_index[true_cat]
                pred_idx = category_to_index[pred_cat]
                count = int(confusion_matrix[true_idx, pred_idx])

                if count == 0:
                    html += '<td></td>\n'
                else:
                    cell_filename = _cell_html_filename(pred_cat, true_cat)

                    # Highlight diagonal (correct predictions) with background color
                    if true_cat == pred_cat:
                        html += '<td style="background-color:#d4edda;">'
                    else:
                        html += '<td>'

                    html += '<a href="{}">{}</a></td>\n'.format(cell_filename, count)

            # ...for each predicted category

            html += '</tr>\n'

        # ...for each true category

        html += '</table>\n'

        # Default sort: N (GT) descending (call twice to toggle from asc to desc)
        html += '<script>sortTable("stats-table",1,"num");sortTable("stats-table",1,"num");</script>\n'

        html += '</body>\n'
        html += '</html>\n'

        html_output_file = os.path.join(options.html_output_dir, 'index.html')
        with open(html_output_file, 'w') as f:
            f.write(html)

        print('\nHTML output written to {}'.format(html_output_file))

    # ...if we're supposed to write HTML output

    ## Build and return results

    results = AnalysisResults()
    results.per_category_results = per_category_results
    results.macro_f1 = float(macro_f1)
    results.micro_f1 = float(micro_f1)
    results.micro_precision = float(micro_precision)
    results.micro_recall = float(micro_recall)
    results.accuracy = float(accuracy)
    results.confusion_matrix = confusion_matrix
    results.active_categories = active_categories
    results.html_output_file = html_output_file

    return results

# ...def analyze_classification_results(...)


def render_misprediction_pages(options, cells_to_render):
    """
    Render detailed HTML pages for specific misprediction cells, typically with a
    large number of images (e.g. 2000) for deep-dive analysis.

    Uses the same data-loading and preparation logic as analyze_classification_results.

    Args:
        options (ClassificationAnalysisOptions): options object; needs results_file,
            gt_file, image_base_dir, html_output_dir.  max_images_per_cell controls
            page length (e.g. set to 2000 for deep dives).
        cells_to_render (list): list of (true_cat, pred_cat, mode) tuples where mode
            is one of:

            - 'standard': entities where true_cat is in GT, pred_cat is in predictions,
              true_cat != pred_cat, and the off-diagonal skip condition is not met.
            - 'strict_fp': entities where pred_cat is among the predictions and
              pred_cat is NOT in the ground truth, and true_cat is in GT.  (The
              "mispredicted as this category" criterion.)
            - 'strict_fn': entities where true_cat is in GT and true_cat is NOT
              among the predictions, and pred_cat is in predictions.  (The
              "mispredicted as" criterion.)

    Returns:
        list: paths to the generated HTML files
    """

    # We may manipulate some properties within options, e.g. if we may
    # choose a confidence threshold based on the detector version if a
    # threshold was not provided, so copy the options struct first.
    options = deepcopy(options)

    assert options.image_base_dir is not None, \
        'image_base_dir is required for render_misprediction_pages'
    assert options.html_output_dir is not None, \
        'html_output_dir is required for render_misprediction_pages'

    analysis_data = _prepare_analysis_data(options)

    filename_to_gt_categories = analysis_data['filename_to_gt_categories']
    filename_to_pred_categories = analysis_data['filename_to_pred_categories']
    active_categories = analysis_data['active_categories']
    results_fn_to_im = analysis_data['results_fn_to_im']
    detection_category_id_to_name = analysis_data['detection_category_id_to_name']
    classification_category_id_to_name = analysis_data['classification_category_id_to_name']
    detection_threshold = analysis_data['detection_threshold']

    os.makedirs(options.html_output_dir, exist_ok=True)
    preview_images_folder = os.path.join(options.html_output_dir, 'images')
    os.makedirs(preview_images_folder, exist_ok=True)

    # Validate requested categories
    active_set = set(active_categories)
    for true_cat, pred_cat, mode in cells_to_render:
        if true_cat not in active_set:
            print('Warning: true category "{}" not in active categories, '
                  'will produce empty page'.format(true_cat))
        if pred_cat not in active_set:
            print('Warning: pred category "{}" not in active categories, '
                  'will produce empty page'.format(pred_cat))
        assert mode in ('standard', 'strict_fp', 'strict_fn'), \
            'mode must be "standard", "strict_fp", or "strict_fn", got "{}"'.format(mode)

    # Collect matching entity IDs for each requested cell
    cell_entity_ids = {}

    for true_cat, pred_cat, mode in cells_to_render:
        key = (true_cat, pred_cat, mode)
        matching = []

        for entity_id in filename_to_gt_categories:
            gt_cats = filename_to_gt_categories[entity_id]
            pred_cats = filename_to_pred_categories[entity_id]

            if true_cat not in gt_cats:
                continue

            if mode == 'standard':
                if pred_cat not in pred_cats:
                    continue
                if true_cat == pred_cat:
                    continue
                # Off-diagonal skip: both categories are correctly present
                if pred_cat in gt_cats and true_cat in pred_cats:
                    continue
                matching.append(entity_id)

            elif mode == 'strict_fp':
                # pred_cat was predicted and is NOT in GT
                if pred_cat not in pred_cats:
                    continue
                if pred_cat in gt_cats:
                    continue
                matching.append(entity_id)

            else:  # strict_fn
                # true_cat is in GT and is NOT among predictions
                if true_cat in pred_cats:
                    continue
                if pred_cat not in pred_cats:
                    continue
                matching.append(entity_id)

        cell_entity_ids[key] = matching

    # Sample to max_images_per_cell
    rng = random.Random(options.random_seed)
    for key in cell_entity_ids:
        entity_ids = cell_entity_ids[key]
        if len(entity_ids) > options.max_images_per_cell:
            cell_entity_ids[key] = rng.sample(entity_ids, options.max_images_per_cell)

    # Choose the images to display for each sampled entity.  For sequence-level
    # analyses, this chooses up to max_images_per_sequence images per sequence.
    entity_id_to_display_filenames = {}
    for entity_ids in cell_entity_ids.values():
        for entity_id in entity_ids:
            if entity_id not in entity_id_to_display_filenames:
                entity_id_to_display_filenames[entity_id] = \
                    _get_entity_display_filenames(entity_id, analysis_data, options)

    # Collect all filenames that need rendering
    filenames_to_render = set()
    for display_filenames in entity_id_to_display_filenames.values():
        filenames_to_render.update(display_filenames)

    # Build image entries for rendering
    images_to_render = []
    for fn in filenames_to_render:
        if fn in results_fn_to_im:
            images_to_render.append(results_fn_to_im[fn])

    if options.sequence_level_analysis:
        print('\nRendering {} images from {} sequences for {} misprediction pages...'.format(
            len(images_to_render), len(entity_id_to_display_filenames), len(cells_to_render)))
    else:
        print('\nRendering {} images for {} misprediction pages...'.format(
            len(images_to_render), len(cells_to_render)))

    # Render images
    render_constants = {
        'image_base_dir': options.image_base_dir,
        'output_dir': preview_images_folder,
        'detection_label_map': detection_category_id_to_name,
        'classification_label_map': classification_category_id_to_name,
        'detection_threshold': detection_threshold,
        'classification_confidence_threshold': options.classification_confidence_threshold,
        'output_image_width': options.output_image_width,
        'overwrite': options.overwrite,
        'max_classifications_per_detection': options.max_classifications_per_detection
    }

    if options.rendering_workers > 1 and len(images_to_render) > 1:

        if options.rendering_pool_type == 'threads':
            pool = ThreadPool(options.rendering_workers)
            worker_string = 'threads'
        else:
            pool = Pool(options.rendering_workers)
            worker_string = 'processes'

        print('Rendering with {} {}'.format(options.rendering_workers, worker_string))

        try:
            rendering_results = list(tqdm(
                pool.imap(
                    partial(_render_single_image, render_constants=render_constants),
                    images_to_render),
                total=len(images_to_render)))
        finally:
            pool.close()
            pool.join()
    else:
        rendering_results = []
        for im in tqdm(images_to_render):
            rendering_results.append(_render_single_image(im, render_constants))

    n_success = sum(1 for r in rendering_results if r['success'])
    print('Successfully rendered {} of {} images'.format(n_success, len(images_to_render)))

    # Generate one HTML page per requested cell
    generated_files = []

    for true_cat, pred_cat, mode in cells_to_render:
        key = (true_cat, pred_cat, mode)
        entity_ids = cell_entity_ids[key]

        html_image_info_list = _build_html_image_info_list(
            entity_ids, entity_id_to_display_filenames, analysis_data, options)

        # Build filename; strict modes get a mode-specific prefix, so pages for the same
        # (true_cat, pred_cat) pair in different modes don't overwrite each other
        if mode == 'standard':
            mode_prefix = ''
        else:
            mode_prefix = mode + '_'
        cell_html_filename = '{}predicted_{}_true_{}.html'.format(
            mode_prefix,
            pred_cat.replace(' ', '_').replace('/', '_'),
            true_cat.replace(' ', '_').replace('/', '_'))
        cell_html_path = os.path.join(options.html_output_dir, cell_html_filename)

        # Use the same page titles as the corresponding pages in analyze_classification_results
        if mode == 'standard':
            mode_title = 'Predicted: {} (true: {})'.format(pred_cat, true_cat)
        elif mode == 'strict_fp':
            mode_title = 'Mispredicted as: {} (true: {})'.format(pred_cat, true_cat)
        else:
            mode_title = 'True: {}, mispredicted as: {}'.format(true_cat, pred_cat)

        analysis_unit = 'sequences' if options.sequence_level_analysis else 'images'
        cell_title = '{} — {} {}'.format(mode_title, len(entity_ids), analysis_unit)
        cell_options = {
            'headerHtml': '<h1>{}</h1>'.format(cell_title),
            'maxFiguresPerHtmlFile': options.max_images_per_html_file
        }

        write_html_image_list(
            filename=cell_html_path,
            images=html_image_info_list,
            options=cell_options)

        generated_files.append(cell_html_path)
        if options.sequence_level_analysis:
            print('  Wrote {} ({} images from {} sequences)'.format(
                cell_html_filename, len(html_image_info_list), len(entity_ids)))
        else:
            print('  Wrote {} ({} images)'.format(cell_html_filename, len(html_image_info_list)))

    return generated_files

# ...def render_misprediction_pages(...)


#%% Interactive driver

if False:

    #%%

    options = ClassificationAnalysisOptions()

    options.results_file = '/home/user/tmp/classification-analysis/subset_results.json'
    options.gt_file = '/home/user/tmp/classification-analysis/subset_gt.json'
    options.image_base_dir = '/home/user/tmp/images'
    options.html_output_dir = '/home/user/tmp/classification-analysis/html_output'
    options.sequence_level_analysis = False
    options.rendering_pool_type = 'processes'
    options.categories_to_ignore = ['vehicle','no cv result','setup_pickup']
    options.single_prediction_per_image = True
    options.single_label_per_image = True

    results = analyze_classification_results(options)

    from megadetector.utils.path_utils import open_file
    open_file(results.html_output_file)


    #%% Deep-dive into specific misprediction cells

    from megadetector.postprocessing.analyze_classification_results import \
        ClassificationAnalysisOptions, render_misprediction_pages
    from megadetector.utils.path_utils import open_file

    deep_dive_options = ClassificationAnalysisOptions()
    deep_dive_options.results_file = '/home/user/tmp/classification-analysis/subset_results.json'
    deep_dive_options.gt_file = '/home/user/tmp/classification-analysis/subset_gt.json'
    deep_dive_options.image_base_dir = '/home/user/tmp/images'
    deep_dive_options.html_output_dir = '/home/user/tmp/classification-analysis/deep_dive'
    deep_dive_options.sequence_level_analysis = False
    deep_dive_options.categories_to_ignore = ['vehicle','no cv result','setup_pickup']
    deep_dive_options.single_prediction_per_image = False
    deep_dive_options.single_label_per_image = False
    deep_dive_options.max_images_per_cell = 2000
    deep_dive_options.rendering_pool_type = 'processes'

    cells = [
        ('domestic cattle', 'empty', 'strict_fp'),
        ('domestic cattle', 'human', 'strict_fn'),
    ]

    generated_files = render_misprediction_pages(deep_dive_options, cells)
    for f in generated_files:
        open_file(f)


#%% Command-line driver

def main():
    """
    Command-line driver for analyze_classification_results
    """

    parser = argparse.ArgumentParser(
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
        description='Analyze classification results against ground truth, '
                    'computing precision/recall/F1 and generating an HTML report.')

    options = ClassificationAnalysisOptions()

    parser.add_argument(
        'results_file', type=str,
        help='MD-formatted results file (.json)')

    parser.add_argument(
        'gt_file', type=str,
        help='Ground truth file in COCO Camera Traps format (.json)')

    parser.add_argument(
        '--image_base_dir', type=str, default=None,
        help='Folder where images live; required if --html_output_dir is specified')

    parser.add_argument(
        '--html_output_dir', type=str, default=None,
        help='Folder for HTML output with confusion matrix and image galleries')

    parser.add_argument(
        '--detection_threshold', type=float, default=None,
        help='Detection confidence threshold (auto-detected if not specified)')

    parser.add_argument(
        '--classification_confidence_threshold',
        type=float,
        default=options.classification_confidence_threshold,
        help='Classification confidence threshold')

    parser.add_argument(
        '--max_total_images',
        type=int,
        default=options.max_total_images,
        help='Maximum total number of images to render')

    parser.add_argument(
        '--max_images_per_cell',
        type=int,
        default=options.max_images_per_cell,
        help='Maximum number of images per confusion matrix cell')

    parser.add_argument(
        '--max_images_per_sequence',
        type=int,
        default=options.max_images_per_sequence,
        help='For sequence-level analyses, maximum number of images to show per sampled sequence')

    parser.add_argument(
        '--random_seed', type=int, default=options.random_seed,
        help='Random seed for image sampling')

    parser.add_argument(
        '--sequence_level', action='store_true',
        help='Perform analysis at the sequence level instead of image level')

    parser.add_argument(
        '--rendering_workers', type=int, default=options.rendering_workers,
        help='Number of workers for image rendering')

    parser.add_argument(
        '--rendering_pool_type', type=str, default='threads',
        choices=['threads', 'processes'],
        help='Type of worker pool for rendering')

    parser.add_argument(
        '--output_image_width', type=int, default=options.output_image_width,
        help='Width of rendered output images (-1 for original size)')

    parser.add_argument(
        '--n_mispredictions_for_table',
        type=int,
        default=options.n_mispredictions_for_table,
        help='Number of top misprediction categories to show in the per-category table')

    parser.add_argument(
        '--categories_to_ignore', type=str, default=None,
        help='Comma-separated list of category names to exclude from analysis')

    parser.add_argument(
        '--single_prediction_per_image', action='store_true',
        help='Collapse predictions to a single category per image/sequence')

    parser.add_argument(
        '--single_label_per_image', action='store_true',
        help='Collapse ground truth to a single category per image/sequence')

    parser.add_argument(
        '--include_empty_rc', action='store_true',
        help='Include rows/columns in the confusion matrix that are entirely empty')

    parser.add_argument(
        '--n_below_threshold_classifications_to_display',
        type=int,
        default=options.n_below_threshold_classifications_to_display,
        help='For images treated as below-threshold (no above-threshold classification), '
             'show up to this many of the actual below-threshold classifications in '
             'rendered example captions (0 to disable)')

    if len(sys.argv[1:]) == 0:
        parser.print_help()
        parser.exit()

    args = parser.parse_args()

    options.results_file = args.results_file
    options.gt_file = args.gt_file
    options.image_base_dir = args.image_base_dir
    options.html_output_dir = args.html_output_dir
    options.detection_threshold = args.detection_threshold
    options.classification_confidence_threshold = args.classification_confidence_threshold
    options.max_total_images = args.max_total_images
    options.max_images_per_cell = args.max_images_per_cell
    options.max_images_per_sequence = args.max_images_per_sequence
    options.random_seed = args.random_seed
    options.sequence_level_analysis = args.sequence_level
    options.rendering_workers = args.rendering_workers
    options.rendering_pool_type = args.rendering_pool_type
    options.output_image_width = args.output_image_width
    options.n_mispredictions_for_table = args.n_mispredictions_for_table
    if args.categories_to_ignore is not None:
        options.categories_to_ignore = [c.strip() for c in args.categories_to_ignore.split(',')]
    options.single_prediction_per_image = args.single_prediction_per_image
    options.single_label_per_image = args.single_label_per_image
    options.include_empty_rc = args.include_empty_rc
    options.n_below_threshold_classifications_to_display = \
        args.n_below_threshold_classifications_to_display

    results = analyze_classification_results(options)

    print('\nResults:')
    print('  Accuracy: {:.4f}'.format(results.accuracy))
    print('  Macro F1: {:.4f}'.format(results.macro_f1))
    print('  Micro F1: {:.4f}'.format(results.micro_f1))

    return results


if __name__ == '__main__':
    main()
