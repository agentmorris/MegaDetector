#%% Header

"""

compare_classification_results.py

Given two results files in MD format for the same images, both containing
species classifications (typically from two different classifiers), writes an HTML report
comparing the two sets of classifications.  This module is intended to help answer
the question "which of these two models works better on my data?" when ground truth
is not available.

The report includes:

* The number of images where A and B assign the same image-level label
* A per-class agreement table (sortable)
* A confusion matrix (rows A, columns B) for the most common classes
* A list of every disagreement ("A says X, B says Y"), each linking to a page of sample images

Each image gets a single label: among detections above the detection threshold, the most
confident classification above the classification threshold that names something; otherwise
the most confident generic label ("animal", "blank", "no cv result", or a detection category
name); "empty" if no detection is above the detection threshold; "failure" if the image failed.

To compare two models with different label sets, supply a category name mapping for one or
both sides, mapping labels into a shared vocabulary.  For taxonomy-aware mapping of SpeciesNet
results onto a short list of taxa, run classification_postprocessing.restrict_to_taxa_list
on the SpeciesNet results first.

"""

#%% Imports and constants

import os
import csv
import sys
import html
import random
import argparse

from collections import defaultdict
from multiprocessing.pool import ThreadPool
from tqdm import tqdm

from megadetector.utils.ct_utils import make_test_folder
from megadetector.utils.ct_utils import write_json
from megadetector.utils.path_utils import flatten_path
from megadetector.utils.write_html_image_list import write_html_image_list
from megadetector.utils.wi_taxonomy_utils import load_md_or_speciesnet_file
from megadetector.detection.run_detector import get_typical_confidence_threshold_from_results
from megadetector.visualization import visualization_utils as vis_utils

# Labels that indicate "something is here" without naming it; a named class on any
# detection takes priority over these.
generic_category_names = ['animal', 'blank', 'no cv result']

css = """body{font-family:sans-serif;margin:2em}table{border-collapse:collapse;margin-bottom:2em}
td,th{border:1px solid #ccc;padding:3px 7px;text-align:right}td:first-child,th:first-child{text-align:left}
.m td{text-align:center;min-width:2.2em}.diag{background:#dfe}.off{background:#fdd}
th.v{writing-mode:vertical-rl;transform:rotate(180deg);text-align:left}
.sort th{cursor:pointer;background:#f4f4f4}.ab td{text-align:left}"""

# Click on a column header to sort by that column (numbers numerically, everything else
# as text); click again to reverse the order.
sort_js = """document.querySelectorAll('table.sort').forEach(t => t.querySelectorAll('th').forEach((th, i) => {
  th.onclick = () => {
    const rows = [...t.rows].slice(1), dir = th.dataset.dir = th.dataset.dir === 'd' ? 'a' : 'd';
    const key = r => { const s = r.cells[i].innerText, n = parseFloat(s);
      return s.trim() === '' ? -Infinity : isNaN(n) ? s : n; };
    rows.sort((x, y) => { const a = key(x), b = key(y);
      const c = typeof a === typeof b ? (a < b ? -1 : a > b) : (typeof a === 'number' ? -1 : 1);
      return dir === 'd' ? -c : c; });
    rows.forEach(r => t.tBodies[0].appendChild(r));
  };
}));"""


#%% Classes

class ClassificationComparisonOptions:
    """
    Options used to parameterize compare_classification_results().
    """

    def __init__(self):

        ### Required inputs

        #: First results file (MD or SpeciesNet format), referred to as "A" in the report
        self.results_file_a = None

        #: Second results file (MD or SpeciesNet format), referred to as "B" in the report
        self.results_file_b = None

        #: Folder where images live; filenames in both results files should be relative to
        #: this folder (absolute filenames within this folder are also OK).
        self.image_folder = None

        #: Folder to which we should write the report
        self.output_folder = None

        ### Optional inputs

        #: Display name for A (e.g. a model name)
        self.name_a = 'Model A'

        #: Display name for B
        self.name_b = 'Model B'

        #: Display name for the job/dataset
        self.job_tag = None

        #: Ignore all detections below this confidence threshold (applies to both files).  If
        #: this is None, a typical threshold is selected based on the detector used for A.
        self.detection_threshold = None

        #: Ignore classifications below this confidence threshold in A
        self.classification_threshold_a = 0.5

        #: Ignore classifications below this confidence threshold in B
        self.classification_threshold_b = 0.5

        #: Optionally rename A's labels before choosing each image's label, typically to map
        #: two models' labels into a shared vocabulary.  Can be a str --> str dict, or a .csv
        #: file with the columns "input_name" and "output_name".  Names are common names (the
        #: last field of a SpeciesNet taxonomy string), case-insensitive.  Labels that don't
        #: appear in the mapping are kept as they are.
        self.category_name_mappings_a = None

        #: Same as category_name_mappings_a, for B
        self.category_name_mappings_b = None

        #: Maximum number of images to render for each disagreement
        self.max_images_per_cell = 50

        #: Limit the confusion matrix to the N most common categories, or None to include all categories
        self.max_confusion_matrix_size = None

        #: Width of rendered output images (-1 to preserve original size)
        self.output_image_width = 1000

        #: Random seed used to sample images to render
        self.random_seed = 0

        #: Number of threads to use when rendering images
        self.rendering_workers = 8

    # ...def __init__(...)

# ...class ClassificationComparisonOptions


class ClassificationComparisonResults:
    """
    Results returned by compare_classification_results().
    """

    def __init__(self):

        #: Path to the HTML report
        self.html_output_file = None

        #: Dict mapping each relative filename in A to a (label, confidence) tuple
        self.image_labels_a = None

        #: Dict mapping each relative filename in B to a (label, confidence) tuple
        self.image_labels_b = None

        #: Number of images present in both files
        self.n_images = None

        #: Number of images where A and B assign the same label
        self.n_agree = None

    # ...def __init__(...)

# ...class ClassificationComparisonResults


#%% Private functions

def _relative_filename(fn, image_folder):
    """
    Returns [fn] relative to [image_folder] (if it's absolute), with forward slashes.

    Args:
        fn (str): a filename from a results file
        image_folder (str): the folder where images live

    Returns:
        str: the relative filename
    """

    if os.path.isabs(fn):
        fn = os.path.relpath(fn, image_folder)
    return fn.replace('\\', '/')


def _load_category_name_mappings(mappings):
    """
    Loads and validates a category name mapping.

    Args:
        mappings (dict or str): a str --> str dict, or a .csv file with the columns
            "input_name" and "output_name", or None

    Returns:
        dict: a dict mapping lowercase, stripped input names to lowercase, stripped output
        names (empty if [mappings] is None)
    """

    if mappings is None:
        return {}

    if isinstance(mappings, str):
        with open(mappings, 'r', encoding='utf-8', newline='') as f:
            reader = csv.DictReader(f)
            assert {'input_name', 'output_name'} <= set(reader.fieldnames or []), \
                '{} needs the columns input_name and output_name'.format(mappings)
            # Use a list rather than a dict, so a name listed twice is caught below
            pairs = [((row['input_name'] or ''), (row['output_name'] or '')) for row in reader]
    else:
        pairs = list(mappings.items())

    output_mappings = {}

    for input_name, output_name in pairs:

        input_name = input_name.strip().lower()
        output_name = output_name.strip().lower()
        assert (len(input_name) > 0) and (len(output_name) > 0), \
            'Empty name in category name mapping {} --> {}'.format(input_name, output_name)
        assert input_name not in ('empty', 'failure'), \
            'Category name mappings can\'t rename "{}"'.format(input_name)
        assert ';' not in input_name, \
            'Category name mapping key {} should be a common name, not a taxonomy string'.format(
                input_name)
        assert output_mappings.get(input_name, output_name) == output_name, \
            'Category name {} is mapped twice'.format(input_name)
        output_mappings[input_name] = output_name

    return output_mappings

# ...def _load_category_name_mappings(...)


def _get_image_labels(results,
                      detection_threshold,
                      classification_threshold,
                      image_folder,
                      category_name_mappings=None,
                      mapped_names=None):
    """
    Chooses a single label for every image in an MD-formatted results dict.

    Category name mappings are applied to every candidate label (classifications and
    detection categories) *before* choosing the image's label, so, e.g., a class that is
    mapped to "animal" loses to a named class on another detection.

    Args:
        results (dict): MD-formatted results
        detection_threshold (float): ignore detections below this confidence
        classification_threshold (float): ignore classifications below this confidence
        image_folder (str): folder where images live, used to make absolute filenames relative
        category_name_mappings (dict, optional): lowercase name --> lowercase name
        mapped_names (set, optional): if not None, every input name in [category_name_mappings]
            that occurs as a candidate label is added to this set

    Returns:
        dict: maps relative filenames to (label, confidence) tuples
    """

    if category_name_mappings is None:
        category_name_mappings = {}

    detection_category_names = results['detection_categories']
    classification_category_names = results.get('classification_categories', {})

    # Detection category names are generic too, unless a mapping renames them
    generic_names = set(generic_category_names) | \
        set(s.lower() for s in detection_category_names.values())

    image_labels = {}

    for im in results['images']:

        fn = _relative_filename(im['file'], image_folder)

        if (im.get('failure') is not None) or (im.get('detections') is None):
            image_labels[fn] = ('failure', 0.0)
            continue

        ## Collect candidate labels

        candidates = [('empty', 1.0)]

        for det in im['detections']:

            if det['conf'] < detection_threshold:
                continue
            candidates.append((detection_category_names[det['category']], det['conf']))

            # Only the top classification for each detection is a candidate
            classifications = det.get('classifications')
            if (classifications is not None) and (len(classifications) > 0):
                cls_id = str(classifications[0][0])
                cls_conf = classifications[0][1]
                if cls_conf >= classification_threshold:
                    candidates.append((classification_category_names[cls_id], cls_conf))

        # ...for each detection

        ## Normalize and map names

        # SpeciesNet taxonomy strings end with the common name
        candidates = [(name.split(';')[-1].strip().lower(), conf) for name, conf in candidates]

        if mapped_names is not None:
            for name, _ in candidates:
                if name in category_name_mappings:
                    mapped_names.add(name)

        candidates = [(category_name_mappings.get(name, name), conf) for name, conf in candidates]

        ## Choose a label

        # Named classes beat generic names, which beat "empty"; ties are broken by confidence
        def _rank(candidate):
            name, conf = candidate
            return ((name != 'empty'), (name not in generic_names), conf)

        image_labels[fn] = max(candidates, key=_rank)

    # ...for each image

    return image_labels

# ...def _get_image_labels(...)


def _render_image(render_info):
    """
    Renders one image with boxes and classifications, for use with a worker pool.

    Args:
        render_info (dict): with fields input_file, output_file, image (an MD results image
            entry), width, detection_categories, classification_categories,
            detection_threshold, classification_threshold
    """

    try:
        image = vis_utils.open_image(render_info['input_file'])
        image = vis_utils.resize_image(image, render_info['width'])
        detections = render_info['image'].get('detections') or []
        vis_utils.render_detection_bounding_boxes(
            detections, image,
            label_map=render_info['detection_categories'],
            classification_label_map=render_info['classification_categories'],
            confidence_threshold=render_info['detection_threshold'],
            classification_confidence_threshold=render_info['classification_threshold'],
            max_classifications=1)
        image.save(render_info['output_file'], quality=85)
    except Exception as e:
        print('Warning: could not render {}: {}'.format(render_info['input_file'], str(e)))


def _ascii_html(s):
    """
    Replaces non-ASCII characters with HTML character references, since write_html_image_list
    writes in the system encoding and drops non-ASCII characters from titles.

    Args:
        s (str): HTML text

    Returns:
        str: [s], ASCII-only
    """

    return s.encode('ascii', 'xmlcharrefreplace').decode('ascii')


def _pct(n, d):
    """
    Formats n/d as a percentage.

    Args:
        n (int): numerator
        d (int): denominator

    Returns:
        str: a percentage like "42%", or an empty string if [d] is zero
    """

    if d == 0:
        return ''
    return '{:.0f}%'.format(100 * n / d)


#%% Public functions

def compare_classification_results(options):
    """
    Compares two classification results files for the same images, and writes an HTML
    report.  See the module header for details.

    Args:
        options (ClassificationComparisonOptions): see ClassificationComparisonOptions

    Returns:
        ClassificationComparisonResults: see ClassificationComparisonResults
    """

    ## Validate options and load results

    assert options.results_file_a is not None, 'results_file_a is required'
    assert options.results_file_b is not None, 'results_file_b is required'
    assert options.image_folder is not None, 'image_folder is required'
    assert options.output_folder is not None, 'output_folder is required'

    results_a = load_md_or_speciesnet_file(options.results_file_a)
    results_b = load_md_or_speciesnet_file(options.results_file_b)

    detection_threshold = options.detection_threshold
    if detection_threshold is None:
        detection_threshold = get_typical_confidence_threshold_from_results(results_a)

    mappings_a = _load_category_name_mappings(options.category_name_mappings_a)
    mappings_b = _load_category_name_mappings(options.category_name_mappings_b)

    ## Choose a label for each image

    mapped_names_a = set()
    mapped_names_b = set()
    labels_a = _get_image_labels(results_a, detection_threshold,
                                 options.classification_threshold_a, options.image_folder,
                                 mappings_a, mapped_names_a)
    labels_b = _get_image_labels(results_b, detection_threshold,
                                 options.classification_threshold_b, options.image_folder,
                                 mappings_b, mapped_names_b)

    files = sorted(set(labels_a) & set(labels_b))
    assert len(files) > 0, 'No images in common between the two results files'
    n_files_in_one_results_file = len(set(labels_a) ^ set(labels_b))

    # Maps each (label in A, label in B) pair to a list of filenames
    cells = defaultdict(list)
    for fn in files:
        cells[(labels_a[fn][0], labels_b[fn][0])].append(fn)

    n_agree = sum(len(fns) for (label_a, label_b), fns in cells.items() if label_a == label_b)

    ## Write one page of sample images per disagreement

    os.makedirs(os.path.join(options.output_folder, 'images'), exist_ok=True)

    fn_to_im_a = {_relative_filename(im['file'], options.image_folder): im
                  for im in results_a['images']}
    name_a = html.escape(options.name_a)
    name_b = html.escape(options.name_b)

    rng = random.Random(options.random_seed)
    render_infos = []

    # Maps each (label in A, label in B) disagreement to its page
    cell_pages = {}

    sorted_cells = sorted(cells.keys(), key=lambda cell: (-len(cells[cell]), cell))

    for i_cell, cell in enumerate(sorted_cells):

        label_a, label_b = cell

        # Skip cells that represent agreement
        if label_a == label_b:
            continue

        fns = sorted(cells[cell])
        rng.shuffle(fns)
        fns_to_render = fns[:options.max_images_per_cell]

        page = 'cell_{:03d}.html'.format(i_cell)
        cell_pages[cell] = page

        html_images = []

        for fn in fns_to_render:

            # The index keeps names unique; flatten_path can map two filenames to one name
            output_fn_relative = 'images/{:06d}_{}'.format(len(render_infos), flatten_path(fn))
            render_infos.append({
                'input_file': os.path.join(options.image_folder, fn),
                'output_file': os.path.join(options.output_folder, output_fn_relative),
                'image': fn_to_im_a[fn],
                'width': options.output_image_width,
                'detection_categories': results_a['detection_categories'],
                'classification_categories': results_a.get('classification_categories', {}),
                'detection_threshold': detection_threshold,
                'classification_threshold': options.classification_threshold_a})
            title = '{} (boxes: {})<br/>{}: <b>{}</b> ({:.2f}) &nbsp; {}: <b>{}</b> ({:.2f})'.format(
                html.escape(fn), name_a,
                name_a, html.escape(label_a), labels_a[fn][1],
                name_b, html.escape(label_b), labels_b[fn][1])
            html_images.append({'filename': output_fn_relative, 'title': _ascii_html(title),
                                'textStyle': 'font-family:sans-serif;font-size:80%;'})

        # ...for each image to render

        header = '<p><a href="index.html">back</a></p><h2>{} says "{}", {} says "{}": ' \
            '{} images (showing {})</h2>'.format(
                name_a, html.escape(label_a), name_b, html.escape(label_b),
                len(fns), len(fns_to_render))
        write_html_image_list(os.path.join(options.output_folder, page), html_images,
                              {'headerHtml': _ascii_html(header),
                               'pageTitle': _ascii_html('{} vs {}'.format(name_a, name_b))})

    # ...for each disagreement

    print('Rendering {} images'.format(len(render_infos)))
    with ThreadPool(options.rendering_workers) as pool:
        list(tqdm(pool.imap(_render_image, render_infos),total=len(render_infos)))

    ## Per-class agreement table

    count_a = defaultdict(int)
    count_b = defaultdict(int)
    for fn in files:
        count_a[labels_a[fn][0]] += 1
        count_b[labels_b[fn][0]] += 1

    def _n_both(c):
        return len(cells.get((c, c), []))

    classes = sorted(set(count_a) | set(count_b), key=lambda c: (-(count_a[c] + count_b[c]), c))

    # Classes where A and B pick exactly the same images get one line below the table
    same_images_classes = [c for c in classes if count_a[c] == count_b[c] == _n_both(c)]

    def _link(cell, text):
        if cell in cell_pages:
            return '<a href="{}">{}</a>'.format(cell_pages[cell], text)
        return text

    class_rows = []

    # For each class where A and B disagree, count the images that exactly one of the two
    # models assigned to that class
    class_to_n_disagreements = {}
    for c in classes:
        if c in same_images_classes:
            continue
        n_only_a = count_a[c] - _n_both(c)
        n_only_b = count_b[c] - _n_both(c)
        class_to_n_disagreements[c] = n_only_a + n_only_b

    # Sort by the number of disagreements (descending), then alphabetically
    classes_with_disagreements = sorted(class_to_n_disagreements.keys(),
                                        key=lambda c: (-class_to_n_disagreements[c], c))

    for c in classes_with_disagreements:

        # The most common other label according to model B for images that model A calls [c],
        # and vice-versa
        alt_b = max(((len(fns), cell[1]) for cell, fns in cells.items()
                     if (cell[0] == c) and (cell[1] != c)), default=None)
        alt_a = max(((len(fns), cell[0]) for cell, fns in cells.items()
                     if (cell[1] == c) and (cell[0] != c)), default=None)
        alt_b_html = '' if alt_b is None else \
            _link((c, alt_b[1]), '{} ({})'.format(html.escape(alt_b[1]), alt_b[0]))
        alt_a_html = '' if alt_a is None else \
            _link((alt_a[1], c), '{} ({})'.format(html.escape(alt_a[1]), alt_a[0]))
        class_rows.append(
            '<tr><td>{}</td><td>{}</td><td>{}</td><td>{}</td><td>{}</td><td>{}</td>'
            '<td>{}</td><td>{}</td></tr>'.format(
                html.escape(c), count_a[c], count_b[c], _n_both(c),
                _pct(_n_both(c), count_a[c]), _pct(_n_both(c), count_b[c]),
                alt_b_html, alt_a_html))

    # ...for each class where A and B disagree

    ## Confusion matrix

    if options.max_confusion_matrix_size is None:
        matrix_classes = classes
    else:
        matrix_classes = classes[:options.max_confusion_matrix_size]

    matrix_rows = []

    for label_a in matrix_classes:

        tds = []
        for label_b in matrix_classes:
            n = len(cells.get((label_a, label_b), []))
            if label_a == label_b:
                style = ' class="diag"'
            elif n > 0:
                style = ' class="off"'
            else:
                style = ''
            text = str(n) if n > 0 else ''
            tds.append('<td{}>{}</td>'.format(style, _link((label_a, label_b), text)))
        matrix_rows.append('<tr><th>{}</th>{}</tr>'.format(html.escape(label_a), ''.join(tds)))

    # ...for each class that will be included in the confusion matrix

    ## List of disagreements

    disagreement_rows = []
    for cell in sorted_cells:
        if cell[0] == cell[1]:
            continue
        disagreement_rows.append(
            '<tr><td>{}</td><td>{}</td><td>{}</td><td><a href="{}">images</a></td></tr>'.format(
                len(cells[cell]), html.escape(cell[0]), html.escape(cell[1]), cell_pages[cell]))

    ## Write the index page

    def _mapping_note(mappings, mapped_names):
        if len(mappings) == 0:
            return ''
        return '; category name mapping: {} of its {} names occur here'.format(
            len(mapped_names), len(mappings))

    if n_files_in_one_results_file > 0:
        missing_note = ' ({} images that occur in only one file are left out)'.format(
            n_files_in_one_results_file)
    else:
        missing_note = ''

    name_comparison_string = ''
    if (name_a != 'A') or (name_b != 'B'):
        name_comparison_string = ': {} vs. {}'.format(name_a,name_b)

    top_classes_string = ''
    if options.max_confusion_matrix_size is not None:
        n_matrix = len(matrix_classes)
        top_classes_string = f'(top {n_matrix} classes) '

    if options.job_tag is None:
        job_tag_string = 'Classification comparison'
    else:
        job_tag_string = options.job_tag

    body = """<h1>{job_tag_string}{name_comparison_string}</h1>
<table class="ab"><tr><th>A</th><td>{name_a}</td><td>{file_a}{note_a}</td></tr>
<tr><th>B</th><td>{name_b}</td><td>{file_b}{note_b}</td></tr></table>
<p>{n_images} images{missing_note}.  A and B assign the same image-level label to
{n_agree} images ({pct_agree}).</p><p>Detection threshold: {det_threshold}<br/><br/>Classification thresholds:
{cls_threshold_a} (A), {cls_threshold_b} (B).</p>
<h2 id="per-class-agreement">Per-class agreement</h2>
<p>Click on a column header to sort.</p>
<table class="sort"><tr><th>class</th><th>A</th><th>B</th><th>both</th>
<th>% of A's images where B agrees</th><th>% of B's images where A agrees</th>
<th>where A says this, B most often says</th><th>where B says this, A most often says</th></tr>
{class_rows}</table>
<h2 id="disagreement-matrix">Disagreement matrix {top_classes_string}(rows A, columns B)</h2>
<table class="m"><tr><th></th>{matrix_header}</tr>
{matrix_rows}</table>
<h2 id="all-disagreements">All disagreements</h2>
<table class="sort"><tr><th>images</th><th>A says</th><th>B says</th><th></th></tr>
{disagreement_rows}</table>""".format(
        job_tag_string=job_tag_string,
        name_a=name_a, name_b=name_b,
        file_a=html.escape(os.path.basename(options.results_file_a)),
        file_b=html.escape(os.path.basename(options.results_file_b)),
        note_a=_mapping_note(mappings_a, mapped_names_a),
        note_b=_mapping_note(mappings_b, mapped_names_b),
        n_images=len(files),
        name_comparison_string=name_comparison_string,
        top_classes_string=top_classes_string,
        missing_note=missing_note,
        n_agree=n_agree,
        pct_agree=_pct(n_agree, len(files)),
        det_threshold=detection_threshold,
        cls_threshold_a=options.classification_threshold_a,
        cls_threshold_b=options.classification_threshold_b,
        class_rows='\n'.join(class_rows),
        matrix_header=''.join('<th class="v">{}</th>'.format(html.escape(c))
                              for c in matrix_classes),
        matrix_rows='\n'.join(matrix_rows),
        disagreement_rows='\n'.join(disagreement_rows))

    html_output_file = os.path.join(options.output_folder, 'index.html')
    with open(html_output_file, 'w', encoding='utf-8') as f:
        f.write('<html><head><meta charset="utf-8"><title>{} vs {}</title><style>{}</style>'
                '</head><body>{}<script>{}</script></body></html>'.format(
                    name_a, name_b, css, body, sort_js))

    results = ClassificationComparisonResults()
    results.html_output_file = html_output_file
    results.image_labels_a = labels_a
    results.image_labels_b = labels_b
    results.n_images = len(files)
    results.n_agree = n_agree

    return results

# ...def compare_classification_results(...)


#%% Command-line driver

def main():
    """
    Command-line driver for compare_classification_results
    """

    options = ClassificationComparisonOptions()

    parser = argparse.ArgumentParser(
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
        description='Compare two classification results files for the same images, with no '
                    'ground truth, and write an HTML report.')

    parser.add_argument(
        'results_file_a', type=str,
        help='First results file (MD format), "A" in the report')

    parser.add_argument(
        'results_file_b', type=str,
        help='Second results file (MD format), "B" in the report')

    parser.add_argument(
        'image_folder', type=str,
        help='Folder where images live')

    parser.add_argument(
        'output_folder', type=str,
        help='Folder for the HTML report')

    parser.add_argument(
        '--name_a', type=str, default=options.name_a,
        help='Display name for model A')

    parser.add_argument(
        '--name_b', type=str, default=options.name_b,
        help='Display name for model B')

    parser.add_argument(
        '--max_confusion_matrix_size', type=str, default=options.max_confusion_matrix_size,
        help='Maximum number of categories to include in the confusion matrix')

    parser.add_argument(
        '--detection_threshold', type=float, default=options.detection_threshold,
        help='Detection confidence threshold (auto-detected from model A if not specified)')

    parser.add_argument(
        '--classification_threshold_a',
        type=float,
        default=options.classification_threshold_a,
        help='Classification confidence threshold for model A')

    parser.add_argument(
        '--classification_threshold_b',
        type=float,
        default=options.classification_threshold_b,
        help='Classification confidence threshold for model B')

    parser.add_argument(
        '--category_name_mappings_a', type=str, default=None,
        help='.csv file with columns input_name,output_name, used to rename A\'s labels')

    parser.add_argument(
        '--category_name_mappings_b', type=str, default=None,
        help='.csv file with columns input_name,output_name, used to rename B\'s labels')

    parser.add_argument(
        '--max_images_per_cell', type=int, default=options.max_images_per_cell,
        help='Maximum number of images to render for each disagreement')

    parser.add_argument(
        '--output_image_width', type=int, default=options.output_image_width,
        help='Width of rendered output images (-1 for original size)')

    if len(sys.argv[1:]) == 0:
        parser.print_help()
        parser.exit()

    args = parser.parse_args()

    options.results_file_a = args.results_file_a
    options.results_file_b = args.results_file_b
    options.image_folder = args.image_folder
    options.output_folder = args.output_folder
    options.name_a = args.name_a
    options.name_b = args.name_b
    options.detection_threshold = args.detection_threshold
    options.classification_threshold_a = args.classification_threshold_a
    options.classification_threshold_b = args.classification_threshold_b
    options.category_name_mappings_a = args.category_name_mappings_a
    options.category_name_mappings_b = args.category_name_mappings_b
    options.max_images_per_cell = args.max_images_per_cell
    options.output_image_width = args.output_image_width

    results = compare_classification_results(options)

    print('A and B agree on {} of {} images, report written to {}'.format(
        results.n_agree, results.n_images, results.html_output_file))

if __name__ == '__main__':
    main()


#%% Tests

def _make_test_results(images, classification_categories=None):
    """
    Wraps a list of image entries in an MD-formatted results dict.

    Args:
        images (list): MD-formatted image entries
        classification_categories (dict, optional): classification category ID --> name

    Returns:
        dict: MD-formatted results
    """

    results = {
        'info': {'format_version': '1.4', 'detector': 'synthetic_detector',
                 'detector_metadata': {'typical_detection_threshold': 0.2}},
        'detection_categories': {'1': 'animal', '2': 'person'},
        'images': images
    }
    if classification_categories is not None:
        results['classification_categories'] = classification_categories
    return results


def test_get_image_labels():
    """
    Test how a single label is chosen for each image, and how category name mappings
    are applied before that choice.
    """

    # os.path.isabs('/imgs') is False on Windows (Python 3.13+), so build a real absolute path
    image_folder = os.path.abspath('imgs')

    def _abs(fn):
        return os.path.join(image_folder, 'a', fn)

    results = _make_test_results(
        [
            {'file': _abs('failure.jpg'), 'failure': 'synthetic failure', 'detections': None},
            {'file': _abs('empty.jpg'), 'detections': [{'category': '1', 'conf': 0.05}]},
            # A generic "animal" at 0.9 should lose to a named "mule deer" at 0.6
            {'file': _abs('named.jpg'), 'detections': [
                {'category': '1', 'conf': 0.9, 'classifications': [['1', 0.9]]},
                {'category': '1', 'conf': 0.5, 'classifications': [['2', 0.6]]}]},
            # With no above-threshold classification, the most confident detection category wins
            {'file': _abs('fallback.jpg'), 'detections': [
                {'category': '2', 'conf': 0.8},
                {'category': '1', 'conf': 0.3, 'classifications': [['0', 0.2]]}]},
            {'file': 'rel/no_detections.jpg', 'detections': []}
        ],
        {'0': 'id;aves;;;;;bird', '1': 'id;;;;;;animal', '2': 'id;mammalia;a;b;c;d;mule deer'})

    labels = _get_image_labels(results, 0.15, 0.5, image_folder)
    assert labels['a/failure.jpg'][0] == 'failure', 'Failed image not labeled as a failure'
    assert labels['a/empty.jpg'][0] == 'empty', 'Below-threshold image not labeled as empty'
    assert labels['a/named.jpg'] == ('mule deer', 0.6), \
        'Named class should beat a generic label, got {}'.format(labels['a/named.jpg'])
    assert labels['a/fallback.jpg'] == ('person', 0.8), \
        'Expected the most confident detection category, got {}'.format(labels['a/fallback.jpg'])
    assert labels['rel/no_detections.jpg'][0] == 'empty', 'Image with no detections not empty'

    # Mappings are applied to every candidate before the choice; unmapped names are kept
    mappings = _load_category_name_mappings({' Mule Deer ': 'Deer', 'person': 'human'})
    assert mappings == {'mule deer': 'deer', 'person': 'human'}, \
        'Mapping names not normalized: {}'.format(mappings)
    mapped_names = set()
    mapped_labels = _get_image_labels(results, 0.15, 0.5, image_folder, mappings, mapped_names)
    assert mapped_labels['a/named.jpg'] == ('deer', 0.6), 'Mapping not applied to a class'
    assert mapped_labels['a/fallback.jpg'] == ('human', 0.8), \
        'Mapping not applied to a detection category'
    assert mapped_labels['a/empty.jpg'] == labels['a/empty.jpg'], 'Unmapped label changed'
    assert mapped_names == {'mule deer', 'person'}, \
        'Wrong set of mapped names: {}'.format(mapped_names)

    # A class mapped to a generic name is generic, so the image falls back to the most
    # confident generic label
    labels = _get_image_labels(results, 0.15, 0.5, image_folder, {'mule deer': 'animal'})
    assert labels['a/named.jpg'] == ('animal', 0.9), \
        'Class mapped to a generic name should be generic, got {}'.format(labels['a/named.jpg'])

# ...def test_get_image_labels(...)


def test_load_category_name_mappings():
    """
    Test loading category name mappings from dicts and .csv files, and rejecting
    invalid mappings.
    """

    test_folder = make_test_folder(subfolder='compare_classification_results_tests')

    def _write_csv(rows):
        fn = os.path.join(test_folder, 'mappings_{}.csv'.format(len(os.listdir(test_folder))))
        with open(fn, 'w', newline='', encoding='utf-8') as f:
            csv.writer(f).writerows(rows)
        return fn

    try:

        expected = {'mule deer': 'deer', 'person': 'human'}
        fn = _write_csv([['input_name', 'output_name'], ['Mule Deer', 'deer'], ['person', 'human']])
        assert _load_category_name_mappings(fn) == expected, '.csv mapping not loaded correctly'
        assert _load_category_name_mappings(None) == {}, 'None should be an empty mapping'
        fn = _write_csv([['input_name', 'output_name']])
        assert _load_category_name_mappings(fn) == {}, 'Header-only .csv should be an empty mapping'

        invalid_mappings = [
            {'a': 'x', 'A ': 'y'},
            _write_csv([['input_name', 'output_name'], ['deer', 'cervid'], ['deer', 'bovid']]),
            {'uid;mammalia;;;;;deer': 'x'},
            {'empty': 'blank'},
            _write_csv([['from', 'to'], ['x', 'y']]),
            _write_csv([['input_name', 'output_name'], ['x', '']])
        ]

        for mappings in invalid_mappings:
            try:
                _load_category_name_mappings(mappings)
            except AssertionError:
                continue
            raise AssertionError('Invalid mapping accepted: {}'.format(mappings))

    finally:

        import shutil
        shutil.rmtree(test_folder)

# ...def test_load_category_name_mappings(...)


def test_compare_classification_results():
    """
    Run a full comparison on three synthetic images, and check the agreement count and
    the pages that get written.
    """

    from PIL import Image

    test_folder = make_test_folder(subfolder='compare_classification_results_tests')

    try:

        image_folder = os.path.join(test_folder, 'images')
        os.makedirs(image_folder)
        # site1~fox.jpg flattens to the same name as site1/fox.jpg; missing.jpg is not on disk
        fns = ['site1/deer.jpg', 'site1/fox.jpg', 'site2/blank.jpg', 'site1~fox.jpg', 'missing.jpg']
        for fn in fns[:4]:
            os.makedirs(os.path.dirname(os.path.join(image_folder, fn)), exist_ok=True)
            Image.new('RGB', (64, 48), (90, 120, 90)).save(os.path.join(image_folder, fn))

        def _image(fn, cls_id, cls_conf):
            return {'file': fn, 'detections': [{'category': '1', 'conf': 0.9,
                                                'bbox': [0.1, 0.1, 0.5, 0.5],
                                                'classifications': [[cls_id, cls_conf]]}]}

        # A and B agree on deer.jpg; B calls the fox a cat; blank.jpg is only in A
        classification_categories = {'0': 'mule deer', '1': 'red fox', '2': 'domestic cat'}
        results_a = _make_test_results([_image(fns[0], '0', 0.9), _image(fns[1], '1', 0.8),
                                        {'file': fns[2], 'detections': []},
                                        _image(fns[3], '1', 0.8), _image(fns[4], '1', 0.8)],
                                       classification_categories)
        results_b = _make_test_results([_image(fns[0], '0', 0.7), _image(fns[1], '2', 0.6),
                                        _image(fns[3], '2', 0.6), _image(fns[4], '2', 0.6)],
                                       classification_categories)

        options = ClassificationComparisonOptions()
        options.results_file_a = os.path.join(test_folder, 'a.json')
        options.results_file_b = os.path.join(test_folder, 'b.json')
        write_json(options.results_file_a, results_a)
        write_json(options.results_file_b, results_b)
        options.image_folder = image_folder
        options.output_folder = os.path.join(test_folder, 'report')
        options.name_b = 'B (ü)'

        # The missing image is skipped with a warning, rather than stopping the report
        results = compare_classification_results(options)
        assert (results.n_images == 4) and (results.n_agree == 1), \
            'Expected 1 of 4 images to agree, got {} of {}'.format(results.n_agree, results.n_images)

        with open(results.html_output_file, 'r', encoding='utf-8') as f:
            index_html = f.read()
        assert '1 images that occur in only one file' in index_html, \
            'Images in only one file not reported'
        assert 'cell_000.html' in index_html, 'No link to the disagreement page'

        # The disagreement page keeps the non-ASCII name, written as an HTML character reference
        with open(os.path.join(options.output_folder, 'cell_000.html'), 'r', encoding='ascii') as f:
            cell_html = f.read()
        assert 'B (&#252;) says' in cell_html, 'Non-ASCII name lost on the disagreement page'

        # Two filenames that flatten to the same name are rendered to two different files
        rendered_images = os.listdir(os.path.join(options.output_folder, 'images'))
        assert len(rendered_images) == 2, \
            'Expected the two existing disagreement images, got {}'.format(rendered_images)

        # A mapping that renames B's "domestic cat" to "red fox" makes A and B agree everywhere
        options.output_folder = os.path.join(test_folder, 'report_mapped')
        options.category_name_mappings_b = {'domestic cat': 'red fox'}
        results = compare_classification_results(options)
        assert results.n_agree == 4, 'Mapping did not resolve the disagreements'

    finally:

        import shutil
        shutil.rmtree(test_folder)

# ...def test_compare_classification_results(...)
