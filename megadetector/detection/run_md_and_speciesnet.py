"""

run_md_and_speciesnet.py

Script to run MegaDetector and SpeciesNet on a folder of images and/or videos.
Runs MD first, then runs SpeciesNet on every above-threshold crop.

To resume an interrupted job, specify --checkpoint_folder on both runs. Use a
dedicated folder for each job and keep the source files and models unchanged.
Image detection and crop classification save separate checkpoints. Video
detection starts over. Checkpoints are retained until you remove the folder.

"""

#%% Constants, imports, environment

import argparse
import hashlib
import json
import multiprocessing
import os
import queue
import shutil
import sys
import tempfile
import time

from tqdm import tqdm
from multiprocessing import JoinableQueue, Process, Queue
from threading import Thread

import humanfriendly

from megadetector.detection import run_detector_batch
from megadetector.detection.video_utils import find_videos, run_callback_on_frames, is_video_file
from megadetector.detection.run_detector_batch import load_and_run_detector_batch
from megadetector.detection.run_detector import DEFAULT_OUTPUT_CONFIDENCE_THRESHOLD
from megadetector.detection.run_detector import CONF_DIGITS
from megadetector.detection.run_detector_batch import write_results_to_file
from megadetector.utils.ct_utils import round_float
from megadetector.utils.ct_utils import write_json
from megadetector.utils.ct_utils import make_temp_folder
from megadetector.utils.ct_utils import is_list_sorted
from megadetector.utils.ct_utils import is_sphinx_build
from megadetector.utils.ct_utils import args_to_object
from megadetector.utils.path_utils import find_images
from megadetector.utils.wi_taxonomy_utils import get_common_name_from_prediction_string
from megadetector.visualization import visualization_utils as vis_utils
from megadetector.postprocessing.validate_batch_results import \
    validate_batch_results, ValidateBatchResultsOptions
from megadetector.detection.process_video import \
    process_videos, ProcessVideoOptions
from megadetector.postprocessing.combine_batch_outputs import combine_batch_output_files

# We aren't taking an explicit dependency on the speciesnet package yet,
# so we wrap this in a try/except so sphinx can still document this module.
try:
    from speciesnet import SpeciesNetClassifier
    from speciesnet.utils import BBox
    from speciesnet.ensemble import SpeciesNetEnsemble
    from speciesnet.geofence_utils import roll_up_labels_to_first_matching_level
    from speciesnet.geofence_utils import geofence_animal_classification
except Exception:
    pass


#%% Constants

DEFAULT_DETECTOR_MODEL = 'MDV5A'
try:
    from speciesnet import DEFAULT_MODEL as DEFAULT_CLASSIFIER_MODEL
except Exception:
    DEFAULT_CLASSIFIER_MODEL = 'kaggle:google/speciesnet/pyTorch/v4.0.3a'
DEFAULT_DETECTION_CONFIDENCE_THRESHOLD_FOR_CLASSIFICATION = 0.1
DEFAULT_DETECTION_CONFIDENCE_THRESHOLD_FOR_OUTPUT = DEFAULT_OUTPUT_CONFIDENCE_THRESHOLD
DEFAULT_DETECTOR_BATCH_SIZE = 1
DEFAULT_CLASSIFIER_BATCH_SIZE = 8
DEFAULT_LOADER_WORKERS = 4
DEFAULT_CHECKPOINT_FREQUENCY = 1000
DEFAULT_WORKER_TYPE = 'thread'

# This determines the maximum number of image filenames that can be assigned to
# each of the producer workers before blocking.  The actual size of the queue
# will be MAX_IMAGE_QUEUE_SIZE_PER_WORKER * n_workers.  This is only used for
# the classification step.
MAX_IMAGE_QUEUE_SIZE_PER_WORKER = 30

# This determines the maximum number of crops that can accumulate in the queue
# used to communicate between the producers (which read and crop images) and the
# consumer (which runs the classifier).  This is only used for the classification step.
MAX_BATCH_QUEUE_SIZE = 300

# Default interval between frames we should process when processing video.
# This is only used for the detection step.
DEFAULT_SECONDS_PER_VIDEO_FRAME = 1.0

# Max number of classification scores to include per detection
DEFAULT_TOP_N_SCORES = 2

# Unless --norollup is specified, roll up taxonomic levels until the
# cumulative confidence is above this value.  Only relevant when
# geofencing is disabled, otherwise the default speciesnet library
# constants are used.
DEFAULT_ROLLUP_TARGET_CONFIDENCE = 0.65

# When the called supplies an existing MD results file, should we validate it before
# starting classification?
VALIDATE_DETECTION_FILE = False

verbose = False


#%% Main options class

class RunMDSpeciesNetOptions:
    """
    Class controlling the behavior of run_md_and_speciesnet()
    """

    def __init__(self):

        #: Folder containing images and/or videos to process
        self.source = None

        #: Output file for results (JSON format)
        self.output_file = None

        #: What to do if the output file exists ('overwrite', 'error', 'skip')
        self.overwrite_handling = 'overwrite'

        #: MegaDetector model identifier (MDv5a, MDv5b, MDv1000-redwood, etc.)
        self.detector_model = DEFAULT_DETECTOR_MODEL

        #: SpeciesNet classifier model identifier (e.g. kaggle:google/speciesnet/pyTorch/v4.0.2a)
        self.classification_model = DEFAULT_CLASSIFIER_MODEL

        #: Batch size for MegaDetector inference
        self.detector_batch_size = DEFAULT_DETECTOR_BATCH_SIZE

        #: Batch size for SpeciesNet classification
        self.classifier_batch_size = DEFAULT_CLASSIFIER_BATCH_SIZE

        #: Number of worker threads for preprocessing
        self.loader_workers = DEFAULT_LOADER_WORKERS

        #: Classify detections above this threshold
        self.detection_confidence_threshold_for_classification = \
            DEFAULT_DETECTION_CONFIDENCE_THRESHOLD_FOR_CLASSIFICATION

        #: Include detections above this threshold in the output
        self.detection_confidence_threshold_for_output = \
            DEFAULT_DETECTION_CONFIDENCE_THRESHOLD_FOR_OUTPUT

        #: Set to save and resume image detection and crop classification checkpoints
        self.checkpoint_folder = None

        #: Checkpoint every N new images or crops, at batch boundaries
        self.checkpoint_frequency = DEFAULT_CHECKPOINT_FREQUENCY

        #: Folder for intermediate files (default: system temp)
        self.intermediate_file_folder = None

        #: Keep intermediate files (e.g. detection-only results file)
        self.keep_intermediate_files = False

        #: Disable taxonomic rollup
        self.norollup = False

        #: Target confidence threshold for taxonomic rollup
        self.rollup_target_confidence = DEFAULT_ROLLUP_TARGET_CONFIDENCE

        #: Country code (ISO 3166-1 alpha-3) for geofencing (default None, no geoferencing)
        self.country = None

        #: Admin1 region/state code for geofencing
        self.admin1_region = None

        #: Path to existing MegaDetector output file (skips detection step)
        self.detections_file = None

        #: Ignore videos, only process images
        self.skip_video = False

        #: Ignore images, only process videos
        self.skip_images = False

        #: Sample every Nth frame from videos
        #:
        #: Mutually exclusive with time_sample
        self.frame_sample = None

        #: Sample frames every N seconds from videos
        #:
        #: Mutually exclusive with frame_sample
        self.time_sample = DEFAULT_SECONDS_PER_VIDEO_FRAME

        #: Enable additional debug output
        self.verbose = False

        #: Worker type for parallelization; should be "thread" or "process"
        self.worker_type = DEFAULT_WORKER_TYPE

        #: Include raw (pre-rollup/geofence) classification scores in output
        self.include_raw_classifications = False

        #: Force downloading the detector and classifier model files, even if the
        #: local files already exist (typically to overwrite corrupted model files).
        #:
        #: Only relevant for named/remote models, i.e. this has no effect for models
        #: that are specified as local files or folders.
        self.force_model_download = False

        if self.time_sample is None and self.frame_sample is None:
            self.time_sample = DEFAULT_SECONDS_PER_VIDEO_FRAME

# ...class RunMDSpeciesNetOptions


#%% Support classes

class CropMetadata:
    """
    Metadata for a crop extracted from an image detection.
    """

    def __init__(self,
                 image_file: str,
                 detection_index: int,
                 bbox: list[float],
                 original_width: int,
                 original_height: int):
        """
        Args:
            image_file (str): path to the original image file
            detection_index (int): index of this detection in the image
            bbox (List[float]): normalized bounding box [x_min, y_min, width, height]
            original_width (int): width of the original image
            original_height (int): height of the original image
        """

        self.image_file = image_file
        self.detection_index = detection_index
        self.bbox = bbox
        self.original_width = original_width
        self.original_height = original_height


class CropBatch:
    """
    A batch of crops with their metadata for classification.
    """

    def __init__(self):
        #: List of preprocessed images
        self.crops = []

        #: List of CropMetadata objects
        self.metadata = []

    def add_crop(self, crop_data, metadata):
        """
        Args:
            crop_data (PreprocessedImage): preprocessed image data from
                SpeciesNetClassifier.preprocess()
            metadata (CropMetadata): metadata for this crop
        """

        self.crops.append(crop_data)
        self.metadata.append(metadata)

    def __len__(self):
        return len(self.crops)


#%% Support functions for classification

def _process_image_detections(file_path: str,
                              absolute_file_path: str,
                              indexed_detections: list,
                              classifier: 'SpeciesNetClassifier',
                              batch_queue: Queue):
    """
    Process detections from a single image.

    Args:
        file_path (str): relative path to the image file
        absolute_file_path (str): absolute path to the image file
        indexed_detections (list): pending (original detection index, detection) pairs
        classifier (SpeciesNetClassifier): classifier instance for preprocessing
        batch_queue (Queue): queue to send crops to
    """

    # Load the image
    try:
        image = vis_utils.load_image(absolute_file_path)
        original_width, original_height = image.size
    except Exception as e:
        print('Warning: failed to load image {}: {}'.format(file_path, str(e)))

        # Send failure information to consumer
        failure_metadata = CropMetadata(
            image_file=file_path,
            detection_index=-1,  # -1 indicates whole-image failure
            bbox=[],
            original_width=0,
            original_height=0
        )
        batch_queue.put(('failure',
                         'Failed to load image: {}'.format(str(e)),
                         failure_metadata))
        return

    _preprocess_and_queue_crops(file_path, image, indexed_detections, classifier, batch_queue)

# ...def _process_image_detections(...)


def _preprocess_and_queue_crops(file_path, image, indexed_detections, classifier, batch_queue):
    """
    Preprocess all the crops from one image (or video frame) and send them to the
    consumer.

    SpeciesNetClassifier.preprocess() converts the whole image to float before
    cropping, so it's much faster to call it once per image with all the boxes
    than once per box; the crops are identical either way.  If the single call fails,
    or returns an unexpected number of crops (e.g. for a classifier that doesn't
    crop), falls back to one call per box, so failures are still reported per
    detection.

    Args:
        file_path (str): relative path to the image (or video) file
        image (PIL.Image.Image): the loaded image (or frame)
        indexed_detections (list): list of (detection_index, detection) tuples
        classifier (SpeciesNetClassifier): classifier instance for preprocessing
        batch_queue (Queue): queue to send crops to
    """

    if len(indexed_detections) == 0:
        return

    original_width, original_height = image.size

    for _, detection in indexed_detections:
        assert len(detection['bbox']) == 4

    # Convert normalized boxes to BBox objects for SpeciesNet
    speciesnet_bboxes = [BBox(xmin=d['bbox'][0],
                              ymin=d['bbox'][1],
                              width=d['bbox'][2],
                              height=d['bbox'][3]) for _, d in indexed_detections]

    preprocessed_crops = None
    if len(indexed_detections) > 1:
        try:
            preprocessed_crops = classifier.preprocess(image,
                                                       bboxes=speciesnet_bboxes,
                                                       resize=True)
            if (preprocessed_crops is not None) and \
               (len(preprocessed_crops) != len(indexed_detections)):
                preprocessed_crops = None
        except Exception:
            # Fall back to one call per box, which will report per-detection failures
            preprocessed_crops = None

    for i_detection, (detection_index, detection) in enumerate(indexed_detections):

        bbox = detection['bbox']

        metadata = CropMetadata(
            image_file=file_path,
            detection_index=detection_index,
            bbox=bbox,
            original_width=original_width,
            original_height=original_height
        )

        try:

            if preprocessed_crops is not None:
                # Each crop is sent as a single-element list, which is what
                # preprocess() returns for a single box
                preprocessed_crop = [preprocessed_crops[i_detection]]
            else:
                preprocessed_crop = classifier.preprocess(
                    image,
                    bboxes=[speciesnet_bboxes[i_detection]],
                    resize=True
                )

            if preprocessed_crop is not None:
                # Send individual crop to the consumer
                batch_queue.put(('crop', preprocessed_crop, metadata))

        except Exception as e:

            print('Warning: failed to preprocess crop from {}, detection {}: {}'.format(
                file_path, detection_index, str(e)))

            # Send failure information to consumer
            batch_queue.put(('failure',
                             'Failed to preprocess crop: {}'.format(str(e)),
                             metadata))

        # ...try/except

    # ...for each detection in this image

# ...def _preprocess_and_queue_crops(...)


def _process_video_detections(file_path: str,
                              absolute_file_path: str,
                              indexed_detections: list,
                              classifier: 'SpeciesNetClassifier',
                              batch_queue: Queue):
    """
    Process detections from a single video.

    Args:
        file_path (str): relative path to the video file
        absolute_file_path (str): absolute path to the video file
        indexed_detections (list): pending (original detection index, detection) pairs
        classifier (SpeciesNetClassifier): classifier instance for preprocessing
        batch_queue (Queue): queue to send crops to
    """

    frames_with_detections = set()
    frame_to_detections = {}
    for detection_index, detection in indexed_detections:

        frame_number = detection['frame_number']
        frames_with_detections.add(frame_number)

        if frame_number not in frame_to_detections:
            frame_to_detections[frame_number] = []
        frame_to_detections[frame_number].append((detection_index, detection))

    # ...for each detection in this video

    if len(frames_with_detections) == 0:
        return

    frames_to_process = sorted(list(frames_with_detections))

    # Define callback for processing each frame
    def frame_callback(frame_array, frame_id):
        """
        Callback to process a single frame.

        Args:
            frame_array (numpy.ndarray): frame data in PIL format
            frame_id (str): frame identifier like "frame0006.jpg"
        """

        # Extract frame number from frame_id (e.g., "frame0006.jpg" -> 6)
        import re
        match = re.match(r'frame(\d+)\.jpg', frame_id)
        if not match:
            print('Warning: could not parse frame number from {}'.format(frame_id))
            return
        frame_number = int(match.group(1))

        # Only process frames for which we have detection results
        if frame_number not in frame_to_detections:
            return

        # Convert numpy array to PIL Image
        from PIL import Image
        if frame_array.dtype != 'uint8':
            frame_array = (frame_array * 255).astype('uint8')
        frame_image = Image.fromarray(frame_array)

        # Preprocess all the crops in this frame and send them to the consumer
        _preprocess_and_queue_crops(file_path, frame_image,
                                    frame_to_detections[frame_number],
                                    classifier, batch_queue)

    # ...def frame_callback(...)

    # Process the video frames
    try:

        run_callback_on_frames(
            input_video_file=absolute_file_path,
            frame_callback=frame_callback,
            frames_to_process=frames_to_process,
            verbose=verbose
        )

    except Exception as e:

        print('Warning: failed to process video {}: {}'.format(file_path, str(e)))

        # Send failure information to consumer for the whole video
        failure_metadata = CropMetadata(
            image_file=file_path,
            detection_index=-1,  # -1 indicates whole-file failure
            bbox=[],
            original_width=0,
            original_height=0
        )
        batch_queue.put(('failure',
                         'Failed to process video: {}'.format(str(e)),
                         failure_metadata))
    # ...try/except

# ...def _process_video_detections(...)


def _crop_producer_func(image_queue: JoinableQueue,
                        batch_queue: Queue,
                        classifier_model: str,
                        source_folder: str,
                        producer_id: int = -1,
                        preloaded_classifier: 'SpeciesNetClassifier' = None):
    """
    Producer function for classification workers.

    Reads images and videos from [image_queue], crops detections above a threshold,
    preprocesses them, and sends individual crops to [batch_queue].
    See the documentation of _crop_consumer_func to for the format of the
    tuples placed on batch_queue.

    Args:
        image_queue (JoinableQueue): queue of (file path, indexed detections) pairs
        batch_queue (Queue): queue to put individual crops into
        classifier_model (str): classifier model identifier to load in this process
        source_folder (str): source folder to resolve relative paths
        producer_id (int, optional): identifier for this producer worker
        preloaded_classifier (SpeciesNetClassifier, optional): pre-loaded classifier instance
            (for thread-based workers, to avoid loading models in threads)
    """

    if verbose:
        print('Classification producer starting: ID {}'.format(producer_id))

    # Load classifier; this is just being used as a preprocessor, so we force device=cpu.
    #
    # When using threads, we pre-load the classifier in the main thread to avoid PyTorch FX
    # issues with loading models in worker threads.
    if preloaded_classifier is not None:
        classifier = preloaded_classifier
        if verbose:
            print('Classification producer {}: using pre-loaded classifier'.format(producer_id))
    else:
        # There are a number of reasons loading the model might fail; note to self: *don't*
        # catch Exceptions here.  This should be a catastrophic failure that stops the whole
        # process.
        classifier = SpeciesNetClassifier(classifier_model, device='cpu')
        if verbose:
            print('Classification producer {}: loaded classifier'.format(producer_id))

    while True:

        # Pull the remaining detections for this image or video
        item = image_queue.get()
        if item is None:
            image_queue.task_done()
            break

        file_path, indexed_detections = item
        process = _process_video_detections if is_video_file(file_path) else _process_image_detections
        process(file_path, os.path.join(source_folder, file_path),
                indexed_detections, classifier, batch_queue)

        image_queue.task_done()

    # ...while(we still have items to process)

    # Send sentinel to indicate this producer is done
    batch_queue.put(None)

    if verbose:
        print('Classification producer {} finished'.format(producer_id))

# ...def _crop_producer_func(...)


def _crop_consumer_func(batch_queue: Queue,
                        results_queue: Queue,
                        classifier_model: str,
                        batch_size: int,
                        num_producers: int,
                        enable_rollup: bool,
                        country: str = None,
                        admin1_region: str = None,
                        preloaded_classifier: 'SpeciesNetClassifier' = None,
                        rollup_target_confidence: float = DEFAULT_ROLLUP_TARGET_CONFIDENCE,
                        previous_results: dict = None,
                        checkpoint_path: str = None,
                        checkpoint_frequency: int = DEFAULT_CHECKPOINT_FREQUENCY):
    """
    Consumer function for classification inference.

    Pulls individual crops from batch_queue, assembles them into batches,
    runs inference, and puts results into results_queue.

    Args:
        batch_queue (Queue): queue containing individual crop tuples or failures.
            Items on this queue are either None (to indicate that a producer finished)
            or tuples formatted as (type,image,metadata).  [type] is a string (either
            "crop" or "failure"), [image] is a PreprocessedImage, and [metadata] is
            a CropMetadata object.  If a producer fails with an exception, it puts a
            failure marker on this queue (see run_detector_batch._run_loader_worker()), and
            this function raises an exception.
        results_queue (Queue): queue to put classification results into
        classifier_model (str): classifier model identifier to load
        batch_size (int): batch size for inference
        num_producers (int): number of producer workers
        enable_rollup (bool): whether to apply taxonomic rollup
        country (str, optional): country code for geofencing
        admin1_region (str, optional): admin1 region for geofencing
        preloaded_classifier (SpeciesNetClassifier, optional): pre-loaded classifier instance
            (for thread-based workers, to avoid loading models in threads)
        previous_results (dict, optional): classifications restored from a checkpoint
        checkpoint_path (str, optional): path for classification checkpoints
        checkpoint_frequency (int, optional): save every N new crops
        rollup_target_confidence (float, optional): target confidence threshold for taxonomic
            rollup.  Ignored if enable_rollup is False.
    """

    if verbose:
        print('Classification consumer starting')

    # Load classifier
    # When using threads, we pre-load the classifier in the main thread to avoid PyTorch FX
    # issues with loading models in worker threads.
    if preloaded_classifier is not None:
        classifier = preloaded_classifier
        if verbose:
            print('Classification consumer: using pre-loaded classifier')
    else:
        try:
            classifier = SpeciesNetClassifier(classifier_model)
            if verbose:
                print('Classification consumer: loaded classifier')
        except Exception as e:
            raise RuntimeError('Could not load classifier {}'.format(classifier_model)) from e

    # image_file -> {original detection index -> classification result}
    all_results = previous_results if previous_results is not None else {}
    n_processed = 0
    current_batch = CropBatch()
    producers_finished = 0

    # Load ensemble metadata if rollup/geofencing is enabled
    taxonomy_map = {}
    geofence_map = {}

    if (enable_rollup) or (country is not None):

        # Note to self: there are a number of reasons loading the ensemble
        # could fail here; don't catch this exception, this should be a
        # catatstrophic failure.
        ensemble = SpeciesNetEnsemble(
            classifier_model, geofence=(country is not None))
        taxonomy_map = ensemble.taxonomy_map
        geofence_map = ensemble.geofence_map

    # ...if we need to load ensemble components

    def process_batch(batch):
        """
        Checkpoint at batch boundaries, including the last partial batch.
        """
        nonlocal n_processed
        _process_classification_batch(
            batch, classifier, all_results, enable_rollup, taxonomy_map,
            geofence_map, country, admin1_region, rollup_target_confidence)
        before = n_processed
        n_processed += len(batch)
        if checkpoint_path is not None and run_detector_batch._checkpoint_boundary_crossed(
                before, n_processed, checkpoint_frequency):
            # Publish only a complete JSON file, even if the job is interrupted during a write.
            with tempfile.TemporaryDirectory(dir=os.path.dirname(checkpoint_path)) as folder:
                staged = os.path.join(folder, 'results.json')
                run_detector_batch.write_checkpoint(staged, all_results)
                os.replace(staged, checkpoint_path)

    while True:

        # Pull an item from the queue
        item = batch_queue.get()

        # Did a producer worker fail with an exception?  This will stop the consumer, and
        # the main process will report the failure.
        if run_detector_batch._is_worker_failure_marker(item):
            raise RuntimeError(run_detector_batch._worker_failure_marker_to_string(item))

        # This indicates that a producer worker finished
        if item is None:

            producers_finished += 1
            if producers_finished == num_producers:
                # Process any remaining images
                if len(current_batch) > 0:
                    process_batch(current_batch)
                break
            continue

        # ...if a producer finished

        # If we got here, we know we have a crop to process, or
        # a failure to ignore.
        assert isinstance(item, tuple) and len(item) == 3
        item_type, data, metadata = item

        if metadata.image_file not in all_results:
            all_results[metadata.image_file] = {}

        # We should never be processing the same detection twice
        assert metadata.detection_index not in all_results[metadata.image_file]

        if item_type == 'failure':

            all_results[metadata.image_file][metadata.detection_index] = {
                'failure': 'Failure classification: {}'.format(data)
            }

        else:

            assert item_type == 'crop'
            current_batch.add_crop(data, metadata)
            assert len(current_batch) <= batch_size

            # Process batch if necessary
            if len(current_batch) == batch_size:
                process_batch(current_batch)
                current_batch = CropBatch()

        # ...was this item a failure or a crop?

    # ...while (we have items to process)

    # Send all the results at once back to the main process
    results_queue.put(all_results)

    if verbose:
        print('Classification consumer finished')

# ...def _crop_consumer_func(...)


def _process_classification_batch(batch: CropBatch,
                                  classifier: 'SpeciesNetClassifier',
                                  all_results: dict,
                                  enable_rollup: bool,
                                  taxonomy_map: dict,
                                  geofence_map: dict,
                                  country: str = None,
                                  admin1_region: str = None,
                                  rollup_target_confidence: float =
                                    DEFAULT_ROLLUP_TARGET_CONFIDENCE):
    """
    Run a batch of crops through the classifier.

    Args:
        batch (CropBatch): batch of crops to process
        classifier (SpeciesNetClassifier): classifier instance
        all_results (dict): dictionary to store results in, modified in-place with format:
            {image_file: {detection_index: {'predictions': [[class_name, score], ...]}
            or {image_file: {detection_index: {'failure': error_message}}}.
        enable_rollup (bool): whether to apply rollup
        taxonomy_map (dict): taxonomy mapping for rollup
        geofence_map (dict): geofence mapping
        country (str, optional): country code for geofencing
        admin1_region (str, optional): admin1 region for geofencing
        rollup_target_confidence (float, optional): target confidence threshold for
            taxonomic rollup, ignored if enable_rollup is False
    """

    if len(batch) == 0:
        print('Warning: _process_classification_batch received empty batch')
        return

    # Prepare batch for inference
    filepaths = [f"{metadata.image_file}_{metadata.detection_index}"
                 for metadata in batch.metadata]

    # Run batch inference
    try:
        batch_results = classifier.batch_predict(filepaths, batch.crops)
    except Exception as e:
        print('*** Batch classification failed: {} ***'.format(str(e)))
        # Mark all crops in this batch as failed
        for metadata in batch.metadata:
            if metadata.image_file not in all_results:
                all_results[metadata.image_file] = {}
            all_results[metadata.image_file][metadata.detection_index] = {
                'failure': 'Failure classification: {}'.format(str(e))
            }
        return

    # Process results
    assert len(batch_results) == len(batch.metadata)
    assert len(batch_results) == len(filepaths)

    for i_result in range(0, len(batch_results)):

        filepath = filepaths[i_result]
        result = batch_results[i_result]
        metadata = batch.metadata[i_result]

        assert metadata.image_file in all_results, \
            'File {} not in results dict'.format(metadata.image_file)

        detection_index = metadata.detection_index

        # Handle classification failure
        if 'failures' in result:
            print('*** Classification failure for image: {} ***'.format(
                filepath))
            all_results[metadata.image_file][detection_index] = {
                'failure': 'Failure classification: SpeciesNet classifier failed'
            }
            continue

        # Extract classification results.  "classifications_list" contains one
        # classification per crop associated with this entry in [filepaths]; we create
        # a separate entry for each detection, so this list should have exactly one
        # element.  Each classification is a dict with keys "classes" and "scores",
        # each of which points to a list.
        assert len(result['classifications_list']) == 1, \
            'Expected one classification for {}, got {}'.format(
                filepath,len(result['classifications_list']))
        classifications = result['classifications_list'][0]
        classes = classifications['classes']
        scores = classifications['scores']

        # "classes" and "scores" only contain the top few classes, but geofencing and rollup
        # need the total score for each genus, family, order, etc., added up over *all*
        # classes.  The classifier provides those totals in "rollup_scores".
        assert 'rollup_scores' in classifications, \
            'No rollup scores found in classifier output, you may need to update the speciesnet package'
        rollup_scores = classifier.rollup_index.group_by_level(classifications['rollup_scores'])

        classification_was_geofenced = False

        predicted_class = classes[0]
        predicted_score = scores[0]

        # Possibly apply geofencing
        if country:

            geofence_result = geofence_animal_classification(
                labels=classes,
                scores=scores,
                country=country,
                admin1_region=admin1_region,
                taxonomy_map=taxonomy_map,
                geofence_map=geofence_map,
                enable_geofence=True,
                rollup_scores=rollup_scores
            )

            geofenced_class, geofenced_score, prediction_source = geofence_result

            if prediction_source != 'classifier':
                classification_was_geofenced = True
                predicted_class = geofenced_class
                predicted_score = geofenced_score

        # ...if we might need to apply geofencing

        # Possibly apply rollup; this was already done if geofencing was applied
        if enable_rollup and (not classification_was_geofenced):

            rollup_result = roll_up_labels_to_first_matching_level(
                labels=classes,
                scores=scores,
                country=country,
                admin1_region=admin1_region,
                target_taxonomy_levels=['species','genus','family','order','class','kingdom'],
                non_blank_threshold=rollup_target_confidence,
                taxonomy_map=taxonomy_map,
                geofence_map=geofence_map,
                enable_geofence=(country is not None),
                rollup_scores=rollup_scores
            )

            if rollup_result is not None:
                rolled_up_class, rolled_up_score, prediction_source = rollup_result
                predicted_class = rolled_up_class
                predicted_score = rolled_up_score

        # ...if we might need to apply taxonomic rollup

        # For now, we'll store category names as strings; these will be assigned to integer
        # IDs before writing results to file later.
        classification = [predicted_class,predicted_score]

        # Also report raw model classifications
        raw_classifications = []
        for i_class in range(0,len(classes)):
            raw_classifications.append([classes[i_class],scores[i_class]])

        all_results[metadata.image_file][detection_index] = {
            'classifications': [classification],
            'raw_classifications': raw_classifications
        }

    # ...for each result in this batch

# ...def _process_classification_batch(...)


#%% Inference functions

def _checkpoint_path(folder, stage, source_folder, settings, inputs):
    """
    Keep different models, settings and inputs from sharing results. Include
    the boxes (in order) for classification, but not timestamps in MD metadata.
    """
    os.makedirs(folder, exist_ok=True)
    source_folder = os.path.realpath(source_folder)
    key = hashlib.sha256(json.dumps([source_folder, settings], default=str).encode())
    for filename, detections in inputs:
        try:
            info = os.stat(os.path.join(source_folder, filename))
            version = (info.st_size, info.st_mtime_ns)
        except OSError:
            version = None
        key.update(json.dumps([filename, version, detections], sort_keys=True).encode())
    return os.path.join(folder, '{}_{}.json'.format(stage, key.hexdigest()[:20]))


def _run_detection_step(source_folder: str,
                        detector_output_file: str,
                        detector_model: str = DEFAULT_DETECTOR_MODEL,
                        detector_batch_size: int = DEFAULT_DETECTOR_BATCH_SIZE,
                        detection_confidence_threshold: float = DEFAULT_OUTPUT_CONFIDENCE_THRESHOLD,
                        detector_worker_threads: int = DEFAULT_LOADER_WORKERS,
                        worker_type: str = DEFAULT_WORKER_TYPE,
                        skip_images: bool = False,
                        skip_video: bool = False,
                        frame_sample: int = None,
                        time_sample: float = None,
                        force_model_download: bool = False,
                        checkpoint_folder: str = None,
                        checkpoint_frequency: int = DEFAULT_CHECKPOINT_FREQUENCY) -> str:
    """
    Run MegaDetector on all images/videos in [source_folder].

    Args:
        source_folder (str): folder containing images/videos
        detector_output_file (str): output .json file
        detector_model (str, optional): detector model identifier
        detector_batch_size (int, optional): batch size for detection
        detection_confidence_threshold (float, optional): confidence threshold for detections
            (to include in the output file)
        detector_worker_threads (int, optional): number of workers to use for preprocessing
        worker_type (str, optional): type of worker parallelization ("thread" or "process")
        skip_images (bool, optional): ignore images, only process videos
        skip_video (bool, optional): ignore videos, only process images
        frame_sample (int, optional): sample every Nth frame from videos
        time_sample (float, optional): sample frames every N seconds from videos
        checkpoint_folder (str, optional): save and resume image detection checkpoints here
        checkpoint_frequency (int, optional): save every N new images
        force_model_download (bool, optional): force downloading the detector model file
            if a named model (e.g. "MDV5A") is supplied, even if the local file already
            exists (typically to overwrite a corrupted model file)
    """

    print('Starting detection step...')

    # Validate arguments
    assert not (frame_sample is None and time_sample is None), \
        'Must specify either frame_sample or time_sample'

    # Find image and video files
    if not skip_images:
        image_files = find_images(source_folder, recursive=True,
                                  return_relative_paths=False)
    else:
        image_files = []

    if not skip_video:
        video_files = find_videos(source_folder, recursive=True,
                                  return_relative_paths=False)
    else:
        video_files = []

    if len(image_files) == 0 and len(video_files) == 0:
        raise ValueError(
            'No images or videos found in {}'.format(source_folder))

    print('Found {} images and {} videos'.format(len(image_files), len(video_files)))

    files_to_merge = []

    # Process images if necessary
    if len(image_files) > 0:

        print('Running MegaDetector on {} images...'.format(len(image_files)))

        use_threads_for_queue = (worker_type == 'thread')

        checkpoint_path = None
        previous_results = None
        if checkpoint_folder is not None:
            checkpoint_path = _checkpoint_path(
                checkpoint_folder, 'detector', source_folder,
                [detector_model, detection_confidence_threshold],
                ((os.path.abspath(fn), None) for fn in image_files))
            if os.path.isfile(checkpoint_path):
                previous_results = run_detector_batch.load_checkpoint(checkpoint_path)

        image_results = load_and_run_detector_batch(
            model_file=detector_model,
            image_file_names=image_files,
            checkpoint_path=checkpoint_path,
            confidence_threshold=detection_confidence_threshold,
            checkpoint_frequency=checkpoint_frequency,
            results=previous_results,
            n_cores=0,
            use_image_queue=True,
            quiet=True,
            image_size=None,
            batch_size=detector_batch_size,
            include_image_size=False,
            include_image_timestamp=False,
            include_exif_tags=None,
            loader_workers=detector_worker_threads,
            preprocess_on_image_queue=True,
            use_threads_for_queue=use_threads_for_queue,
            force_model_download=force_model_download
        )

        # Write image results to temporary file
        image_output_file = detector_output_file.replace('.json', '_images.json')
        write_results_to_file(image_results,
                              image_output_file,
                              relative_path_base=source_folder,
                              detector_file=detector_model)

        print('Image detection results written to {}'.format(image_output_file))
        files_to_merge.append(image_output_file)

    # ...if we had images to process

    # Process videos if necessary
    if len(video_files) > 0:

        print('Running MegaDetector on {} videos...'.format(len(video_files)))

        # If we also had images to process, we already forced a download of the
        # detector model above, so there's no need to download it again here.
        force_model_download_for_videos = force_model_download and (len(image_files) == 0)

        # Set up video processing options
        video_options = ProcessVideoOptions()
        video_options.model_file = detector_model
        video_options.force_model_download = force_model_download_for_videos
        video_options.input_video_file = source_folder
        video_options.output_json_file = detector_output_file.replace('.json', '_videos.json')
        video_options.json_confidence_threshold = detection_confidence_threshold
        video_options.frame_sample = frame_sample
        video_options.time_sample = time_sample
        video_options.recursive = True
        video_options.batch_size = detector_batch_size
        video_options.use_image_queue = True
        video_options.preprocess_on_image_queue = True
        video_options.use_threads_for_queue = (worker_type == 'thread')
        video_options.loader_workers = detector_worker_threads

        # Process videos
        process_videos(video_options)

        print('Video detection results written to {}'.format(video_options.output_json_file))
        files_to_merge.append(video_options.output_json_file)

    # ...if we had videos to process

    # Merge results if we have both images and videos
    if len(files_to_merge) > 1:
        print('Merging image and video detection results...')
        combine_batch_output_files(files_to_merge, detector_output_file)
        print('Merged detection results written to {}'.format(detector_output_file))
    elif len(files_to_merge) == 1:
        # Just rename the single file
        if files_to_merge[0] != detector_output_file:
            if os.path.isfile(detector_output_file):
                print('Detector file {} exists, over-writing'.format(detector_output_file))
                os.remove(detector_output_file)
            os.rename(files_to_merge[0], detector_output_file)
        print('Detection results written to {}'.format(detector_output_file))

# ...def _run_detection_step(...)


def _run_classification_step(detector_results_file: str,
                             merged_results_file: str,
                             source_folder: str,
                             classifier_model: str = DEFAULT_CLASSIFIER_MODEL,
                             classifier_batch_size: int = DEFAULT_CLASSIFIER_BATCH_SIZE,
                             classifier_worker_threads: int = DEFAULT_LOADER_WORKERS,
                             detection_confidence_threshold: float = \
                                DEFAULT_DETECTION_CONFIDENCE_THRESHOLD_FOR_CLASSIFICATION,
                             enable_rollup: bool = True,
                             country: str = None,
                             admin1_region: str = None,
                             top_n_scores: int = DEFAULT_TOP_N_SCORES,
                             worker_type: str = DEFAULT_WORKER_TYPE,
                             include_raw_classifications: bool = False,
                             rollup_target_confidence: float = DEFAULT_ROLLUP_TARGET_CONFIDENCE,
                             force_model_download: bool = False,
                             checkpoint_folder: str = None,
                             checkpoint_frequency: int = DEFAULT_CHECKPOINT_FREQUENCY):
    """
    Run SpeciesNet classification on detections from MegaDetector results.

    Args:
        detector_results_file (str): path to MegaDetector output .json file
        merged_results_file (str): path to which we should write the merged results
        source_folder (str): source folder for resolving relative paths
        classifier_model (str, optional): classifier model identifier
        classifier_batch_size (int, optional): batch size for classification
        classifier_worker_threads (int, optional): number of worker threads
        detection_confidence_threshold (float, optional): classify detections above this threshold
        enable_rollup (bool, optional): whether to apply taxonomic rollup
        country (str, optional): country code for geofencing
        admin1_region (str, optional): admin1 region (typically a state code) for geofencing
        top_n_scores (int, optional): maximum number of scores to include for each detection
        worker_type (str, optional): type of worker parallelization ("thread" or "process")
        include_raw_classifications (bool, optional): include raw (pre-rollup/geofence)
            classification scores in output
        rollup_target_confidence (float, optional): target confidence threshold for taxonomic
            rollup.  Ignored if enable_rollup is False.
        checkpoint_folder (str, optional): save and resume classification checkpoints here
        checkpoint_frequency (int, optional): save every N new crops
        force_model_download (bool, optional): force downloading the classifier model files
            if a remote model (e.g. a "kaggle:" or "hf:" identifier) is supplied, even if
            the local files already exist (typically to overwrite corrupted model files)
    """

    print('Starting classification step...')

    # Load MegaDetector results
    print('Reading detection results from {}'.format(detector_results_file))

    with open(detector_results_file, 'r') as f:
        detector_results = json.load(f)

    print('Classification step loaded detection results for {} images'.format(
        len(detector_results['images'])))

    images = detector_results['images']
    if len(images) == 0:
        raise ValueError('No images found in detector results')

    previous_results = {}
    checkpoint_path = None
    if checkpoint_folder is not None:
        checkpoint_path = _checkpoint_path(
            checkpoint_folder, 'classifier', source_folder,
            [classifier_model, detection_confidence_threshold, enable_rollup,
             country, admin1_region, rollup_target_confidence],
            ((im['file'], im.get('detections')) for im in images))
        if os.path.isfile(checkpoint_path):
            saved = run_detector_batch.load_checkpoint(checkpoint_path)
            # JSON object keys are strings. Retry failed crops, including image load errors.
            for filename, results in saved.items():
                previous_results[filename] = {int(i): r for i, r in results.items() if 'failure' not in r}
            del saved

    print('Using SpeciesNet classifier: {}'.format(classifier_model))

    # The classifier gets loaded in several places below (in the main thread and/or in
    # worker threads/processes, depending on [worker_type]), and it doesn't make sense
    # to force a download in all of those places.  Instead, if we've been asked to force
    # a download, we load a throwaway instance here, on the CPU, just to make sure the
    # model files are freshly downloaded (and loadable) before we do anything else.
    if force_model_download:

        print('Forcing a download of classifier model {}'.format(classifier_model))
        throwaway_classifier = SpeciesNetClassifier(classifier_model,
                                                    device='cpu',
                                                    force_model_download=True)
        del throwaway_classifier
        print('Finished forced download of classifier model {}'.format(classifier_model))

    # ...if we need to force a model download

    # Set multiprocessing start method to 'spawn' for CUDA compatibility; we restore the
    # original start method when we're done starting workers (see the "finally" clause below).
    original_start_method = None
    if worker_type == 'process':
        current_start_method = multiprocessing.get_start_method()
        if current_start_method != 'spawn':
            original_start_method = current_start_method
            multiprocessing.set_start_method('spawn', force=True)
            print('Set multiprocessing start method to spawn (was {})'.format(
                original_start_method))

    ## Set up multiprocessing queues

    # This queue receives filenames and their pending (index, detection) pairs
    # from the "main" thread (the one you're reading right now).  Items are pulled off
    # of this queue by producer workers (on _crop_producer_func), where the corresponding
    # images are loaded from disk and preprocessed into crops.
    image_queue = JoinableQueue(maxsize= \
                                classifier_worker_threads * MAX_IMAGE_QUEUE_SIZE_PER_WORKER)

    # This queue receives cropped images from producers (on _crop_producer_func); those
    # crops are pulled off of this queue by the consumer (on _crop_consumer_func).
    batch_queue = Queue(maxsize=MAX_BATCH_QUEUE_SIZE)

    # This is not really used as a queue, rather it's just used to send all the results
    # at once from the consumer process to the main process (the one you're reading right
    # now).
    results_queue = Queue()

    WorkerClass = Thread if worker_type == 'thread' else Process # noqa

    # When using threads, pre-load classifiers in the main thread to avoid PyTorch FX issues
    # with loading models in worker threads. When using processes, pass None and let each
    # process load its own classifier.
    if worker_type == 'thread':
        # Producer classifier (CPU only, used for preprocessing)
        producer_classifier = SpeciesNetClassifier(classifier_model, device='cpu')
        # Consumer classifier (GPU if available, used for inference)
        consumer_classifier = SpeciesNetClassifier(classifier_model)
    else:
        producer_classifier = None
        consumer_classifier = None

    producers = []
    consumer = None

    def _find_worker_failure():
        """
        Returns a description of the problem if the consumer has stopped (it only stops
        on its own after sending results), or if a producer process has exited with an error,
        otherwise None.  We don't need to check producer threads; the only way a thread can
        fail without taking down the whole process is with an exception, which
        run_detector_batch._run_loader_worker() reports via the consumer.
        """

        if not consumer.is_alive():
            return '{} stopped without sending results'.format(
                run_detector_batch._describe_worker(consumer,'Classification consumer'))

        failed_producers = [
            run_detector_batch._describe_worker(p,'Classification producer {}'.format(i_worker)) \
            for i_worker,p in enumerate(producers) \
            if isinstance(p,Process) and (p.exitcode is not None) and (p.exitcode != 0)]
        if len(failed_producers) > 0:
            return 'Classification worker(s) failed: {}'.format('; '.join(failed_producers))

        return None

    # ...def _find_worker_failure(...)

    def _get_results():
        """
        Waits for results from the consumer, raising an exception if the consumer reports a
        failure, or if a worker stops unexpectedly.
        """

        results = run_detector_batch._get_with_liveness_check(results_queue,_find_worker_failure)
        if run_detector_batch._is_worker_failure_marker(results):
            raise RuntimeError(run_detector_batch._worker_failure_marker_to_string(results))
        return results

    def _put_image(image_data):
        """
        Puts an item on [image_queue], raising an exception if a worker stops unexpectedly
        while we're waiting for space on the queue.
        """

        while True:
            try:
                image_queue.put(image_data,
                                timeout=run_detector_batch.worker_liveness_check_interval)
                return
            except queue.Full:
                failure = _find_worker_failure()
                if failure is None:
                    continue
                # Before we're done sending images, the consumer only sends something if it
                # failed with an exception; if it did, report that error, which is more
                # informative than [failure].
                try:
                    item = results_queue.get(
                        timeout=run_detector_batch.worker_failure_grace_period)
                except queue.Empty:
                    item = None
                if run_detector_batch._is_worker_failure_marker(item):
                    raise RuntimeError(
                        run_detector_batch._worker_failure_marker_to_string(item))
                raise RuntimeError(failure)

    # ...def _put_image(...)

    try:

        ## Start producer workers

        # run_detector_batch._run_loader_worker() reports exceptions in the producers to the
        # consumer (via batch_queue), and exceptions in the consumer to this function (via
        # results_queue).
        for i_worker in range(classifier_worker_threads):
            producer_args = (image_queue, batch_queue, classifier_model,
                             source_folder, i_worker,
                             producer_classifier)
            p = WorkerClass(target=run_detector_batch._run_loader_worker,
                            args=(_crop_producer_func, batch_queue,
                                  'Classification producer {}'.format(i_worker),
                                  producer_args))
            # Threads are daemon threads, so they don't prevent this process from exiting
            # if we have to stop because of a failure.  Processes are not, so we can terminate
            # them (see run_detector_batch._stop_producers()).
            p.daemon = (worker_type == 'thread')
            p.start()
            producers.append(p)


        ## Start consumer worker

        consumer_args = (batch_queue, results_queue, classifier_model,
                         classifier_batch_size, classifier_worker_threads,
                         enable_rollup, country, admin1_region, consumer_classifier,
                         rollup_target_confidence, previous_results,
                         checkpoint_path, checkpoint_frequency)
        consumer = WorkerClass(target=run_detector_batch._run_loader_worker,
                               args=(_crop_consumer_func, results_queue,
                                     'Classification consumer', consumer_args))
        consumer.daemon = (worker_type == 'thread')
        consumer.start()

        # This will block every time the queue reaches its maximum depth, so for
        # very small jobs, this will not be a useful progress bar.
        with tqdm(total=len(images),desc='Classification') as pbar:
            for image_data in images:
                # Preserve the original indices even for a partially classified image or video.
                if 'failure' not in image_data:
                    filename = image_data['file']
                    done = previous_results.get(filename, {})
                    pending = [(i, d) for i, d in enumerate(image_data['detections'])
                               if d['conf'] >= detection_confidence_threshold and i not in done]
                    if pending:
                        _put_image((filename, pending))
                pbar.update()

        # Send sentinel signals to producers
        for _ in range(classifier_worker_threads):
            _put_image(None)


        ## Wait for results

        # The consumer only sends results after every producer has finished, so once we have
        # results, all the work on [image_queue] is done.
        classification_results = _get_results()

        image_queue.join()

        print('Finished waiting for input queue')

    except BaseException:

        # Stop the remaining workers, so we don't wait forever for workers that are blocked
        # on a queue.
        workers = producers + ([consumer] if consumer is not None else [])
        run_detector_batch._stop_producers(workers,[image_queue,batch_queue,results_queue])
        raise

    finally:

        # Don't change the start method for the rest of the caller's session
        if original_start_method is not None:
            multiprocessing.set_start_method(original_start_method, force=True)

    # ...try/except/finally


    ## Clean up processes

    for p in producers:
        p.join()
    consumer.join()

    print('Finished waiting for workers')


    ## Format results and write output

    class CategoryState:
        """
        Helper class to manage classification category IDs.
        """

        def __init__(self):

            self.next_category_id = 0

            # Maps common name to string-int IDs
            self.common_name_to_id = {}

            # Maps string-ints to common names, as per format standard
            self.classification_categories = {}

            # Maps string-ints to latin taxonomy strings, as per format standard
            self.classification_category_descriptions = {}

        def _get_category_id(self, class_name):
            """
            Get an integer-valued category ID for the 7-token string [class_name],
            creating a new one if necessary.
            """

            # E.g.:
            #
            # "cb553c4e-42c9-4fe0-9bd0-da2d6ed5bfa1;mammalia;carnivora;canidae;urocyon;littoralis;island fox"
            tokens = class_name.split(';')
            assert len(tokens) == 7
            common_name = get_common_name_from_prediction_string(class_name)

            if common_name not in self.common_name_to_id:

                self.common_name_to_id[common_name] = str(self.next_category_id)
                self.classification_categories[str(self.next_category_id)] = common_name
                self.classification_category_descriptions[str(self.next_category_id)] = class_name
                self.next_category_id += 1

            category_id = self.common_name_to_id[common_name]

            return category_id

    # ...class CategoryState

    category_state = CategoryState()

    # Merge classification results back into detector results with proper category IDs
    for image_data in images:

        image_file = image_data['file']

        if ('detections' not in image_data) or (image_data['detections'] is None):
            continue

        detections = image_data['detections']

        if image_file not in classification_results:
            continue

        image_classifications = classification_results[image_file]

        for detection_index, detection in enumerate(detections):

            if detection_index in image_classifications:

                result = image_classifications[detection_index]

                if 'failure' in result:
                    # Add failure to the image, not the detection
                    if 'failure' not in image_data:
                        image_data['failure'] = result['failure']
                    else:
                        image_data['failure'] += ';' + result['failure']
                else:

                    # Convert class names to category IDs
                    classification_pairs = []
                    raw_classification_pairs = []

                    scores = [x[1] for x in result['classifications']]
                    assert is_list_sorted(scores, reverse=True)

                    # Only report the requested number of scores per detection
                    if len(result['classifications']) > top_n_scores:
                        result['classifications'] = \
                            result['classifications'][0:top_n_scores]

                    if len(result['raw_classifications']) > top_n_scores:
                        result['raw_classifications'] = \
                            result['raw_classifications'][0:top_n_scores]

                    for class_name, score in result['classifications']:

                        category_id = category_state._get_category_id(class_name)
                        score = round_float(score, precision=CONF_DIGITS)
                        classification_pairs.append([category_id, score])

                    for class_name, score in result['raw_classifications']:

                        category_id = category_state._get_category_id(class_name)
                        score = round_float(score, precision=CONF_DIGITS)
                        raw_classification_pairs.append([category_id, score])

                    # Add classifications to the detection
                    detection['classifications'] = classification_pairs
                    if include_raw_classifications:
                        detection['raw_classifications'] = raw_classification_pairs

                # ...if this classification contains a failure

            # ...if this detection has classification information

        # ...for each detection

    # ...for each image

    # Update metadata in the results
    if 'info' not in detector_results:
        detector_results['info'] = {}

    detector_results['info']['classifier'] = classifier_model
    detector_results['info']['classification_completion_time'] = time.strftime(
        '%Y-%m-%d %H:%M:%S')

    # Add classification category mapping
    detector_results['classification_categories'] = \
        category_state.classification_categories
    detector_results['classification_category_descriptions'] = \
        category_state.classification_category_descriptions

    print('Writing output file')

    # Keep the last complete output if classification or serialization is interrupted.
    target = os.path.realpath(merged_results_file)
    with tempfile.TemporaryDirectory(dir=os.path.dirname(target)) as folder:
        staged = os.path.join(folder, 'results.json')
        write_json(staged, detector_results)
        if os.path.isfile(target):
            shutil.copymode(target, staged)
        os.replace(staged, target)

    if verbose:
        print('Classification results written to {}'.format(merged_results_file))

# ...def _run_classification_step(...)


#%% Main function

def run_md_and_speciesnet(options):
    """
    Main entry point, runs MegaDetector and SpeciesNet on a folder.  See
    RunMDSpeciesNetOptions for available arguments.

    Args:
        options (RunMDSpeciesNetOptions): options controlling MD and SN inference
    """

    # Set global verbose flag
    global verbose
    verbose = options.verbose

    # Also set the run_detector_batch verbose flag
    run_detector_batch.verbose = verbose

    # Validate arguments
    if not os.path.isdir(options.source):
        raise ValueError(
            'Source folder does not exist: {}'.format(options.source))

    if (options.admin1_region is not None) and (options.country is None):
        raise ValueError('--admin1_region requires --country to be specified')

    if options.checkpoint_folder is not None and options.checkpoint_frequency <= 0:
        raise ValueError('Checkpoint frequency must be positive')

    if options.skip_images and options.skip_video:
        raise ValueError('Cannot skip both images and videos')

    if (options.frame_sample is not None) and (options.time_sample is not None):
        raise ValueError('--frame_sample and --time_sample are mutually exclusive')
    if (options.frame_sample is None) and (options.time_sample is None):
        options.time_sample = DEFAULT_SECONDS_PER_VIDEO_FRAME

    if options.worker_type not in ('thread','process'):
        raise ValueError('Unknown worker type {}'.format(options.worker_type))

    # Set up intermediate file folder
    if options.intermediate_file_folder:
        temp_folder = options.intermediate_file_folder
        os.makedirs(temp_folder, exist_ok=True)
    else:
        temp_folder = make_temp_folder(subfolder='run_md_and_speciesnet')

    start_time = time.time()

    print('Processing folder: {}'.format(options.source))
    print('Output file: {}'.format(options.output_file))
    print('Intermediate file folder: {}'.format(temp_folder))

    assert options.overwrite_handling in ('overwrite','error','skip'), \
        'Unknown overwrite_handling value {}'.format(options.overwrite_handling)

    if os.path.isdir(options.output_file):
        raise ValueError('Output file {} exists, but is a directory'.format(
            options.output_file))
    if os.path.isfile(options.output_file):
        if options.overwrite_handling == 'overwrite':
            if not os.access(options.output_file, os.W_OK):
                raise PermissionError(options.output_file)
            print('Over-writing existing output file {}'.format(options.output_file))
        elif options.overwrite_handling == 'error':
            raise ValueError('Output file {} exists, and overwrite_handling is "error"'.format(
                options.output_file))
        elif options.overwrite_handling == 'skip':
            print('Bypassing processing: output file {} exists, and overwrite_handling is "skip"'.format(
                options.output_file))
            return

    # Verify that we can create the output file
    # Check the destination without truncating a previous run before inference starts.
    output_dir = os.path.dirname(os.path.realpath(options.output_file))
    os.makedirs(output_dir, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=output_dir):
        pass

    # Determine detector output file path
    if options.detections_file is not None:
        detector_output_file = options.detections_file
        if VALIDATE_DETECTION_FILE:
            print('Using existing detections file: {}'.format(detector_output_file))
            validation_options = ValidateBatchResultsOptions()
            validation_options.check_image_existence = True
            validation_options.relative_path_base = options.source
            validation_options.raise_errors = True
            validate_batch_results(detector_output_file,options=validation_options)
            print('Validated detections file')
        else:
            print('Bypassing validation of {}'.format(options.detections_file))
    else:
        detector_output_file = os.path.join(temp_folder, 'detector_output.json')

        # Run MegaDetector
        _run_detection_step(
            source_folder=options.source,
            detector_output_file=detector_output_file,
            detector_model=options.detector_model,
            detector_batch_size=options.detector_batch_size,
            detection_confidence_threshold=options.detection_confidence_threshold_for_output,
            detector_worker_threads=options.loader_workers,
            skip_images=options.skip_images,
            skip_video=options.skip_video,
            frame_sample=options.frame_sample,
            time_sample=options.time_sample,
            worker_type=options.worker_type,
            checkpoint_folder=options.checkpoint_folder,
            checkpoint_frequency=options.checkpoint_frequency,
            force_model_download=options.force_model_download
        )

    # Run SpeciesNet
    _run_classification_step(
        detector_results_file=detector_output_file,
        merged_results_file=options.output_file,
        source_folder=options.source,
        classifier_model=options.classification_model,
        classifier_batch_size=options.classifier_batch_size,
        classifier_worker_threads=options.loader_workers,
        detection_confidence_threshold=options.detection_confidence_threshold_for_classification,
        enable_rollup=(not options.norollup),
        country=options.country,
        admin1_region=options.admin1_region,
        worker_type=options.worker_type,
        include_raw_classifications=options.include_raw_classifications,
        rollup_target_confidence=options.rollup_target_confidence,
        checkpoint_folder=options.checkpoint_folder,
        checkpoint_frequency=options.checkpoint_frequency,
        force_model_download=options.force_model_download
    )

    elapsed_time = time.time() - start_time
    print(
        'Processing complete in {}'.format(humanfriendly.format_timespan(elapsed_time)))
    print('Results written to: {}'.format(options.output_file))

    # Clean up intermediate files if requested
    if (not options.keep_intermediate_files) and \
       (not options.intermediate_file_folder) and \
       (not options.detections_file):
        try:
            os.remove(detector_output_file)
        except Exception as e:
            print('Warning: error removing temporary output file {}: {}'.format(
                detector_output_file, str(e)))

# ...def run_md_and_speciesnet(...)


#%% Command-line driver

def main():
    """
    Command-line driver for run_md_and_speciesnet.py
    """

    if 'speciesnet' not in sys.modules:
        print('It looks like the speciesnet package is not available, try "pip install speciesnet"')
        if not is_sphinx_build():
            sys.exit(-1)

    parser = argparse.ArgumentParser(
        description='Run MegaDetector and SpeciesNet on a folder of images/videos',
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )

    # Required arguments
    parser.add_argument('source',
                        help='Folder containing images and/or videos to process')
    parser.add_argument('output_file',
                        help='Output file for results (JSON format)')

    # Optional arguments
    parser.add_argument('--detector_model',
                        default=DEFAULT_DETECTOR_MODEL,
                        help='MegaDetector model identifier')
    parser.add_argument('--classification_model',
                        default=DEFAULT_CLASSIFIER_MODEL,
                        help='SpeciesNet classifier model identifier')
    parser.add_argument('--detector_batch_size',
                        type=int,
                        default=DEFAULT_DETECTOR_BATCH_SIZE,
                        help='Batch size for MegaDetector inference')
    parser.add_argument('--classifier_batch_size',
                        type=int,
                        default=DEFAULT_CLASSIFIER_BATCH_SIZE,
                        help='Batch size for SpeciesNet classification')
    parser.add_argument('--loader_workers',
                        type=int,
                        default=DEFAULT_LOADER_WORKERS,
                        help='Number of workers for image loading and preprocessing ' + \
                             '(default {})'.format(DEFAULT_LOADER_WORKERS))
    parser.add_argument('--worker_type',
                        choices=['threads','processes'],
                        default=DEFAULT_WORKER_TYPE + 's',
                        help='Use threads or processes for image loading and preprocessing ' + \
                             '(default {}s).  Processes are faster for large images, but use '.format(
                                 DEFAULT_WORKER_TYPE) + \
                             'considerably more memory.')
    parser.add_argument('--detection_confidence_threshold_for_classification',
                        type=float,
                        default=DEFAULT_DETECTION_CONFIDENCE_THRESHOLD_FOR_CLASSIFICATION,
                        help='Classify detections above this threshold')
    parser.add_argument('--detection_confidence_threshold_for_output',
                        type=float,
                        default=DEFAULT_DETECTION_CONFIDENCE_THRESHOLD_FOR_OUTPUT,
                        help='Include detections above this threshold in the output')
    parser.add_argument('--checkpoint_folder',
                        default=None,
                        help='Save and resume image detection and crop classification in this folder. '
                             'Use a separate folder per job. Video detection is not checkpointed.')
    parser.add_argument('--checkpoint_frequency',
                        type=int, default=DEFAULT_CHECKPOINT_FREQUENCY,
                        help='With --checkpoint_folder, save after every N new images or crops '
                             'at batch boundaries.')
    parser.add_argument('--intermediate_file_folder',
                        default=None,
                        help='Folder for intermediate files (default: system temp)')
    parser.add_argument('--keep_intermediate_files',
                        action='store_true',
                        help='Keep intermediate files (e.g. detection-only results file)')
    parser.add_argument('--norollup',
                        action='store_true',
                        help='Disable taxonomic rollup')
    parser.add_argument('--rollup_target_confidence',
                        type=float,
                        default=DEFAULT_ROLLUP_TARGET_CONFIDENCE,
                        help='Target confidence threshold for taxonomic rollup ' + \
                             f'(default {DEFAULT_ROLLUP_TARGET_CONFIDENCE}), only ' + \
                             'used when geofencing is disabled')
    parser.add_argument('--country',
                        default=None,
                        help='Country code (ISO 3166-1 alpha-3) for geofencing')
    parser.add_argument('--admin1_region', '--state',
                        default=None,
                        help='Admin1 region/state code for geofencing')
    parser.add_argument('--detections_file',
                        default=None,
                        help='Path to existing MegaDetector output file (skips detection step)')
    parser.add_argument('--skip_video',
                        action='store_true',
                        help='Ignore videos, only process images')
    parser.add_argument('--skip_images',
                        action='store_true',
                        help='Ignore images, only process videos')
    parser.add_argument('--frame_sample',
                        type=int,
                        default=None,
                        help='Sample every Nth frame from videos (mutually exclusive with --time_sample)')
    parser.add_argument('--time_sample',
                        type=float,
                        default=None,
                        help='Sample frames every N seconds from videos (default {})'.\
                            format(DEFAULT_SECONDS_PER_VIDEO_FRAME) + \
                            ' (mutually exclusive with --frame_sample)')
    parser.add_argument('--verbose',
                        action='store_true',
                        help='Enable additional debug output')
    parser.add_argument('--include_raw_classifications',
                        action='store_true',
                        help='Include raw (pre-rollup/geofence) classification scores in output')
    parser.add_argument('--force_model_download',
                        action='store_true',
                        help='Force a download of both the detector and classifier models, even if ' + \
                             'the local model files already exist (typically to overwrite corrupted ' + \
                             'model files)')

    if len(sys.argv[1:]) == 0:
        parser.print_help()
        parser.exit()

    args = parser.parse_args()

    # The CLI uses plural worker type names; the options object uses singular names
    args.worker_type = {'threads':'thread','processes':'process'}[args.worker_type]

    options = RunMDSpeciesNetOptions()
    args_to_object(args,options)

    run_md_and_speciesnet(options)

# ...def main(...)


if __name__ == '__main__':
    main()


#%% Tests

def test_classification_checkpoint(monkeypatch):
    """
    Resume in the middle of an image, with a below-threshold detection
    between two finished crops. No model, GPU or speciesnet install needed.
    """

    from megadetector.utils.ct_utils import make_test_folder
    from PIL import Image
    from pathlib import Path
    from types import SimpleNamespace

    processed = []

    class Classifier:
        def __init__(self, *args, **kwargs):
            self.rollup_index = SimpleNamespace(group_by_level=lambda scores: {})

        def preprocess(self, image, bboxes, resize):
            return bboxes

        def batch_predict(self, filepaths, crops):
            processed.extend(filepaths)
            results = []
            for crop in crops:
                name = ';;;;;;animal {}'.format(crop[0].xmin)
                scores = {'classes': [name], 'scores': [0.9], 'rollup_scores': {}}
                results.append({'classifications_list': [scores]})
            return results

    monkeypatch.setitem(globals(), 'SpeciesNetClassifier', Classifier)
    monkeypatch.setitem(globals(), 'BBox', SimpleNamespace)

    tmp_path = Path(make_test_folder())
    try:
        Image.new('RGB', (100, 100)).save(tmp_path / 'example.jpg')
        detections = [{'conf': conf, 'bbox': [i / 5, 0, 0.2, 0.2], 'category': '1'}
                      for i, conf in enumerate([0.9, 0.01, 0.1, 0.8])]
        options = RunMDSpeciesNetOptions()
        options.source = str(tmp_path)
        options.detections_file = str(tmp_path / 'detections.json')
        options.output_file = str(tmp_path / 'output.json')
        options.intermediate_file_folder = str(tmp_path)
        options.norollup = True
        options.include_raw_classifications = True
        options.loader_workers = 1
        options.classifier_batch_size = 2
        write_json(options.detections_file, {'images': [{'file': 'example.jpg', 'detections': detections}]})

        def run():
            processed.clear()
            run_md_and_speciesnet(options)
            with open(options.output_file) as f:
                result = json.load(f)
            del result['info']['classification_completion_time']
            return result

        expected = run()
        assert processed == ['example.jpg_0', 'example.jpg_2', 'example.jpg_3']
        assert 'classifications' in expected['images'][0]['detections'][2]
        assert 'classifications' not in expected['images'][0]['detections'][1]

        # The last partial batch doesn't cross another checkpoint boundary.
        options.checkpoint_folder = str(tmp_path / 'checkpoints')
        options.checkpoint_frequency = 2
        assert run() == expected
        options.classifier_batch_size = 1
        assert run() == expected
        assert processed == ['example.jpg_3']

        # Don't silently apply a checkpoint produced with a different model.
        options.classification_model = 'another-model'
        assert run()['images'] == expected['images']
        assert len(processed) == 3

        # A failed restart shouldn't truncate the last good output.
        output = Path(options.output_file)
        previous = output.read_bytes()
        options.detections_file = str(tmp_path / 'missing.json')
        try:
            run()
            raise AssertionError('Expected the missing file to raise an error')
        except FileNotFoundError:
            pass
        assert output.read_bytes() == previous

    finally:
        shutil.rmtree(tmp_path, ignore_errors=True)

# ...def test_classification_checkpoint(...)
