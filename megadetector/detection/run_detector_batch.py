"""

run_detector_batch.py

Module to run MegaDetector on lots of images, writing the results
to a file in the MegaDetector results format.

https://lila.science/megadetector-output-format

This enables the results to be used in our post-processing pipeline; see postprocess_batch_results.py.

This script can save results to checkpoints intermittently, in case disaster
strikes. To enable this, set --checkpoint_frequency to n > 0, and results
will be saved as a checkpoint every n images. Checkpoints will be written
to a file in the same directory as the output_file, and after all images
are processed and final results file written to output_file, the temporary
checkpoint file will be deleted. If you want to resume from a checkpoint, set
the checkpoint file's path using --resume_from_checkpoint.

Has parallel inference support for CPUs only; if a GPU is available, it will
use the GPU instead of CPUs, and the --ncores option will be ignored.

The lack of parallel GPU inference support might sound annoying for the small handful of users
with two GPUs, but in practice we run a gazillion MegaDetector images on multiple GPUs using this
script, we just only use one GPU *per invocation of this script*.  Dividing a list of images into
one chunk per GPU happens outside of this script.

Does not have a command-line option to bind the process to a particular GPU, but you can
prepend with "CUDA_VISIBLE_DEVICES=0 ", for example, to bind to GPU 0, e.g.:

CUDA_VISIBLE_DEVICES=0 python detection/run_detector_batch.py md_v4.1.0.pb ~/data ~/mdv4test.json

You can disable GPU processing entirely by setting CUDA_VISIBLE_DEVICES=-1.

"""

#%% Constants, imports, environment

import argparse
import json
import os
import sys
import time
import copy
import queue
import traceback
import shutil
import random
import warnings
import itertools
import humanfriendly

from datetime import datetime
from functools import partial
from copy import deepcopy
from tqdm import tqdm

import multiprocessing
from threading import Thread
from multiprocessing import Process, Manager

# This pool is used for multi-CPU parallelization, not for data loading workers
# from multiprocessing.pool import ThreadPool as workerpool
from multiprocessing.pool import Pool as workerpool

from megadetector.detection import run_detector
from megadetector.detection.run_detector import \
    is_gpu_available,\
    check_augmentation_support,\
    load_detector,\
    try_download_known_detector,\
    get_detector_version_from_filename,\
    get_detector_metadata_from_version_string,\
    get_detector_category_info

from megadetector.utils import path_utils
from megadetector.utils import ct_utils
from megadetector.utils.ct_utils import parse_kvp_list
from megadetector.utils.ct_utils import parse_bool_string
from megadetector.utils.ct_utils import split_list_into_n_chunks
from megadetector.utils.ct_utils import sort_list_of_dicts_by_key
from megadetector.visualization import visualization_utils as vis_utils
from megadetector.data_management import read_exif
from megadetector.data_management.annotation_constants import DEFAULT_DETECTOR_LABEL_MAP

# Numpy FutureWarnings from tensorflow import
warnings.filterwarnings('ignore', category=FutureWarning)

# Should we load images on a pool of loader workers (the "image queue") by default?
default_use_image_queue = True

# Default number of loaders to use for the image queue
default_loaders = 4

# Should we do preprocessing on the image queue?
default_preprocess_on_image_queue = True

# Maximum size of the image loading queue (in images).
max_queue_size = 32

# How often should we print progress when using the image queue?
n_queue_print = 1000

# When we're waiting on a queue that is fed by loader workers, how often (in seconds) should
# we check for workers that have stopped unexpectedly (e.g. because they crashed)?  This only
# applies while the queue is empty; it doesn't limit how long it takes to process an image or a
# batch.
worker_liveness_check_interval = 20

# After we find a worker that has stopped unexpectedly, how long (in seconds) should we wait for
# items that the worker might have put on a queue just before it stopped, before we give up?
worker_failure_grace_period = 5

# Only used if --include_exif_tags or --include_image_timestamp are supplied
exif_options_base = read_exif.ReadExifOptions()
exif_options_base.processing_library = 'pil'
exif_options_base.byte_handling = 'convert_to_string'

# Only relevant when we're running our test harness; because bugs in batch
# inference are dependent on batch grouping, we randomize batch grouping
# during testing to maximize the probability that latent bugs come up
# eventually.
randomize_batch_order_during_testing = True

# Enable additional debug output
verbose = False

# File format version
current_format_version = '1.6'


#%% Support functions for multiprocessing

def _set_worker_torch_threads(n_workers):
    """
    Initializer for the worker pool used for multi-CPU inference (--ncores > 1).  This is
    not related to the worker pool used for background loading, and this initializer has no
    impact on single-process inference or GPU inference.

    PyTorch creates threads within each process for intra-op parallelization; the number of
    threads PyTorch creates defaults to the number of physical cores.  So when we start
    multiple PyTorch processes, we are creating more threads than we have physical cores.

    On Linux, where PyTorch uses GNU OpenMP, some of those extra threads spin even when
    they're not kept busy, which hurts overall performance, so this initializer reduce the
    number of threads per process to match the number of available cores on Linux.

    On common Windows configurations, where PyTorch uses Intel OpenMP, those extra threads
    yield rather than holding the CPU, and having the extra threads available appears to improve
    performance, especially on CPUs with hyper-threading.

    On Mac this isn't really relevant, since Macs without MPS are very rare now, but were it
    to come up, PyTorch behavior wrt threads on Mac is similar to Windows.

    So, tl;dr, this initializer reduces the number of threads per process, but only on Linux.

    Args:
        n_workers (int): number of worker processes in the pool
    """

    if (not sys.platform.startswith('linux')):
        return

    try:
        import torch
    except ImportError:
        return

    n_threads = torch.get_num_threads()
    target_threads = max(1,n_threads // n_workers)

    if target_threads < n_threads:
        print('Reducing PyTorch per-process threads from {} to {}'.format(
            n_threads,target_threads))

    torch.set_num_threads(target_threads)

# ...def _set_worker_torch_threads(...)


def _load_preprocessor(preprocessor, detector_options=None, verbose=False):
    """
    Loads a detector object that will only be used for preprocessing, i.e., without loading
    model weights.  Used by the loader workers when preprocessing is enabled on the image
    queue.  Also used by process_video.py.

    Args:
        preprocessor (str): model file path/identifier
        detector_options (dict, optional): key/value pairs that are interpreted differently
            by different detectors
        verbose (bool, optional): enable additional debug output

    Returns:
        detector object: a detector that supports preprocess_image()
    """

    assert isinstance(preprocessor,str)

    if detector_options is None:
        detector_options = {}
    else:
        detector_options = deepcopy(detector_options)

    # Tell the detector object it's being loaded as a preprocessor, so it
    # shouldn't actually load model weights.
    detector_options['preprocess_only'] = True

    return load_detector(preprocessor,
                         detector_options=detector_options,
                         verbose=verbose)

# ...def _load_preprocessor(...)


def _preprocess_image(preprocessor, image, image_id, image_size=None, verbose=False):
    """
    Preprocesses a loaded image on a loader worker.  Raises an exception if preprocessing
    fails.  Also used by process_video.py.

    Args:
        preprocessor (detector object): a detector object returned by _load_preprocessor()
        image (Image or np.array): the image to preprocess
        image_id (str): identifier for this image, typically a filename
        image_size (int, optional): image size to use for preprocessing
        verbose (bool, optional): enable additional debug output

    Returns:
        dict: the preprocessed image and associated metadata
    """

    image_info = preprocessor.preprocess_image(image,
                                               image_id=image_id,
                                               image_size=image_size,
                                               verbose=verbose)

    if 'failure' in image_info:
        assert image_info['failure'].startswith(run_detector.FAILURE_INFER)
        raise Exception('Preprocessing failure for {}: {}'.format(
            image_id,image_info['failure']))

    return image_info

# ...def _preprocess_image(...)


def _run_loader_worker(worker_func, failure_queue, worker_name, worker_args):
    """
    Runs a loader worker function (e.g. _producer_func()), and if it fails with an exception,
    puts a failure marker (see _is_worker_failure_marker()) on [failure_queue], so whoever is
    reading that queue can report the failure, rather than waiting forever for a worker that
    will never finish.  This is the target function for all of our loader worker threads and
    processes.

    Args:
        worker_func (function): the worker function to run
        failure_queue (Queue): the queue to put the failure marker on, typically the
            queue that [worker_func] puts its results on
        worker_name (str): a name for this worker (e.g. "Loader worker 2"), included in the
            failure marker
        worker_args (tuple): arguments to pass to [worker_func]
    """

    try:
        worker_func(*worker_args)
    except Exception:
        # Exception objects aren't always picklable, so we send the traceback as a string
        tb = traceback.format_exc()
        print('{} failed:\n{}'.format(worker_name,tb))
        sys.stdout.flush()
        failure_queue.put({'worker_failure': tb, 'worker_name': worker_name})

# ...def _run_loader_worker(...)


def _is_worker_failure_marker(item):
    """
    Determines whether an item that we pulled from a queue is a failure marker sent by
    _run_loader_worker().  The normal items on our queues are lists or tuples, and None means
    "this worker finished", so a dict with the key "worker_failure" is unambiguous.

    Args:
        item (object): an item pulled from a queue

    Returns:
        bool: whether [item] is a failure marker
    """

    return isinstance(item,dict) and ('worker_failure' in item)


def _worker_failure_marker_to_string(item):
    """
    Formats a failure marker sent by _run_loader_worker() for use in an exception message.

    Args:
        item (dict): a failure marker

    Returns:
        str: a description of the failure, including the worker's traceback
    """

    return '{} failed:\n{}'.format(item['worker_name'],item['worker_failure'])


def _describe_worker(worker, worker_name):
    """
    Describes a worker thread or process, including its exit code if it's a process that has
    exited, for use in error messages.

    Args:
        worker (Thread or Process): the worker to describe
        worker_name (str): a name for this worker (e.g. "Loader worker 2")

    Returns:
        str: a description of [worker]
    """

    if not isinstance(worker,Process):
        return '{} (thread)'.format(worker_name)

    s = '{} (process'.format(worker_name)
    exit_code = worker.exitcode

    if exit_code is not None:

        s += ', exit code {}'.format(exit_code)

        # E.g. 0xC0000005 for an access violation on Windows
        if exit_code > 255:
            s += ' (0x{:X})'.format(exit_code)

        # On Linux/macOS, a negative exit code means the process was killed by a signal
        elif exit_code < 0:
            s += ', killed by signal {}'.format(-exit_code)

    s += ')'

    return s


def _get_with_liveness_check(q, find_worker_failure):
    """
    Gets an item from [q], waiting for as long as necessary, as long as the workers that feed
    [q] are working normally.  While [q] is empty, calls [find_worker_failure] every
    [worker_liveness_check_interval] seconds; if it reports a failure, waits a little
    longer (worker_failure_grace_period) for any items still in transit, then raises an
    exception.

    Args:
        q (Queue): the queue to read from
        find_worker_failure (function): a function that takes no arguments, and returns a
            string describing the problem if a worker feeding [q] has stopped unexpectedly,
            otherwise None

    Returns:
        object: the next item on [q]
    """

    while True:

        try:
            return q.get(timeout=worker_liveness_check_interval)
        except queue.Empty:
            pass

        failure = find_worker_failure()
        if failure is None:
            continue

        # A worker that put an item on the queue right before it stopped (e.g. a worker
        # that finished normally) may not have had that item delivered yet.  If anything
        # arrives, we'll check again the next time the queue is empty.
        try:
            return q.get(timeout=worker_failure_grace_period)
        except queue.Empty:
            raise RuntimeError(failure)

    # ...while True

# ...def _get_with_liveness_check(...)


def _producer_func(q,
                   image_files,
                   producer_id=-1,
                   preprocessor=None,
                   detector_options=None,
                   verbose=False,
                   image_size=None,
                   augment=None,
                   include_image_size=False,
                   include_image_timestamp=False,
                   include_exif_tags=None,
                   include_md5=False):
    """
    Producer function; only used when using the (optional) image queue.

    Reads images from disk, optionally preprocesses them (depending on whether "preprocessor"
    is None), then puts them on the blocking queue for processing.  Each image is queued as a list of
    [filename,image,producer_id,image_metadata], where image_metadata holds the metadata fields
    requested for the output file (see _read_image_metadata()), read here so the consumer doesn't
    need the original image.  Sends "None" to the queue when finished.

    The "detector" argument is only used for preprocessing.

    Args:
        q (Queue): multiprocessing queue to put loaded/preprocessed images into
        image_files (list): list of image file paths to process
        producer_id (int, optional): identifier for this producer worker (for logging)
        preprocessor (str, optional): model file path/identifier for preprocessing, or None to skip preprocessing
        detector_options (dict, optional): key/value pairs that are interpreted differently
            by different detectors
        verbose (bool, optional): enable additional debug output
        image_size (int, optional): image size to use for preprocessing
        augment (bool, optional): enable image augmentation during preprocessing
        include_image_size (bool, optional): read image dimensions for the output
        include_image_timestamp (bool, optional): read image timestamps for the output
        include_exif_tags (str, optional): comma-separated list of EXIF tags to read for the output
        include_md5 (bool, optional): compute the MD5 hash of each image file for the output
    """

    if verbose:
        print('Producer starting: ID {}, preprocessor {}'.format(producer_id,preprocessor))
        sys.stdout.flush()

    if preprocessor is not None:
        preprocessor = _load_preprocessor(preprocessor,
                                          detector_options=detector_options,
                                          verbose=verbose)

    for im_file in image_files:

        image_metadata = {}

        try:

            image = vis_utils.load_image(im_file)

            image_metadata = _read_image_metadata(image,
                                                  im_file,
                                                  include_image_size=include_image_size,
                                                  include_image_timestamp=include_image_timestamp,
                                                  include_exif_tags=include_exif_tags,
                                                  include_md5=include_md5)

            if preprocessor is not None:

                image = _preprocess_image(preprocessor,
                                          image,
                                          im_file,
                                          image_size=image_size,
                                          verbose=verbose)

        except Exception as e:
            print('Producer process: image {} cannot be loaded:\n{}'.format(im_file,str(e)))
            image = run_detector.FAILURE_IMAGE_OPEN

        q.put([im_file,image,producer_id,image_metadata])

    # ...for each image

    # This is a signal to the consumer function that a worker has finished
    q.put(None)

    if verbose:
        print('Loader worker {} finished'.format(producer_id))
    sys.stdout.flush()

# ...def _producer_func(...)


def _consumer_func(q,
                   model_file,
                   confidence_threshold,
                   loader_workers,
                   image_size=None,
                   include_image_size=False,
                   include_image_timestamp=False,
                   include_exif_tags=None,
                   include_md5=False,
                   augment=False,
                   detector_options=None,
                   preprocess_on_image_queue=default_preprocess_on_image_queue,
                   n_total_images=None,
                   batch_size=1,
                   checkpoint_path=None,
                   checkpoint_frequency=-1,
                   previous_results=None,
                   result_callback=None,
                   producers=None
                   ):
    """
    Consumer function: pulls images from a blocking queue and processes them.
    Returns when "None" has been read from each loader's queue.  Raises an exception if a
    loader worker fails.

    Only used within run_detector_batch when using the image queue.  Also used by
    process_video.py when using a video queue.

    Args:
        q (Queue): multiprocessing queue to pull images from
        model_file (str): model file path or identifier (e.g. "MDV5A")
        confidence_threshold (float): only detections above this threshold are returned
        loader_workers (int): number of producer workers (used to know when all are finished)
        image_size (int, optional): image size to use for inference
        include_image_size (bool, optional): include image dimensions in output
        include_image_timestamp (bool, optional): include image timestamps in output
        include_exif_tags (str, optional): comma-separated list of EXIF tags to include in output
        include_md5 (bool, optional): include the MD5 hash of each image file in the output
        augment (bool, optional): enable image augmentation
        detector_options (dict, optional): key/value pairs that are interpreted differently
            by different detectors
        preprocess_on_image_queue (bool, optional): whether images are already preprocessed on
            the queue
        n_total_images (int, optional): total number of images expected (for progress bar)
        batch_size (int, optional): batch size for GPU inference
        checkpoint_path (str, optional): path to write checkpoint files, None disables
            checkpointing
        checkpoint_frequency (int, optional): write checkpoint every N images, -1 disables
            checkpointing
        previous_results (list, optional): results restored from a previous checkpoint; these
            are included in checkpoints, but not in the results this function returns
        result_callback (function, optional): if not None, this function is called with a list
            of new results each time the results are available (i.e., after each image
            or batch)
        producers (list, optional): the Thread or Process objects for the loader workers,
            used to detect workers that stop without finishing (e.g. because they crashed).

    Returns:
        list: list of dicts in the format returned by process_image(), not including
        [previous_results]
    """

    if verbose:
        print('Consumer starting'); sys.stdout.flush()

    assert isinstance(model_file,str), \
        'The consumer function requires a model filename or identifier'

    start_time = time.time()

    detector = load_detector(model_file,
                             detector_options=detector_options,
                             verbose=verbose)
    elapsed = time.time() - start_time
    print('Loaded model (before queueing) in {}, printing updates every {} images'.format(
        humanfriendly.format_timespan(elapsed),n_queue_print))
    sys.stdout.flush()

    results = []

    if previous_results is None:
        previous_results = []

    n_images_processed = 0
    n_queues_finished = 0
    last_checkpoint_count = 0

    # The number of results we've passed to [result_callback] so far
    n_results_reported = 0

    pbar = None
    if n_total_images is not None:
        pbar = tqdm(total=n_total_images)

    # Batch processing state
    if batch_size > 1:
        current_batch_items = []

    def _find_stopped_producer():
        """
        Returns a description of the problem if more loader workers have stopped than have
        sent a "finished" signal (None), i.e. if a worker stopped without finishing,
        otherwise None.
        """

        stopped_producers = [_describe_worker(p,'Loader worker {}'.format(i_producer)) \
                             for i_producer,p in enumerate(producers) if not p.is_alive()]
        if len(stopped_producers) <= n_queues_finished:
            return None
        return '{} loader worker(s) stopped, but only {} finished normally; stopped workers: {}'.format(
            len(stopped_producers),n_queues_finished,'; '.join(stopped_producers))

    while True:

        if producers is None:
            r = q.get()
        else:
            r = _get_with_liveness_check(q,_find_stopped_producer)

        # Did a loader worker fail with an exception?
        if _is_worker_failure_marker(r):
            raise RuntimeError(_worker_failure_marker_to_string(r))

        # Is this the last image in one of the producer queues?
        if r is None:

            n_queues_finished += 1
            q.task_done()

            if verbose:
                print('Consumer thread: {} of {} queues finished'.format(
                    n_queues_finished,loader_workers))

            # Was this the last worker to finish?
            if n_queues_finished == loader_workers:

                # Do we have any leftover images?
                if (batch_size > 1) and (len(current_batch_items) > 0):

                    # We should never have more than one batch of work left to do, so this loop
                    # not strictly necessary; it's a bit of future-proofing.
                    leftover_batches = _group_into_batches(current_batch_items, batch_size)

                    if len(leftover_batches) > 1:
                        print('Warning: after all producer queues finished, '
                              '{} images were left for processing, which is more than'
                              'the batch size of {}'.format(len(current_batch_items),batch_size))

                    for leftover_batch in leftover_batches:

                        batch_results = _process_batch(leftover_batch,
                                                       detector,
                                                       confidence_threshold,
                                                       quiet=True,
                                                       image_size=image_size,
                                                       include_image_size=include_image_size,
                                                       include_image_timestamp=include_image_timestamp,
                                                       include_exif_tags=include_exif_tags,
                                                       include_md5=include_md5,
                                                       augment=augment)
                        results.extend(batch_results)

                        if pbar is not None:
                            pbar.update(len(leftover_batch))

                        n_images_processed += len(leftover_batch)

                        # In theory we could write a checkpoint here, but because we're basically
                        # done at this point, there's not much upside to writing another checkpoint,
                        # so for simplicity, I'm skipping it.

                    # ...for each batch we have left to process

                # Report any new results to the caller
                if (result_callback is not None) and (len(results) > n_results_reported):
                    result_callback(results[n_results_reported:])
                    n_results_reported = len(results)

                return results

            else:

                continue

        # ...if we pulled the sentinel signal (None) telling us that a worker finished

        # At this point, we have a real image (i.e., not a sentinel indicating that a worker
        # finished).
        #
        # "r" is always a list of [filename,image,producer_id,image_metadata].
        #
        # Image can be a PIL image (if the loader wasn't doing preprocessing) or a dict with
        # a preprocessed image and associated metadata.
        im_file = r[0]
        image = r[1]

        # This may be empty, if no metadata was requested, or if, e.g., we're
        # processing video.  But it will always be a dict.
        image_metadata = r[3]

        # Handle failed images immediately (don't batch them)
        #
        # Loader workers communicate failures by passing a string to
        # the consumer, rather than an image.
        if isinstance(image,str):

            results.append({'file': im_file,
                            'failure': image})
            n_images_processed += 1

            if pbar is not None:
                pbar.update(1)

        # This would be an internal failure; preprocessing workers should
        # be passing consumer dicts that represent processed images.
        elif preprocess_on_image_queue and (not isinstance(image,dict)):

            print('Expected a dict, received an image of type {}'.format(type(image)))
            results.append({'file': im_file,
                            'failure': 'illegal image type'})
            n_images_processed += 1

            if pbar is not None:
                pbar.update(1)

        else:

            # At this point, "image" is either an image (if the producer workers are only
            # doing loading) or a dict (if the producer workers are doing preprocessing)

            if batch_size > 1:

                # Add to current batch
                current_batch_items.append([im_file, image, r[2], image_metadata])

                # Process batch when full
                if len(current_batch_items) >= batch_size:
                    batch_results = _process_batch(current_batch_items,
                                                   detector,
                                                   confidence_threshold,
                                                   quiet=True,
                                                   image_size=image_size,
                                                   include_image_size=include_image_size,
                                                   include_image_timestamp=include_image_timestamp,
                                                   include_exif_tags=include_exif_tags,
                                                   include_md5=include_md5,
                                                   augment=augment)
                    results.extend(batch_results)

                    if pbar is not None:
                        pbar.update(len(current_batch_items))

                    n_images_processed += len(current_batch_items)
                    current_batch_items = []
            else:

                # Process single image
                result = _process_image(im_file=im_file,
                                        detector=detector,
                                        confidence_threshold=confidence_threshold,
                                        image=image,
                                        quiet=True,
                                        image_size=image_size,
                                        include_image_size=include_image_size,
                                        include_image_timestamp=include_image_timestamp,
                                        include_exif_tags=include_exif_tags,
                                        include_md5=include_md5,
                                        augment=augment,
                                        image_metadata=image_metadata)
                results.append(result)
                n_images_processed += 1

                if pbar is not None:
                    pbar.update(1)

            # ...if we are/aren't doing batch processing

            # Write checkpoint if necessary
            if (checkpoint_path is not None) and \
                _checkpoint_boundary_crossed(last_checkpoint_count,
                                             n_images_processed,
                                             checkpoint_frequency):
                print('Consumer: writing checkpoint after {} images'.format(
                    n_images_processed))
                # Include any results restored from a previous checkpoint, so this checkpoint
                # covers every image processed so far, not just images processed since the
                # last restart.
                write_checkpoint(checkpoint_path, previous_results + results)
                last_checkpoint_count = n_images_processed

        # ...whether we received a string (indicating failure) or an image from the loader worker

        # Report results to the caller, e.g. for progress bars or checkpointing
        if (result_callback is not None) and (len(results) > n_results_reported):
            result_callback(results[n_results_reported:])
            n_results_reported = len(results)

        q.task_done()

    # ...while True (consumer loop)

# ...def _consumer_func(...)


def _stop_producers(producers, queues):
    """
    Stops the loader workers after a failure in the main/consume process (e.g., a model that can't
    be loaded, or a loader worker that failed).  Without this, we would wait forever for workers
    that are blocked on a full queue.

    Worker processes are terminated.  Worker threads can't be stopped (this is a Python limitation,
    there is nothing special about our threads), but we launched them with daemon=True,
    which means they won't prevent the main process from existing, and Python will drop them
    when the main process terminates.

    Args:
        producers (list): the Thread or Process objects for the loader workers
        queues (list): the queues that the loader workers put items on
    """

    for q in queues:
        # If we're using threads, items that the workers put on a queue may be buffered in this
        # process; don't wait at exit for those items to be written to a queue that nobody is
        # reading.
        q.cancel_join_thread()

    # Processes that never started have no pid
    started_processes = [p for p in producers if isinstance(p,Process) and (p.pid is not None)]

    for p in started_processes:
        p.terminate()

    for p in started_processes:
        p.join()

# ...def _stop_producers(...)


def _start_producers(producers, use_threads_for_queue):
    """
    Starts the loader workers.

    Worker processes are started concurrently.  With the "spawn" start method (the only one
    on Windows, and the default on macOS), Process.start() writes the pickled worker arguments
    to a pipe that the child only reads after it has re-imported the main module, which takes
    several seconds when that module imports torch.  When the arguments are larger than the pipe
    buffer (any real list of images), each start() blocks until that child is ready, so starting
    workers one at a time costs several seconds per worker.

    Args:
        producers (list): the Thread or Process objects for the loader workers
        use_threads_for_queue (bool): whether the workers are threads (True) or processes (False)
    """

    for producer in producers:
        # We launch workers with daemon=True if we are using threads, so they don't prevent
        # the main process from exiting.  If we are using processes, we can clean up immediately
        # if the main process has an error, as long as daemon=False, so we set daemon=False if
        # we're using processes.
        #
        # Also see _stop_producers().
        producer.daemon = use_threads_for_queue

    if use_threads_for_queue or (len(producers) < 2):
        for producer in producers:
            producer.start()
        return

    start_errors = []

    def _start(producer):
        try:
            producer.start()
        except BaseException as e:
            start_errors.append(e)

    starters = [Thread(target=_start,args=(producer,)) for producer in producers]
    for starter in starters:
        starter.start()
    for starter in starters:
        starter.join()

    if len(start_errors) > 0:
        raise start_errors[0]

# ...def _start_producers(...)


def _run_detector_with_image_queue(image_files,
                                   model_file,
                                   confidence_threshold,
                                   quiet=True,
                                   image_size=None,
                                   include_image_size=False,
                                   include_image_timestamp=False,
                                   include_exif_tags=None,
                                   include_md5=False,
                                   augment=False,
                                   detector_options=None,
                                   loader_workers=default_loaders,
                                   preprocess_on_image_queue=default_preprocess_on_image_queue,
                                   batch_size=1,
                                   checkpoint_path=None,
                                   checkpoint_frequency=-1,
                                   use_threads_for_queue=False,
                                   previous_results=None):
    """
    Driver function for the (optional) multiprocessing-based image queue.  Spawns workers to read and
    preprocess images, runs the consumer function in the calling process.

    Args:
        image_files (str): list of absolute paths to images
        model_file (str): filename or model identifier (e.g. "MDV5A")
        confidence_threshold (float): minimum confidence detection to include in
            output
        quiet (bool, optional): suppress per-image console printouts
        image_size (int, optional): image size to use for inference, only mess with this
            if (a) you're using a model other than MegaDetector or (b) you know what you're
            doing
        include_image_size (bool, optional): should we include image size in the output for each image?
        include_image_timestamp (bool, optional): should we include image timestamps in the output for each image?
        include_exif_tags (str, optional): comma-separated list of EXIF tags to include in output
        include_md5 (bool, optional): include the MD5 hash of each image file in the output
        augment (bool, optional): enable image augmentation
        detector_options (dict, optional): key/value pairs that are interpreted differently
            by different detectors
        loader_workers (int, optional): number of loaders to use
        preprocess_on_image_queue (bool, optional): if the image queue is enabled, should it handle
            image loading and preprocessing (True), or just image loading (False)?
        batch_size (int, optional): batch size for GPU processing
        checkpoint_path (str, optional): path to write checkpoint files, None disables checkpointing
        checkpoint_frequency (int, optional): write checkpoint every N images, -1 disables checkpointing
        use_threads_for_queue (bool, optional): use threads (rather than processes) for the data
            loading workers
        previous_results (list, optional): results restored from a previous checkpoint; these
            are included in checkpoints, but not in the results this function returns

    Returns:
        list: list of dicts in the format returned by process_image()
    """

    # Validate inputs
    assert isinstance(model_file,str)

    if loader_workers <= 0:
        loader_workers = 1

    if detector_options is None:
        detector_options = {}

    q = multiprocessing.JoinableQueue(max_queue_size)

    producers = []

    worker_string = 'thread' if use_threads_for_queue else 'process'
    print('Starting a {} pool with {} workers'.format(worker_string,loader_workers))

    preprocessor = None

    if preprocess_on_image_queue:
        print('Enabling image queue preprocessing')
        preprocessor = model_file

    n_total_images = len(image_files)

    chunks = split_list_into_n_chunks(image_files, loader_workers, chunk_strategy='greedy')
    for i_chunk,chunk in enumerate(chunks):
        producer_args = (q,
                         chunk,
                         i_chunk,
                         preprocessor,
                         detector_options,
                         verbose,
                         image_size,
                         augment,
                         include_image_size,
                         include_image_timestamp,
                         include_exif_tags,
                         include_md5)
        # _run_loader_worker() reports exceptions in the worker to the consumer
        worker_args = (_producer_func,q,'Loader worker {}'.format(i_chunk),producer_args)
        if use_threads_for_queue:
            producer = Thread(target=_run_loader_worker,args=worker_args)
        else:
            producer = Process(target=_run_loader_worker,args=worker_args)
        producers.append(producer)

    _start_producers(producers,use_threads_for_queue)

    # The consumer runs here in the calling process, and returns when all the producers
    # have finished
    try:

        results = _consumer_func(q,
                                 model_file,
                                 confidence_threshold,
                                 loader_workers,
                                 image_size,
                                 include_image_size,
                                 include_image_timestamp,
                                 include_exif_tags,
                                 include_md5,
                                 augment,
                                 detector_options,
                                 preprocess_on_image_queue,
                                 n_total_images,
                                 batch_size,
                                 checkpoint_path,
                                 checkpoint_frequency,
                                 previous_results,
                                 producers=producers)

    except BaseException:

        # E.g., the model couldn't be loaded, a checkpoint couldn't be written, or a loader
        # worker failed
        _stop_producers(producers,[q])
        raise

    # ...try/except

    if verbose:
        print('Consumer loop finished')

    for i_producer,producer in enumerate(producers):
        producer.join()
        if verbose:
            print('Producer {} finished'.format(i_producer))

    if verbose:
        print('All producers finished')

    q.join()
    if verbose:
        print('Queue joined')

    return results

# ...def _run_detector_with_image_queue(...)


#%% Other support functions

def _chunks_by_number_of_chunks(ls, n):
    """
    Splits a list into n even chunks.

    External callers should use ct_utils.split_list_into_n_chunks().

    Args:
        ls (list): list to break up into chunks
        n (int): number of chunks
    """

    for i in range(0, n):
        yield ls[i::n]


#%% Batch processing helper functions

def _group_into_batches(items, batch_size):
    """
    Group items into batches.

    Args:
        items (list): items to group into batches
        batch_size (int): size of each batch

    Returns:
        list: list of batches, where each batch is a list of items
    """

    if batch_size <= 0:
        raise ValueError('Batch size must be positive')

    batches = []
    for i_item in range(0, len(items), batch_size):
        batch = items[i_item:i_item + batch_size]
        batches.append(batch)

    return batches


def _process_batch(image_items_batch,
                   detector,
                   confidence_threshold,
                   quiet=False,
                   image_size=None,
                   include_image_size=False,
                   include_image_timestamp=False,
                   include_exif_tags=None,
                   include_md5=False,
                   augment=False):
    """
    Process a batch of images using generate_detections_one_batch().  Does not necessarily return
    results in the same order in which they were supplied; in particular, images that fail preprocessing
    will be returned out of order.

    Args:
        image_items_batch (list): list of image file paths (strings) or list of lists
            [filename, image, producer_id, image_metadata]
        detector: loaded detector object
        confidence_threshold (float): confidence threshold for detections
        quiet (bool, optional): suppress per-image output
        image_size (int, optional): image size override
        include_image_size (bool, optional): include image dimensions in results
        include_image_timestamp (bool, optional): include image timestamps in results
        include_exif_tags (str, optional): comma-separated list of EXIF tags to include in output
        include_md5 (bool, optional): include the MD5 hash of each image file in the output
        augment (bool, optional): whether to use image augmentation

    Returns:
        list of dict: list of results for each image in the batch
    """

    # This will be the set of items we send for inference; it may be
    # smaller than the input list (image_items_batch) if some images
    # fail to load.  [valid_images] will be either a list of PIL Image
    # objects or a list of dicts containing preprocessed images.
    valid_images = []
    valid_image_filenames = []

    # The metadata fields requested for the output file, for each valid image (see
    # _read_image_metadata())
    valid_image_metadata = []

    batch_results = []

    for i_image, item in enumerate(image_items_batch):

            # Handle both filename strings and tuples
            if isinstance(item, str):
                im_file = item
                try:
                    image = vis_utils.load_image(im_file)
                except Exception as e:
                    print('Image {} cannot be loaded: {}'.format(im_file,str(e)))
                    failed_result = {
                        'file': im_file,
                        'failure': run_detector.FAILURE_IMAGE_OPEN
                    }
                    batch_results.append(failed_result)
                    continue
                image_metadata = _read_image_metadata(image,
                                                      im_file,
                                                      include_image_size=include_image_size,
                                                      include_image_timestamp=include_image_timestamp,
                                                      include_exif_tags=include_exif_tags,
                                                      include_md5=include_md5)
            else:
                assert len(item) == 4
                im_file, image, producer_id, image_metadata = item

            valid_images.append(image)
            valid_image_filenames.append(im_file)
            valid_image_metadata.append(image_metadata)

    # ...for each image in the batch

    assert len(valid_images) == len(valid_image_filenames)

    valid_batch_results = []

    # Process the batch if we have any valid images
    if len(valid_images) > 0:

        try:

            batch_detections = \
                detector.generate_detections_one_batch(valid_images,
                                                       valid_image_filenames,
                                                       detection_threshold=confidence_threshold,
                                                       image_size=image_size,
                                                       augment=augment,
                                                       verbose=verbose)

            assert len(batch_detections) == len(valid_images)

            # Apply confidence threshold and add metadata
            for i_valid_image,image_result in enumerate(batch_detections):

                assert valid_image_filenames[i_valid_image] == image_result['file']

                if 'failure' not in image_result:

                    # Apply confidence threshold
                    image_result['detections'] = \
                        [det for det in image_result['detections'] if det['conf'] >= confidence_threshold]

                    _add_image_metadata(image_result,valid_image_metadata[i_valid_image])

                # ...if this image succeeded

                # Failures here should be very rare; there's almost no reason an image would fail
                # within a batch once it's been loaded
                else:

                    print('Warning: within-batch processing failure for image {}'.format(
                        image_result['file']))

                # Add to the list of results for the batch whether or not it succeeded
                valid_batch_results.append(image_result)

            # ...for each image in this batch

        except Exception as e:

            print('Batch processing failure for {} images: {}'.format(len(valid_images),str(e)))

            # Throw out any successful results for this batch, this should almost never happen
            valid_batch_results = []

            for image_id in valid_image_filenames:
                r = {'file':image_id,'failure': run_detector.FAILURE_INFER}
                valid_batch_results.append(r)

        # ...try/except

        assert len(valid_batch_results) == len(valid_images)

    # ...if we have valid images in this batch

    batch_results.extend(valid_batch_results)

    return batch_results

# ...def _process_batch(...)


#%% Image processing functions

def _read_image_metadata(image,
                         im_file,
                         include_image_size=False,
                         include_image_timestamp=False,
                         include_exif_tags=None,
                         include_md5=False):
    """
    Reads the metadata fields requested from a loaded image.  When the image queue is enabled,
    this runs on the loader workers, so the original image doesn't have to be passed to the
    consumer.

    Errors are returned rather than raised; _add_image_metadata() raises them once inference on
    this image has succeeded.  That way an error has the same effect whether the metadata was
    read on a loader worker or in the process that runs inference.

    Args:
        image (Image): the PIL image returned by vis_utils.load_image()
        im_file (str): the file (or URL) that [image] was loaded from
        include_image_size (bool, optional): read the image dimensions
        include_image_timestamp (bool, optional): read the EXIF timestamp
        include_exif_tags (str, optional): comma-separated list of EXIF tags to read
        include_md5 (bool, optional): compute the MD5 hash of [im_file]; this is None if
            [im_file] isn't a local file

    Returns:
        dict or str: dict with the requested fields ('width', 'height', 'datetime',
        'exif_metadata', 'md5'), or the traceback of the exception raised while reading them
    """

    image_metadata = {}

    try:

        if include_image_size:
            image_metadata['width'] = image.width
            image_metadata['height'] = image.height

        if include_image_timestamp:
            image_metadata['datetime'] = get_image_datetime(image)

        if include_exif_tags is not None:
            exif_options = copy.copy(exif_options_base)
            exif_options.tags_to_include = include_exif_tags
            image_metadata['exif_metadata'] = read_exif.read_pil_exif(image,exif_options)

        if include_md5:
            image_metadata['md5'] = path_utils.compute_file_hash(im_file,algorithm='md5')

    except Exception:

        # Return the error as a string, since exception objects aren't always picklable
        return traceback.format_exc()

    return image_metadata

# ...def _read_image_metadata(...)


def _add_image_metadata(result, image_metadata):
    """
    Copies the metadata fields returned by _read_image_metadata() into the result for an image,
    or raises an exception if there was an error reading them.

    Args:
        result (dict): the result for one image, modified in place
        image_metadata (dict or str): the return value of _read_image_metadata()
    """

    if isinstance(image_metadata,str):
        raise Exception('Error reading metadata for {}:\n{}'.format(
            result['file'],image_metadata))

    result.update(image_metadata)

# ...def _add_image_metadata(...)


def _process_images(im_files,
                   detector,
                   confidence_threshold,
                   quiet=False,
                   image_size=None,
                   checkpoint_queue=None,
                   include_image_size=False,
                   include_image_timestamp=False,
                   include_exif_tags=None,
                   include_md5=False,
                   augment=False,
                   detector_options=None):
    """
    Runs a detector (typically MegaDetector) over a list of image files, one image at a time.
    Used by the workers in the multi-core (CPU) inference path, where each worker processes
    one chunk of images.

    Args:
        im_files (list): paths to image files
        detector (str or detector object): loaded model or str; if this is a string, it can be a
            path to a .pb/.pt model file or a known model identifier (e.g. "MDV5A")
        confidence_threshold (float): only detections above this threshold are returned
        quiet (bool, optional): suppress per-image printouts
        image_size (int, optional): image size to use for inference, only mess with this
            if (a) you're using a model other than MegaDetector or (b) you know what you're
            doing
        checkpoint_queue (Queue, optional): internal parameter used to pass image queues around
        include_image_size (bool, optional): should we include image size in the output for each image?
        include_image_timestamp (bool, optional): should we include image timestamps in the output for each image?
        include_exif_tags (str, optional): comma-separated list of EXIF tags to include in output
        include_md5 (bool, optional): include the MD5 hash of each image file in the output
        augment (bool, optional): enable image augmentation
        detector_options (dict, optional): key/value pairs that are interpreted differently
            by different detectors

    Returns:
        list: list of dicts, in which each dict represents detections on one image,
        see the 'images' key in https://lila.science/megadetector-output-format
    """

    if isinstance(detector, str):

        start_time = time.time()
        detector = load_detector(detector,
                                 detector_options=detector_options,
                                 verbose=verbose)
        elapsed = time.time() - start_time
        print('Loaded model (process_images) in {}'.format(humanfriendly.format_timespan(elapsed)))

    results = []

    for im_file in im_files:

        result = _process_image(im_file,
                                detector,
                                confidence_threshold,
                                quiet=quiet,
                                image_size=image_size,
                                include_image_size=include_image_size,
                                include_image_timestamp=include_image_timestamp,
                                include_exif_tags=include_exif_tags,
                                include_md5=include_md5,
                                augment=augment)

        if checkpoint_queue is not None:
            checkpoint_queue.put(result)
        results.append(result)

    # ...for each image

    return results

# ...def _process_images(...)


def _process_image(im_file,
                   detector,
                   confidence_threshold,
                   image=None,
                   quiet=False,
                   image_size=None,
                   include_image_size=False,
                   include_image_timestamp=False,
                   include_exif_tags=False,
                   include_md5=False,
                   augment=False,
                   image_metadata=None):
    """
    Runs a detector (typically MegaDetector) on a single image file.

    Args:
        im_file (str): path to image file
        detector (detector object): loaded model, this can no longer be a string by the time
            you get this far down the pipeline
        confidence_threshold (float): only detections above this threshold are returned
        image (Image or dict, optional): previously-loaded image, if available, used when a worker
            thread is handling image loading (and possibly preprocessing)
        quiet (bool, optional): suppress per-image printouts
        image_size (int, optional): image size to use for inference, only mess with this
            if (a) you're using a model other than MegaDetector or (b) you know what you're
            doing
        include_image_size (bool, optional): should we include image size in the output for each image?
        include_image_timestamp (bool, optional): should we include image timestamps in the output for each image?
        include_exif_tags (str, optional): comma-separated list of EXIF tags to include in output
        include_md5 (bool, optional): include the MD5 hash of each image file in the output
        augment (bool, optional): enable image augmentation
        image_metadata (dict, optional): the metadata fields requested for the output file, as
            returned by _read_image_metadata(), if they were read when [image] was loaded; if
            this is None, they are read from [image]

    Returns:
        dict: dict representing detections on one image,
        see the 'images' key in https://lila.science/megadetector-output-format
    """

    if not quiet:
        print('Processing image {}'.format(im_file))

    if image is None:
        try:
            image = vis_utils.load_image(im_file)
        except Exception as e:
            if not quiet:
                print('Image {} cannot be loaded. Exception: {}'.format(im_file, e))
            result = {
                'file': im_file,
                'failure': run_detector.FAILURE_IMAGE_OPEN
            }
            return result

    if image_metadata is None:
        image_metadata = _read_image_metadata(image,
                                              im_file,
                                              include_image_size=include_image_size,
                                              include_image_timestamp=include_image_timestamp,
                                              include_exif_tags=include_exif_tags,
                                              include_md5=include_md5)

    try:

        result = detector.generate_detections_one_image(
                    image,
                    im_file,
                    detection_threshold=confidence_threshold,
                    image_size=image_size,
                    augment=augment,
                    verbose=verbose)

    except Exception as e:
        if not quiet:
            print('Image {} cannot be processed. Exception: {}'.format(im_file, e))
        result = {
            'file': im_file,
            'failure': run_detector.FAILURE_INFER + ': ' + str(e)
        }
        return result

    _add_image_metadata(result,image_metadata)

    return result

# ...def _process_image(...)


#%% Main function

def load_and_run_detector_batch(model_file,
                                image_file_names,
                                checkpoint_path=None,
                                confidence_threshold=run_detector.DEFAULT_OUTPUT_CONFIDENCE_THRESHOLD,
                                checkpoint_frequency=-1,
                                results=None,
                                n_cores=1,
                                use_image_queue=None,
                                quiet=False,
                                image_size=None,
                                class_mapping_filename=None,
                                include_image_size=False,
                                include_image_timestamp=False,
                                include_exif_tags=None,
                                augment=False,
                                force_model_download=False,
                                detector_options=None,
                                loader_workers=default_loaders,
                                preprocess_on_image_queue=default_preprocess_on_image_queue,
                                batch_size=1,
                                verbose_output=False,
                                use_threads_for_queue=True,
                                include_md5=False):
    """
    Load a model file and run it on a list of images.

    Args:
        model_file (str): path to model file, or supported model string (e.g. "MDV5A")
        image_file_names (list or str): list of strings (image filenames), a single image filename,
            a folder to recursively search for images in, or a .json or .txt file containing a list
            of images.
        checkpoint_path (str, optional): path to use for checkpoints (if None, checkpointing
            is disabled)
        confidence_threshold (float, optional): only detections above this threshold are returned.
            None is equivalent to the default; specify 0 if you want no thresholding.
        checkpoint_frequency (int, optional): int, write results to JSON checkpoint file every N
            images, -1 disabled checkpointing
        results (list, optional): list of dicts, existing results loaded from checkpoint; generally
            not useful if you're using this function outside of the CLI
        n_cores (int, optional): number of parallel worker to use, ignored if we're running on a GPU
        use_image_queue (bool, optional): load (and by default preprocess) images on a pool of
            loader workers.  None (default) enables the image queue, unless n_cores > 1 and no GPU
            is available, in which case it uses n_cores parallel workers without an image queue.
        quiet (bool, optional): disable per-image console output
        image_size (int, optional): image size to use for inference, only mess with this
            if (a) you're using a model other than MegaDetector or (b) you know what you're
            doing
        class_mapping_filename (str, optional): use a class mapping supplied in a .json, .txt, or
            YOLO dataset.yaml file, rather than the class names stored in the model file; class IDs
            in this file should match the class IDs produced by the model (typically starting at
            zero).  If you use this option, pass the same categories to write_results_to_file()
            (see run_detector.get_detector_category_info()).
        include_image_size (bool, optional): should we include image size in the output for each image?
        include_image_timestamp (bool, optional): should we include image timestamps in the output for each image?
        include_exif_tags (str, optional): comma-separated list of EXIF tags to include in output
        augment (bool, optional): enable image augmentation
        force_model_download (bool, optional): force downloading the model file if
            a named model (e.g. "MDV5A") is supplied, even if the local file already
            exists (typically to handle the case where the model file is corrupted).
        detector_options (dict, optional): key/value pairs that are interpreted differently
            by different detectors.  Can also be a list of k=v pairs, or a comma-delimited
            string containing a list of k=v pairs.
        loader_workers (int, optional): number of loaders to use, only relevant when use_image_queue is True
        preprocess_on_image_queue (bool, optional): if the image queue is enabled, should it handle
            image loading and preprocessing (True), or just image loading (False)?  Ignored (and
            treated as False) for TensorFlow (.pb) models, which don't support preprocessing on
            the image queue.
        batch_size (int, optional): batch size for GPU processing, automatically set to 1 for CPU processing
        verbose_output (bool, optional): enable additional debug output
        use_threads_for_queue (bool, optional): use threads (rather than processes) for the data
            loading workers
        include_md5 (bool, optional): should we include the MD5 hash of each image file in the output?

    Returns:
        results: list of dicts; each dict represents detections on one image
    """

    # Validate input arguments
    if (n_cores is None) or (n_cores <= 0):
        n_cores = 1

    if detector_options is None:
        detector_options = {}
    elif isinstance(detector_options,list):
        detector_options = parse_kvp_list(detector_options)
    elif isinstance(detector_options,str):
        detector_options = parse_kvp_list(detector_options.split(','))
    else:
        # We add values to [detector_options] below (e.g. batch size, image size), so we work
        # with a copy, rather than modifying the caller's dict.
        detector_options = deepcopy(detector_options)
    assert isinstance(detector_options,dict)

    if confidence_threshold is None:
        confidence_threshold = run_detector.DEFAULT_OUTPUT_CONFIDENCE_THRESHOLD

    # Disable checkpointing if checkpoint_path is None
    if checkpoint_frequency is None or checkpoint_path is None:
        checkpoint_frequency = -1

    # The class mapping file is passed to the detector via detector_options, so it's available
    # wherever the detector is loaded (including worker processes)
    if class_mapping_filename is not None:
        detector_options['class_mapping_filename'] = class_mapping_filename

    global verbose
    if verbose_output:
        print('Enabling verbose output')
        verbose = True

    # Handle the case where image_file_names is not yet actually a list
    if isinstance(image_file_names,str):

        # Find the images to score; images can be a directory, may need to recurse
        if os.path.isdir(image_file_names):
            image_dir = image_file_names
            image_file_names = path_utils.find_images(image_dir, True)
            print('{} image files found in folder {}'.format(len(image_file_names),image_dir))

        # A single file, or a list of image paths
        elif os.path.isfile(image_file_names):
            list_file = image_file_names
            if image_file_names.endswith('.json'):
                with open(list_file,'r') as f:
                    image_file_names = json.load(f)
                print('Loaded {} image filenames from .json list file {}'.format(
                    len(image_file_names),list_file))
            elif image_file_names.endswith('.txt'):
                with open(list_file,'r') as f:
                    image_file_names = f.readlines()
                    image_file_names = [s.strip() for s in image_file_names if len(s.strip()) > 0]
                print('Loaded {} image filenames from .txt list file {}'.format(
                    len(image_file_names),list_file))
            elif path_utils.is_image_file(image_file_names):
                image_file_names = [image_file_names]
                print('Processing image {}'.format(image_file_names[0]))
            else:
                raise ValueError(
                    'File {} supplied as [image_file_names] argument, but extension is neither .json nor .txt'\
                        .format(
                        list_file))
        else:
            raise ValueError(
                '{} supplied as [image_file_names] argument, but it does not appear to be a file or folder'.format(
                    image_file_names))

    if results is None:
        results = []

    already_processed = set([i['file'] for i in results])

    model_file = try_download_known_detector(model_file,
                                             force_download=force_model_download,
                                             verbose=verbose)

    # Check this before we start any workers; this is typically a typo in a model name or filename
    if not os.path.isfile(model_file):
        raise ValueError('{} is not a known model name or an existing model file'.format(model_file))

    # Error if augmentation is enabled for a no-augmentation-support model
    if augment:
        check_augmentation_support(model_file)

    # Print debug information about GPU availability
    gpu_available = is_gpu_available(model_file, context_string='load_and_run_detector_batch')

    if (n_cores > 1) and gpu_available:

        print('Warning: multiple cores requested, but a GPU is available; parallelization across ' + \
              'GPUs is not currently supported, defaulting to one GPU')
        n_cores = 1

    # By default, use the image queue, unless the caller asked for multiple CPU cores (if a
    # GPU is available, we've already reduced n_cores to 1)
    if use_image_queue is None:
        use_image_queue = (n_cores <= 1)

    if (n_cores > 1) and use_image_queue:

        print('Warning: multiple cores requested, but the image queue is enabled; parallelization ' + \
              'with the image queue is not currently supported, defaulting to one worker')
        n_cores = 1

    # TensorFlow detectors don't support preprocessing on the image queue
    if use_image_queue and preprocess_on_image_queue and model_file.endswith('.pb'):

        print('Preprocessing on the image queue is not supported for TensorFlow models, ' + \
              'loading images on the image queue without preprocessing')
        preprocess_on_image_queue = False

    if (batch_size is None) or (batch_size <=0):
        batch_size = 1

    # Batching only helps on a GPU, so we reduce the batch size to 1 if batch inference is
    # requested on a CPU.  This needs to happen before we create any detector objects,
    # detectors may compile themselves for a specific batch size at load time.
    if (batch_size > 1) and (not gpu_available):

        print('Batch size of {} requested, but no GPU is available, using batch size 1'.format(
            batch_size))
        batch_size = 1

    # Some detectors (currently just RF-DETR) need to know the batch size at the time the
    # model is loaded; this is ignored by other detectors.
    #
    # First, for future-proofing, make sure that if someone supplied batch_size at the command
    # line *and* in detector options, we don't have inconsistent values.  There's no reason anyone
    # would do this, this is just future-proofing.  Values in detector_options may be strings
    # (they typically come from the command line), so we compare ints.
    detector_options_batch_size = detector_options.get('batch_size',None)
    if (batch_size != 1) and (detector_options_batch_size is not None) and \
        (int(detector_options_batch_size) != batch_size):
        raise ValueError('Incompatible batch_size values: {} vs. {}'.format(
            detector_options_batch_size,batch_size))
    if batch_size != 1:
        detector_options['batch_size'] = batch_size

    # Some detectors (currently just RF-DETR) need to know the image size at the time the
    # model is loaded, so we make sure it's in detector_options.  This is ignored by other
    # detectors.
    #
    # First, for future-proofing, make sure that if someone supplied image_size at the command
    # line *and* in detector options, we don't have inconsistent values.  There's no reason anyone
    # would do this, this is just future-proofing.  Values in detector_options may be strings
    # (they typically come from the command line), so we compare ints.
    detector_options_image_size = detector_options.get('image_size',None)
    if (image_size is not None) and (detector_options_image_size is not None) and \
        (int(detector_options_image_size) != image_size):
        raise ValueError('Incompatible image_size values: {} vs. {}'.format(
            detector_options_image_size,image_size))
    if image_size is not None:
        detector_options['image_size'] = image_size

    if use_image_queue:

        assert n_cores <= 1

        # Filter out already processed images
        images_to_process = [im_file for im_file in image_file_names
                             if im_file not in already_processed]

        if len(images_to_process) != len(image_file_names):
            print('Bypassing {} images that have already been processed'.format(
                len(image_file_names) - len(images_to_process)))

        new_results = _run_detector_with_image_queue(images_to_process,
                          model_file,
                          confidence_threshold,
                          quiet,
                          image_size=image_size,
                          include_image_size=include_image_size,
                          include_image_timestamp=include_image_timestamp,
                          include_exif_tags=include_exif_tags,
                          include_md5=include_md5,
                          augment=augment,
                          detector_options=detector_options,
                          loader_workers=loader_workers,
                          preprocess_on_image_queue=preprocess_on_image_queue,
                          batch_size=batch_size,
                          checkpoint_path=checkpoint_path,
                          checkpoint_frequency=checkpoint_frequency,
                          use_threads_for_queue=use_threads_for_queue,
                          previous_results=results)

        # Merge new results with existing results from checkpoint
        results.extend(new_results)

    elif n_cores <= 1:

        # Single-threaded inference, no image queue

        # Load the detector
        start_time = time.time()
        detector = load_detector(model_file,
                                 detector_options=detector_options,
                                 verbose=verbose)
        elapsed = time.time() - start_time
        print('Loaded model in {}'.format(humanfriendly.format_timespan(elapsed)))

        # Filter out already processed images
        images_to_process = [im_file for im_file in image_file_names
                             if im_file not in already_processed]

        if len(images_to_process) != len(image_file_names):
            print('Bypassing {} images that have already been processed'.format(
                len(image_file_names) - len(images_to_process)))

        image_count = 0

        if (batch_size > 1):

            # During testing, randomize the order of images_to_process to help detect
            # non-deterministic batching issues
            if randomize_batch_order_during_testing and ('PYTEST_CURRENT_TEST' in os.environ):
                print('PyTest detected: randomizing batch order')
                random.seed(int(time.time()))
                debug_seed = random.randint(0, 2**31 - 1)
                print('Debug seed: {}'.format(debug_seed))
                random.seed(debug_seed)
                random.shuffle(images_to_process)

            # Use batch processing
            image_batches = _group_into_batches(images_to_process, batch_size)

            for batch in tqdm(image_batches):
                batch_results = _process_batch(batch,
                                               detector,
                                               confidence_threshold,
                                               quiet=quiet,
                                               image_size=image_size,
                                               include_image_size=include_image_size,
                                               include_image_timestamp=include_image_timestamp,
                                               include_exif_tags=include_exif_tags,
                                               include_md5=include_md5,
                                               augment=augment)

                results.extend(batch_results)
                image_count_before_batch = image_count
                image_count += len(batch)

                # Write a checkpoint if necessary; the image count doesn't necessarily land on
                # multiples of the checkpoint frequency, so we check whether this batch crossed
                # a checkpoint boundary.
                if _checkpoint_boundary_crossed(image_count_before_batch,
                                                image_count,
                                                checkpoint_frequency):
                    print('Writing a new checkpoint after having processed {} images since '
                          'last restart'.format(image_count))
                    write_checkpoint(checkpoint_path, results)

        else:

            # Use non-batch processing
            for im_file in tqdm(images_to_process):

                image_count += 1

                result = _process_image(im_file,
                                       detector,
                                       confidence_threshold,
                                       quiet=quiet,
                                       image_size=image_size,
                                       include_image_size=include_image_size,
                                       include_image_timestamp=include_image_timestamp,
                                       include_exif_tags=include_exif_tags,
                                       include_md5=include_md5,
                                       augment=augment)
                results.append(result)

                # Write a checkpoint if necessary
                if (checkpoint_frequency != -1) and ((image_count % checkpoint_frequency) == 0):
                    print('Writing a new checkpoint after having processed {} images since '
                          'last restart'.format(image_count))
                    write_checkpoint(checkpoint_path, results)

        # ...if the batch size is > 1

    else:

        # Parallel inference is enabled at this point (and the image queue is disabled)

        # When using parallel inference, tell the inference workers to load the model on
        # each worker, by passing the model_file string as the "model" argument to
        # process_images.
        detector = model_file

        print('Creating worker pool with {} cores'.format(n_cores))

        if len(already_processed) > 0:
            n_images_all = len(image_file_names)
            image_file_names = [fn for fn in image_file_names if fn not in already_processed]
            print('Loaded {} of {} images from checkpoint'.format(
                len(already_processed),n_images_all))

        # Divide images into chunks; we'll send one chunk to each worker process
        image_chunks = list(_chunks_by_number_of_chunks(image_file_names, n_cores))

        pool = None
        try:
            pool = workerpool(n_cores,
                              initializer=_set_worker_torch_threads,
                              initargs=(n_cores,))

            if checkpoint_path is not None:

                # Parallel inference and checkpointing are both enabled at this point

                checkpoint_queue = Manager().Queue()

                # Pass the "results" array (which may already contain images loaded from an
                # existing checkpoint) to the checkpoint queue handler function, which will
                # append results to the list as they become available.
                checkpoint_thread = Thread(target=_checkpoint_queue_handler,
                                           args=(checkpoint_path, checkpoint_frequency,
                                                 checkpoint_queue, results), daemon=True)
                checkpoint_thread.start()

                pool.map(partial(_process_images,
                                 detector=detector,
                                 confidence_threshold=confidence_threshold,
                                 quiet=quiet,
                                 image_size=image_size,
                                 checkpoint_queue=checkpoint_queue,
                                 include_image_size=include_image_size,
                                 include_image_timestamp=include_image_timestamp,
                                 include_exif_tags=include_exif_tags,
                                 include_md5=include_md5,
                                 augment=augment,
                                 detector_options=detector_options),
                                 image_chunks)

                checkpoint_queue.put(None)

            else:

                # Multprocessing is enabled, but checkpointing is not

                new_results = pool.map(partial(_process_images,
                                               detector=detector,
                                               confidence_threshold=confidence_threshold,
                                               quiet=quiet,
                                               checkpoint_queue=None,
                                               image_size=image_size,
                                               include_image_size=include_image_size,
                                               include_image_timestamp=include_image_timestamp,
                                               include_exif_tags=include_exif_tags,
                                               include_md5=include_md5,
                                               augment=augment,
                                               detector_options=detector_options),
                                               image_chunks)

                new_results = list(itertools.chain.from_iterable(new_results))

                # Append the results we just computed to "results", which is *usually* empty, but will
                # be non-empty if we resumed from a checkpoint
                results.extend(new_results)

            # ...if checkpointing is/isn't enabled

        finally:
            if pool is not None:
                pool.close()
                pool.join()
                print('Pool closed and joined for multi-core inference')

    # ...if we're running (1) with image queue, (2) on one core, or (3) on multiple cores

    # 'results' may have been modified in place, but we also return it for
    # backwards-compatibility.
    return results

# ...def load_and_run_detector_batch(...)


def _checkpoint_boundary_crossed(n_images_before, n_images_after, checkpoint_frequency):
    """
    Determines whether a checkpoint is due, i.e., whether the number of processed images crossed
    a multiple of [checkpoint_frequency] when going from [n_images_before] to [n_images_after].
    When images are processed in batches, the image count doesn't necessarily land on multiples
    of [checkpoint_frequency], so checking whether the count is divisible by [checkpoint_frequency]
    can skip checkpoints.

    Args:
        n_images_before (int): number of images processed as of the last time we checked
        n_images_after (int): number of images processed now
        checkpoint_frequency (int): write a checkpoint every N images; None or values <= 0
            disable checkpointing

    Returns:
        bool: whether we should write a checkpoint
    """

    if (checkpoint_frequency is None) or (checkpoint_frequency <= 0):
        return False

    return (n_images_after // checkpoint_frequency) > (n_images_before // checkpoint_frequency)

# ...def _checkpoint_boundary_crossed(...)


def _checkpoint_queue_handler(checkpoint_path, checkpoint_frequency, checkpoint_queue, results):
    """
    Thread function to accumulate results and write checkpoints when checkpointing and
    parallel inference are both enabled.
    """

    result_count = 0
    while True:
        result = checkpoint_queue.get()
        if result is None:
            break

        result_count +=1
        results.append(result)

        if (checkpoint_frequency != -1) and (result_count % checkpoint_frequency == 0):

            print('Writing a new checkpoint after having processed {} images since '
                    'last restart'.format(result_count))

            write_checkpoint(checkpoint_path, results)

# ...def _checkpoint_queue_handler(...)


def write_checkpoint(checkpoint_path, results):
    """
    Writes the object in [results] to a json checkpoint file, as a dict with the
    key "checkpoint".  First backs up the checkpoint file if it exists, in case we
    crash while writing the file.

    Args:
        checkpoint_path (str): the file to write the checkpoint to
        results (object): the object we should write
    """

    assert checkpoint_path is not None

    # Back up any previous checkpoints, to protect against crashes while we're writing
    # the checkpoint file.
    checkpoint_tmp_path = None
    if os.path.isfile(checkpoint_path):
        checkpoint_tmp_path = checkpoint_path + '_tmp'
        shutil.copyfile(checkpoint_path,checkpoint_tmp_path)

    # Write the new checkpoint
    ct_utils.write_json(checkpoint_path, {'checkpoint': results}, force_str=True)

    # Remove the backup checkpoint if it exists
    if checkpoint_tmp_path is not None:
        try:
            os.remove(checkpoint_tmp_path)
        except Exception as e:
            print('Warning: error removing backup checkpoint file {}:\n{}'.format(
                checkpoint_tmp_path,str(e)))

# ...def write_checkpoint(...)


def load_checkpoint(checkpoint_path):
    """
    Loads results from a checkpoint file.  A checkpoint file is always a dict
    with the key "checkpoint".

    Args:
        checkpoint_path (str): the .json file to load

    Returns:
        object: object retrieved from the checkpoint, typically a list of results
    """

    print('Loading previous results from checkpoint file {}'.format(checkpoint_path))

    with open(checkpoint_path, 'r') as f:
        checkpoint_data = json.load(f)

    if 'checkpoint' not in checkpoint_data:
        raise ValueError('Checkpoint file {} is missing "checkpoint" field'.format(checkpoint_path))

    results = checkpoint_data['checkpoint']
    print('Restored {} entries from the checkpoint {}'.format(len(results),checkpoint_path))

    return results

# ...def load_checkpoint(...)


def _resolve_checkpoint_to_resume(resume_from_checkpoint,
                                  checkpoint_path,
                                  output_dir,
                                  checkpoint_prefix='md_checkpoint'):
    """
    Determines which checkpoint file to resume from, given the value of the
    --resume_from_checkpoint option, which is either a checkpoint filename or "auto".  If it's
    "auto", uses [checkpoint_path] if it's not None, otherwise finds the most recent checkpoint
    in [output_dir].  Also used by process_video.py.

    Args:
        resume_from_checkpoint (str): a checkpoint filename, or "auto"
        checkpoint_path (str): the checkpoint path specified by the user, or None
        output_dir (str): the folder in which we should look for checkpoints if
            [resume_from_checkpoint] is "auto" and [checkpoint_path] is None
        checkpoint_prefix (str, optional): when searching [output_dir], only consider .json files
            whose names start with this string

    Returns:
        str: the checkpoint file to resume from
    """

    if resume_from_checkpoint != 'auto':
        return resume_from_checkpoint

    if checkpoint_path is not None:
        if not os.path.isfile(checkpoint_path):
            raise ValueError('resume_from_checkpoint set to "auto" with checkpoint path {}, '
                             'but that file does not exist'.format(checkpoint_path))
        return checkpoint_path

    if len(output_dir) == 0:
        output_dir = '.'

    checkpoint_files = []
    if os.path.isdir(output_dir):
        checkpoint_files = os.listdir(output_dir)
        checkpoint_files = [fn for fn in checkpoint_files if \
                            (fn.startswith(checkpoint_prefix) and fn.endswith('.json'))]

    if len(checkpoint_files) == 0:
        raise ValueError('resume_from_checkpoint set to "auto", but no checkpoints found in {}'.format(
            output_dir))

    if len(checkpoint_files) > 1:
        print('Warning: found {} checkpoints in {}, using the latest'.format(
            len(checkpoint_files),output_dir))

    # Checkpoint filenames include a timestamp, so the last one is the most recent
    checkpoint_files = sorted(checkpoint_files)
    return os.path.join(output_dir,checkpoint_files[-1])

# ...def _resolve_checkpoint_to_resume(...)


def get_image_datetime(image):
    """
    Reads EXIF datetime from a PIL Image object.

    Args:
        image (Image): the PIL Image object from which we should read datetime information

    Returns:
        str: the EXIF datetime from [image] (a PIL Image object), if available, as a string;
        returns None if EXIF datetime is not available.
    """

    exif_tags = read_exif.read_pil_exif(image,exif_options_base)

    try:
        datetime_str = exif_tags['DateTimeOriginal']
        _ = time.strptime(datetime_str, '%Y:%m:%d %H:%M:%S')
        return datetime_str

    except Exception:
        return None


def write_results_to_file(results,
                          output_file,
                          relative_path_base=None,
                          detector_file=None,
                          info=None,
                          include_max_conf=False,
                          custom_metadata=None,
                          force_forward_slashes=True,
                          detection_categories=None):
    """
    Writes list of detection results to JSON output file. Format matches:

    https://lila.science/megadetector-output-format

    Args:
        results (list): list of dict, each dict represents detections on one image
        output_file (str): path to JSON output file, should end in '.json'
        relative_path_base (str, optional): path to a directory as the base for relative paths, can
            be None if the paths in [results] are absolute
        detector_file (str, optional): filename of the detector used to generate these results, used
            to pull out a version number for the "info" field, and to determine the detection categories
            if [detection_categories] is None
        info (dict, optional): dictionary to put in the results file instead of the default "info" field
        include_max_conf (bool, optional): old files (version 1.2 and earlier) included a "max_conf" field
            in each image; this was removed in version 1.3.  Set this flag to force the inclusion
            of this field.
        custom_metadata (object, optional): additional data to include as info['custom_metadata']; typically
            a dictionary, but no type/format checks are performed
        force_forward_slashes (bool, optional): convert all slashes in filenames within [results] to
            forward slashes
        detection_categories (dict, optional): dict mapping string category IDs to category names; if
            this is None, categories are read from [detector_file] (see
            run_detector.get_detector_category_info()), or, if [detector_file] is also None, the
            default MD categories are used.  Raises an error if any detection in [results] uses a
            category that is not in the detection categories.

    Returns:
        dict: the MD-formatted dictionary that was written to [output_file]
    """

    if relative_path_base is not None:
        results_relative = []
        for r in results:
            r_relative = copy.copy(r)
            r_relative['file'] = os.path.relpath(r_relative['file'], start=relative_path_base)
            results_relative.append(r_relative)
        results = results_relative

    if force_forward_slashes:
        results_converted = []
        for r in results:
            r_converted = copy.copy(r)
            r_converted['file'] = r_converted['file'].replace('\\','/')
            results_converted.append(r_converted)
        results = results_converted

    # The typical case: we need to build the 'info' struct
    if info is None:

        info = {
            'detection_completion_time': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
            'format_version': current_format_version
        }

        if detector_file is not None:
            detector_filename = os.path.basename(detector_file)
            detector_version = get_detector_version_from_filename(detector_filename,verbose=True)
            detector_metadata = get_detector_metadata_from_version_string(detector_version)
            info['detector'] = detector_filename
            info['detector_metadata'] = detector_metadata
        else:
            info['detector'] = 'unknown'
            info['detector_metadata'] = get_detector_metadata_from_version_string('unknown')

    # If the caller supplied the entire "info" struct
    else:

        if detector_file is not None:
            print('Warning (write_results_to_file): info struct and detector file ' + \
                  'supplied, ignoring detector file')

    if custom_metadata is not None:
        info['custom_metadata'] = custom_metadata

    # The 'max_detection_conf' field used to be included by default, and it caused all kinds
    # of headaches, so it's no longer included unless the user explicitly requests it.
    if not include_max_conf:
        for im in results:
            if 'max_detection_conf' in im:
                del im['max_detection_conf']

    # Sort results by filename; not required by the format, but convenient for consistency
    results = sort_list_of_dicts_by_key(results,'file')

    # Sort detections in descending order by confidence; not required by the format, but
    # convenient for consistency
    for im in results:
        if ('detections' in im) and (im['detections'] is not None):
            im['detections'] = sort_list_of_dicts_by_key(im['detections'], 'conf', reverse=True)

    for im in results:
        if 'failure' in im:
            if 'detections' in im:
                assert im['detections'] is None, 'Illegal failure/detection combination'
            else:
                im['detections'] = None

    ## Determine the detection categories

    if detection_categories is None:
        if detector_file is not None:
            detection_categories = \
                get_detector_category_info(detector_file)['detection_categories']
        else:
            print('Warning (write_results_to_file): no detection categories or detector file ' + \
                  'supplied, using default MegaDetector categories')
            detection_categories = dict(DEFAULT_DETECTOR_LABEL_MAP)

    # Make sure every detection uses one of these categories
    for im in results:
        if ('detections' not in im) or (im['detections'] is None):
            continue
        for det in im['detections']:
            if det['category'] not in detection_categories:
                raise ValueError(
                    'Detection category {} (in {}) is not in the detection categories ({})'.format(
                        det['category'], im['file'], ','.join(detection_categories.keys())))

    final_output = {
        'images': results,
        'detection_categories': detection_categories,
        'info': info
    }

    # Create the folder where the output file belongs; this will fail if
    # this is a relative path with no folder component
    try:
        os.makedirs(os.path.dirname(output_file),exist_ok=True)
    except Exception:
        pass

    ct_utils.write_json(output_file, final_output, force_str=True)
    print('Output file saved at {}'.format(output_file))

    return final_output

# ...def write_results_to_file(...)


#%% Command-line driver

def main(): # noqa

    parser = argparse.ArgumentParser(
        description='Module to run a TF/PT animal detection model on lots of images')
    parser.add_argument(
        'detector_file',
        help='Path to detector model file (.pb or .pt).  Can also be the strings "MDV4", ' + \
             '"MDV5A", or "MDV5B" to request automatic download.')
    parser.add_argument(
        'image_file',
        help=\
        'Path to a single image file, a .json or .txt file containing a list of paths to images, or a directory')
    parser.add_argument(
        'output_file',
        help='Path to output JSON results file, should end with a .json extension')
    parser.add_argument(
        '--recursive',
        action='store_true',
        help='Recurse into directories, only meaningful if image_file points to a directory')
    parser.add_argument(
        '--output_relative_filenames',
        action='store_true',
        help='Output relative file names, only meaningful if image_file points to a directory')
    parser.add_argument(
        '--include_max_conf',
        action='store_true',
        help='Include the "max_detection_conf" field in the output')
    parser.add_argument(
        '--verbose',
        action='store_true',
        help='Enable additional debug output')
    parser.add_argument(
        '--image_size',
        type=int,
        default=None,
        help=('Force image resizing to a specific integer size on the long axis (not recommended to change this)'))
    parser.add_argument(
        '--augment',
        action='store_true',
        help='Enable image augmentation'
    )
    parser.add_argument(
        '--no_use_image_queue',
        action='store_true',
        help='Disable the image queue (by default, images are loaded on a pool of workers, ' + \
             'which helps keep your GPU busy)')
    parser.add_argument(
        '--no_preprocess_on_image_queue',
        action='store_true',
        help='Only load images on the image queue, rather than loading and preprocessing them ' + \
             '(by default, images are loaded and preprocessed on the image queue)')
    parser.add_argument(
        '--use_threads_for_queue',
        action='store_true',
        help='Use threads (rather than processes) for the image queue')
    parser.add_argument(
        '--fp16',
        action='store_true',
        help='Use half-precision (fp16) inference; faster on most GPUs, but results differ ' + \
             'slightly from full-precision inference.  Only supported for YOLOv5-based models on ' + \
             'CUDA devices, ignored otherwise.')

    # This argument is deprecated: the image queue is now enabled by default (see
    # --no_use_image_queue), so this is a no-op, retained so existing command lines still work.
    parser.add_argument(
        '--use_image_queue',
        action='store_true',
        help=argparse.SUPPRESS)

    # This argument is deprecated: preprocessing on the image queue is now enabled by default (see
    # --no_preprocess_on_image_queue), so this is a no-op, retained so existing command lines still
    # work.
    parser.add_argument(
        '--preprocess_on_image_queue',
        action='store_true',
        help=argparse.SUPPRESS)
    parser.add_argument(
        '--threshold',
        type=float,
        default=run_detector.DEFAULT_OUTPUT_CONFIDENCE_THRESHOLD,
        help="Confidence threshold between 0 and 1.0, don't include boxes below this " + \
            "confidence in the output file. Default is {}".format(
                run_detector.DEFAULT_OUTPUT_CONFIDENCE_THRESHOLD))
    parser.add_argument(
        '--checkpoint_frequency',
        type=int,
        default=-1,
        help='Write results to a temporary file every N images; default is -1, which ' + \
             'disables this feature')
    parser.add_argument(
        '--checkpoint_path',
        type=str,
        default=None,
        help='File name to which checkpoints will be written if checkpoint_frequency is > 0, ' + \
             'defaults to md_checkpoint_[date].json in the same folder as the output file')
    parser.add_argument(
        '--resume_from_checkpoint',
        type=str,
        default=None,
        help='Path to a JSON checkpoint file to resume from, or "auto" to ' + \
             'find the most recent checkpoint in the same folder as the output file.  "auto" uses ' + \
             '--checkpoint_path (rather than searching the output folder) if --checkpoint_path is specified.')
    parser.add_argument(
        '--allow_checkpoint_overwrite',
        action='store_true',
        help='By default, this script will bail if the specified checkpoint file ' + \
              'already exists; this option allows it to overwrite existing checkpoints')
    parser.add_argument(
        '--ncores',
        type=int,
        default=1,
        help='Number of cores to use for inference; only applies to CPU-based inference (default 1)')
    parser.add_argument(
        '--loader_workers',
        type=int,
        default=default_loaders,
        help='Number of image loader workers to use; ignored if --no_use_image_queue ' + \
            'is set (default {})'.format(default_loaders))
    parser.add_argument(
        '--class_mapping_filename',
        type=str,
        default=None,
        help='Use a class mapping supplied in a .json file with a dictionary mapping int-strings ' + \
            'to strings, rather than the class names stored in the model file.  Class IDs in this file ' + \
            'should match the class IDs produced by the model (typically starting at zero).  Can also ' + \
            'be a YOLO dataset.yaml file or a .txt file with one class name per line.')
    parser.add_argument(
        '--include_image_size',
        action='store_true',
        help='Include image dimensions in output file'
    )
    parser.add_argument(
        '--include_image_timestamp',
        action='store_true',
        help='Include image datetime (if available) in output file'
    )
    parser.add_argument(
        '--include_exif_tags',
        type=str,
        default=None,
        help='Command-separated list of EXIF tags to include in output, or "all" to include all tags'
    )
    parser.add_argument(
        '--include_md5',
        action='store_true',
        help='Include the MD5 hash of each image file in the output file, e.g. to match results ' + \
            'to images that are renamed or moved later'
    )
    parser.add_argument(
        '--overwrite_handling',
        type=str,
        default='overwrite',
        help='What should we do if the output file exists?  overwrite/skip/error (default overwrite)'
    )
    parser.add_argument(
        '--force_model_download',
        action='store_true',
        help=('If a named model (e.g. "MDV5A") is supplied, force a download of that model even if the ' +\
              'local file already exists (typically to overwrite a corrupted model model).'))
    parser.add_argument(
        '--previous_results_file',
        type=str,
        default=None,
        help=('If supplied, this should point to a previous .json results file; any results in that ' +\
              'file will be transferred to the output file without reprocessing those images.  Useful ' +\
              'for "updating" a set of results when you may have added new images to a folder you\'ve ' +\
              'already processed.  Only supported when using relative paths.'))
    parser.add_argument(
        '--detector_options',
        nargs='*',
        metavar='KEY=VALUE',
        default='',
        help='Detector-specific options, as a space-separated list of key-value pairs')
    parser.add_argument(
        '--batch_size',
        type=int,
        default=1,
        help='Batch size for GPU inference (default 1). CPU inference will ignore this and use batch_size=1.')

    # This argument is deprecated, we always use what was formerly "quiet mode"
    parser.add_argument(
        '--quiet',
        action='store_true',
        help=argparse.SUPPRESS)

    # This argument is deprecated in favor use --include_exif_tags
    parser.add_argument(
        '--include_exif_data',
        action='store_true',
        help=argparse.SUPPRESS)

    if len(sys.argv[1:]) == 0:
        parser.print_help()
        parser.exit()

    args = parser.parse_args()

    # Support the legacy --include_exif_data flag
    if args.include_exif_data and (args.include_exif_tags is None):
        args.include_exif_tags = 'all'

    # --use_image_queue and --preprocess_on_image_queue are deprecated (they are now the
    # defaults), but they can't be combined with the options that disable them
    if args.use_image_queue and args.no_use_image_queue:
        raise ValueError('--use_image_queue and --no_use_image_queue are incompatible')
    if args.preprocess_on_image_queue and args.no_preprocess_on_image_queue:
        raise ValueError('--preprocess_on_image_queue and --no_preprocess_on_image_queue are incompatible')

    # None means "use the image queue unless --ncores > 1 on a CPU"; --use_image_queue
    # requests the image queue even when --ncores > 1, as it did before the image queue
    # became the default.
    if args.no_use_image_queue:
        use_image_queue = False
    elif args.use_image_queue:
        use_image_queue = True
    else:
        use_image_queue = None

    detector_options = parse_kvp_list(args.detector_options)

    if args.fp16:
        if ('fp16' in detector_options) and (not parse_bool_string(detector_options['fp16'])):
            raise ValueError('--fp16 is incompatible with detector option fp16={}'.format(
                detector_options['fp16']))
        detector_options['fp16'] = True

    # If the specified detector file is really the name of a known model, find
    # (and possibly download) that model
    args.detector_file = try_download_known_detector(args.detector_file,
                                                     force_download=args.force_model_download,
                                                     verbose=verbose)

    assert os.path.exists(args.detector_file), \
        'detector file {} does not exist'.format(args.detector_file)
    assert 0.0 <= args.threshold <= 1.0, 'Confidence threshold needs to be between 0 and 1'
    assert args.output_file.endswith('.json'), 'output_file specified needs to end with .json'
    if args.checkpoint_frequency != -1:
        assert args.checkpoint_frequency > 0, 'Checkpoint_frequency needs to be > 0 or == -1'
    if args.output_relative_filenames:
        assert os.path.isdir(args.image_file), \
            f'Could not find folder {args.image_file}, must supply a folder when ' + \
                '--output_relative_filenames is set'
    if args.previous_results_file is not None:
        assert os.path.isdir(args.image_file) and args.output_relative_filenames, \
            "Can only process previous results when using relative paths"
    if os.path.exists(args.output_file):
        if args.overwrite_handling == 'overwrite':
            print('Warning: output file {} already exists and will be overwritten'.format(
                args.output_file))
        elif args.overwrite_handling == 'skip':
            print('Output file {} exists, returning'.format(
                args.output_file))
            return
        elif args.overwrite_handling == 'error':
            raise Exception('Output file {} exists'.format(args.output_file))
        else:
            raise ValueError('Illegal overwrite handling string {}'.format(args.overwrite_handling))

    output_dir = os.path.dirname(args.output_file)

    if len(output_dir) > 0:
        os.makedirs(output_dir,exist_ok=True)

    assert not os.path.isdir(args.output_file), 'Specified output file is a directory'

    # Determine the detection categories now (rather than after inference), so we fail early if
    # we can't determine categories for this model.
    category_detector_options = dict(detector_options)
    if args.class_mapping_filename is not None:
        category_detector_options['class_mapping_filename'] = args.class_mapping_filename
    detection_categories = get_detector_category_info(
        args.detector_file, detector_options=category_detector_options)['detection_categories']

    # Load the checkpoint if available
    #
    # File paths in the checkpoint are always absolute paths; conversion to relative paths
    # (if requested) happens at the time results are exported at the end of a job.
    if args.resume_from_checkpoint is not None:
        # If --resume_from_checkpoint is "auto", this resumes from --checkpoint_path if it was
        # specified, otherwise from the most recent checkpoint in the output folder.
        checkpoint_file = _resolve_checkpoint_to_resume(args.resume_from_checkpoint,
                                                        args.checkpoint_path,
                                                        output_dir,
                                                        checkpoint_prefix='md_checkpoint')
        results = load_checkpoint(checkpoint_file)
    else:
        results = []

    # Find the images to process; images can be a directory, may need to recurse
    if os.path.isdir(args.image_file):
        image_file_names = path_utils.find_images(args.image_file, args.recursive)
        if len(image_file_names) > 0:
            print('{} image files found in the input directory'.format(len(image_file_names)))
        else:
            if (args.recursive):
                print('No image files found in directory {}, exiting'.format(args.image_file))
            else:
                print('No image files found in directory {}, did you mean to specify '
                      '--recursive?'.format(
                    args.image_file))
            return

    # A json list of image paths
    elif os.path.isfile(args.image_file) and args.image_file.endswith('.json'):
        with open(args.image_file) as f:
            image_file_names = json.load(f)
        print('Loaded {} image filenames from .json list file {}'.format(
            len(image_file_names),args.image_file))

    # A text list of image paths
    elif os.path.isfile(args.image_file) and args.image_file.endswith('.txt'):
        with open(args.image_file) as f:
            image_file_names = f.readlines()
            image_file_names = [fn.strip() for fn in image_file_names if len(fn.strip()) > 0]
        print('Loaded {} image filenames from .txt list file {}'.format(
            len(image_file_names),args.image_file))

    # A single image file
    elif os.path.isfile(args.image_file) and path_utils.is_image_file(args.image_file):
        image_file_names = [args.image_file]
        print('Processing image {}'.format(args.image_file))

    else:
        raise ValueError('image_file specified is not a directory, a json list, or an image file, '
                         '(or does not have recognizable extensions).')

    # At this point, regardless of how they were specified, [image_file_names] is a list of
    # absolute image paths.
    assert len(image_file_names) > 0, 'Specified image_file does not point to valid image files'

    # Convert to forward slashes to facilitate comparison with previous results
    image_file_names = [fn.replace('\\','/') for fn in image_file_names]

    # We can head off many problems related to incorrect command line formulation if we confirm
    # that one image exists before proceeding.  The use of the first image for this test is
    # arbitrary.
    assert os.path.exists(image_file_names[0]), \
        'The first image to be processed does not exist at {}'.format(image_file_names[0])

    # Possibly load results from a previous pass
    previous_results = None

    if args.previous_results_file is not None:

        assert os.path.isfile(args.previous_results_file), \
            'Could not find previous results file {}'.format(args.previous_results_file)
        with open(args.previous_results_file,'r') as f:
            previous_results = json.load(f)

        assert previous_results['detection_categories'] == detection_categories, \
            "Can't merge previous results when those results use a different set of detection categories"

        print('Loaded previous results for {} images from {}'.format(
            len(previous_results['images']), args.previous_results_file))

        # Convert previous result filenames to absolute paths if necessary
        #
        # We asserted above to make sure that we are using relative paths and processing a
        # folder, but just to be super-clear...
        assert os.path.isdir(args.image_file)

        previous_image_files_set = set()
        for im in previous_results['images']:
            assert not os.path.isabs(im['file']), \
                "When processing previous results, relative paths are required"
            fn_abs = os.path.join(args.image_file,im['file']).replace('\\','/')
            # Absolute paths are expected at the final output stage below
            im['file'] = fn_abs
            previous_image_files_set.add(fn_abs)

        image_file_names_to_keep = []
        for fn_abs in image_file_names:
            if fn_abs not in previous_image_files_set:
                image_file_names_to_keep.append(fn_abs)

        print('Based on previous results file, processing {} of {} images'.format(
            len(image_file_names_to_keep), len(image_file_names)))

        image_file_names = image_file_names_to_keep

    # ...if we're handling previous results

    # Test that we can write to the output_file's dir if checkpointing requested
    if args.checkpoint_frequency != -1:

        if args.checkpoint_path is not None:
            checkpoint_path = args.checkpoint_path
        else:
            checkpoint_path = os.path.join(output_dir,
                                           'md_checkpoint_{}.json'.format(
                                               datetime.now().strftime("%Y%m%d%H%M%S")))

        # Don't overwrite existing checkpoint files, this is a sure-fire way to eventually
        # erase someone's checkpoint.
        if (checkpoint_path is not None) and (not args.allow_checkpoint_overwrite) \
            and (args.resume_from_checkpoint is None):

            assert not os.path.isfile(checkpoint_path), \
                f'Checkpoint path {checkpoint_path} already exists, delete or move it before ' + \
                're-using the same checkpoint path, or specify --allow_checkpoint_overwrite'

        print('The checkpoint file will be written to {}'.format(checkpoint_path))

    else:

        if args.checkpoint_path is not None:
            print('Warning: checkpointing disabled because checkpoint_frequency is -1, ' + \
                  'but a checkpoint path was specified')
        checkpoint_path = None

    start_time = time.time()

    results = load_and_run_detector_batch(model_file=args.detector_file,
                                          image_file_names=image_file_names,
                                          checkpoint_path=checkpoint_path,
                                          confidence_threshold=args.threshold,
                                          checkpoint_frequency=args.checkpoint_frequency,
                                          results=results,
                                          n_cores=args.ncores,
                                          use_image_queue=use_image_queue,
                                          quiet=True,
                                          image_size=args.image_size,
                                          class_mapping_filename=args.class_mapping_filename,
                                          include_image_size=args.include_image_size,
                                          include_image_timestamp=args.include_image_timestamp,
                                          include_exif_tags=args.include_exif_tags,
                                          augment=args.augment,
                                          # Don't download the model *again*
                                          force_model_download=False,
                                          detector_options=detector_options,
                                          loader_workers=args.loader_workers,
                                          preprocess_on_image_queue=(not args.no_preprocess_on_image_queue),
                                          batch_size=args.batch_size,
                                          verbose_output=args.verbose,
                                          use_threads_for_queue=args.use_threads_for_queue,
                                          include_md5=args.include_md5)

    elapsed = time.time() - start_time
    images_per_second = len(results) / elapsed
    print('Finished inference for {} images in {} ({:.2f} images per second)'.format(
        len(results),humanfriendly.format_timespan(elapsed),images_per_second))

    relative_path_base = None

    # We asserted above to make sure that if output_relative_filenames is set,
    # args.image_file is a folder, but we'll double-check for clarity.
    if args.output_relative_filenames:
        assert os.path.isdir(args.image_file)
        relative_path_base = args.image_file

    # Merge results from a previous file if necessary
    if previous_results is not None:
        previous_filenames_set = set([im['file'] for im in previous_results['images']])
        new_filenames_set = set([im['file'] for im in results])
        assert len(previous_filenames_set.intersection(new_filenames_set)) == 0, \
            'Previous results handling error: redundant image filenames'
        results.extend(previous_results['images'])

    write_results_to_file(results,
                          args.output_file,
                          relative_path_base=relative_path_base,
                          detector_file=args.detector_file,
                          include_max_conf=args.include_max_conf,
                          detection_categories=detection_categories)

    if checkpoint_path and os.path.isfile(checkpoint_path):
        os.remove(checkpoint_path)
        print('Deleted checkpoint file {}'.format(checkpoint_path))

    print('Done, thanks for MegaDetect\'ing!')

if __name__ == '__main__':
    main()


#%% Tests

class _FakeDetector:
    """
    Stand-in for a detector object, used to test internal logic (e.g. related to checkpointing
    and multiprocessing without loading a model.  Returns an empty detection list for every image.
    """

    def generate_detections_one_image(self, image, image_id, **kwargs):
        """
        Returns an empty detection list for one image.

        Args:
            image (Image): the image (ignored)
            image_id (str): the image filename
            kwargs (dict): other arguments accepted by real detectors (ignored)

        Returns:
            dict: a result for [image_id] with no detections
        """

        return {'file': image_id, 'detections': []}

    def generate_detections_one_batch(self, images, image_ids, **kwargs):
        """
        Returns an empty detection list for each image in a batch.

        Args:
            images (list): the images (ignored)
            image_ids (list): the image filenames
            kwargs (dict): other arguments accepted by real detectors (ignored)

        Returns:
            list: a result with no detections for each element of [image_ids]
        """

        return [{'file': image_id, 'detections': []} for image_id in image_ids]

    def preprocess_image(self, image, image_id='unknown', **kwargs):
        """
        Returns a stand-in for a preprocessed image.  Like the dicts returned by
        PTDetector.preprocess_image(), this doesn't include the original image.

        Args:
            image (Image): the image (ignored)
            image_id (str): the image filename
            kwargs (dict): other arguments accepted by real detectors (ignored)

        Returns:
            dict: a dict with only the 'file' field
        """

        return {'file': image_id}

# ...class _FakeDetector


def test_checkpoints_when_resuming():
    """
    Tests the checkpoints written by load_and_run_detector_batch() when resuming from a
    checkpoint, with and without the image queue, and with and without batching.  Uses a
    fake detector, so this doesn't require a model or a GPU.

    Every checkpoint written after resuming should include the results restored from the
    previous checkpoint, and a checkpoint should be written each time the number of new
    images crosses a multiple of the checkpoint frequency, even when the batch size doesn't
    divide the checkpoint frequency.
    """

    from PIL import Image

    global load_detector, is_gpu_available, write_checkpoint

    original_load_detector = load_detector
    original_is_gpu_available = is_gpu_available
    original_write_checkpoint = write_checkpoint

    # The filenames in each checkpoint we write, in the order the checkpoints were written
    checkpoint_filenames = []

    def _fake_load_detector(*args, **kwargs):
        """
        Replaces load_detector() for this test.
        """

        return _FakeDetector()

    def _fake_is_gpu_available(*args, **kwargs):
        """
        Replaces is_gpu_available() for this test; pretends a GPU is available, so batch
        sizes > 1 aren't reduced to 1.
        """

        return True

    def _record_checkpoint(checkpoint_path, results):
        """
        Replaces write_checkpoint() for this test; records the filenames in each checkpoint,
        then writes the checkpoint.
        """

        checkpoint_filenames.append([r['file'] for r in results])
        original_write_checkpoint(checkpoint_path, results)

    test_folder = ct_utils.make_test_folder(subfolder='run_detector_batch_tests')

    try:

        load_detector = _fake_load_detector
        is_gpu_available = _fake_is_gpu_available
        write_checkpoint = _record_checkpoint

        ## Create test images

        n_images = 20
        image_files = []
        for i_image in range(n_images):
            image_file = os.path.join(test_folder,'image_{:02d}.jpg'.format(i_image)).replace('\\','/')
            Image.new('RGB', (32,32), color='green').save(image_file)
            image_files.append(image_file)

        # load_and_run_detector_batch() checks that the model file exists, but we're using a
        # fake detector, so the contents don't matter
        model_file = os.path.join(test_folder,'fake-model.pt')
        with open(model_file,'w') as f:
            f.write('')

        # Pretend that the first few images were restored from a previous checkpoint
        n_restored_images = 4
        restored_results = [{'file': image_file, 'detections': []}
                            for image_file in image_files[0:n_restored_images]]
        restored_files = set(image_files[0:n_restored_images])

        checkpoint_frequency = 5

        ## Run inference with and without the image queue and batching

        # Each tuple is (use_image_queue, batch_size, expected number of results in each checkpoint).
        #
        # We have four restored images and 16 new images.  When processing one image at a time, we
        # should write checkpoints after 5, 10, and 15 new images.  With a batch size of 4, the
        # number of new images goes 4, 8, 12, 16, so we should write checkpoints after 8, 12, and
        # 16 new images.  Every checkpoint should also include the restored images.
        test_cases = [
            (False, 1, [9, 14, 19]),
            (False, 4, [12, 16, 20]),
            (True, 1, [9, 14, 19]),
            (True, 4, [12, 16, 20])
        ]

        for use_image_queue, batch_size, expected_checkpoint_sizes in test_cases:

            print('Testing checkpoints with use_image_queue={}, batch_size={}'.format(
                use_image_queue,batch_size))

            checkpoint_path = os.path.join(test_folder,'checkpoint_queue_{}_batch_{}.json'.format(
                use_image_queue,batch_size))
            checkpoint_filenames.clear()

            results = load_and_run_detector_batch(model_file=model_file,
                                                  image_file_names=image_files,
                                                  checkpoint_path=checkpoint_path,
                                                  checkpoint_frequency=checkpoint_frequency,
                                                  results=list(restored_results),
                                                  use_image_queue=use_image_queue,
                                                  use_threads_for_queue=True,
                                                  loader_workers=2,
                                                  batch_size=batch_size,
                                                  quiet=True)

            ## Validate the final results

            result_files = [r['file'] for r in results]
            assert len(result_files) == n_images, \
                'Expected {} results, got {}'.format(n_images,len(result_files))
            assert set(result_files) == set(image_files), \
                'Final results do not match the set of input images'

            ## Validate the checkpoints

            checkpoint_sizes = [len(filenames) for filenames in checkpoint_filenames]
            assert checkpoint_sizes == expected_checkpoint_sizes, \
                'Expected checkpoints with {} results, got {}'.format(
                    expected_checkpoint_sizes,checkpoint_sizes)

            for filenames in checkpoint_filenames:
                assert len(set(filenames)) == len(filenames), \
                    'Checkpoint contains duplicate results'
                assert restored_files.issubset(filenames), \
                    'Checkpoint is missing results restored from the previous checkpoint'

            # The checkpoint file should contain the last checkpoint we wrote
            checkpoint_results = load_checkpoint(checkpoint_path)
            assert [r['file'] for r in checkpoint_results] == checkpoint_filenames[-1], \
                'Checkpoint file does not match the last checkpoint written'

        # ...for each test case

    finally:

        load_detector = original_load_detector
        is_gpu_available = original_is_gpu_available
        write_checkpoint = original_write_checkpoint
        shutil.rmtree(test_folder,ignore_errors=True)

# ...def test_checkpoints_when_resuming(...)


def _test_producer_stops_silently(*args, **kwargs):
    """
    Replaces _producer_func() in test_loader_worker_failures(); stops without loading any images
    and without sending the "finished" signal (None), like a worker that stopped without running
    any Python cleanup code.
    """

    return


def _test_producer_exits_abruptly(*args, **kwargs):
    """
    Replaces _producer_func() in test_loader_worker_failures(); exits the worker process
    immediately with exit code 3, without running any Python cleanup code (like a worker that
    crashed in native code).  This is a module-level function so it can be used in a spawned
    worker process.
    """

    os._exit(3)


def test_loader_worker_failures():
    """
    Tests that when a loader worker fails, load_and_run_detector_batch() raises an exception
    when using the image queue, rather than waiting forever for the worker to finish.  Covers a
    worker that fails with a Python exception, a worker thread that stops without finishing, and
    a worker process that exits abruptly.  Uses a fake detector, so this doesn't require a model
    or a GPU.
    """

    from PIL import Image

    global load_detector, _load_preprocessor, _producer_func
    global worker_liveness_check_interval, worker_failure_grace_period

    original_load_detector = load_detector
    original_load_preprocessor = _load_preprocessor
    original_producer_func = _producer_func
    original_worker_liveness_check_interval = worker_liveness_check_interval
    original_worker_failure_grace_period = worker_failure_grace_period

    def _fake_load_detector(*args, **kwargs):
        """
        Replaces load_detector() for this test.
        """

        return _FakeDetector()

    def _failing_load_preprocessor(*args, **kwargs):
        """
        Replaces _load_preprocessor() for this test; raises an exception in the loader workers.
        """

        raise ValueError('Simulated loader worker failure')

    test_folder = ct_utils.make_test_folder(subfolder='run_detector_batch_worker_failure_tests')

    try:

        load_detector = _fake_load_detector

        # Don't make the test wait 20 seconds to notice a worker that stopped
        worker_liveness_check_interval = 1
        worker_failure_grace_period = 1

        ## Create test images

        image_files = []
        for i_image in range(10):
            image_file = os.path.join(test_folder,'image_{:02d}.jpg'.format(i_image)).replace('\\','/')
            Image.new('RGB', (32,32), color='green').save(image_file)
            image_files.append(image_file)

        # load_and_run_detector_batch() checks that the model file exists, but we're using a
        # fake detector, so the contents don't matter
        model_file = os.path.join(test_folder,'fake-model.pt')
        with open(model_file,'w') as f:
            f.write('')

        def _run(use_threads_for_queue, preprocess_on_image_queue):
            """
            Runs inference with the image queue, and returns the exception it raised, or
            None if it didn't raise an exception.
            """

            try:
                load_and_run_detector_batch(model_file=model_file,
                                            image_file_names=image_files,
                                            use_image_queue=True,
                                            use_threads_for_queue=use_threads_for_queue,
                                            preprocess_on_image_queue=preprocess_on_image_queue,
                                            loader_workers=2,
                                            quiet=True)
            except RuntimeError as e:
                return e
            return None

        ## A worker that fails with an exception

        # Our replacement for _load_preprocessor() only exists in this process, so we can only
        # test this with threads.
        print('Testing a loader worker that fails with an exception')
        _load_preprocessor = _failing_load_preprocessor
        e = _run(use_threads_for_queue=True, preprocess_on_image_queue=True)
        _load_preprocessor = original_load_preprocessor
        assert e is not None, 'A failed loader worker did not cause an exception'
        assert 'Simulated loader worker failure' in str(e), \
            'Exception does not include the worker\'s error: {}'.format(str(e))

        ## A worker thread that stops without finishing

        print('Testing a loader worker thread that stops without finishing')
        _producer_func = _test_producer_stops_silently
        e = _run(use_threads_for_queue=True, preprocess_on_image_queue=False)
        _producer_func = original_producer_func
        assert e is not None, 'A loader worker that stopped did not cause an exception'
        assert 'stopped' in str(e), 'Unexpected exception: {}'.format(str(e))

        ## A worker process that exits abruptly

        print('Testing a loader worker process that exits abruptly')
        _producer_func = _test_producer_exits_abruptly
        e = _run(use_threads_for_queue=False, preprocess_on_image_queue=False)
        _producer_func = original_producer_func
        assert e is not None, 'A loader worker that exited did not cause an exception'
        assert 'exit code 3' in str(e), 'Unexpected exception: {}'.format(str(e))

        ## Make sure everything still works after all of that

        print('Testing normal operation after worker failures')
        for use_threads_for_queue in [True, False]:
            assert _run(use_threads_for_queue=use_threads_for_queue,
                        preprocess_on_image_queue=False) is None

    finally:

        load_detector = original_load_detector
        _load_preprocessor = original_load_preprocessor
        _producer_func = original_producer_func
        worker_liveness_check_interval = original_worker_liveness_check_interval
        worker_failure_grace_period = original_worker_failure_grace_period
        shutil.rmtree(test_folder,ignore_errors=True)

# ...def test_loader_worker_failures(...)


def test_image_metadata_with_image_queue():
    """
    Tests that image size, timestamp, EXIF, and MD5 fields are the same with and without the image
    queue, with and without preprocessing on the queue, and with and without batching.  When
    preprocessing on the queue, the consumer only receives what preprocess_image() returns,
    so this also tests that the loaders pass these fields along.  Uses a fake detector, so this
    doesn't require a model or a GPU.
    """

    import hashlib
    from PIL import Image

    global load_detector, is_gpu_available

    original_load_detector = load_detector
    original_is_gpu_available = is_gpu_available

    def _fake_load_detector(*args, **kwargs):
        """
        Replaces load_detector() for this test.
        """

        return _FakeDetector()

    def _fake_is_gpu_available(*args, **kwargs):
        """
        Replaces is_gpu_available() for this test; pretends a GPU is available, so batch
        sizes > 1 aren't reduced to 1.
        """

        return True

    test_folder = ct_utils.make_test_folder(subfolder='run_detector_batch_metadata_tests')

    try:

        load_detector = _fake_load_detector
        is_gpu_available = _fake_is_gpu_available

        ## Create test images

        image_datetime = '2024:05:06 07:08:09'

        def _make_exif(orientation=None):
            exif = Image.Exif()
            exif[0x010F] = 'TestCamera' # Make
            if orientation is not None:
                exif[0x0112] = orientation # Orientation
            exif.get_ifd(0x8769)[0x9003] = image_datetime # DateTimeOriginal
            return exif

        exif_file = os.path.join(test_folder,'exif.jpg').replace('\\','/')
        Image.new('RGB', (64,48), color='green').save(exif_file, exif=_make_exif())

        # Orientation 6 means "rotate 90 degrees clockwise", so this loads as 48x64
        rotated_file = os.path.join(test_folder,'rotated.jpg').replace('\\','/')
        Image.new('RGB', (64,48), color='green').save(rotated_file, exif=_make_exif(6))

        no_exif_file = os.path.join(test_folder,'no_exif.jpg').replace('\\','/')
        Image.new('RGB', (64,48), color='green').save(no_exif_file)

        not_an_image_file = os.path.join(test_folder,'not_an_image.jpg').replace('\\','/')
        with open(not_an_image_file,'w') as f:
            f.write('not an image')

        image_files = [exif_file, rotated_file, no_exif_file, not_an_image_file]

        # load_and_run_detector_batch() checks that the model file exists, but we're using a
        # fake detector, so the contents don't matter
        model_file = os.path.join(test_folder,'fake-model.pt')
        with open(model_file,'w') as f:
            f.write('')

        ## Run inference with and without the image queue, preprocessing, and batching

        # Each tuple is (use_image_queue, preprocess_on_image_queue, batch_size); the first case
        # is the reference for the others
        test_cases = [
            (False, False, 1),
            (False, False, 3),
            (True, False, 1),
            (True, False, 3),
            (True, True, 1),
            (True, True, 3)
        ]

        reference_results = None

        for use_image_queue, preprocess_on_image_queue, batch_size in test_cases:

            print('Testing image metadata with use_image_queue={}, preprocess_on_image_queue={}, '
                  'batch_size={}'.format(use_image_queue,preprocess_on_image_queue,batch_size))

            results = load_and_run_detector_batch(model_file=model_file,
                                                  image_file_names=image_files,
                                                  use_image_queue=use_image_queue,
                                                  preprocess_on_image_queue=preprocess_on_image_queue,
                                                  use_threads_for_queue=True,
                                                  loader_workers=2,
                                                  batch_size=batch_size,
                                                  include_image_size=True,
                                                  include_image_timestamp=True,
                                                  include_exif_tags='all',
                                                  include_md5=True,
                                                  quiet=True)
            results = sort_list_of_dicts_by_key(results,'file')

            if reference_results is None:
                reference_results = results
            else:
                assert results == reference_results, \
                    'Results differ from the results without the image queue'

        # ...for each test case

        ## Validate the reference results

        file_to_result = {r['file']: r for r in reference_results}

        r = file_to_result[exif_file]
        assert (r['width'],r['height']) == (64,48)
        assert r['datetime'] == image_datetime
        assert r['exif_metadata']['Make'] == 'TestCamera'

        r = file_to_result[rotated_file]
        assert (r['width'],r['height']) == (48,64)
        assert r['datetime'] == image_datetime

        r = file_to_result[no_exif_file]
        assert (r['width'],r['height']) == (64,48)
        assert r['datetime'] is None
        assert r['exif_metadata'] == {}

        r = file_to_result[not_an_image_file]
        assert r['failure'] == run_detector.FAILURE_IMAGE_OPEN
        assert 'width' not in r
        assert 'md5' not in r

        for image_file in [exif_file, rotated_file, no_exif_file]:
            with open(image_file,'rb') as f:
                assert file_to_result[image_file]['md5'] == hashlib.md5(f.read()).hexdigest()

        ## MD5 hashes are optional, and are also available from the multi-core (CPU) workers

        r = _process_images([exif_file],_FakeDetector(),0.1,quiet=True)[0]
        assert 'md5' not in r

        r = _process_images([exif_file],_FakeDetector(),0.1,quiet=True,include_md5=True)[0]
        assert r['md5'] == file_to_result[exif_file]['md5']

        # Images that weren't loaded from a local file have no hash, but that's not a failure
        assert _read_image_metadata(Image.new('RGB',(8,8)),
                                    'https://example.com/image.jpg',
                                    include_md5=True) == {'md5': None}

    finally:

        load_detector = original_load_detector
        is_gpu_available = original_is_gpu_available
        shutil.rmtree(test_folder,ignore_errors=True)

# ...def test_image_metadata_with_image_queue(...)
