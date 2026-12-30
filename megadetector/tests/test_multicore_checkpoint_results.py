"""

test_multicore_checkpoint_results.py

Tests that run_detector_batch returns results for every image when multi-core inference and
checkpointing are both enabled.  Uses a fake detector, so this doesn't require a model or a GPU.

"""

#%% Imports

import multiprocessing.dummy
import time

from PIL import Image

from megadetector.detection import run_detector_batch
from megadetector.detection.run_detector_batch import _FakeDetector


#%% Tests

def test_multicore_checkpoint_results(tmp_path, monkeypatch):
    """
    Results are collected on a separate thread that also writes checkpoints.  This makes writing
    checkpoints slow, so that thread is still working when inference finishes.
    """

    original_write_checkpoint = run_detector_batch.write_checkpoint

    def _slow_write_checkpoint(*args, **kwargs):
        time.sleep(0.2)
        original_write_checkpoint(*args, **kwargs)

    monkeypatch.setattr(run_detector_batch,'write_checkpoint',_slow_write_checkpoint)
    monkeypatch.setattr(run_detector_batch,'load_detector',lambda *args, **kwargs: _FakeDetector())
    monkeypatch.setattr(run_detector_batch,'is_gpu_available',lambda *args, **kwargs: False)

    # Use threads instead of processes, so the workers use the fake detector
    monkeypatch.setattr(run_detector_batch,'workerpool',multiprocessing.dummy.Pool)

    image_files = []
    for i_image in range(0,10):
        image_file = str(tmp_path / 'image_{}.jpg'.format(i_image))
        Image.new('RGB',(32,32),color='green').save(image_file)
        image_files.append(image_file)

    # load_and_run_detector_batch() checks that the model file exists, but the contents don't
    # matter
    model_file = tmp_path / 'fake-model.pt'
    model_file.write_text('')

    results = run_detector_batch.load_and_run_detector_batch(
        model_file=str(model_file),
        image_file_names=image_files,
        checkpoint_path=str(tmp_path / 'checkpoint.json'),
        checkpoint_frequency=2,
        n_cores=2,
        quiet=True)

    assert sorted([r['file'] for r in results]) == sorted(image_files)
