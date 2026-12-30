"""

test_md5_in_output.py

Tests that process_video writes the MD5 hash of each video to its output file when it's asked to,
and only then.  Uses a fake detector, so this doesn't require a model or a GPU.

The equivalent test for images is test_image_metadata_with_image_queue(), in run_detector_batch.py.

"""

#%% Imports and constants

import hashlib
import json
import os

import cv2
import numpy as np
import pytest

from megadetector.detection import process_video
from megadetector.detection import run_detector_batch
from megadetector.detection.run_detector_batch import _FakeDetector


#%% Support functions

def _write_video(video_file, color):
    """
    Writes a five-frame video in a single color.
    """

    writer = cv2.VideoWriter(video_file,cv2.VideoWriter_fourcc(*'MJPG'),5,(64,48))
    assert writer.isOpened()
    for _ in range(0,5):
        writer.write(np.full((48,64,3),color,dtype=np.uint8))
    writer.release()


def _fake_load_detector(*args, **kwargs):
    """
    Replaces load_detector() for these tests.
    """

    return _FakeDetector()


#%% Tests

@pytest.mark.parametrize('use_image_queue',[True,False])
def test_md5_in_video_output(tmp_path, monkeypatch, use_image_queue):
    """
    Checks the hashes for valid videos, and makes sure that failed videos don't have one.
    """

    monkeypatch.setattr(process_video,'load_detector',_fake_load_detector)
    monkeypatch.setattr(run_detector_batch,'load_detector',_fake_load_detector)

    video_folder = tmp_path / 'videos'
    video_folder.mkdir()
    _write_video(str(video_folder / 'a.avi'),50)
    _write_video(str(video_folder / 'b.avi'),200)
    (video_folder / 'broken.avi').write_text('not a video')

    # process_videos() checks that the model file exists, but the contents don't matter.  Class
    # names aren't read from .pb files, so this can be empty.
    model_file = tmp_path / 'fake-model.pb'
    model_file.write_text('')

    def _run(include_md5):

        options = process_video.ProcessVideoOptions()
        options.model_file = str(model_file)
        options.input_video_file = str(video_folder)
        options.output_json_file = str(tmp_path / 'results.json')
        options.use_image_queue = use_image_queue
        options.preprocess_on_image_queue = False
        options.include_md5 = include_md5
        process_video.process_videos(options)

        with open(options.output_json_file,'r') as f:
            return {os.path.basename(im['file']): im for im in json.load(f)['images']}

    results = _run(include_md5=True)
    assert set(results.keys()) == {'a.avi','b.avi','broken.avi'}

    for fn in ['a.avi','b.avi']:
        assert results[fn]['md5'] == hashlib.md5((video_folder / fn).read_bytes()).hexdigest()

    assert 'failure' in results['broken.avi']
    assert 'md5' not in results['broken.avi']

    results = _run(include_md5=False)
    assert all('md5' not in im for im in results.values())
