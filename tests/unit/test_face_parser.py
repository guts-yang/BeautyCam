"""Optional neural path contracts without downloading or using training labels."""
from copy import deepcopy
from concurrent.futures import ThreadPoolExecutor
import hashlib
import time

import cv2
import numpy as np
import pytest

from beauty import face_parser
from beauty.modules.skin_detect import detect_skin


class FakeNet:
    def setPreferableBackend(self, value):
        pass

    def setPreferableTarget(self, value):
        pass

    def setInput(self, blob):
        self.blob = blob

    def forward(self, output_name):
        assert output_name == 'output', 'Auxiliary heads must not be used for prediction'
        time.sleep(.005)
        result = np.full((1, 19, 512, 512), -10, np.float32)
        result[:, 0] = 0
        if self.blob.mean() > 0:
            result[:, 1, 100:400, 100:400] = 5
            result[:, 10, 200:300, 230:280] = 6
            result[:, 12, 320:340, 220:290] = 7
        return result


@pytest.fixture
def parser_resource(tmp_path, monkeypatch):
    payload = b'model fixture - not an executable model'
    path = tmp_path / 'model.onnx'
    path.write_bytes(payload)
    net = FakeNet()
    monkeypatch.setattr(cv2.dnn, 'readNetFromONNX', lambda data: net)
    instance = face_parser.FaceParser(path, hashlib.sha256(payload).hexdigest())
    monkeypatch.setattr(face_parser, 'load_parser', lambda cfg: instance)
    return instance, net


def test_semantic_mapping_keeps_nose_and_protects_lip_without_mutating_input(parser_resource):
    image = np.full((512, 512, 3), 255, np.uint8)
    image.flags.writeable = False
    original = image.copy()
    cfg = {'backend': 'bisenet', 'neural': {'include_nose': True},
           'postprocess': {'enabled': False}}
    original_cfg = deepcopy(cfg)
    mask = detect_skin(image, cfg)
    assert mask[150, 150] == 255 and mask[250, 250] == 255
    assert mask[330, 250] == 0 and mask[10, 10] == 0
    assert mask.shape == image.shape[:2] and mask.dtype == np.uint8
    assert set(np.unique(mask)) == {0, 255}
    assert np.array_equal(image, original) and cfg == original_cfg
    assert not np.shares_memory(mask, image)
    cfg['neural']['include_nose'] = False
    core = detect_skin(image, cfg)
    assert core[250, 250] == 0 and core[150, 150] == 255


def test_cached_net_serializes_inputs_from_concurrent_callers(parser_resource):
    instance, net = parser_resource
    white = np.full((35, 47, 3), 255, np.uint8)
    black = np.zeros((29, 41, 3), np.uint8)
    with ThreadPoolExecutor(max_workers=2) as pool:
        first = pool.submit(instance.predict_labels, white)
        second = pool.submit(instance.predict_labels, black)
        a, b = first.result(), second.result()
    assert a.shape == (35, 47) and b.shape == (29, 41)
    assert np.any(a == 1) and not np.any(b)


def test_preprocessing_is_rgb_imagenet_and_model_output_is_fresh(parser_resource):
    instance, net = parser_resource
    image = np.full((17, 23, 3), (40, 100, 200), np.uint8)
    first = instance.predict_labels(image)
    expected = (np.array([200, 100, 40], np.float32) / 255 -
                np.array([.485, .456, .406], np.float32)) / np.array([.229, .224, .225], np.float32)
    np.testing.assert_allclose(net.blob[0, :, 0, 0], expected, rtol=1e-6)
    second = instance.predict_labels(image)
    assert not np.shares_memory(first, second)


def test_hash_mismatch_is_rejected_before_model_loading(tmp_path, monkeypatch):
    path = tmp_path / 'bad.onnx'
    path.write_bytes(b'corrupt')
    def unexpected_load(*args):
        raise AssertionError('Unverified graph must not be loaded')
    monkeypatch.setattr(cv2.dnn, 'readNetFromONNX', unexpected_load)
    with pytest.raises(ValueError, match='SHA256'):
        face_parser.FaceParser(path, '0' * 64)


def test_unknown_backend_does_not_silently_use_traditional():
    with pytest.raises(ValueError, match='backend'):
        detect_skin(np.zeros((8, 8, 3), np.uint8), {'backend': 'typo'})


@pytest.mark.parametrize('value', ['true', 1, None])
def test_include_nose_must_be_boolean(value):
    with pytest.raises(ValueError, match='include_nose'):
        face_parser.detect_face_skin(np.zeros((8, 8, 3), np.uint8), {'include_nose': value})


def test_missing_model_is_explicit_and_download_is_not_automatic(tmp_path):
    with pytest.raises(FileNotFoundError, match='fetch_face_parser'):
        face_parser.load_parser({'model_path': str(tmp_path / 'missing.onnx')})
