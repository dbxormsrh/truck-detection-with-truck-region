import json
import base64
import re
import sys
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import main
from core import detector
from core.service import create_policy, DetectionService
from test_service import Tensor


class Model:
    names = dict(enumerate(['cargo', 'cargo_type', 'dump_type', 'van_type', 'special purpose', 'special equipment']))

    def __init__(self, outcomes):
        self.outcomes = iter(outcomes)
        self.calls = []

    def predict(self, source, **kwargs):
        self.calls.append((source.copy(), kwargs))
        ids = next(self.outcomes)
        class Boxes:
            xyxy = Tensor([[2,3,15,17]] * len(ids))
            conf = Tensor([.9] * len(ids))
            cls = Tensor(ids)
            def __len__(self): return len(ids)
        return [SimpleNamespace(boxes=Boxes(), names=self.names)]


@pytest.fixture
def config(tmp_path):
    cfg = json.loads((Path(main.BASE_DIR) / 'config.json').read_text())
    cfg.update(mask_root=str(tmp_path / 'missing'), model_path='unused.pt')
    cfg['server'].update(max_upload_mb=1, max_image_pixels=10000)
    return cfg


@pytest.fixture
def image():
    return np.full((24,32,3), 175, np.uint8)


def post(client, image, endpoint='/detect', **data):
    raw = cv2.imencode('.png', image)[1].tobytes()
    return client.post(endpoint, files={'image': ('image.png', raw, 'image/png')}, data=data)


def add_mask(config, mask):
    path = Path(config['mask_root']) / 'IC252_Lane3'
    path.mkdir(parents=True, exist_ok=True)
    np.save(path / 'truck_region.npy', mask)


@pytest.mark.parametrize('fields', [{}, {'use_truck_region':'false'}, {'ic':'bad','lane':'bad'}, {'ic':252,'lane':3}])
def test_disabled_missing_masks(config, image, fields, monkeypatch):
    model = Model([[]])
    def forbidden(*args): raise AssertionError('Mask must not be queried')
    monkeypatch.setattr(detector.MaskStore, 'get', forbidden)
    with TestClient(main.create_app(config, lambda _:model)) as client:
        assert client.get('/cameras').json() == {'cameras': []}
        result = post(client, image, **fields)
        assert result.status_code == 200, result.text
        body = result.json()
        assert body['ic'] is None and body['lane'] is None
        assert body['redetection'] is None and body['truck_region_image'] is None
        assert body['redetection_attempted'] is False
        assert len(model.calls) == 1
        assert np.array_equal(model.calls[0][0], image)
        assert set(body) == {'ic','lane','baseline','redetection_attempted','truck_region_image','redetection','detected','detections','original_image','image_width','image_height','processing_time_ms'}


@pytest.mark.parametrize('endpoint', ['/detect','/is_non_overload'])
@pytest.mark.parametrize('fields', [{}, {'ic':'252'}, {'ic':'bad','lane':'3'}, {'ic':'2.5','lane':'3'}])
def test_required_camera(config, image, endpoint, fields):
    model = Model([])
    with TestClient(main.create_app(config, lambda _:model)) as client:
        assert post(client, image, endpoint, use_truck_region='true', **fields).status_code == 422
    assert not model.calls


@pytest.mark.parametrize('ids,expected', [([1], True), ([2,4,5], True), ([1,0], False), ([3], False), ([1,3], False), ([0], False), ([], False)])
def test_classification_response(config, image, ids, expected):
    model = Model([ids])
    with TestClient(main.create_app(config, lambda _:model)) as client:
        response = post(client, image, '/is_non_overload', policy='untrusted', production_policy='untrusted')
        assert response.status_code == 200, response.text
        body = response.json()
        assert body['is_non_overload'] is expected
        assert body['detected'] is bool(ids)
        assert [d['class_id'] for d in body['detections']] == ids
        assert body['baseline']['detections'] == body['detections']
        assert body['ic'] is None and body['lane'] is None
        assert body['redetection'] is None and body['truck_region_image'] is None
        preview = cv2.imdecode(np.frombuffer(base64.b64decode(body['original_image']), np.uint8), cv2.IMREAD_COLOR)
        assert preview.shape == image.shape
        schema = client.get('/openapi.json').json()
        ref = schema['paths']['/is_non_overload']['post']['requestBody']['content']['multipart/form-data']['schema']['$ref'].split('/')[-1]
        assert 'policy' not in schema['components']['schemas'][ref]['properties']
    assert len(model.calls) == 1


@pytest.mark.parametrize('outcomes,expected,count', [([[],[1]],True,2), ([[],[0,1]],False,2), ([[],[]],False,2), ([[0]],False,1), ([[3]],False,1)])
def test_classification_retry(config, image, outcomes, expected, count):
    mask = np.zeros(image.shape[:2], bool); mask[4:20,5:25] = True
    add_mask(config, mask)
    model = Model(outcomes)
    with TestClient(main.create_app(config, lambda _:model)) as client:
        response = post(client, image, '/is_non_overload', use_truck_region='true', ic=252, lane=3)
        assert response.status_code == 200, response.text
        body = response.json()
        assert body['is_non_overload'] is expected
        assert body['ic'] == 252 and body['lane'] == 3
        assert body['redetection_attempted'] is (count == 2)
        assert [d['class_id'] for d in body['detections']] == outcomes[-1]
    assert len(model.calls) == count
    if count == 2:
        masked = image.copy(); masked[~mask] = 0
        assert np.array_equal(model.calls[1][0], masked)
        preview = cv2.imdecode(np.frombuffer(base64.b64decode(body['truck_region_image']), np.uint8), cv2.IMREAD_COLOR)
        assert np.array_equal(preview, masked)
        assert body['redetection']['detections'] == body['detections']


@pytest.mark.parametrize('mask', [np.zeros((24,32), bool), np.ones((24,32), np.uint8), np.ones((24,32,1), bool), np.ones((12,16), bool)])
def test_invalid_mask_is_optional(config, image, mask):
    add_mask(config, mask)
    model = Model([[1]])
    with TestClient(main.create_app(config, lambda _:model)) as client:
        assert post(client, image).status_code == 200
        assert post(client, image, use_truck_region='true', ic=252, lane=3).status_code == 422
    assert len(model.calls) == 1


@pytest.mark.parametrize('endpoint', ['/detect','/is_non_overload'])
def test_invalid_requests(config, image, endpoint):
    model = Model([])
    with TestClient(main.create_app(config, lambda _:model)) as client:
        assert post(client, image, endpoint, use_truck_region='true', ic=252, lane=3).status_code == 404
        assert post(client, image, endpoint, use_truck_region='nonsense').status_code == 422
        assert client.post(endpoint).status_code == 422
        for raw, code in [(b'',400), (b'invalid',400), (b'x'*(1024*1024+1),413)]:
            assert client.post(endpoint, files={'image':('image.png',raw,'image/png')}).status_code == code
        assert post(client, np.zeros((101,100,3),np.uint8), endpoint).status_code == 413
    assert not model.calls


def test_static_and_schema(config):
    with TestClient(main.create_app(config, lambda _:Model([]))) as client:
        for route in ['/', '/docs','/static/app.js','/static/style.css']:
            assert client.get(route).status_code == 200
        assert 'id="use-truck-region"' in client.get('/').text
        page = client.get('/')
        assert page.headers['cache-control'] == 'no-store'
        assert '__ASSET_VERSION__' not in page.text
        urls = re.findall(r'(\/static\/(?:app.js|style.css)\?v=[a-f0-9]{16})', page.text)
        assert len(urls) == 2
        for url in urls + ['/static/app.js', '/static/style.css']:
            asset = client.get(url)
            assert asset.status_code == 200
            assert asset.headers['cache-control'] == 'no-store'
            cached = client.get(url, headers={'If-None-Match': asset.headers['etag']})
            assert cached.headers['cache-control'] == 'no-store'
        assert client.get('/', headers={'If-Modified-Since': 'Wed, 01 Jan 2031 00:00:00 GMT'}).status_code == 200
        schema = client.get('/openapi.json').json()
        assert not any(path.startswith('/test') for path in schema['paths'])
        response = schema['paths']['/is_non_overload']['post']['responses']['200']['content']['application/json']['schema']
        props = schema['components']['schemas'][response['$ref'].split('/')[-1]]['properties']
        assert props['is_non_overload']['type'] == 'boolean'
        assert 'baseline' in props and 'original_image' in props
        for path in ['/detect','/is_non_overload']:
            ref = schema['paths'][path]['post']['requestBody']['content']['multipart/form-data']['schema']['$ref'].split('/')[-1]
            body = schema['components']['schemas'][ref]
            assert body['required'] == ['image']
            assert body['properties']['use_truck_region']['default'] is False
            assert body['properties']['ic']['anyOf'] == [{'type':'integer'}, {'type':'null'}]


def test_startup_rejects_model_names(config):
    model = Model([]); model.names = {0:'wrong'}
    with pytest.raises(ValueError, match='model.names'):
        with TestClient(main.create_app(config, lambda _:model)):
            pass


def test_local_config_priority(tmp_path, monkeypatch):
    monkeypatch.setattr(main, 'BASE_DIR', tmp_path)
    (tmp_path / 'config.json').write_text('{"source":"base"}')
    assert main.load_config()['source'] == 'base'
    (tmp_path / 'config.local.json').write_text('{"source":"local"}')
    assert main.load_config() == {'source':'local'}


def test_core_and_compatibility(config, image, monkeypatch):
    from detector import TruckDetector as LegacyDetector
    assert LegacyDetector is detector.TruckDetector
    model = Model([[5]])
    service = DetectionService(detector.TruckDetector(model, {}), None, create_policy(config))
    def forbidden(*args): raise AssertionError('Core boolean helper must skip encoding')
    monkeypatch.setattr(detector, 'encode_image', forbidden)
    assert service.is_non_overload(image) is True


@pytest.mark.parametrize('raw', [b'', b'not numpy'])
def test_unreadable_mask_does_not_block_baseline(config, image, raw):
    add_mask(config, np.ones(image.shape[:2], bool))
    path = Path(config['mask_root']) / 'IC252_Lane3' / 'truck_region.npy'
    path.write_bytes(raw)
    with TestClient(main.create_app(config, lambda _:Model([[1]]))) as client:
        assert post(client, image).status_code == 200
        assert post(client, image, use_truck_region='true', ic=252, lane=3).status_code == 422


def test_duplicate_mask_only_rejected_when_used(config, image):
    add_mask(config, np.ones(image.shape[:2], bool))
    duplicate = Path(config['mask_root']) / 'IC0252_Lane3'
    duplicate.mkdir()
    np.save(duplicate / 'truck_region.npy', np.ones(image.shape[:2], bool))
    with TestClient(main.create_app(config, lambda _:Model([[1]]))) as client:
        assert post(client, image).status_code == 200
        assert post(client, image, use_truck_region='true', ic=252, lane=3).status_code == 422


def test_policy_configuration_is_snapshotted(config, image):
    app = main.create_app(config, lambda _:Model([[1]]))
    config['non_overload']['policies']['class_based']['required_any_class_ids'] = [2]
    with TestClient(app) as client:
        assert post(client, image, '/is_non_overload?policy=other', policy='other').json()['is_non_overload'] is True
