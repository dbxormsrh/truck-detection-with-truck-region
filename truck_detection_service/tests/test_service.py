import base64
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from main import create_app


class Tensor:
    def __init__(self, value): self.value = np.asarray(value)
    def cpu(self): return self
    def numpy(self): return self.value


class Boxes:
    def __init__(self, found):
        self.xyxy = Tensor([[2, 3, 15, 17]] if found else np.empty((0, 4)))
        self.conf = Tensor([0.9] if found else [])
        self.cls = Tensor([1] if found else [])
    def __len__(self): return len(self.conf.value)


class FakeModel:
    names = dict(enumerate(['cargo', 'cargo_type', 'dump_type', 'van_type', 'special purpose', 'special equipment']))
    def __init__(self, outcomes): self.outcomes = iter(outcomes); self.calls = []
    def predict(self, source, **kwargs):
        self.calls.append(source.copy())
        return [SimpleNamespace(boxes=Boxes(next(self.outcomes)), names={1: 'cargo_type'})]


@pytest.fixture
def setup(tmp_path):
    mask = np.zeros((24, 32), bool); mask[4:20, 5:25] = True
    for name in ['IC252_Lane1','IC252_Lane3','IC253_Lane2']:
        folder=tmp_path / name; folder.mkdir(); np.save(folder / 'truck_region.npy', mask)
    config={'mask_root':str(tmp_path),'model_path':'unused.pt','inference':{'conf':0.25,'classes':None},'server':{'max_upload_mb':1,'max_image_pixels':10000}}
    defaults = json.loads((Path(__file__).resolve().parents[1] / 'config.json').read_text())
    config.update({key: defaults[key] for key in ('model_classes', 'non_overload')})
    img=np.full((24,32,3), 175, np.uint8)
    return config, mask, img


def post(client, image, ic=252, lane=3):
    data=cv2.imencode('.png',image)[1].tobytes()
    return client.post('/detect',files={'image':('test.png',data,'image/png')},data={'ic':ic,'lane':lane,'use_truck_region':'true'})


@pytest.mark.parametrize('outcomes,detected,attempted', [([True],True,False),([False,True],True,True),([False,False],False,True)])
def test_detection_paths(setup,outcomes,detected,attempted):
    config, mask, img=setup
    model=FakeModel(outcomes)
    with TestClient(create_app(config,lambda _:model)) as client:
        response=post(client,img)
        assert response.status_code==200,response.text
        data=response.json()
        assert data['detected']==detected
        assert data['redetection_attempted']==attempted
        assert len(model.calls)==(2 if attempted else 1)
        assert np.array_equal(model.calls[0],img)
        assert data['baseline']['detected']==outcomes[0]
        if attempted:
            expected=img.copy();expected[~mask]=0
            assert np.array_equal(model.calls[1],expected)
            decoded=cv2.imdecode(np.frombuffer(base64.b64decode(data['truck_region_image']),np.uint8),cv2.IMREAD_COLOR)
            assert np.array_equal(decoded,expected)
            assert data['redetection']['detected']==outcomes[-1]
        else:
            assert data['redetection'] is None and data['truck_region_image'] is None
        if detected:
            assert data['detections'][0]['bbox']==[2,3,15,17]
            assert data['detections'][0]['class_name']=='cargo_type'
        else: assert data['detections']==[]


def test_endpoints_and_validation(setup):
    config,mask,img=setup
    model=FakeModel([])
    with TestClient(create_app(config,lambda _:model)) as client:
        assert 'Truck Detection System' in client.get('/').text
        assert client.get('/static/app.js').status_code==200
        assert client.get('/docs').status_code==200
        assert client.get('/cameras').json()['cameras']==[{'ic':252,'lane':1},{'ic':252,'lane':3},{'ic':253,'lane':2}]
        assert post(client,img,lane=9).status_code==404
        assert post(client,img[:12]).status_code==422
        assert client.post('/detect',files={'image':('invalid.jpg',b'not an image','image/jpeg')},data={'ic':252,'lane':3}).status_code==400
        assert client.post('/detect',files={'image':('large.jpg',b'x'*(1024*1024+1),'image/jpeg')},data={'ic':252,'lane':3}).status_code==413
        assert model.calls==[]
