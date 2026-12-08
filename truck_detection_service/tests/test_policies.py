import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from core.policies import ClassBasedPolicy, PolicyRegistry, default_registry
from core.service import create_policy, validate_model_classes, configured_classes


@pytest.fixture
def config():
    return json.loads((Path(__file__).resolve().parents[1] / 'config.json').read_text())


@pytest.mark.parametrize('ids,expected', [([1], True), ([2], True), ([4], True), ([5], True),
    ([1,2,4,5], True), ([1,0], False), ([3], False), ([1,3], False), ([0], False), ([], False)])
def test_class_policy(config, ids, expected):
    assert create_policy(config).evaluate([{'class_id': i, 'confidence': .9, 'bbox': [1,2,3,4]} for i in ids]) is expected


def test_registry(config):
    registry = PolicyRegistry()
    registry.register('custom', ClassBasedPolicy)
    assert registry.names() == ('custom',)
    assert isinstance(registry.create('custom', config['non_overload']['policies']['class_based']), ClassBasedPolicy)
    with pytest.raises(ValueError, match='duplicate'):
        registry.register('custom', ClassBasedPolicy)
    with pytest.raises(ValueError, match='implement'):
        registry.register('invalid', object)
    with pytest.raises(ValueError, match='Unknown'):
        registry.create('missing', {})
    assert default_registry().names() == ('class_based',)


@pytest.mark.parametrize('key,value', [('required_any_class_ids', []), ('excluded_class_ids', [True]),
    ('excluded_class_ids', [-1]), ('excluded_class_ids', [0,0]), ('excluded_class_ids', ['0']),
    ('excluded_class_ids', [1]), ('excluded_class_ids', [9]), ('required_any_class_ids', None)])
def test_invalid_policy(config, key, value):
    config['non_overload']['policies']['class_based'][key] = value
    with pytest.raises(ValueError):
        create_policy(config)


@pytest.mark.parametrize('classes', [[1,2,3,4,5], [0,1,2,4,5], [], [0,1,2,3,4,5,9], ['0'], [True]])
def test_class_filter_rejected(config, classes):
    config['inference']['classes'] = classes
    with pytest.raises(ValueError):
        create_policy(config)


def test_all_classes_allowed(config):
    config['inference']['classes'] = list(range(6))
    assert create_policy(config).required_class_ids == set(range(6))


@pytest.mark.parametrize('names', [{}, {'x': 'cargo'}, {'01': 'cargo'}, {'0': ''}, {'1': 'cargo'}, {'0': 'a', '1': 'a'}, []])
def test_bad_mapping(config, names):
    config['model_classes'] = names
    with pytest.raises(ValueError):
        configured_classes(config)


def test_model_mapping(config):
    names = configured_classes(config)
    validate_model_classes(SimpleNamespace(names=names), config)
    validate_model_classes(SimpleNamespace(names=list(names.values())), config)
    with pytest.raises(ValueError, match='model.names'):
        validate_model_classes(SimpleNamespace(names={0: 'wrong'}), config)
    with pytest.raises(ValueError):
        validate_model_classes(SimpleNamespace(), config)


@pytest.mark.parametrize('settings', [None, {}, {'production_policy':'missing', 'policies':{}},
    {'production_policy':'unknown', 'policies':{'unknown':{}}},
    {'production_policy':'class_based','policies':{'class_based':None}}])
def test_invalid_policy_selection(config, settings):
    config['non_overload'] = settings
    with pytest.raises(ValueError):
        create_policy(config)
