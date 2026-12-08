"""Cache configuration checks without a browser or a model process."""
import json
import re
import sys
from pathlib import Path

import pytest
from starlette.requests import Request
from starlette.responses import Response

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import main


def home(app):
    return next(route for route in app.routes if getattr(route, 'path', None) == '/').endpoint()


def test_asset_version_changes_with_content(tmp_path, monkeypatch):
    config = json.loads((main.BASE_DIR / 'config.json').read_text())
    web = tmp_path / 'web'
    web.mkdir()
    for name in ['index.html', 'app.js', 'style.css']:
        (web / name).write_bytes((main.BASE_DIR / 'web' / name).read_bytes())
    monkeypatch.setattr(main, 'BASE_DIR', tmp_path)
    original = home(main.create_app(config)).body.decode()
    for filename in ['app.js', 'style.css']:
        with (web / filename).open('a') as file:
            file.write('\n/* changed */\n')
        updated = home(main.create_app(config)).body.decode()
        assert re.findall(r'\?v=([a-f0-9]{16})', original) != re.findall(r'\?v=([a-f0-9]{16})', updated)
        assert '__ASSET_VERSION__' not in updated
        original = updated


@pytest.mark.parametrize('path,status', [('/',200), ('/static/app.js',200), ('/static/style.css',304)])
def test_web_cache_policy(path, status):
    app = main.create_app()
    dispatch = app.user_middleware[0].kwargs['dispatch']
    request = Request({'type':'http', 'path':path, 'headers':[], 'query_string':b'', 'scheme':'http'})

    async def next_response(request):
        return Response(status_code=status)

    # Both awaits resolve immediately; no loop/socket is needed for this unit check.
    coroutine = dispatch(request, next_response)
    with pytest.raises(StopIteration) as result:
        coroutine.send(None)
    assert result.value.value.headers['cache-control'] == 'no-store'
