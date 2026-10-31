import io

from scripts.gemini_sft_eval import Token


def test_cloud_metadata_token_is_cached_without_cli(monkeypatch):
    import scripts.gemini_sft_eval as module

    requests = []

    def respond(request, **kwargs):
        requests.append(request)
        return io.BytesIO(b'{"access_token":"synthetic-token"}')

    monkeypatch.setattr(module.urllib.request, "urlopen", respond)
    token = Token("metadata")
    assert token.get() == token.get() == "synthetic-token"
    assert len(requests) == 1
    assert requests[0].get_header("Metadata-flavor") == "Google"
