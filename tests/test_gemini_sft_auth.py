import io

import pytest

from scripts.gemini_sft_eval import Token, verify_access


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


def test_preflight_checks_greedy_and_sample_modes(monkeypatch):
    import scripts.gemini_sft_eval as module

    calls = []

    def respond(model, example, config, token, tries):
        calls.append((config, tries))
        return {"candidates": [{"content": {"parts": [{"text": "10 -20"}]}}]}

    monkeypatch.setattr(module, "call", respond)
    verify_access("synthetic-model", {}, Token("metadata"), 8)
    assert [config["candidateCount"] for config, _ in calls] == [1, 8]
    assert all(tries == 1 for _, tries in calls)


@pytest.mark.parametrize("response", [{"error": 403}, {"candidates": []}])
def test_preflight_rejects_permission_and_format_failures(monkeypatch, response):
    import scripts.gemini_sft_eval as module

    monkeypatch.setattr(module, "call", lambda *args, **kwargs: response)
    with pytest.raises(RuntimeError, match="greedy preflight failed"):
        verify_access("synthetic-model", {}, Token("metadata"), 8)


def test_preflight_cli_does_not_write_evaluation_receipts(monkeypatch, tmp_path):
    import sys

    import scripts.gemini_sft_eval as module

    (tmp_path / "eval.jsonl").write_text('{}\n')
    monkeypatch.setattr(module, "verify_access", lambda *args: None)
    monkeypatch.setattr(sys, "argv", ["gemini_sft_eval.py", str(tmp_path), "--preflight",
                                    "--tag", "tuned", "--model", "synthetic-model", "--auth", "metadata"])
    module.main()
    assert [path.name for path in tmp_path.iterdir()] == ["eval.jsonl"]
