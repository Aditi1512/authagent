from types import SimpleNamespace

from authagent.llm import LLMClient


class FakeAPI:
    """Mimics Groq: JSON mode fails validation when a reasoning model returns nothing."""

    def __init__(self, replies):
        self.replies, self.calls = list(replies), []
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self.create))

    def create(self, **kw):
        self.calls.append(kw)
        r = self.replies.pop(0)
        if isinstance(r, Exception):
            raise r
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=r))],
                               usage=SimpleNamespace(prompt_tokens=10, completion_tokens=5))


def client(tmp_path, api, **kw):
    c = LLMClient(model="m", base_url="http://x", api_key="k", cache_path=tmp_path / "c.jsonl", **kw)
    c._client = api
    return c


def test_json_validate_failed_retries_without_json_mode(tmp_path, monkeypatch):
    monkeypatch.setenv("LLM_REASONING_EFFORT", "low")
    err = Exception("Error code: 400 - {'code': 'json_validate_failed', 'failed_generation': ''}")
    api = FakeAPI([err, 'Sure: {"tool": "finish", "args": {}}'])
    c = client(tmp_path, api, json_mode=True)
    r = c.chat([{"role": "user", "content": "hi"}], purpose="agent")
    assert '"finish"' in r.text
    assert "response_format" in api.calls[0] and "response_format" not in api.calls[1]
    assert api.calls[0]["extra_body"] == {"reasoning_effort": "low"} and api.calls[0]["max_tokens"] == 4000


def test_empty_reply_is_not_cached(tmp_path):
    api = FakeAPI(["", '{"tool": "finish"}'])
    c = client(tmp_path, api, json_mode=False)
    msgs = [{"role": "user", "content": "hi"}]
    assert c.chat(msgs).text == ""
    assert c.chat(msgs).text == '{"tool": "finish"}'  # asked again, not served from cache
    assert c.chat(msgs).cached


class FakeBadRequest(Exception):
    def __init__(self, gen):
        super().__init__("Error code: 400 - json_validate_failed")
        self.body = {"error": {"code": "json_validate_failed", "failed_generation": gen}}


def test_two_actions_in_one_reply_are_salvaged_without_another_call(tmp_path):
    gen = '{"tool":"evaluate_rule","args":{"criterion_id":"C2"}}{"tool":"record_decision","args":{}}'
    api = FakeAPI([FakeBadRequest(gen)])
    c = client(tmp_path, api, json_mode=True)
    r = c.chat([{"role": "user", "content": "hi"}], purpose="agent")
    assert '"evaluate_rule"' in r.text and len(api.calls) == 1
