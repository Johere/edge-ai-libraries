import asyncio
from unittest.mock import MagicMock, patch

import pytest
from fastapi import HTTPException

from video_analyzer.core import summarizer as summarizer_module
from video_analyzer.core.summarizer import VideoSummarizer, plan_group_size
from video_analyzer.model_serving import openai_llm
from video_analyzer.model_serving.openai_llm import ASSUMED_CONTEXT_LEN, CONTEXT_EXCEEDED, LLM, REJECTED_PREFIX


class FakeLLM:
    """Text model with a fixed context: 4 chars per token, answers of a fixed length."""
    context = 4096
    reject_first = 0            # reject this many calls whose prompt is longer than `reject_above` chars
    reject_above = 0

    def __init__(self, **kwargs):
        self.prompts = []

    def context_len(self):
        return self.context, "env"

    def check_served(self):
        pass

    async def count_tokens(self, text):
        return len(text) // 4 + 1

    count_tokens_many = LLM.count_tokens_many

    async def async_infer(self, prompt):
        self.prompts.append(prompt)
        if FakeLLM.reject_first and len(prompt) > FakeLLM.reject_above:
            FakeLLM.reject_first -= 1
            return f"{REJECTED_PREFIX} (HTTP 400): {CONTEXT_EXCEEDED}"
        return "s" * 400

    def get_token_usage(self):
        return {}


def _srt(n, words=40):
    text = " ".join(["word"] * words)
    return "\n".join(f"{i + 1}\n00:{i // 60:02d}:{i % 60:02d},000 --> 00:{i // 60:02d}:{i % 60:02d},900\n{text}\n"
                     for i in range(n))


def _run(n_chunks, context=4096, words=40, **kwargs):
    FakeLLM.context = context
    with patch.object(summarizer_module, "LLM", FakeLLM), patch.object(summarizer_module, "VLM", MagicMock()):
        s = VideoSummarizer(video_path="none", video_subtitles={"text": _srt(n_chunks, words)},
                            vlm_model_name="v", llm_model_name="l", vlm_base_url="http://x/v1",
                            llm_base_url="http://x/v1", method="SIMPLE", **kwargs)
        _, response = asyncio.run(s.summarize())
    return s, response


@pytest.fixture(autouse=True)
def _reset_fake():
    FakeLLM.reject_first = 0
    yield
    FakeLLM.reject_first = 0


def test_plan_group_size():
    assert plan_group_size([10] * 10, 1000) == 5            # at least two groups
    assert plan_group_size([10] * 10, 40) == 4              # 3 groups of 4, 4, 2
    assert plan_group_size([10] * 10, 50) == 5              # 2 groups of 5
    assert plan_group_size([10] * 9, 60) == 5               # 2 groups, balanced 5 + 4 rather than 6 + 3
    assert plan_group_size([100, 10, 10, 10], 110) == 2     # [100, 10] [10, 10]
    assert plan_group_size([100, 100], 150) is None         # no two items fit
    assert plan_group_size([10] * 4, 0) is None


def test_auto_single_subtitle_still_summarized():
    # caption-only chunks take no inference: one subtitle still gets the global summary
    s, response = _run(1)
    assert (response["levels"], response["level_sizes"]) == (2, [1, -1])
    assert len(s.llm.prompts) == 1


def test_auto_many_subtitles():
    # level 0 carries each subtitle twice (as the chunk text and as its subtitle); grouping removes the copy
    s, response = _run(400, context=32768)
    assert response["levels"] >= 3
    assert all(len(p) // 4 + 1 + 512 <= 32768 for p in s.llm.prompts)


def test_auto_two_levels_when_all_fit():
    s, response = _run(5)
    assert (response["levels"], response["level_sizes"]) == (2, [1, -1])
    assert len(s.llm.prompts) == 1


def test_auto_groups_when_context_is_small():
    s, response = _run(80, context=2800, words=4)
    assert response["levels"] >= 3
    assert response["level_sizes"][0] == 1 and response["level_sizes"][-1] == -1
    # every prompt fits the context with the answer
    assert all(len(p) // 4 + 1 + 512 <= 2800 for p in s.llm.prompts)
    expected_calls = 1 + sum(len(s.chunklist_dict[lv]) for lv in range(1, s.rootLevel))
    assert len(s.llm.prompts) == expected_calls

    # the reported structure replayed as explicit levels gives the same chunks
    replay, replay_response = _run(80, context=2800, words=4, levels=response["levels"], level_sizes=response["level_sizes"])
    assert replay_response["levels"] == response["levels"]
    for lv in range(1, s.rootLevel + 1):
        assert ([(c.time_st, c.time_end) for c in replay.chunklist_dict[lv]]
                == [(c.time_st, c.time_end) for c in s.chunklist_dict[lv]])


def test_auto_replans_a_rejected_global_summary():
    FakeLLM.reject_first, FakeLLM.reject_above = 1, 3000
    s, response = _run(12, context=8192)
    assert response["levels"] == 3
    assert not s.rootChunk.desc.startswith("Error")


def test_auto_context_too_small():
    with pytest.raises(HTTPException) as e:
        _run(6, context=900, global_with_subtitles=False)
    assert e.value.status_code == 400


def test_auto_ignores_level_sizes():
    _, response = _run(5, level_sizes=[1, 6, -1])
    assert response["level_sizes"] == [1, -1]


def test_explicit_levels_unchanged():
    s, response = _run(13, levels=3, level_sizes=[1, 6, -1])
    assert (response["levels"], response["level_sizes"]) == (3, [1, 6, -1])
    assert [len(c.chunk_list) for c in s.chunklist_dict[1]] == [6, 6, 1]


def test_context_len_sources(monkeypatch):
    openai_llm._context_len_cache.clear()
    llm = LLM(model_name="m", api_key="k", base_url="http://127.0.0.1:9/v1")
    monkeypatch.setattr(openai_llm.settings, "MODEL_SERVING_CONTEXT_LEN", 12345)
    assert llm.context_len() == (12345, "env")

    monkeypatch.setattr(openai_llm.settings, "MODEL_SERVING_CONTEXT_LEN", 0)
    model = MagicMock(id="m", max_model_len=65536)
    with patch.object(llm.client.models, "list", return_value=MagicMock(data=[model])):
        assert llm.context_len() == (65536, "server")

    openai_llm._context_len_cache.clear()
    with patch.object(llm.client.models, "list", side_effect=ConnectionError()):
        assert llm.context_len() == (ASSUMED_CONTEXT_LEN, "assumed")
    openai_llm._context_len_cache.clear()


def test_auto_long_subtitles_rejected_before_inference():
    # 400 subtitles of ~50 tokens: ~20k tokens, over 80% of the context
    calls = []
    with patch.object(FakeLLM, "async_infer", lambda self, prompt: calls.append(prompt)):
        with pytest.raises(HTTPException) as e:
            _run(400, context=16384)
    assert e.value.status_code == 413 and "global_with_subtitles" in e.value.detail["details"]
    assert calls == []


def test_auto_global_without_subtitles():
    s, response = _run(400, context=16384, global_with_subtitles=False)
    assert s.rootLevel in s._levels_without_subtitles
    assert all(len(p) // 4 + 1 + 512 <= 16384 for p in s.llm.prompts)
    assert "word word" not in s.llm.prompts[-1]            # the global prompt has summaries only


def test_explicit_levels_global_without_subtitles():
    s, _ = _run(13, levels=3, level_sizes=[1, 6, -1], global_with_subtitles=False)
    assert s._levels_without_subtitles == {2}
    assert "word word" in s.llm.prompts[0] and "word word" not in s.llm.prompts[-1]


def test_global_with_subtitles_must_be_bool():
    with pytest.raises(HTTPException) as e:
        _run(5, global_with_subtitles="no")
    assert e.value.status_code == 400
