"""SpecStream 搜索后端的离线单测（mock httpx，不发真实请求）。

从仓库根目录运行：
uv run python -m unittest discover -s experiments/search-r1 -p "test_*.py"
"""

import argparse
import os
import unittest
from unittest import mock

import httpx

import search
from search import (
    SPECSTREAM_SEARCH_ENDPOINT,
    SpecStreamSearchClient,
    create_search_client,
)


def ok_response(payload: dict) -> httpx.Response:
    request = httpx.Request("POST", SPECSTREAM_SEARCH_ENDPOINT)
    return httpx.Response(200, json=payload, request=request)


def error_response(
    status: int,
    payload: dict | None = None,
    headers: dict[str, str] | None = None,
) -> httpx.Response:
    request = httpx.Request("POST", SPECSTREAM_SEARCH_ENDPOINT)
    if payload is None:
        return httpx.Response(status, headers=headers or {}, request=request)
    return httpx.Response(status, json=payload, headers=headers or {}, request=request)


SOURCES = {
    "data": {
        "request_id": "req_test",
        "query": "who wrote Beloved",
        "took_ms": 412,
        "price_usd": 0.001,
        "sources": [
            {
                "url": "https://en.wikipedia.org/wiki/Beloved_(novel)",
                "title": "Beloved (novel)",
                "snippet": "Beloved is a 1987 novel by Toni Morrison. " + "x" * 2000,
                "site": "en.wikipedia.org",
                "published": None,
                "highlights": [],
            },
            {
                "url": "https://example.com/morrison",
                "title": "Toni Morrison",
                "snippet": "",
                "highlights": ["Toni Morrison wrote Beloved.", "It won a Pulitzer."],
            },
            {"title": "No URL", "snippet": "dropped because it has no url"},
            {"url": "https://example.com/empty", "title": "Empty", "snippet": ""},
        ],
    }
}


class SpecStreamClientTest(unittest.TestCase):
    def setUp(self) -> None:
        patcher = mock.patch.dict(os.environ, {"SPECSTREAM_API_KEY": ""})
        patcher.start()
        self.addCleanup(patcher.stop)
        self.sleep = mock.patch.object(search.time, "sleep").start()
        self.addCleanup(mock.patch.stopall)

    def client(self, **kwargs) -> SpecStreamSearchClient:
        kwargs.setdefault("api_key", "ss_test")
        kwargs.setdefault("count", 5)
        return SpecStreamSearchClient(**kwargs)

    def test_missing_key_raises_without_request(self) -> None:
        with mock.patch.object(search.httpx, "post") as post:
            with self.assertRaisesRegex(ValueError, "SPECSTREAM_API_KEY"):
                SpecStreamSearchClient()
        post.assert_not_called()

    def test_request_shape_and_auth_header(self) -> None:
        with mock.patch.dict(os.environ, {"SPECSTREAM_API_KEY": " ss_env "}):
            client = SpecStreamSearchClient()
        with mock.patch.object(
            search.httpx, "post", return_value=ok_response(SOURCES)
        ) as post:
            client.search("  who wrote Beloved ")
        self.assertEqual(post.call_args.args[0], SPECSTREAM_SEARCH_ENDPOINT)
        self.assertEqual(
            post.call_args.kwargs["headers"], {"Authorization": "Bearer ss_env"}
        )
        self.assertEqual(
            post.call_args.kwargs["json"],
            {"q": "who wrote Beloved", "num": 3, "speed": "fast"},
        )
        self.assertNotIn("ss_env", repr(client))

    def test_data_envelope_is_parsed(self) -> None:
        with mock.patch.object(search.httpx, "post", return_value=ok_response(SOURCES)):
            client = self.client()
            result = client.search("who wrote Beloved")
        self.assertTrue(result.ok)
        self.assertEqual(len(result.items), 2)
        first, second = result.items
        self.assertEqual(first.title, "Beloved (novel)")
        self.assertEqual(len(first.content), search.SPECSTREAM_MAX_CONTENT_CHARS)
        self.assertEqual(first.source, "en.wikipedia.org")
        self.assertEqual(first.url, "https://en.wikipedia.org/wiki/Beloved_(novel)")
        # 没有 snippet 时拼接 highlights，没有 site 时用 URL 的域名。
        self.assertEqual(
            second.content, "Toni Morrison wrote Beloved. It won a Pulitzer."
        )
        self.assertEqual(second.source, "example.com")
        self.assertEqual(client.stats.billable_requests, 1)
        self.assertEqual(client.stats.result_count, 2)

    def test_missing_envelope_is_invalid_response(self) -> None:
        payload = {"sources": SOURCES["data"]["sources"]}
        with mock.patch.object(search.httpx, "post", return_value=ok_response(payload)):
            result = self.client().search("q")
        self.assertFalse(result.ok)
        self.assertEqual(result.error, "invalid search response")

    def test_http_error_surfaces_error_message(self) -> None:
        body = {"error": {"code": "unauthorized", "message": "Invalid API key"}}
        with mock.patch.object(
            search.httpx, "post", return_value=error_response(401, body)
        ) as post:
            result = self.client().search("q")
        self.assertFalse(result.ok)
        self.assertEqual(result.status, 401)
        self.assertEqual(result.error, "HTTP 401: Invalid API key")
        self.assertEqual(post.call_count, 1)

    def test_http_error_without_body_uses_status(self) -> None:
        with mock.patch.object(
            search.httpx, "post", return_value=error_response(503)
        ) as post:
            result = self.client(max_retries=2).search("q")
        self.assertFalse(result.ok)
        self.assertEqual(result.error, "HTTP 503")
        self.assertEqual(post.call_count, 3)
        self.assertEqual([c.args[0] for c in self.sleep.call_args_list], [1.0, 2.0])

    def test_429_retries_after_short_retry_after(self) -> None:
        responses = [
            error_response(429, {"error": {"message": "slow down"}}, {"Retry-After": "2"}),
            ok_response(SOURCES),
        ]
        with mock.patch.object(search.httpx, "post", side_effect=responses):
            client = self.client()
            result = client.search("q")
        self.assertTrue(result.ok)
        self.sleep.assert_any_call(2.0)
        self.assertEqual(client.stats.rate_limits, 1)

    def test_long_retry_after_returns_error_without_waiting(self) -> None:
        response = error_response(
            429, {"error": {"message": "rate limited"}}, {"Retry-After": "600"}
        )
        with mock.patch.object(search.httpx, "post", return_value=response) as post:
            result = self.client().search("q")
        self.assertFalse(result.ok)
        self.assertEqual(result.error, "HTTP 429: rate limited")
        self.assertEqual(post.call_count, 1)
        self.sleep.assert_not_called()

    def test_timeout_is_reported(self) -> None:
        with mock.patch.object(
            search.httpx, "post", side_effect=httpx.ReadTimeout("slow")
        ):
            client = self.client(max_retries=0)
            result = client.search("q")
        self.assertFalse(result.ok)
        self.assertEqual(result.error, "request timeout")
        self.assertEqual(client.stats.timeouts, 1)

    def test_empty_query_is_rejected_without_request(self) -> None:
        with mock.patch.object(search.httpx, "post") as post:
            result = self.client().search("   ")
        self.assertFalse(result.ok)
        self.assertEqual(result.status, 400)
        post.assert_not_called()

    def test_factory_builds_specstream_client(self) -> None:
        with mock.patch.dict(os.environ, {"SPECSTREAM_API_KEY": "ss_test"}):
            client = create_search_client("specstream", None, count=5)
        self.assertIsInstance(client, SpecStreamSearchClient)
        self.assertEqual(client.count, 5)
        self.assertEqual(client.speed, "fast")
        self.assertEqual(client.timeout, search.DEFAULT_SEARCH_TIMEOUT["specstream"])
        self.assertIn("search/billable_requests", client.stats.metrics())


class EvalSummaryTest(unittest.TestCase):
    def test_summary_records_specstream_endpoint_and_count(self) -> None:
        try:
            import eval as eval_module
        except ImportError as error:  # pytrio 等训练依赖未安装时跳过
            self.skipTest(f"eval.py 依赖不可用: {error}")
        args = argparse.Namespace(
            base_model="Qwen/Qwen3.5-4B",
            model_path=None,
            search_backend="specstream",
            search_concurrency=8,
            search_timeout=30.0,
            search_count=3,
        )
        record = eval_module.summary_record(args, [], {})
        self.assertEqual(record["search_api"], SPECSTREAM_SEARCH_ENDPOINT)
        self.assertEqual(record["search_count"], 3)
        self.assertEqual(record["search_text_field"], "snippet")


if __name__ == "__main__":
    unittest.main()
