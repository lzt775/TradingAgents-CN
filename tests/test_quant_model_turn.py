import json
import unittest
from unittest.mock import Mock

from cli.quant_completion import ManagerAbstained, RoleReplyError, quant_turn, reply_shape


class QuantModelTurn(unittest.TestCase):
    def setUp(self):
        self.logs = []
        self.requests = []

    def turn(self, role, replies, specs=(), system="", **context):
        def post(*args, **kw):
            self.requests.append(kw["json"])
            body = replies.pop(0)
            r = Mock(status_code=200)
            r.json.return_value = {"choices": [body], "usage": {"completion_tokens": 1}}
            return r
        return quant_turn("dummy", {}, "model", {}, system, dict(role=role, question="Q", **context),
                          specs, post=post, record=self.logs.append)

    @staticmethod
    def answer(text, stop="stop"):
        return {"message": {"content": text}, "finish_reason": stop}

    def test_bounded_and_diagnostic(self):
        with self.assertRaisesRegex(RoleReplyError, "空正文"):
            self.turn("news", [self.answer("半份正文", "length"), self.answer("")])
        self.assertEqual([e["status"] for e in self.logs], ["输出被截断", "空正文"])

    def test_output_limit_retry_uses_the_same_receipts_and_upstream_material(self):
        receipts = [dict(id=f"E-{i}", tool="lookup_market", result="行情" * 450) for i in range(5)]
        shared = {r["id"]: dict(request={"tool": r["tool"]}, coverage={"day": i})
                  for i, r in enumerate(receipts)}
        opinion = "季报来源" * 220
        report = "季报覆盖该季度，逐日份额仍待核验。"
        result = self.turn("etf_analyst_v2", [self.answer("未写完的交稿", "length"), self.answer(report)],
                           specs=[{"type": "function"}], evidence=receipts, shared_queries=shared,
                           upstream={"index": opinion})
        self.assertEqual(result, report)
        packets = [json.loads(p["messages"][1]["content"].split("\n", 1)[1].split("\n\n材料结束。")[0])
                   for p in self.requests]
        first, retry = packets
        self.assertEqual([e["id"] for e in first["recent_role_queries"]], [r["id"] for r in reversed(receipts)])
        self.assertEqual(first["upstream"]["index"], opinion)
        self.assertEqual(len(first["shared_query_index"]), len(shared))
        self.assertEqual(retry, first)

    def test_manager_requires_decision_and_three_fields(self):
        with self.assertRaisesRegex(ManagerAbstained, "缺公告"):
            self.turn("research_manager_v2", [self.answer(""), self.answer('{"decision":"abstain","reason":"缺公告"}')])
        proposal = dict(decision="propose", hypothesis="竞价价差", control="原账户", falsifier="扣费收益未改善")
        self.assertIn("原账户", self.turn("research_manager_v2", [self.answer(json.dumps(proposal))]))
        with self.assertRaises(RoleReplyError):
            self.turn("research_manager_v2", [self.answer('{"report":"已完成"}')] * 2)
        with self.assertRaises(RoleReplyError):
            self.turn("research_manager_v2", [self.answer('{"decision":"abstain","reason":true}')] * 2)

    def test_short_opinions_and_formula_survive_retry_with_role_and_opponent(self):
        turn = dict(role="bull", round=2, text="同一口径的对照尚未完成")
        system = "背景。" * 600 + "单独核查竞价时点。"
        for report in ("未覆盖披露日", "- 若 `gap > 0` 且量比 < 1，保留为假设"):
            with self.subTest(report=report):
                self.assertEqual(self.turn("bear", [self.answer("", "length"), self.answer(report)],
                                           system=system, discussion=[turn]), report)
                first, retry = self.requests[-2:]
                for payload in (first, retry):
                    self.assertIn(system, payload["messages"][0]["content"])
                    self.assertIn(turn["text"], payload["messages"][1]["content"])
                self.assertIn("输出被截断", retry["messages"][0]["content"])

    def test_diagnostics_describe_an_echo_or_encoded_object_without_logging_values(self):
        echoed = json.dumps({"role": "financials", "question": "私有研究问题"}, ensure_ascii=False)
        self.assertEqual(reply_shape(echoed)["fields"], [["role", "str", 10], ["question", "str", 6]])
        self.assertTrue(reply_shape(json.dumps(echoed))["encoded_object"])

    def test_tool_and_actual_report_are_distinct(self):
        choice = {"message": {"tool_calls": [{"id":"x", "type":"function",
                  "function":{"name":"stat","arguments":"{}"}}]}, "finish_reason":"tool_calls"}
        self.assertEqual(self.turn("news", [choice], specs=[{"type":"function"}])["tool_calls"][0]["id"], "x")
        report = "该窗口缺少相关新闻原文，尚无足够证据归因。"
        self.assertEqual(self.turn("news", [choice, self.answer(json.dumps({"report":report}))]), report)

    def test_plain_role_report_requires_completed_prose_and_is_never_a_manager_proposal(self):
        text = "现有基金持仓和成交数据足以核对样本，公告与后续回落的关系仍待验证。"
        self.assertEqual(self.turn("news", [self.answer(text)]), text)
        self.assertEqual(self.logs[-1]["status"], "交稿（纯文本）")
        for invalid in ('{"report":"' + text, json.dumps({"answer":text}, ensure_ascii=False),
                        '{"report":"role_analysis... wait, just report field"}',
                        "<think>" + text, "用户要求我按以下输出格式研究基金，" + text, "<tool_call>" + text):
            with self.subTest(invalid=invalid), self.assertRaises(RoleReplyError):
                self.turn("news", [self.answer(invalid)] * 2)
        with self.assertRaises(RoleReplyError):
            self.turn("news", [self.answer(text, "length")] * 2)
        with self.assertRaises(RoleReplyError):
            self.turn("research_manager_v2", [self.answer(text)] * 2)
