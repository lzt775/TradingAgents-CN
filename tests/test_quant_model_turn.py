import io
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

from cli.quant_completion import ManagerAbstained, RoleReplyError, quant_turn, reply_shape


class QuantModelTurn(unittest.TestCase):
    def test_cli_only_sends_configured_output_limit_including_on_retry(self):
        from cli.local_etf_research import main
        for setting in (None, "", "16384"):
            with self.subTest(setting=setting):
                env = {"ETF_LLM_BASE_URL": "https://example.invalid", "ETF_LLM_MODEL": "test"}
                if setting is not None:
                    env["ETF_LLM_MAX_TOKENS"] = setting
                sent = []

                def post(url, **kwargs):
                    sent.append(dict(kwargs["json"]))
                    response = Mock(status_code=200)
                    choice = self.answer("", "length") if len(sent) == 1 else self.answer('{"queries":[]}')
                    response.json.return_value = {"choices": [choice]}
                    return response

                data = b'{"action":"select_quant_data","experiment":{}}'
                with (patch.dict(os.environ, env, clear=True),
                      io.TextIOWrapper(io.BytesIO(data)) as stdin,
                      io.TextIOWrapper(io.BytesIO()) as stdout,
                      patch("sys.stdin", stdin), patch("sys.stdout", stdout),
                      patch("requests.post", side_effect=post)):
                    main()
                self.assertEqual(len(sent), 2)
                for payload in sent:
                    if setting:
                        self.assertEqual(payload["max_tokens"], int(setting))
                    else:
                        self.assertNotIn("max_tokens", payload)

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

    def test_truncated_section_can_query_then_continue_its_draft(self):
        spec = [{"type":"function", "function":{"name":"read_evidence"}}]
        tool = {"message":{"tool_calls":[{"type":"function", "id":"page",
                "function":{"name":"read_evidence","arguments":"{}"}}]}, "finish_reason":"tool_calls"}
        draft = "观察：原公告披露于"
        pending = self.turn("news", [self.answer(draft, "length"), tool], specs=spec)
        self.assertEqual(self.requests[-1]["tools"], spec)
        self.assertEqual(pending["_resume_section"]["fragment"], draft)
        body = self.turn("news", [self.answer("十月。")], specs=spec, _resume_section=pending["_resume_section"])
        self.assertEqual(body, draft + "十月。")

    def test_output_limit_retry_uses_the_same_receipts_and_upstream_material(self):
        receipts = [dict(id=f"E-{i}", tool="lookup_market", result="行情" * 450) for i in range(5)]
        shared = {r["id"]: dict(request={"tool": r["tool"]}, coverage={"day": i})
                  for i, r in enumerate(receipts)}
        opinion = "季报来源" * 220
        report = "季报覆盖该季度，逐日份额仍待核验。"
        result = self.turn("etf_analyst_v2", [self.answer("未写完的交稿", "length"), self.answer(report)],
                           specs=[{"type": "function"}], evidence=receipts, shared_queries=shared,
                           upstream={"index": opinion})
        self.assertEqual(result, "未写完的交稿" + report)
        self.assertIn("未写完的交稿", self.requests[1]["messages"][1]["content"])
        packets = [json.loads(p["messages"][1]["content"].split("\n", 1)[1].split("\n\n材料结束。")[0])
                   for p in self.requests]
        first, retry = packets
        self.assertEqual([e["id"] for e in first["recent_role_queries"]], [r["id"] for r in reversed(receipts)])
        self.assertEqual(first["upstream"]["index"], opinion)
        self.assertEqual(len(first["shared_query_index"]), len(shared))
        self.assertEqual(retry, first)

    def test_subquestions_save_sections_and_continue_current_section_only(self):
        with TemporaryDirectory() as tmp, patch.dict(os.environ, LOG_TRACE_PATH=tmp):
            result = self.turn("news", [
                self.answer("事件是利率决议[E-1]。\n下一问：公告何时公开？"),
                self.answer("公告在竞价", "length"), self.answer("前公开", "length"), self.answer("，来源[E-2]。")])
            self.assertEqual(result, "事件是利率决议[E-1]。\n\n公告何时公开？\n公告在竞价前公开，来源[E-2]。")
            self.assertIn("本节只回答这个小问题：公告何时公开？", self.requests[1]["messages"][1]["content"])
            self.assertEqual([log["section"] for log in self.logs], [1, 2, 2, 2])
            path, = (Path(tmp)/"role_drafts").glob("*.jsonl")
            entries = [json.loads(line) for line in path.read_text(encoding="utf8").splitlines()]
            self.assertEqual([e["kind"] for e in entries], ["section", "fragment", "fragment", "section"])
            self.assertEqual(entries[-1]["text"], "公告在竞价前公开，来源[E-2]。")

    def test_failed_followup_keeps_first_section_out_of_failed_report(self):
        with TemporaryDirectory() as tmp, patch.dict(os.environ, LOG_TRACE_PATH=tmp):
            with self.assertRaises(RoleReplyError):
                self.turn("news", [self.answer("利率事件已核实。\n下一问：产业归因可靠吗？"),
                                   self.answer(""), self.answer("")])
            path, = (Path(tmp)/"role_drafts").glob("*.jsonl")
            self.assertEqual(json.loads(path.read_text(encoding="utf8"))["text"], "利率事件已核实。")

    def test_question_before_closing_note_schedules_followup(self):
        lead = "观察：回执覆盖了样本期。"
        note = "（本研究仅使用开盘时已知的信息。）"
        report = self.turn("etf_analyst_v2", [
            self.answer(lead + "\n\n下一问：覆盖了多少次高开？\n\n" + note),
            self.answer("回执覆盖四次高开。")])
        self.assertIn(lead + "\n\n" + note, report)
        self.assertIn("本节只回答这个小问题：覆盖了多少次高开？", self.requests[-1]["messages"][1]["content"])
        ordinary = lead + "\n下一问：这里引用了什么？\n这句话只是被研究的文本。"
        self.assertEqual(self.turn("etf_analyst_v2", [self.answer(ordinary)]), ordinary)

    def test_section_limit_leaves_further_question_open_and_deduplicates_tail(self):
        tail = "这条公告当日已经公开"
        answer = self.turn("news", [self.answer("首节结论。\n下一问：时间？"),
                                   self.answer("据记录，" + tail, "length"),
                                   self.answer(tail + "。\n下一问：来源？"),
                                   self.answer("来源为公告。\n下一问：影响？")])
        self.assertEqual(answer.count(tail), 1)
        self.assertTrue(answer.endswith("待查问题：影响？"))
        self.assertEqual(len(self.requests), 4)

    def test_structurally_separate_reasoning_is_not_archived_or_continued(self):
        text = "内部推演样本"
        with TemporaryDirectory() as tmp, patch.dict(os.environ, LOG_TRACE_PATH=tmp):
            first = self.answer("<think>" + text, "length")
            first["message"]["reasoning_content"] = text
            last = self.answer([{"type":"reasoning", "text":text}, {"type":"text", "text":"暂无归因证据。"}])
            report = self.turn("news", [first, last])
            self.assertEqual(report, "暂无归因证据。")
            self.assertEqual(self.logs[0]["reasoning_channels"], ["reasoning_content", "inline_think"])
            self.assertEqual(self.logs[1]["reasoning_channels"], ["reasoning_block"])
            self.assertNotIn(text, str(self.requests[-1]))
            self.assertNotIn(text, str(self.logs))
            path, = (Path(tmp)/"role_drafts").glob("*.jsonl")
            self.assertEqual(json.loads(path.read_text(encoding="utf8"))["text"], report)

    def test_report_wording_does_not_decide_channel_even_when_truncated(self):
        first = "用户要求核对成交时点。\nI need to answer 只是引用的原句。\n观察：公告"
        self.assertEqual(self.turn("news", [self.answer(first, "length"), self.answer("已公开。")]), first+"已公开。")
        self.assertEqual(self.turn("news", [self.answer("观察一。<think>内部内容</think>观察二。")]), "观察一。观察二。")

    def test_manager_requires_decision_and_three_fields(self):
        with self.assertRaisesRegex(ManagerAbstained, "缺公告"):
            self.turn("research_manager_v2", [self.answer(""), self.answer('{"decision":"abstain","reason":"缺公告"}')])
        proposal = dict(decision="propose", hypothesis="竞价价差", control="原账户", falsifier="扣费收益未改善")
        self.assertIn("原账户", self.turn("research_manager_v2", [self.answer(json.dumps(proposal))]))
        with self.assertRaises(RoleReplyError):
            self.turn("research_manager_v2", [self.answer('{"report":"已完成"}')] * 2)
        with self.assertRaises(RoleReplyError):
            self.turn("research_manager_v2", [self.answer('{"decision":"abstain","reason":true}')] * 2)

    def test_single_etf_manager_corrects_off_topic_proposal_without_banning_peer_data(self):
        wrong = dict(decision="propose", hypothesis="测试588358科创芯片50在低价策略下月度收益优于沪深300指数",
                     control="科创50指数同期涨跌幅", falsifier="月度收益低于科创50指数")
        valid = dict(decision="propose", hypothesis="588170高开且588060昨日跑输时，竞价结束前确定小幅减仓。",
                     control="同底仓、费用和时点，对比原账户、逢高开就小卖两种账户",
                     falsifier="候选相对对照扣费收益未提高。")
        def propose(*candidates):
            return self.turn("research_manager_v2", [self.answer(json.dumps(q)) for q in candidates],
                             scope="588170", gap_ticker="588170")

        self.assertIn("588060", propose(wrong, valid))
        self.assertIn("提案偏离竞价实验", self.requests[-1]["messages"][0]["content"])
        self.assertIn("实验固定对照", propose(valid | {"control":"按588060昨日涨幅分组比较"}))
        with self.assertRaisesRegex(RoleReplyError, "不能取代固定"):
            propose(*[valid | {"control":"仅比较科创50指数"}] * 2)
        with self.assertRaisesRegex(RoleReplyError, "竞价决策时不可见"):
            propose(*[valid | {"hypothesis":valid["hypothesis"]+"使用当日收盘价决定是否减仓。"}] * 2)

    def test_analyst_retries_one_owned_receipt_after_unusable_truncation(self):
        ref = "E-1:before_pct"
        context = dict(evidence=[dict(id="E-1", tool="auction_segments", result="行情"*400)],
                       cutoff="2026-08-21", fact_references={"E-other": {}, ref: {"period":"开盘至约09:35"}})
        for text, valid in [("观察尚待验证 [E-1:before_pct]", True), ("观察尚待验证", True),
                            ("观察尚待验证 [E-other]", False)]:
            replies = [self.answer("<think>未完成", "length"),
                       self.answer(json.dumps({"report":text},ensure_ascii=False))]
            if valid:
                self.assertEqual(self.turn("etf_analyst_v2", replies, **context), "观察尚待验证 [E-1:before_pct]")
            else:
                with self.assertRaisesRegex(RoleReplyError, "引用不符"):
                    self.turn("etf_analyst_v2", replies, **context)
            retry = self.requests[-1]
            prompt = retry["messages"][1]["content"]
            self.assertIn(ref, prompt)
            self.assertIn("2026-08-21", prompt)
            self.assertNotIn("E-other", prompt)
            self.assertNotIn("recent_role_queries", prompt)
            self.assertNotIn("response_format", retry)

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
                        "<think>" + text, "<tool_call>" + text):
            with self.subTest(invalid=invalid), self.assertRaises(RoleReplyError):
                self.turn("news", [self.answer(invalid)] * 2)
        with self.assertRaises(RoleReplyError):
            self.turn("news", [self.answer(text, "length")] * 2)
        with self.assertRaises(RoleReplyError):
            self.turn("research_manager_v2", [self.answer(text)] * 2)
