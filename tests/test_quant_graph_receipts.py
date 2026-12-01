"""Regression for non-analyst nodes whose native tools run inside one graph turn."""
import json
import unittest
from unittest.mock import Mock

from cli.local_etf_research import analyze
from cli.quant_completion import quant_turn


class QuantGraphReceipts(unittest.TestCase):
    def test_focused_retry_preserves_field_timing_and_only_delivers_archived_receipt(self):
        from quantumn.auction_evidence import AUCTION_FEATURE_TIMING

        tk = Mock(funds=["588170"], catalog={"auction_segments":{}}, schemas={}, recheck=None)
        tk.names.return_value = []
        tk.preflight.return_value = ("probe", {"symbol":"588170"})
        tk.invoke.return_value = {"source":"模拟源", "matched":2}
        tk.excerpt.side_effect = lambda data: data
        replies = iter([("<think>尚在规划", "length"), ("编造的观察，无引用。", "stop")])
        def complete(system, user, recovery, **kwargs):
            def post(*args, **kw):
                self.assertIn(AUCTION_FEATURE_TIMING, kw["json"]["messages"][0]["content"])
                content, stop = next(replies)
                response = Mock(status_code=200)
                response.json.return_value = {"choices":[{"message":{"content":content}, "finish_reason":stop}]}
                return response
            return quant_turn("local", {}, "mock", {}, system, recovery, post=post, record=lambda _: None)
        bundle = dict(ticker="588170",as_of="2025-05-19T16:00:00+08:00",news=[],research={"question":"观察高开"})
        result = analyze(bundle, "deep", complete, rebuild_analysts=["etf_analyst_v2"], quant_tools=tk)
        delivery = result["role_deliveries"]["etf_analyst_v2"]
        self.assertEqual(delivery["status"], "facts_only")
        section, = delivery["sections"]
        self.assertEqual(section["kind"], "fact")
        self.assertEqual(section["text"], delivery["facts"][0]["text"])
        self.assertNotIn("编造", result["reports"]["etf_analyst_v2"])

    def test_single_analyst_citing_only_a_checked_median_has_no_independent_opinion(self):
        tk = Mock(funds=["588170"], catalog={"auction_segments":{}},
                  schemas={"auction_segments":{"function":{"name":"auction_segments"}}}, recheck=None)
        tk.names.return_value = ["auction_segments"]
        tk.preflight.return_value = None
        tk.invoke.return_value = dict(source="samples", symbol="SH588170", summary={
            "window":["2025-05-12","2025-05-19"], "aligned":6, "high_opens":3,
            "before_pct":{"median":-0.2, "mean":-0.1, "down":2}})
        tk.excerpt.side_effect = lambda data:data
        def complete(system, user, recovery, **kwargs):
            ref = next(iter(recovery["fact_references"]))
            def post(*args, **kw):
                response = Mock(status_code=200)
                text = f"高开日开盘至约09:35的毛收益中位数为-0.2% [{ref}]。"
                response.json.return_value = {"choices":[{"message":{"content":text}, "finish_reason":"stop"}]}
                return response
            return quant_turn("local", {}, "mock", {}, system, recovery, post=post, record=lambda _: None)
        bundle = dict(ticker="588170",as_of="2025-05-19T16:00:00+08:00",news=[],research={"question":"观察高开"})
        result = analyze(bundle, "deep", complete, rebuild_analysts=["etf_analyst_v2"], quant_tools=tk)
        delivery = result["role_deliveries"]["etf_analyst_v2"]
        self.assertEqual(delivery["status"], "facts_only")
        self.assertEqual([s["kind"] for s in delivery["sections"]], ["observation"])
        self.assertTrue(delivery["facts"])

    def test_partial_and_facts_only_survive_until_manager_reads_them(self):
        from cli.quant_completion import RoleReplyError
        tk = Mock(funds=["588170"], catalog={}, schemas={}, recheck=None)
        tk.names.return_value = []
        tk.preflight.side_effect = lambda role: ("probe", {"role":role}) if role in (
            "etf_analyst_v2","market_analyst_v2") else None
        tk.invoke.return_value = {"source":"模拟源", "matched":2}
        tk.excerpt.side_effect = lambda data: data
        bundle = dict(ticker="588170",as_of="2026-08-21T16:00:00+08:00",news=[],research={"question":"比较样本"})
        manager_inputs = []

        def complete(system, user, recovery, specs=(), **kwargs):
            role = recovery["role"]
            if role == "research_manager_v2":
                manager_inputs.append(recovery["upstream_deliveries"])
                return "假设：比较信号\n对照：原账户\n证伪条件：未改善"
            if role == "market_analyst_v2":
                raise RoleReplyError("网关空正文")
            if role != "etf_analyst_v2":
                return "本角色意见"
            key = recovery["evidence"][0]["id"]
            replies = iter([f"观察：模拟源返回两条。[{key}]\n下一问：发布时点是否一致？", "", ""])
            def post(*args, **kw):
                response = Mock(status_code=200)
                response.json.return_value = {"choices":[{"message":{"content":next(replies)}, "finish_reason":"stop"}]}
                return response
            return quant_turn("local", {}, "mock", {}, system, recovery, specs, post=post, record=lambda e: None)

        result = analyze(bundle, "deep", complete, quant_tools=tk)
        deliveries = result["role_deliveries"]
        part = deliveries["etf_analyst_v2"]
        self.assertEqual(part["status"], "partial")
        self.assertEqual([s["kind"] for s in part["sections"]], ["observation"])
        self.assertIn("发布时点", part["pending"][0])
        self.assertIn("模拟源", part["facts"][0]["text"])
        self.assertEqual(deliveries["market_analyst_v2"]["status"], "facts_only")
        self.assertEqual(deliveries["market_analyst_v2"]["sections"], [])
        self.assertIn("模拟源", result["reports"]["market_analyst_v2"])
        self.assertIn("部分完成", result["reports"]["etf_analyst_v2"])
        self.assertEqual(manager_inputs[0]["etf_analyst_v2"], part)

    def test_other_role_reads_dated_receipt_page_without_losing_middle_or_reopening_review(self):
        from cli.quant_completion import packet_for_role
        from cli.quant_research_tools import QuantResearchTools
        from io import StringIO
        from unittest.mock import patch
        tk = QuantResearchTools(dict(tools={"get_etf_fundamentals":{}, "read_evidence":{}}, funds=["588170"],
                                     cutoff="2025-04-18T16:00:00+08:00"), StringIO())
        original = "原" * 600 + "需核实的原句" + "文" * 570
        read = {"receipt_page": original, "next_offset": 1200}
        source = None
        manager_calls = []
        def model(system, user, recovery, **kwargs):
            nonlocal source
            role = recovery["role"]
            if role == "etf_analyst_v2":
                source = recovery["evidence"][0]["id"]
            if role == "research_manager_v2":
                manager_calls.append(role)
            if role == "trader_v2":
                if not recovery["evidence"]:
                    self.assertIn(source, recovery["shared_queries"])
                    return {"role":"assistant", "tool_calls":[{"id":"read", "function":{
                        "name":"read_evidence","arguments":json.dumps({"evidence_id":source})}}]}
                packet = packet_for_role(recovery)
                self.assertEqual(packet["recent_role_queries"][0]["result"], read)
            return "本角色意见"
        bundle = dict(ticker="588170", as_of="2025-04-18T16:00:00+08:00", news=[], research={"question":"样本"})
        with patch("sys.stdin", StringIO(json.dumps({"result":original})+"\n"+json.dumps(read)+"\n")):
            analyze(bundle, "deep", model, quant_tools=tk)
        self.assertEqual(len(manager_calls), 1)
        events = [json.loads(row) for row in tk.output.getvalue().splitlines()]
        roster, = [row["roles"] for row in events if row["type"] == "roster"]
        self.assertEqual(len(roster), 15)
        self.assertEqual({e["request"]["tool"] for e in events if e["type"]=="query"}, {"get_etf_fundamentals","read_evidence"})

    def test_joint_graph_delivers_debate_and_dated_news_details_to_the_model(self):
        titles, details = "get_stock_news_headlines_unified", "get_stock_news_details_unified"
        date_args = dict(ticker="588170", curr_date="2025-04-18", fund="588170")
        tk = Mock(funds=["588170"], catalog={}, recheck=None)
        tk.schemas = {name: {"type":"function", "function":{"name":name}} for name in (titles, details, "probe")}
        tk.names.side_effect = lambda role: {"news_analyst_v2": [titles, details], "trader_v2": ["probe"]}.get(role, [])
        tk.preflight.side_effect = lambda role: (titles, date_args) if role == "news_analyst_v2" else None
        tk.excerpt.side_effect = lambda v: v
        headline = ("- [news_id: skip] **同题转述**\n  - 明细建议: 可暂不展开\n"
                    "- [news_id: hit] **首次披露**\n  - 明细建议: 建议查看（直接事件）")
        receipts = {titles: headline, details: "模拟公告原文", "probe": "新增成交时点证据"}
        tk.invoke.side_effect = lambda role, name, args, **kw: {"result": receipts[name]}
        sent = {}

        def post(endpoint, **kwargs):
            system, user = kwargs["json"]["messages"]
            packet = json.loads(user["content"].split("\n", 1)[1].split("\n\n材料结束。")[0])
            role = packet["role"]
            history = sent.setdefault(role, [])
            history.append(packet)
            text = f"{role} 第{len(history)}次意见"
            if role == "research_manager_v2":
                text = json.dumps(dict(decision="propose", hypothesis="观察价差", control="原规则", falsifier="无改善"))
            if role == "risk_manager_v2":
                self.assertNotIn("输出必须是 JSON 代码块", system["content"])
            response = Mock(status_code=200)
            choice = {"finish_reason":"stop", "message":{"content":text}}
            if role == "trader_v2" and len(history) == 1:
                choice = {"finish_reason":"tool_calls", "message":{"tool_calls":[
                    {"id":"extra", "type":"function", "function":{"name":"probe", "arguments":"{}"}}]}}
            response.json.return_value = {"choices":[choice]}
            return response

        def complete(system, user, specs=(), history=(), unavailable=None, recovery=None):
            return quant_turn("dummy", {}, "model", {}, system, recovery, specs, post=post, record=lambda _: None)

        bundle = dict(ticker="588170", as_of=date_args["curr_date"] + "T16:00:00+08:00", news=[], research={"question":"样本课题"})
        analyze(bundle, "deep", complete, debate_rounds=2, quant_tools=tk)
        self.assertEqual(sent["bear"][0]["discussion"][-1], dict(role="bull", round=1, text="bull 第1次意见"))
        self.assertEqual(sent["bull"][1]["discussion"][-1]["text"], "bear 第1次意见")
        self.assertEqual(sent["research_manager_v2"][0]["discussion"][-1]["text"], "bear 第2次意见")
        self.assertEqual(sent["neutral"][0]["discussion"][-1]["role"], "safe_analyst_v2")
        self.assertEqual(sent["risk_manager_v2"][0]["discussion"][-1]["role"], "neutral")
        revision = sent["research_manager_v2"][1]
        self.assertIn("新增成交时点证据", str(revision["late_evidence"]))
        self.assertEqual(revision["discussion"], sent["research_manager_v2"][0]["discussion"])
        self.assertIn("假设", revision["previous_report"])
        call, = [c for c in tk.invoke.call_args_list if c.args[1] == details]
        self.assertEqual(call.args[2], dict(date_args, news_ids="hit"))
        self.assertEqual(call.kwargs["followup"]["parent"]["tool"], titles)
        self.assertIn("模拟公告原文", str(sent["news_analyst_v2"][-1]["recent_role_queries"]))

    def test_three_role_recheck_excludes_absent_opinions_and_never_calls_tools(self):
        roles = ("etf_analyst_v2","market_analyst_v2","news_analyst_v2","index","sector",
                 "financials","sentiment","bull","bear","research_manager_v2","trader_v2",
                 "risky","safe_analyst_v2","neutral","risk_manager_v2")
        initial = {r:"模型未交稿（测试）" for r in roles}
        initial.update(index="实际指数意见", news_analyst_v2="role_analysis... wait, just report field")
        tk = Mock(funds=["588170"], catalog={}, schemas={})
        tk.names.return_value = []
        tk.excerpt.side_effect = lambda v: v
        tk.recheck = dict(source_run="20261201T040353Z_d6ef9cce", reports=initial,
            earlier_reports={"research_manager_v2":"假设：保留原稿"}, queries=[dict(role="index",
            evidence_id="E-abcdef123456", request={"tool":"index_data","arguments":{}},result={"matched":2})])
        calls = []
        def model(system,user,recovery,**kw):
            self.assertEqual(kw["specs"], [])
            self.assertIn("E-abcdef123456", recovery["shared_queries"])
            self.assertNotIn("news_analyst_v2", recovery["upstream"])
            calls.append(recovery["role"])
            return "复核交稿"
        result = analyze(dict(ticker="588170",as_of="2026-08-21T16:00:00+08:00",news=[],research={"question":"Q"}),
                         "deep", model, quant_tools=tk)
        self.assertEqual(calls, ["research_manager_v2","trader_v2","risk_manager_v2"])
        self.assertEqual(result["research_audit"]["source"]["reports"], initial)
        tk.invoke.assert_not_called()

    def test_manager_next_turn_reads_its_new_result(self):
        class Toolkit:
            funds = ["588170"]
            schemas = {"probe": {"function": {"name": "probe"}}}
            catalog = schemas
            recheck = None

            def names(self, role):
                return ["probe"] if role == "research_manager_v2" else []

            def preflight(self, role):
                return None

            def emit(self, *args, **kwargs):
                pass

            def invoke(self, role, name, args):
                return {"observed_day": "2026-02-03"}

            @staticmethod
            def excerpt(result):
                return result

        calls = []

        def model(system, user, recovery, **kwargs):
            if recovery["role"] != "research_manager_v2":
                return "其他角色意见"
            calls.append([item["result"] for item in recovery["evidence"]])
            if len(calls) == 1:
                return {"role": "assistant", "tool_calls": [
                    {"id": "q", "type":"function", "function":{"name":"probe", "arguments":"{}"}}]}
            return "研究经理意见"

        bundle = dict(ticker="588170", as_of="2026-08-21T16:00:00+08:00", news=[], research={"question":"Q"})
        analyze(bundle, "deep", model, quant_tools=Toolkit())
        self.assertEqual(calls, [[], [{"observed_day":"2026-02-03"}]])
