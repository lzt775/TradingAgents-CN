"""Role-scoped native tool calls backed by the host experiment's dated catalogue."""
import json
import sys
from datetime import date
from hashlib import sha256

from cli.etf_graph_tools import ResearchTools, ROLE_TOOLS


class QuantResearchTools:
    def __init__(self, brief, output):
        self.output = output
        self.catalog = brief["tools"]
        self.funds = brief.get("funds", [])
        self.day = brief["cutoff"][:10]
        self.train = brief.get("train") or []
        self.schemas = {}
        for name, spec in self.catalog.items():
            spec = spec if isinstance(spec, dict) else {"description": spec}
            arguments = spec.get("arguments")
            params = dict(arguments) if isinstance(arguments, dict) else {"type": "object", "properties": {}}
            props = dict(params.get("properties", {}))
            if spec.get("fund"):
                props["fund"] = {"type": "string", "enum": self.funds}
                if len(self.funds) > 1:
                    params["required"] = [*params.get("required", []), "fund"]
            if name in ("training_bars", "auction_outcomes"):
                props.update({k: {"type": "string"} for k in ("symbol", "start", "end")})
                if name == "training_bars":
                    props["fields"] = {"type":"array", "items":{"type":"string", "enum":spec["fields"]}}
                    params["required"] = ["fields"]
            self.schemas[name] = {"type":"function", "function":{"name":name,
                "description": str(spec.get("description") or arguments or name)[:900],
                "parameters": dict(params, properties=props)}}

    def names(self, role):
        common = ["research_universe", "archived_reports", "training_bars", "development_market", "auction_segments", "read_evidence"]
        if role in ("research_manager_v2", "trader_v2", "risk_manager_v2", "bull", "bear", "safe_analyst_v2", "risky", "neutral"):
            return list(self.schemas)
        names = [*ROLE_TOOLS.get(role, ()), *common]
        if role in ("news_analyst_v2", "sector", "market_analyst_v2") and self.funds:
            names.append("lookup_filing")
        if role in ("sector", "index"):
            names.append("get_research_feed")
        if role in ("market_analyst_v2", "index"):
            names.append("auction_outcomes")
        if role in ("financials", "fundamentals_analyst_v2", "news_analyst_v2", "sector", "sentiment"):
            names.extend(["stock_disclosures", "stock_news", "stock_financials"])
        return [name for name in dict.fromkeys(names) if name in self.schemas]

    def preflight(self, role):
        if not self.funds and "research_universe" in self.catalog and role in (
                "market_analyst_v2", "fundamentals_analyst_v2", "news_analyst_v2", "sector", "index", "sentiment"):
            return "research_universe", {}
        if len(self.funds) == 1:
            if role == "financials" and "lookup_filing" in self.catalog:
                return "lookup_filing", {"query":"", "fund":self.funds[0]}
            query = ResearchTools.default_query(role, self.funds[0], self.day)
            if query and query[0] in self.catalog:
                name, args = query
                params = dict(args, fund=self.funds[0])
                props = self.schemas[name]["function"]["parameters"]["properties"]
                if name in ("get_market_breadth", "get_index_data", "get_sector_daily_tool") and self.train and "lookback_days" in props:
                    days = (date.fromisoformat(self.train[1]) - date.fromisoformat(self.train[0])).days + 1
                    params["lookback_days"] = min(days, props["lookback_days"].get("maximum", 365))
                return name, params
        if role == "market_analyst_v2" and "training_bars" in self.catalog:
            return "training_bars", {"fields":["close"]}
        if len(self.funds) == 1 and role in ("etf_analyst_v2", "news_analyst_v2"):
            name = "lookup_market" if role == "etf_analyst_v2" else "lookup_news"
            if name in self.catalog:
                return name, {"query":"", "fund":self.funds[0]}
        if role == "index" and "research_universe" in self.catalog:
            return "research_universe", {}
        return None

    def emit(self, kind, **fields):
        print(json.dumps(dict(type=kind, **fields), ensure_ascii=False), file=self.output, flush=True)

    @staticmethod
    def excerpt(value):
        if isinstance(value, dict) and ("row_page" in value or "receipt_page" in value):
            return value
        if isinstance(value, dict) and "summary" in value and "rows" in value:
            if len(value["rows"]) > 1:
                return dict(source=value["source"], summary=value["summary"], detail="用 auction_segments(day) 查看指定日完整价格")
            return value
        text = json.dumps(value, ensure_ascii=False)
        if len(text) <= 4200:
            return value
        if isinstance(value, dict) and isinstance(value.get("items"),list):
            return {**value, "items":value["items"][:6], "shown":min(len(value["items"]),6),
                    "detail":"原始查询保留完整返回；可缩窄日期继续查询"}
        return {"excerpt": text[:4000], "truncated":True}

    def invoke(self, role, name, args, *, followup=None):
        if name not in self.names(role):
            raise ValueError("工具不在本角色的研究范围内")
        key = sha256(json.dumps([name, args], ensure_ascii=False, sort_keys=True).encode()).hexdigest()[:12]
        self.emit("query", role=role, evidence_id="E-" + key, request={"tool":name, "arguments":args},
                  **({"followup":followup} if followup else {}))
        return json.loads(sys.stdin.readline())
