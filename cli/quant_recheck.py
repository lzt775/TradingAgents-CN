"""Rebuild a read-only evidence set for the final joint-research review."""
import re

from quantumn.auction_role_facts import report_conflicts, role_facts


def restore_source(seed, valid_roles):
    records = {}
    source = seed["source_run"]
    if not re.fullmatch(r"\d{8}T\d{6}Z_[a-f0-9]{8}", source):
        raise ValueError("来源运行编号无效")
    reports = seed["reports"]
    if set(reports) != set(valid_roles) or not seed["queries"]:
        raise ValueError("来源没有完整角色记录或已执行的工具记录")
    for entry in seed["queries"]:
        key, role, request = entry["evidence_id"], entry["role"], entry["request"]
        if not re.fullmatch(r"E-[a-f0-9]{12}",key) or key in records or role not in valid_roles:
            raise ValueError("来源工具身份或证据编号异常")
        name = request["tool"]
        records[key] = dict(name=name, request=request, result=entry["result"], roles=[role], source_run=source,
                            uses=[dict(role=role, trigger="archived")])
        if "followup" in entry:
            records[key]["followup"] = entry["followup"]
    facts = role_facts(records)
    accepted, excluded = {}, {}
    for role, text in reports.items():
        if not isinstance(text,str):
            raise ValueError("来源角色正文格式无效")
        if text.startswith(("模型未交","该角色的解释仍待核实")) or not re.search(r"[\u3400-\u9fff]{2}", text):
            excluded[role] = "来源缺席、占位或已退回核验"
        elif "role_analysis..." in text:
            excluded[role] = "来源为格式占位"
        elif report_conflicts(text, facts):
            excluded[role] = "来源正文未通过当前事实核验"
        else:
            accepted[role] = text
    return records, accepted, excluded
