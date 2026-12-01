"""Model turns for the local joint research graph."""
import json
import os
from datetime import datetime, timezone
from pathlib import Path
import re
import time

import requests


class RoleReplyError(RuntimeError):
    """A role exhausted its text attempts. Its tool receipts remain usable."""


class ManagerAbstained(RuntimeError):
    pass


def reply_shape(content):
    """Diagnostic structure only. Do not persist arbitrary model keys or values."""
    inspected = content.strip()
    fenced = inspected.startswith("```")
    if fenced:
        inspected = re.sub(r"^```(?:json)?\s*", "", inspected, flags=re.I).removesuffix("```").strip()
    try:
        value = json.loads(inspected)
    except ValueError:
        return dict(kind="text", fenced=fenced, contains_braces="{" in inspected,
                    cjk_chars=len(re.findall(r"[\u3400-\u9fff]", inspected)))
    shape = dict(kind=type(value).__name__, fenced=fenced)
    if isinstance(value, dict):
        shape["fields"] = [
            [key if re.fullmatch(r"[a-zA-Z_]{1,30}|[\u3400-\u9fff]{1,10}",key) else "(other)",
             type(v).__name__, len(v) if isinstance(v, (str, list, dict)) else None]
            for key,v in list(value.items())[:10]]
    if isinstance(value, str):
        try:
            inner = json.loads(value)
        except ValueError:
            inner = None
        shape["encoded_object"] = isinstance(inner, dict)
    return shape


def is_role_prose(content, finish_reason):
    """Recognize a finished Chinese opinion without prescribing its research vocabulary."""
    if finish_reason != "stop":
        return False
    text = content.strip()
    if re.match(r'^(?:\{|\[\s*[{"]|```(?:json\b|\s*\{))', text, re.I) or re.search(
        r"<\s*/?\s*(?:think|tool_call|function_calls?|[｜|]+DSML)\b|"
        r"^(?:思考过程|推理过程|思维链|用户(?:要求|希望|让我)|系统指令|analysis to=)", text, re.I
    ):
        return False
    return bool(re.search(r"[\u3400-\u9fff]", text))


def packet_for_role(context):
    """Budget by field, retaining citations for data whose original lives in the run."""
    def dump(value):
        return json.dumps(value, ensure_ascii=False, separators=(",", ":"))

    def clip(value, length):
        if isinstance(value, str):
            if len(value) <= length:
                return value
            return value[:length // 2] + "…（摘录）…" + value[-length // 2:]
        return value if len(dump(value)) <= length else clip(dump(value), length)

    size = 1000
    packet = {k: context[k] for k in ("role", "scope", "question", "cutoff") if context.get(k)}
    for key in ("previous_report", "conflicts", "draft"):
        if context.get(key):
            packet[key] = clip(context[key], size)
    packet["upstream"] = {k:clip(v, size) for k,v in context.get("upstream", {}).items()}
    discussion = context.get("discussion") or []
    if discussion:
        # Keep the last exchange verbatim. Older turns are bounded but retain speaker and round.
        packet["discussion"] = [
            dict(turn, text=clip(turn["text"], size)) for turn in discussion[-6:-1]
        ] + [discussion[-1]]
    packet["fact_references"] = context.get("fact_references", {})
    # Prioritise quantitative scopes and the dated release facts over long raw rows.
    room = 6500
    selected = []
    shared = context.get("shared_queries", {})
    if "read_evidence" in context.get("available_tools", ()):
        index = {}
        for key, entry in shared.items():
            tool = entry["request"]["tool"]
            if tool != "read_evidence":
                index.setdefault(tool, []).append(key)
        packet["receipt_ids_by_tool"] = index
    for entry in reversed(context.get("evidence", [])):
        key = entry["id"]
        summary = shared.get(key, {})
        result = entry.get("result", {})
        item = dict(id=key, request=summary.get("request", entry["tool"]), coverage=summary.get("coverage", {}),
                    result=result if entry["tool"] == "read_evidence" else clip(result, min(room, size)))
        if len(dump(item)) <= room:
            selected.append(item)
            room -= len(dump(item))
    packet["recent_role_queries"] = selected
    for name in ("late_evidence", "event_receipts"):
        if context.get(name):
            packet[name] = clip(context[name], size)
    packet["shared_query_index"] = [
        dict(id=k, request=v["request"], coverage=clip(v["coverage"], 180))
        for k,v in list(shared.items())[-12:]
    ]
    return packet


def log_call(record):
    directory = os.environ.get("LOG_TRACE_PATH")
    if directory:
        target = Path(directory) / "trading_model_calls.jsonl"
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open("a", encoding="utf8") as stream:
            stream.write(json.dumps(record, ensure_ascii=False) + "\n")


def quant_turn(endpoint, headers, model, options, system, context, specs=(), unavailable=None,
               post=requests.post, record=log_call):
    role = context["role"]
    manager = role == "research_manager_v2"
    # A new tool turn builds fresh evidence. Both delivery attempts use the same snapshot.
    evidence = json.dumps(packet_for_role(context), ensure_ascii=False, separators=(",", ":"))
    reason = ""
    for attempt in (1, 2):
        tools = specs if attempt == 1 else ()
        system_text = system + (
            "\n按本角色职责用中文简明交稿，允许短句、列表和公式。证据不足时说明查询范围或缺口。")
        if manager:
            system_text += ('交稿仅返回JSON。提出假设用 {"decision":"propose","hypothesis":"可计算假设",'
                            '"control":"可执行对照","falsifier":"证伪条件"}，'
                            '依据不足用 {"decision":"abstain","reason":"理由"}。')
        elif not tools:
            system_text += "本次直接交付研究正文。"
        if attempt == 2:
            system_text += "\n上次未完成交稿的原因：" + reason + "。请依据已有材料完成本角色的交付。"
            if reason == "输出被截断":
                system_text += ("按 decision 模板直接作答，每个字段用一句话写清。" if manager else
                                "先写一句结论，再引用最相关的一两条证据并说明关键缺口，完成后结束。")
        task = ("依据以上证据提出可执行的假设、对照与证伪条件，或明确主动弃权。按系统给出的 decision 模板交稿。"
                if manager else "请写出本角色的中文研究结论和依据，说明证据不足之处。直接输出报告正文。")
        if tools:
            task += "仍有具体线索时可以先调用工具。"
        messages = [{"role":"system", "content":system_text},
                    {"role":"user", "content":"以下 JSON 是只读证据材料。\n" + evidence +
                     "\n\n材料结束。不要复述输入字段。\n" + task}]
        payload = dict(model=model, messages=messages, **options)
        if tools:
            payload["tools"] = tools
        elif manager:
            payload["response_format"] = {"type":"json_object"}
        started = time.monotonic()
        info = dict(at=datetime.now(timezone.utc).isoformat(), role=role, attempt=attempt,
                    prompt_chars=sum(len(m["content"]) for m in messages), tools=len(tools))
        reason = ""
        try:
            response = post(endpoint, headers=headers, json=payload, timeout=(10, 180), allow_redirects=False)
            info["http"] = response.status_code
            if tools and response.status_code in (400, 422) and "tool" in response.text.lower() and any(
                w in response.text.lower() for w in ("unsupported", "not support", "not allowed", "不支持")):
                if unavailable:
                    unavailable()
                reason = "网关不支持工具"
                continue
            if response.status_code in (502, 503, 504, 429):
                reason = f"模型网关 HTTP {response.status_code}"
                continue
            response.raise_for_status()
            body = response.json()
            choice = (body.get("choices") or [{}])[0]
            message = choice.get("message") or {}
            content = (message.get("content") or "").rsplit("</think>",1)[-1].strip()
            stop = choice.get("finish_reason")
            info.update(finish_reason=stop, visible_chars=len(content), shape=reply_shape(content), usage=body.get("usage"))
            calls = message.get("tool_calls") or []
            if stop == "length":
                reason = "输出被截断"
            elif calls and tools and all(c.get("type") == "function" and c.get("function", {}).get("name")
                                        and isinstance(c["function"].get("arguments"), str) for c in calls):
                reason = "调用工具"
                return {"role":"assistant","content":None,"tool_calls":calls}
            elif calls or stop == "tool_calls" or re.search(r"<\s*/?\s*(?:[｜|]+DSML|tool_call\b|function_calls\b)", content, re.I):
                reason = "仅有工具标记或参数无效"
            elif not content:
                reason = "空正文"
            elif stop != "stop":
                reason = "模型未正常完成交稿"
            elif manager or not tools or content.lstrip().startswith(("{","```json")):
                try:
                    data = json.loads(content.removeprefix("```json").removesuffix("```").strip())
                except ValueError:
                    data = None
                if not isinstance(data, dict):
                    if data is None and not manager and is_role_prose(content, stop):
                        reason = "交稿（纯文本）"
                        return content
                    reason = "缺少结构化交稿"
                elif manager and data.get("decision") == "abstain" and isinstance(data.get("reason"), str) and data["reason"].strip():
                    reason = "经理主动弃权"
                    raise ManagerAbstained("研究经理依据不足，主动弃权：" + str(data["reason"])[:350])
                elif manager and data.get("decision") == "propose" and all(isinstance(data.get(k), str) and data[k].strip()
                                                                         for k in ("hypothesis","control","falsifier")):
                    reason = "交稿"
                    return f"假设：{data['hypothesis']}\n对照：{data['control']}\n证伪条件：{data['falsifier']}"
                elif not manager and isinstance(data.get("report"), str):
                    report = data["report"].strip()
                    if is_role_prose(report, stop):
                        reason = "交稿"
                        return report
                    reason = "报告字段缺少有效研究正文"
                else:
                    reason = "缺少有效经理提案" if manager else "缺少角色报告字段"
            else:
                if is_role_prose(content, stop):
                    reason = "交稿（纯文本）"
                    return content
                reason = "缺少有效研究正文"
        except (requests.Timeout, requests.ConnectionError) as exc:
            reason = type(exc).__name__
        finally:
            record(dict(info, duration_s=round(time.monotonic() - started, 2), status=reason or "请求异常"))
    raise RoleReplyError(reason or "缺少可用交稿")
