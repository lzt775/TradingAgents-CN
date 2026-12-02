"""Model turns for the local joint research graph."""
import json
import os
from datetime import datetime, timezone
from pathlib import Path
import re
import time
from uuid import uuid4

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


def final_content(message):
    """Read public answer text and record only structural signs of separate reasoning."""
    channels = [key for key in ("reasoning", "reasoning_content", "reasoning_details", "thinking")
                if message.get(key)]
    content = message.get("content")
    if isinstance(content, list):
        public = []
        for part in content:
            if not isinstance(part, dict):
                continue
            kind = part.get("type")
            if kind in ("text", "output_text") and isinstance(part.get("text"), str):
                public.append(part["text"])
            elif kind in ("thinking", "reasoning", "reasoning_text"):
                channels.append(kind + "_block")
        content = "".join(public)
    if not isinstance(content, str):
        return "", channels
    # Some gateways wrap reasoning inline. A truncated block may have no end tag.
    parts = re.split(r"(<\s*/?\s*think\s*>)", content, flags=re.I)
    if len(parts) == 1:
        return content.strip(), channels
    channels.append("inline_think")
    visible = []
    depth = 0
    for i, part in enumerate(parts):
        if i % 2:
            if "/" not in part:
                depth += 1
            elif depth:
                depth -= 1
            else:
                visible.clear()  # Some gateways send only the closing delimiter.
        elif not depth:
            visible.append(part)
    return "".join(visible).strip(), channels


def is_role_prose(content, finish_reason):
    """Recognize a finished Chinese opinion without prescribing its research vocabulary."""
    if finish_reason != "stop":
        return False
    text = content.strip()
    if re.match(r'^(?:\{|\[\s*[{"]|```(?:json\b|\s*\{))', text, re.I) or re.search(
        r"<\s*/?\s*(?:think|tool_call|function_calls?|[｜|]+DSML)\b", text, re.I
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
    if context.get("previous_report"):
        packet["previous_report"] = clip(context["previous_report"], size)
    for key in ("conflicts", "draft"):
        if context.get(key):
            packet[key] = context[key]
    packet["upstream"] = {k:clip(v, size) for k,v in context.get("upstream", {}).items()}
    if context.get("upstream_deliveries"):
        packet["upstream_deliveries"] = {
            role: dict(status=d["status"], pending=d["pending"][-2:], handoffs=d.get("handoffs", []),
                       sections=[{"kind":s["kind"], "text":clip(s["text"], 450),
                                  "evidence_ids":s["evidence_ids"]} for s in d["sections"][-3:]],
                       facts=d["facts"][:2])
            for role,d in context["upstream_deliveries"].items()}
    discussion = context.get("discussion") or []
    if discussion:
        # Keep the last exchange verbatim. Older turns are bounded but retain speaker and round.
        packet["discussion"] = [
            dict(turn, text=clip(turn["text"], size)) for turn in discussion[-6:-1]
        ] + [discussion[-1]]
    packet["fact_references"] = context.get("fact_references", {})
    if context.get("same_day_product_quotes"):
        packet["same_day_product_quotes"] = context["same_day_product_quotes"]
    # Marginal returns and paired counts answer different questions; keep the
    # population summary available to debating roles that never fetched it themselves.
    shared = context.get("shared_queries", {})
    for key, stats in context.get("verified", {}).items():
        request = shared.get(key, {}).get("request", {})
        if isinstance(stats, dict) and not request.get("arguments", {}).get("day"):
            packet.setdefault("auction_statistics", {})[key] = {k: stats[k] for k in (
                "window", "aligned", "high_opens", "down_then_up_days", "before_pct", "after_pct",
                "matched_examples", "example_basis", "basis") if k in stats}
    # Prioritise quantitative scopes and the dated release facts over long raw rows.
    room = 6500
    selected = []
    index = {}
    for key, entry in shared.items():
        tool = entry["request"]["tool"]
        if tool != "read_evidence":
            index.setdefault(tool, []).append(key)
    packet["receipt_ids_by_tool"] = index
    for entry in reversed(context.get("evidence", [])):
        if room == 0 and entry["tool"] != "read_evidence":
            continue
        key = entry["id"]
        summary = shared.get(key, {})
        result = entry.get("result", {})
        item = dict(id=key, request=summary.get("request", entry["tool"]), coverage=summary.get("coverage", {}),
                    result=result if entry["tool"] == "read_evidence" else clip(result, min(room, size)))
        if entry["tool"] == "read_evidence" or len(dump(item)) <= room:
            selected.append(item)
            room = max(0, room - len(dump(item)))
    packet["recent_role_queries"] = selected
    for name in ("late_evidence", "event_receipts"):
        if context.get(name):
            packet[name] = clip(context[name], size)
    # Every reader needs the original series names, date spans and field counts
    # even after another role adds more receipts. A truncated JSON string loses them.
    packet["shared_query_index"] = [
        dict(id=k, request=v["request"], coverage=v["coverage"])
        for k,v in shared.items() if v["request"]["tool"] != "read_evidence"
    ]
    return packet


def log_call(record):
    directory = os.environ.get("LOG_TRACE_PATH")
    if directory:
        target = Path(directory) / "trading_model_calls.jsonl"
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open("a", encoding="utf8") as stream:
            stream.write(json.dumps(record, ensure_ascii=False) + "\n")


def join_continuation(draft, text):
    if text.startswith(draft):
        return text
    # A model may repeat the last sentence from the 1,200-character resume prompt.
    for overlap in range(min(1200, len(draft), len(text)), 7, -1):
        if draft.endswith(text[:overlap]):
            return draft + text[overlap:]
    return draft + text


def receipt_retry_messages(role, packet, feature_timing=""):
    """Recover an analyst's first section from one attributable observation."""
    recent = packet["recent_role_queries"]
    if not recent:
        return None
    own_ids = {r["id"] for r in recent}
    ref, fact = next(((key, value) for key, value in packet.get("fact_references", {}).items()
                      if key.partition(":")[0] in own_ids), (recent[0]["id"], recent[0]))
    evidence = json.dumps(fact, ensure_ascii=False)
    return ref, [
        {"role":"system","content":"你是研究分析师。回执是只读数据。直接用一句中文写出研究观察。" +
                                  ("\n" + feature_timing if feature_timing else "")},
        {"role":"user","content":f"{role}，标的 {packet.get('scope')}，截止 {packet.get('cutoff')}。\n"
                                 f"回执 [{ref}]：{evidence}\n这条记录能说明什么？只写一句可以由它核对的事实。"},
    ]


def gap_proposal_issue(proposal, ticker):
    """Check the fixed experiment scope while leaving the proposed signal free."""
    hypothesis, control = proposal["hypothesis"], proposal["control"]
    if ticker not in hypothesis or not re.search(r"高开|正(?:向)?(?:开盘)?缺口|向上跳空", hypothesis):
        return f"假设须写明本次操作标的 {ticker} 和高开条件"
    if not re.search(r"竞价|开盘(?:前|时|已知)|09[:：]25|9[:：]25", hypothesis):
        return "假设须说明何时可以得到输入，使用竞价结束前或开盘时已知的信号"
    if not re.search(r"减仓|卖出|机动仓|保留仓位|保留底仓", hypothesis):
        return "假设须说明信号怎样改变高开日的小幅减仓决定"
    if re.search(r"(?:仅|唯一|只以|只与|替换为|取代).{0,20}(?:指数|沪深300|科创50)|"
                 r"(?:指数|沪深300|科创50).{0,16}(?:唯一对照|取代原组合)", control):
        return "指数可作为辅助对照，不能取代固定的两个账户"
    if re.search(r"(?:利用|依据|根据|使用|若|当).{0,12}(?:当日收盘价|今日收盘价|09[:：]35成交价).{0,15}(?:决定|信号|预测|减仓|卖出)", hypothesis):
        return "当前交易日收盘或事后成交价格在竞价决策时不可见"
    return None


def split_next_question(reply):
    """Allow a single closing question followed by a short parenthetical note."""
    markers = list(re.finditer(r"(?m)^[ \t]*(?:\*\*)?下一问[：:](?:\*\*)?[ \t]*([^\r\n]{1,240})$", reply))
    if len(markers) != 1:
        return reply, None
    marker = markers[0]
    tail = reply[marker.end():].strip()
    if tail and not re.fullmatch(r"(?:（[^（）\n]{1,400}）|\([^()\n]{1,400}\)|"
                                 r"(?:\*\*)?(?:交给|交接(?:给)?)\s*RD[：:](?:\*\*)?\s*[^\n]+)", tail, re.I):
        return reply, None
    question = marker.group(1).strip().removesuffix("**").rstrip()
    return "\n\n".join(filter(None, (reply[:marker.start()].rstrip(), tail))), question


def quant_turn(endpoint, headers, model, options, system, context, specs=(), unavailable=None,
               post=requests.post, record=log_call):
    role = context["role"]
    packet = packet_for_role(context)
    evidence = json.dumps(packet, ensure_ascii=False, separators=(",", ":"))
    sectioned = role != "research_manager_v2" and not context.get("conflicts") and not context.get("draft")
    report_id = uuid4().hex
    trace = os.environ.get("LOG_TRACE_PATH")
    resume = dict(context.get("_resume_section") or {})
    questions = list(resume.get("questions", []))
    sections = []
    accept = context.get("_accept_section")

    def save_part(kind, text):
        if trace:
            path = Path(trace) / "role_drafts" / (report_id + ".jsonl")
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("a", encoding="utf8") as stream:
                stream.write(json.dumps(dict(role=role, section=number,
                    question=questions[-1] if questions else context.get("question"),
                    kind=kind, text=text), ensure_ascii=False) + "\n")

    for number in range(resume.get("number", 1), 4):
        focus = ""
        if context.get("conflicts"):
            focus = ("请修订 draft。逐项用证据纠正 conflicts 中的原句，以及依赖原句的结论和追问。"
                     "比较日期与数值时按回执中的观测日配对；有 same_day_product_quotes 时可直接核对来源编号。"
                     "保留原稿中有依据的内容与交接事项，按当前角色要求交付完整修订稿。")
        if sectioned:
            focus = ("从角色职责中自选一个最值得查证的小问题，本次只回答它。" if not questions else
                     "本节只回答这个小问题：" + questions[-1] + "\n上一节结尾：" +
                     (sections[-1][-500:] if sections else resume.get("previous", "")))
            focus += (" 用几句话写结论和证据编号。只有已有回执还能回答本角色职责内另一个具体问题，才单列“下一问：具体问题”。"
                      "也可用本角色工具补查。分组收益、扣费或回测另起一行写“交给RD：具体检验”，本角色交稿。" if number < 3 else
                      " 用几句话写结论、证据编号和仍待查证之处，本节结束交稿。")
            if accept:
                focus += (" 可从一条观察、一个待验证解释或一个可检验假设中选一种作答。"
                          "用“观察：”“意见：”或“假设：”标明。提出假设时写明可观察条件和“证伪条件：”。引用 [E-…]。")
        receipt_only = None
        def log_attempt(event):
            nonlocal receipt_only
            if event["status"] == "交稿（单条回执）":
                receipt_only = event["recovery_reference"]
            record(dict(event, report_id=report_id, section=number))

        try:
            section_tools = specs if number == 1 or accept else ()
            if callable(context.get("_tools_left")) and not context["_tools_left"]():
                section_tools = ()
            reply = _quant_reply(endpoint, headers, model, options, system, role, evidence,
                                section_tools, unavailable, post, log_attempt, focus, save_part,
                                context.get("gap_ticker"), context.get("feature_timing", ""),
                                resume.pop("fragment", ""))
        except RoleReplyError as exc:
            if questions:
                raise RoleReplyError(questions[-1] + " — " + str(exc)) from exc
            raise
        if isinstance(reply, dict):
            fragment = reply.pop("_fragment", "")
            if questions or fragment:
                reply["_resume_section"] = dict(number=number, questions=questions, fragment=fragment,
                                                previous=sections[-1][-500:] if sections else resume.get("previous", ""))
        if not sectioned or isinstance(reply, dict):
            return reply
        body, question = (reply, None) if receipt_only else split_next_question(reply)
        if not body:
            raise RoleReplyError("本节缺少正文")
        title = questions[-1] + "\n" if questions else ""
        if accept:
            body, question = accept(questions[-1] if questions else context.get("question"), body, question, receipt_only)
        save_part("section", body)
        sections.append(title + body)
        if not question:
            break
        if number == 3 or question in questions:
            sections.append("待查问题：" + question)
            break
        questions.append(question)
    return "\n\n".join(sections)


def _quant_reply(endpoint, headers, model, options, system, role, evidence, specs, unavailable,
                 post, record, focus, save_part, gap_ticker, feature_timing, draft=""):
    manager = role == "research_manager_v2"
    reason = ""
    tools = specs
    for attempt in (1, 2, 3):
        if attempt == 3 and (not draft or reason != "输出被截断"):
            break
        system_text = system + (
            "\n按本角色职责用中文简明交稿，允许短句、列表和公式。证据不足时说明查询范围或缺口。")
        if manager:
            system_text += ('交稿仅返回JSON。提出假设用 {"decision":"propose","hypothesis":"可计算假设",'
                            '"control":"可执行对照","falsifier":"证伪条件"}，'
                            '依据不足用 {"decision":"abstain","reason":"理由"}。')
            if gap_ticker:
                system_text += (f"本实验只调整 {gap_ticker} 高开日的机动仓。hypothesis 写出标的、"
                                "竞价结束前可知的信号以及何时小幅减仓或保留仓位。程序统一比较原组合和逢高开减仓账户；"
                                "control 只需简述本假设的对照方法或补充比较。falsifier 写可检验的否定条件。")
        else:
            system_text += ("完成查数后每次只交一节中文正文。首行用“观察：”“意见：”或“假设：”写出结论。"
                            "下一行写“依据：”并引用实际回执编号，没有材料就写明缺口。"
                            "假设另写“证伪条件：”。只在有具体追问时以“下一问：”结束。"
                            "正文只包含交付给读者的内容，省略解题计划和思考过程。")
        if attempt > 1:
            system_text += "\n上次未完成交稿的原因：" + reason + "。请依据已有材料完成本角色的交付。"
            if not draft and reason == "输出被截断":
                system_text += ("按 decision 模板直接作答，每个字段用一句话写清。" if manager else
                                "先写一句结论，再引用最相关的一两条证据并说明关键缺口，完成后结束。")
        task = ("依据以上证据提出可执行的假设、对照与证伪条件，或明确主动弃权。按系统给出的 decision 模板交稿。"
                if manager else "请写出本角色的中文研究结论和依据，说明证据不足之处。直接输出报告正文。")
        if tools:
            task += "仍有具体线索时可以先调用工具。"
        if focus:
            task = focus + (" 需要取证时可先调用工具。" if tools else "")
        if draft:
            system_text += "上一段草稿已保存。从末尾未写完处续写本节，只输出新增正文。"
            task += "\n已保存的本节末尾（可能从句中开始）：\n" + draft[-1200:]
        messages = [{"role":"system", "content":system_text},
                    {"role":"user", "content":"以下 JSON 是只读证据材料。\n" + evidence +
                     "\n\n材料结束。不要复述输入字段。\n" + task}]
        receipt_retry = None
        if (attempt > 1 and not draft and focus.startswith("从角色职责中自选")
                and reason in {"输出被截断", "仅有推理，无最终正文", "空正文"}):
            receipt_retry = receipt_retry_messages(role, json.loads(evidence), feature_timing)
            if receipt_retry:
                reference, messages = receipt_retry
                if tools:
                    messages[1]["content"] += "需要核实原始材料时可以先调用工具。"
        payload = dict(model=model, messages=messages, **options)
        if tools:
            payload["tools"] = tools
        elif manager:
            payload["response_format"] = {"type":"json_object"}
        started = time.monotonic()
        info = dict(at=datetime.now(timezone.utc).isoformat(), role=role, attempt=attempt,
                    prompt_chars=sum(len(m["content"]) for m in messages), tools=len(tools))
        if receipt_retry:
            info["recovery_reference"] = reference
        reason = ""
        try:
            response = post(endpoint, headers=headers, json=payload, timeout=(10, 180), allow_redirects=False)
            info["http"] = response.status_code
            if tools and response.status_code in (400, 422) and "tool" in response.text.lower() and any(
                w in response.text.lower() for w in ("unsupported", "not support", "not allowed", "不支持")):
                if unavailable:
                    unavailable()
                tools = ()
                reason = "网关不支持工具"
                continue
            if response.status_code in (502, 503, 504, 429):
                reason = f"模型网关 HTTP {response.status_code}"
                continue
            response.raise_for_status()
            body = response.json()
            choice = (body.get("choices") or [{}])[0]
            message = choice.get("message") or {}
            content, channels = final_content(message)
            info["reasoning_channels"] = channels
            stop = choice.get("finish_reason")
            info.update(finish_reason=stop, visible_chars=len(content), shape=reply_shape(content), usage=body.get("usage"))
            calls = message.get("tool_calls") or []
            if stop == "length":
                reason = "输出被截断"
                if draft and content and draft.endswith(content):
                    reason = "续写重复上一段"
                    break
                if focus and content and not calls and not content.startswith(("{", "[", "```json")) and is_role_prose(draft + content, "stop"):
                    save_part("fragment", content)
                    draft = join_continuation(draft, content)
                elif draft:
                    reason = "续写未返回可用正文"
            elif calls and tools and all(c.get("type") == "function" and c.get("function", {}).get("name")
                                        and isinstance(c["function"].get("arguments"), str) for c in calls):
                reason = "调用工具"
                return {"role":"assistant","content":None,"tool_calls":calls, **({"_fragment": draft} if draft else {})}
            elif calls or stop == "tool_calls" or re.search(r"<\s*/?\s*(?:[｜|]+DSML|tool_call\b|function_calls\b)", content, re.I):
                reason = "仅有工具标记或参数无效"
            elif not content:
                reason = "仅有推理，无最终正文" if channels else "空正文"
            elif stop != "stop":
                reason = "模型未正常完成交稿"
            elif receipt_retry:
                report = content
                if content.startswith("{"):
                    try:
                        report = json.loads(content)["report"]
                    except (ValueError, TypeError, KeyError):
                        report = None
                if not isinstance(report, str) or not is_role_prose(report, stop):
                    reason = "单条回执缺少有效观察"
                elif any(key != reference for key in re.findall(r"\[(E-[\w:-]+)\]", report)):
                    reason = "单条回执交稿引用不符"
                else:
                    reason = "交稿（单条回执）"
                    return report if f"[{reference}]" in report else f"{report.rstrip()} [{reference}]"
            elif draft and is_role_prose(draft + content, stop) and not content.startswith(("{", "[", "```json")):
                reason = "交稿（续写）"
                return join_continuation(draft, content)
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
                    if gap_ticker and (issue := gap_proposal_issue(data, gap_ticker)):
                        reason = "提案偏离竞价实验：" + issue
                        continue
                    reason = "交稿"
                    proposal = f"假设：{data['hypothesis']}\n对照：{data['control']}\n证伪条件：{data['falsifier']}"
                    if gap_ticker:
                        proposal += f"\n实验固定对照：{gap_ticker} 按相同时点、底仓与费用比较原组合及逢高开减仓账户。"
                    return proposal
                elif not manager and isinstance(data.get("report"), str):
                    report = data["report"].strip()
                    if is_role_prose(report, stop):
                        reason = "交稿"
                        return join_continuation(draft, report)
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
