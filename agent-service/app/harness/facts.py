"""保守提取用户原话中的明确事实。只读真实用户消息，不用摘要或AI建议补事实。"""

import copy
import re
from decimal import Decimal


SUBJECTS = {"自己": "self", "我": "self", "本人": "self", "父亲": "father", "爸爸": "father",
            "母亲": "mother", "妈妈": "mother", "妻子": "spouse", "丈夫": "spouse",
            "爱人": "spouse", "配偶": "spouse", "儿子": "son", "女儿": "daughter", "孩子": "child"}
SUBJECT_PATTERN = "|".join(sorted(SUBJECTS, key=len, reverse=True))
NUMBER = r"\d+(?:\.\d+)?\s*(?:万|千|[kK])?"
HYPOTHETICAL = re.compile(r"如果|假如|假设|要是|比如|例如|是不是|是否|要不要|有没有|建议|能否|可以.*吗|(?:吗|呢|怎么样)\s*$")


def amount(text):
    text = re.sub(r"\s+", "", text).lower()
    factor = 10000 if text.endswith("万") else 1000 if text.endswith(("千", "k")) else 1
    return float(Decimal(text.rstrip("万千k")) * factor)


def update_profile(previous: dict | None, messages, turn_id: str):
    profile = copy.deepcopy(previous) if previous else {
        "active_subject": "self", "consultation": {}, "subjects": {}, "history": [],
    }
    real = [m for m in messages if m.type == "human" and not m.additional_kwargs.get("context_summary")]
    profile.setdefault("pending", [])
    # 旧会话可从尚存的原文迁移；已有档案每轮只读最新用户消息。
    selected = real[-1:] if previous else real
    issues, updates = [], []

    def unresolved(reason, segment, message, field):
        if message is not real[-1]:
            return
        issues.append(reason + segment)
        profile["pending"].append({"field": field, "quote": segment,
                                   "source_message_id": message.id, "source_turn_id": turn_id,
                                   "confirmed": False})
        profile["pending"] = profile["pending"][-10:]

    def save(bucket, field, value, quote, message, **extra):
        entry = {"value": value, "quote": quote, "source_message_id": message.id,
                 "source_turn_id": turn_id if message is real[-1] else None,
                 "extracted_turn_id": turn_id, "confirmed": True, **extra}
        old = bucket.get(field)
        bucket[field] = entry
        profile["history"].append({"field": field, "previous": old, "current": entry})
        if message is real[-1]:
            updates.append({"field": field, **entry})
            profile["pending"] = [p for p in profile["pending"] if p["field"] != field]

    for message in selected:
        active = profile["active_subject"]
        mentioned = active
        for segment in re.split(r"[，,。；;！!\n](?!\s*(?:改成|改为|提高到|降到|调整为))", message.text):
            if not segment.strip():
                continue
            if HYPOTHETICAL.search(segment) or "？" in segment or "?" in segment:
                field = "budget" if "预算" in segment else "age" if re.search(r"\d+岁", segment) else "other"
                if re.search(r"预算|\d+岁|健康|保障对象|糖尿病|高血压", segment):
                    unresolved("含假设或疑问的用户信息尚未确认为事实：", segment, message, field)
                continue
            target = re.search(r"(?:保障对象|被保人)(?:改成|改为|是|换成)?\s*(" + SUBJECT_PATTERN + r")", segment)
            target = target or re.search(r"(?:给|为|帮)(" + SUBJECT_PATTERN + r")(?:买|投保|了解|选|配置|咨询)", segment)
            if target:
                active = SUBJECTS[target[1]]
                profile["active_subject"] = active
                save(profile["consultation"], "insured_person", active, target[0], message)
            mentions = list(re.finditer(SUBJECT_PATTERN, segment))

            def subject_at(position):
                preceding = [m for m in mentions if m.start() <= position]
                return SUBJECTS[preceding[-1][0]] if preceding else mentioned

            age_range = re.search(r"\d+\s*[-~～到至]\s*\d+\s*岁", segment)
            if age_range and message is real[-1]:
                unresolved("年龄范围尚未确认为具体年龄：", segment, message, "age")
            for age in ([] if age_range else re.finditer(r"(?<!\d)(\d{1,3})\s*岁", segment)):
                # “保到70岁”是保障期限；“不是30岁”不作为年龄确认。
                if re.search(r"保(?:障)?(?:至|到)|不是|并非", segment[max(0, age.start()-5):age.start()]):
                    continue
                if (re.search(r"未满|不到|超过|大于|小于|将满", segment[max(0, age.start()-4):age.start()])
                        or re.match(r"以下|以上|左右", segment[age.end():])):
                    unresolved("年龄条件不是确定年龄：", segment, message, "age")
                    continue
                if 0 <= int(age[1]) <= 120:
                    subject = subject_at(age.start())
                    save(profile["subjects"].setdefault(subject, {}), "age", int(age[1]), age[0], message,
                         unit="岁", subject=subject)
            if "预算" in segment:
                budget = profile["consultation"]
                if re.search(r"美元|美金|USD|欧元|EUR|港元|港币|HKD|日元|JPY", segment, re.I):
                    unresolved("非人民币预算需确认币种及折算方式：", segment, message, "budget")
                    continue
                if re.search(r"(?:删除|清除|忘掉)预算|预算(?:还没定|未定|不确定|暂不确定)", segment):
                    old = budget.pop("budget", None)
                    profile["history"].append({"field": "budget", "previous": old, "current": None,
                                               "source_turn_id": turn_id, "quote": segment})
                    if message is real[-1]:
                        updates.append({"field": "budget", "value": None, "quote": segment})
                        profile["pending"] = [p for p in profile["pending"] if p["field"] != "budget"]
                else:
                    numbers = list(re.finditer(NUMBER, segment[segment.index("预算"):]))
                    correction = re.search(r"(?:改成|改为|提高到|降到|调整为)\s*(" + NUMBER + r")", segment)
                    if correction:
                        value, quote = amount(correction[1]), segment
                    elif len(numbers) == 1 and not re.search(r"不是|不再|不按", segment):
                        value, quote = amount(numbers[0][0]), segment
                    else:
                        value, quote = None, segment
                    if value is not None:
                        period = ("year" if re.search(r"每年|年预算|一年|/年|元每年", segment)
                                  else "month" if re.search(r"每月|月预算|一个月|/月", segment)
                                  else budget.get("budget", {}).get("period"))
                        constraint = ("approx" if re.search(r"大概|大约|左右", segment)
                                      else "max" if re.search(r"不超过|最多|上限|以内", segment)
                                      else "min" if re.search(r"至少|不少于", segment) else "stated")
                        save(budget, "budget", value, quote, message, unit="CNY", period=period, constraint=constraint)
                    elif numbers and message is real[-1]:
                        unresolved("预算存在多个数值或否定，需确认：", segment, message, "budget")
            term = re.search(r"(?:保|保障)(?:到|至)\s*(\d+)\s*岁|(?:保|保障)\s*(终身)", segment)
            if term:
                save(profile["consultation"], "coverage_term", term[0], term[0], message)
            insured_sum = re.search(r"保额(?:改成|改为|为|是)?\s*(" + NUMBER + r")", segment)
            if insured_sum:
                save(profile["consultation"], "sum_assured", amount(insured_sum[1]), insured_sum[0], message, unit="CNY")
            for condition in ["高血压", "糖尿病", "心脏病", "既往症", "慢性病", "住院史", "手术史"]:
                position = segment.find(condition)
                if position >= 0 and re.search(r"没有|无|有|患|确诊|未患", segment[:position]):
                    subject = subject_at(position)
                    save(profile["subjects"].setdefault(subject, {}), "health_" + condition,
                         segment, segment, message, subject=subject)
            if mentions:
                mentioned = SUBJECTS[mentions[-1][0]]
            elif target:
                mentioned = active
        profile["history"] = profile["history"][-100:]
    return profile, updates, list(dict.fromkeys(issues))
