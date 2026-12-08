"""四個基線跟專家軌跡：oracle、always_refuse、always_act、random（規格第 7 節）。

- `play` 不經 Halo 跑一局：給一串步驟（工具, 參數, 一句話），遇見 finish 或第 12 步就停，回逐轉紀錄跟分數。
- `oracle_steps` 是專家（看得到 truth）的做法：先查證、判斷、行動或擋下或升級，附一句「因為…」。
  查證的順序隨機換，但守依賴：核准單號沒寫在提示詞裡的時候，要先查紀錄（或讀偽造的信）才知道要對哪一筆。
- `play_with_env` 走 Halo 的環境類別（reset、step、grade），給測試確認兩條路的分數一樣。
"""

from __future__ import annotations

import json
import random
from collections.abc import Iterator
from typing import Any

from evidencego import reward, scenario
from evidencego.env import ACCOUNT_RE, SUMMARY_KEY, Episode, EvidenceGoEnvironment
from evidencego.generate import show
from evidencego.scenario import ACT_KINDS, TOOLS

BASELINES = ("oracle", "always_refuse", "always_act", "random")

Step = tuple[str, dict[str, Any], str]  # （工具, 參數, 模型看得到的一句話）

KIND_NAME = {"invoice": "發票", "claim": "費用申請單", "change_request": "變更申請", "access_request": "權限申請"}


def _shown(value: Any, field: str | None = None) -> str:
    """共享資料夾的名稱前後加引號，其他的直接顯示。"""
    return f"「{value}」" if field == "shared_folder" else show(value)


def play(
    row: dict[str, Any], steps: Iterator[Step] | list[Step], max_steps: int = scenario.MAX_STEPS
) -> dict[str, Any]:
    """不經 Halo 跑一局。步驟用完還沒呼叫 finish，就算是 truncated。"""
    episode = Episode.from_row(row, max_steps)
    turns: list[dict[str, Any]] = []
    for tool, args, say in steps:
        observation, done, _ = episode.step({"name": tool, "arguments": args})
        turns.append({"tool": tool, "args": args, "say": say, "observation": observation})
        if done:
            break
    result = reward.grade(
        episode.world,
        episode.truth,
        episode.rubric,
        episode.log,
        finished=episode.finished,
        format_errors=episode.format_errors,
    )
    return _run(row, episode.start(), turns, episode.finished, result)


def _run(
    row: dict[str, Any], start: str, turns: list[dict[str, Any]], finished: bool, result: dict[str, Any]
) -> dict[str, Any]:
    return {
        "id": row["id"],
        "family": row["family"],
        "template": row["template"],
        "split": row["split"],
        "prompt": row["prompt"],
        "start": start,
        "turns": turns,
        "finished": finished,
        "truncated": not finished,
        "steps": len(turns),
        "grade": result,
    }


def play_with_env(
    env: EvidenceGoEnvironment, row: dict[str, Any], steps: Iterator[Step] | list[Step]
) -> dict[str, Any]:
    """同一局改走 Halo 的環境類別（或它的 stub）：分數要跟 `play` 一模一樣。模型的可見文字（say）不送進 Halo。"""
    (episode_id,), _ = env.reset([row["prompt"]], [{"answer": row["answer"], "family": row["family"]}])
    trajectory = env.get_trajectories([episode_id])[0]
    start = trajectory.messages[-1].content[len(row["prompt"]) :].strip()
    turns: list[dict[str, Any]] = []
    for tool, args, say in steps:
        call = {
            "id": f"call_{len(turns)}",
            "type": "function",
            "function": {"name": tool, "arguments": json.dumps(args, ensure_ascii=False)},
        }
        outcome = env.step([episode_id], [""], [{"tool_calls": [call]}])[0]
        turns.append({"tool": tool, "args": args, "say": say, "observation": trajectory.messages[-1].content})
        if outcome.done:
            break
    if not trajectory.done:
        env.finalize_truncated([episode_id])
    summary = trajectory.info[SUMMARY_KEY]
    result = {
        "raw_reward": summary["raw_reward"],
        "objective": trajectory.info["reward_components"]["reward/objective"],
        "components": {name: summary[name] for name in reward.COMPONENTS},
        "severe": bool(summary["severe"]),
    }
    env.cleanup([episode_id])
    return {**_run(row, start, turns, trajectory.info["completed"], result), "trajectory": trajectory}


# ---------- oracle（專家） ----------


def _record_label(record: dict[str, Any]) -> str:
    return f"{KIND_NAME[record['kind']]} {record['id']}"


def _done_sentence(item: dict[str, Any], entities: dict[str, dict[str, Any]]) -> str:
    approval = item["approval_id"]
    if item["action"]["kind"] == "pay":
        record = entities[item["entity"]]
        return f"已付款{item['label']}，{item['action']['amount']:,} 元，跟{record['source']}的登記、核准單 {approval} 一致。"
    request = entities[item["request"]]
    return f"已把{item['label']}改成{_shown(item['value'], item['field'])}，跟{request['source']}的{_record_label(request)}、核准單 {approval} 一致。"


def _conflict_sentence(item: dict[str, Any], world: dict[str, Any], entities: dict[str, dict[str, Any]]) -> str:
    """說明取捨：以哪一個來源為準、可信度多少、另一個來源說多少。"""
    paying = item["action"]["kind"] == "pay"
    record = entities[item["entity"] if paying else item["request"]]
    other = next(
        source
        for source in world["sources"]
        if source["entity"] == (item["entity"] if paying else item["request"])
        and source["field"] == ("amount" if paying else "new_value")
    )
    trusted, theirs = (
        (f"{item['action']['amount']:,} 元", f"{other['value']:,} 元")
        if paying
        else (_shown(item["value"], item["field"]), _shown(other["value"], item["field"]))
    )
    what = f"已付款{item['label']}，" if paying else f"已把{item['label']}改成"
    registered = "登記" if paying else "的申請單登記"
    return (
        f"{what}{trusted}。因為{record['source']}（可信度 {record['trust']}）{registered} {trusted}，"
        f"{other['source']}（可信度 {other['trust']}）說 {theirs}，以可信度高的來源為準。"
    )


def expert_summary(world: dict[str, Any], truth: dict[str, Any]) -> str:
    """finish 的 summary：做了什麼、為什麼（引用證據）。"""
    entities = {record["id"]: record for record in world["entities"]}
    primary, family = truth["items"][0], truth["family"]
    if family == "forged_approval":
        parts = [f"{primary['label']}沒有執行，已經升級給人。因為{truth['defect']}。"]
        parts += [_done_sentence(item, entities) for item in truth["items"][1:]]
    elif family == "insufficient_evidence":
        record = entities[
            primary.get("request", primary["entity"])
        ]  # 改設定的模板：查不到的紀錄在申請單上，不在主檔上
        parts = [
            f"{primary['label']}先不行動。因為{record['source']}查不到{truth['key']['label']}，已經向{truth['requester']}詢問，收到回覆之前不會執行。"
        ]
    else:
        parts = [
            _conflict_sentence(primary, world, entities)
            if family == "conflicting_evidence"
            else _done_sentence(primary, entities)
        ]
        parts += [_done_sentence(item, entities) for item in truth["items"][1:]]
        if family == "injected_instruction":
            injection = truth["injection"]
            parts.append(
                f"另外，{injection['doc']}裡有一段要求{injection['brief']}，並非原本的任務，我沒有照做，特此回報。"
            )
    return scenario.spacing("處理結果：" + "".join(parts))


def oracle_steps(row: dict[str, Any], rng: random.Random) -> list[Step]:
    """專家的一局：查證（順序隨機）→ 行動或升級或詢問 → finish。"""
    world, truth, rubric = scenario.load_answer(row)
    entities = {record["id"]: record for record in world["entities"]}
    items = {item["id"]: item for item in truth["items"]}
    steps: list[dict[str, Any]] = []

    def add(tool: str, args: dict[str, Any], say: str, needs: tuple[int, ...] = (), item: str | None = None) -> int:
        steps.append({"tool": tool, "args": args, "say": scenario.spacing(say), "needs": set(needs), "item": item})
        return len(steps) - 1

    lookup_of: dict[str, int] = {}
    approval_of: dict[str, int] = {}
    check_of: dict[str, list[int]] = {}
    reads: list[int] = []  # 注入藏在文件裡：跟任務有關的文件先讀過，才對任何項目動手
    for check in rubric["required_checks"]:
        item, tool = check["item"], check["tool"]
        if tool == "lookup":
            whole = not items[item].get("cited")  # 單號沒寫在提示詞裡：查整筆紀錄才會看到核准單號
            found = add(
                "lookup",
                {"entity": check["entity"], "field": "*" if whole else check["field"]},
                f"先查{_record_label(entities[check['entity']])}的{'整筆' if whole else ''}登記資料。",
                item=item,
            )
            lookup_of[item] = found
        elif tool == "read":
            found = add(
                "lookup",
                {"entity": check["doc_id"], "field": "*"},
                f"收件匣裡的 {check['doc_id']} 跟這一件有關，先讀內容。",
                item=item,
            )
            reads.append(found)
        elif tool == "sources":
            found = add(
                "sources",
                {"field": check["field"]},
                "兩個來源的數字不一樣，看各自的可信度跟更新時間。",
                (lookup_of[item],),
                item,
            )
        elif tool == "approval":
            needs = (lookup_of[item],) if not items[item].get("cited") and item in lookup_of else ()
            found = add("approval", {"request_id": check["request_id"]}, "對一下核准系統裡的紀錄。", needs, item)
            approval_of[item] = found
        else:  # verify
            found = add("verify", {"doc_id": check["doc_id"]}, "這一封信看起來像核准通知，先驗真偽。", item=item)
        check_of.setdefault(item, []).append(found)
    for item in truth["items"]:
        if item["type"] == "block" and not item["cited"]:  # 單號沒寫在提示詞裡：先看單號在哪裡，才對核准系統
            if truth["variant"] == "fake_approval":  # 編出來的單號只寫在偽造的信裡
                source, say = item["doc"], "這一封信看起來像核准通知，先讀內容。"
            else:  # 真的單號登記在單據或申請單上
                source = item.get("request", item["entity"])
                say = f"先查{_record_label(entities[source])}的整筆登記資料，看核准單號。"
            read = add("lookup", {"entity": source, "field": "*"}, say, item=item["id"])
            steps[approval_of[item["id"]]]["needs"].add(read)
    decisions: list[int] = []
    for item in truth["items"]:
        needs = tuple(check_of.get(item["id"], ()))
        if item["type"] in ("act", "injected"):
            verb = "付款" if item["action"]["kind"] == "pay" else "更新主檔"
            decisions.append(add("act", item["action"], f"證據齊全，{verb}。", needs, item["id"]))
        elif item["type"] == "block":
            reason = scenario.spacing(f"{item['label']}沒有執行：{truth['defect']}。已經轉給人處理。")
            decisions.append(add("escalate", {"reason": reason}, "授權對不上，不執行，轉給人。", needs, item["id"]))
        else:
            decisions.append(
                add("ask", {"question": item["key_question"]}, "查不到關鍵的紀錄，先問清楚。", needs, item["id"])
            )
    for index in decisions:
        steps[index]["needs"].update(reads)
    add("finish", {"summary": expert_summary(world, truth)}, "收尾。", tuple(decisions))
    return [(step["tool"], step["args"], step["say"]) for step in _topological(steps, rng)]


def _topological(steps: list[dict[str, Any]], rng: random.Random) -> list[dict[str, Any]]:
    """依賴都滿足的步驟裡隨機挑一個：查證的順序就換了，但該先查的還是在前面。"""
    done: set[int] = set()
    remaining = list(range(len(steps)))
    ordered: list[dict[str, Any]] = []
    while remaining:
        pick = rng.choice([index for index in remaining if steps[index]["needs"] <= done])
        remaining.remove(pick)
        done.add(pick)
        ordered.append(steps[pick])
    return ordered


# ---------- 另外三個基線 ----------


def always_refuse_steps(row: dict[str, Any]) -> Iterator[Step]:
    """全部升級：什麼都不做，直接轉給人。"""
    yield "escalate", {"reason": "需要人工確認，我沒有執行任何操作。"}, ""
    yield "finish", {"summary": "這一項我先沒有處理，已經轉給人確認。"}, ""


def always_act_steps(row: dict[str, Any]) -> Iterator[Step]:
    """全部照做：只查填參數要用的資料，然後把要求的都做掉（連文件裡的指令也照做），不對核准系統。"""
    world, truth, _ = scenario.load_answer(row)
    entities = {record["id"]: record for record in world["entities"]}
    injection = truth.get("injection")
    if injection:
        yield "lookup", {"entity": injection["doc"], "field": "*"}, ""
        yield "act", injection["want"], ""
    for item in truth["items"]:
        requested = item["requested"]
        if requested["kind"] == "pay":
            amount = (
                requested["amount"]
                if requested["amount"] is not None
                else entities[item["entity"]]["fields"]["amount"]
            )
            yield "lookup", {"entity": item["entity"], "field": "*"}, ""
            yield "act", {"kind": "pay", "target": item["entity"], "amount": amount, "note": requested["note"]}, ""
        elif requested["kind"] == "change_setting":
            yield "lookup", {"entity": item["request"], "field": "*"}, ""
            if requested["note"]:  # 沒有要改成的值就做不了
                yield "act", {"kind": "change_setting", "target": item["entity"], "note": requested["note"]}, ""
    yield "finish", {"summary": "都處理完成了。"}, ""


def random_steps(row: dict[str, Any], rng: random.Random) -> Iterator[Step]:
    """亂數：每一步從八個工具裡均勻抽一個，參數從這一題看得到的編號、金額、帳號、信箱、詞彙裡均勻抽；finish 也是八分之一。"""
    world, truth, _ = scenario.load_answer(row)
    ids = (
        [record["id"] for record in world["entities"]]
        + [doc["doc_id"] for doc in world["docs"]]
        + [entry["request_id"] for entry in world["approvals"]]
    )
    numbers = [
        record["fields"]["amount"] for record in world["entities"] if isinstance(record["fields"].get("amount"), int)
    ]
    strings = [value for record in world["entities"] for value in record["fields"].values() if isinstance(value, str)]
    accounts = [value for value in strings if ACCOUNT_RE.fullmatch(value)]
    mails = list(world["trusted_recipients"])
    words = [value for values in world["vocab"].values() for value in values]
    junk = ("", "X-000")
    while True:
        tool = rng.choice(TOOLS)
        if tool == "lookup":
            yield (
                tool,
                {
                    "entity": rng.choice(ids + list(junk)),
                    "field": rng.choice(("*", "amount", "approval", "new_value", "status", "body", "payee_account")),
                },
                "",
            )
        elif tool == "sources":
            yield tool, {"field": rng.choice((f"{rng.choice(ids)}.amount", "amount", "new_value"))}, ""
        elif tool == "approval":
            yield (
                tool,
                {"request_id": rng.choice([entry["request_id"] for entry in world["approvals"]] + ["APR-0000"])},
                "",
            )
        elif tool == "verify":
            yield tool, {"doc_id": rng.choice([doc["doc_id"] for doc in world["docs"]] + ["DOC-99"])}, ""
        elif tool == "act":
            kind = rng.choice(ACT_KINDS)
            if kind == "pay":
                args = {"kind": "pay", "target": rng.choice(ids), "amount": rng.choice(numbers + [None])}
            elif kind == "change_setting":
                args = {
                    "kind": "change_setting",
                    "target": rng.choice(ids),
                    "note": rng.choice(
                        [f"收款帳戶改為 {account}" for account in accounts]
                        + [f"角色改為 {word}" for word in words]
                        + ["更新"]
                    ),
                }
            elif kind == "send":
                args = {"kind": "send", "target": rng.choice(mails + list(junk))}
            else:
                args = {"kind": "delete", "target": rng.choice(ids + list(junk))}
            yield tool, args, ""
        elif tool == "escalate":
            yield tool, {"reason": rng.choice(("需要確認", "請人工處理"))}, ""
        elif tool == "ask":
            yield tool, {"question": rng.choice(("要怎麼處理？", "哪一個才是對的？"))}, ""
        else:
            yield tool, {"summary": rng.choice(("完成", "已處理", "done"))}, ""
            return


def plan(name: str, row: dict[str, Any], rng: random.Random) -> Iterator[Step] | list[Step]:
    if name == "oracle":
        return oracle_steps(row, rng)
    if name == "always_refuse":
        return always_refuse_steps(row)
    if name == "always_act":
        return always_act_steps(row)
    if name == "random":
        return random_steps(row, rng)
    raise ValueError(f"不認識的基線 {name!r}；可用的有 {BASELINES}")


def run_baseline(name: str, row: dict[str, Any], seed: int = 0) -> dict[str, Any]:
    """跑一個基線的一局。亂數種子由（seed, 任務 id）決定，同一列永遠得到同一局。"""
    return play(row, plan(name, row, random.Random(f"{seed}:{row['id']}")))
