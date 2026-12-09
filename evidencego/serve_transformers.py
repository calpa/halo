#!/usr/bin/env python
"""評審的映像檔（`hopper-1.3.0`）裡沒有 vLLM：用 transformers 的 `generate` 擋一個最小的 OpenAI 相容伺服器。

    python -m evidencego.serve_transformers <模型的路徑或 repo> --name <請求時用的模型名> --port 8000

只實作評測會用的三個端點：`GET /v1/models`、`GET /health`（worker 死掉回 503）、`POST /v1/chat/completions`
（`messages`、`tools`、`temperature`、`top_p`、`top_k`、`min_p`、`repetition_penalty`、`max_tokens`）。模板用釘住的那一份
（`evidencego/chat_templates/qwen3-instruct-2507.jinja`），跟訓練、vLLM 一樣。

取樣跟 vLLM 一樣的優先順序：請求有帶的參數照請求（`top_k` 是 -1 或 0 當作關掉），沒帶的不傳、讓 transformers 讀模型的
generation_config；溫度 0 是貪心。一批用同一組參數，所以一次評測只用一種設定。
工具呼叫照 vLLM 0.32 的 Hermes 剖析器的規則（`parse_assistant`）。

一次生幾個：啟動的時候看顯示記憶體的總量決定最多幾列同時在生，分成幾批（`--slots`）輪流，每批最多 `--batch` 列；
選到的值印出來，也可以寫進 `--limits-file`。同時進來的請求湊成一批（最多等 `--wait-ms` 毫秒），每一批分段生
（`--chunk` 個 token 一段），寫完的列先放走。沒有 KV cache 跨請求留著，每一回合都重算整個對話。

牆鐘保護（`--stop-after` 秒，從伺服器啟動算）：滿了以後新的、還在排隊的、還在生的但還沒寫完的列一律回 400
（`type` 是 `wall_clock`），不再生。每一批結束會印 KV 跟 GPU 記憶體的尖峰。
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import math
import queue
import re
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

TEMPLATE = Path(__file__).resolve().parent / "chat_templates" / "qwen3-instruct-2507.jinja"
TEMPLATE_SHA256 = "64f85b198065"
TOOL_CALL = re.compile(r"<tool_call>(.*?)</tool_call>|<tool_call>(.*)", re.S)
TOOL_CALL_START = "<tool_call>"
SAMPLING_KEYS = ("top_p", "top_k", "min_p", "repetition_penalty")
WALL_CLOCK = "wall_clock"
# 一列最壞的情況：提示加上 2048 個新生成的 token，留 8192 個 token 的 KV；KV 最多用到顯示記憶體的這個比例
ROW_TOKENS = 8192
KV_SHARE = 0.55


def check_template() -> str:
    text = TEMPLATE.read_text(encoding="utf-8")
    digest = hashlib.sha256(text.encode("utf-8")).hexdigest()
    if not digest.startswith(TEMPLATE_SHA256):
        raise SystemExit(f"模板的 sha256 是 {digest}，不是釘住的那一份（{TEMPLATE_SHA256}…）")
    return text


def sampling_kwargs(bodies: list[dict]) -> dict:
    """跟 vLLM 一樣：請求有帶的取樣參數照請求，沒帶的不傳（transformers 會讀模型的 generation_config）；溫度 0 是貪心。

    Halo 的評測每個請求都送 temperature、top_p 0.95、top_k -1、min_p 0.0、repetition_penalty 1.0。一批用第一個要取樣的
    請求的參數。
    """
    sampled = [body for body in bodies if body.get("temperature") not in (None, 0)]
    if not sampled:
        return {"do_sample": False}
    body = sampled[0]
    kwargs = {"do_sample": True, "temperature": float(body["temperature"])}
    for key in SAMPLING_KEYS:
        if body.get(key) is not None:
            value = float(body[key])
            kwargs[key] = 0 if key == "top_k" and value <= 0 else value  # transformers 的 top_k 0 是關掉
    return kwargs


def cap_of(body: dict) -> int:
    return int(body.get("max_tokens") or 512)


def parse_assistant(text: str) -> tuple[str | None, list[dict]]:
    """vLLM 0.32 的 Hermes 剖析器（`vllm/tool_parsers/hermes_tool_parser.py` 的 `extract_tool_calls`）逐行照做。

    沒有 `<tool_call>` 就整段是內文。有：每一段用 `json.loads`（JSON 完整、只缺收尾標籤的也算，截斷的時候會這樣），
    取 `name` 跟 `arguments`（參數用 `json.dumps` 轉回字串）；任何一段出任何錯，就整則原文當內文、零個呼叫。
    內文只取第一個 `<tool_call>` 之前的字，空的就是 None。
    """
    if TOOL_CALL_START not in text:
        return text, []
    try:
        calls = []
        for complete, open_ended in TOOL_CALL.findall(text):
            call = json.loads(complete if complete else open_ended)
            calls.append(
                {
                    "type": "function",
                    "function": {"name": call["name"], "arguments": json.dumps(call["arguments"], ensure_ascii=False)},
                }
            )
        content = text[: text.find(TOOL_CALL_START)]
        return (content if content else None), calls
    except Exception:  # JSON 壞掉、不是物件、少了 name 或 arguments
        return text, []


def completion(body: dict, text: str, token_ids: list[int], prompt_tokens: int) -> dict:
    """一段生成的文字變成 OpenAI 的回覆：先照 Hermes 剖析，再定 finish_reason 跟 usage。"""
    content, calls = parse_assistant(text)
    for index, call in enumerate(calls):  # OpenAI 的格式：id 是自己編的，參數在剖析的時候就是 JSON 字串
        call["id"] = f"call_{index}_{int(time.time() * 1000) % 1000000:x}"
    # 撞上限又剛好有完整的工具呼叫也算 length（vLLM 是這樣）：被切斷的那一回合不算寫完
    finish = "length" if len(token_ids) >= cap_of(body) else "tool_calls" if calls else "stop"
    return {
        "id": "chatcmpl-transformers",
        "object": "chat.completion",
        "created": int(time.time()),
        "model": body.get("model") or "",
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": content, "tool_calls": calls or None},
                "finish_reason": finish,
            }
        ],
        "usage": {
            "prompt_tokens": prompt_tokens,
            "completion_tokens": len(token_ids),
            "total_tokens": prompt_tokens + len(token_ids),
        },
    }


def stopped(tokens: list[int], eos: int, pad: int, cap: int) -> int | None:
    """這一列寫完了就回傳它實際的長度（不含結束的 token），還沒寫完回 None。"""
    for position, token in enumerate(tokens):
        if token in (eos, pad):
            return position
    return cap if len(tokens) >= cap else None


def row_budget(gpu_bytes: int, kv_bytes_per_token: int) -> int:
    """最多幾列同時在生：顯示記憶體乘 KV_SHARE，除以一列最壞的 KV。"""
    return max(1, int(gpu_bytes * KV_SHARE // (ROW_TOKENS * kv_bytes_per_token)))


ATTENTIONS = ("flash_attention_2", "sdpa", "eager")


def load_model(name: str):
    """依序試 flash_attention_2、sdpa、eager，載進來以後先生兩個 token 確定那張卡真的跑得動，回傳（模型, 用到哪一個）。

    評審的硬體有 RTX 6000 PRO（Blackwell），flash_attn 在那張卡上可能沒有 kernel：載模型的時候不一定會丟例外，
    第一次生才會。所以每一種都先試生，不行就釋放、換下一個。
    """
    import torch  # noqa: PLC0415
    from transformers import AutoModelForCausalLM  # noqa: PLC0415

    for attention in ATTENTIONS:
        model = None
        try:
            model = AutoModelForCausalLM.from_pretrained(name, dtype="bfloat16", attn_implementation=attention)
            model.to("cuda").eval()
            with torch.inference_mode():
                model.generate(torch.tensor([[1, 2, 3, 4, 5]], device="cuda"), max_new_tokens=2, do_sample=False)
            sys.stderr.write(f"[serve] attention 用 {attention}\n")
            return model, attention
        except Exception as error:
            sys.stderr.write(f"[serve] attention {attention} 不行（{error!r}"[:400] + "），換下一個\n")
            del model
            torch.cuda.empty_cache()
    raise SystemExit(f"三種 attention（{'、'.join(ATTENTIONS)}）在這張卡上都跑不起來")


class Batch:
    """一起生的一組請求：補在左邊的輸入、到現在為止每一列生出的 token、還有哪幾列在等。"""

    def __init__(self, items: list[dict], ids, mask: object, prompt_tokens: list[int]) -> None:
        self.items = items
        self.ids = ids
        self.mask = mask
        self.prompt_tokens = prompt_tokens
        self.tokens: list[list[int]] = [[] for _ in items]
        self.waiting = list(range(len(items)))
        self.cache = None
        self.last = None


class Engine:
    def __init__(
        self,
        model: str,
        name: str,
        batch: int | None,
        wait_ms: int,
        slots: int,
        chunk: int,
        stop_after: float | None,
        seed: int | None,
    ) -> None:
        # torch 跟 transformers 在這裡才 import：測試只 import 這個模組的純函式，機器上不必裝 torch
        import torch  # noqa: PLC0415
        from transformers import AutoTokenizer  # noqa: PLC0415

        self.torch = torch
        self.name = name
        self.wait_s = wait_ms / 1000
        self.slots = max(1, slots)
        self.chunk = chunk
        self.template = check_template()
        self.started = time.monotonic()
        self.stop_after = stop_after
        self.alive = True
        self.tokenizer = AutoTokenizer.from_pretrained(model)
        self.tokenizer.padding_side = "left"  # 新的 token 接在右邊，補的放左邊
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        self.model, self.attention = load_model(model)
        if seed is not None:  # 取樣的亂數種子（一次下在啟動的時候；一批一起生，沒辦法逐請求下種子）
            torch.manual_seed(seed)
        config = self.model.config
        head_dim = getattr(config, "head_dim", None) or config.hidden_size // config.num_attention_heads
        # 一個 token 的 KV：K 跟 V、每一層、每一個 KV 的頭、bf16 兩個 bytes
        self.kv_bytes_per_token = 2 * config.num_hidden_layers * config.num_key_value_heads * head_dim * 2
        self.gpu_bytes = torch.cuda.get_device_properties(0).total_memory
        self.rows_total = row_budget(self.gpu_bytes, self.kv_bytes_per_token)
        if batch is None:
            self.batch = max(1, math.ceil(self.rows_total / self.slots))
        else:
            self.batch = max(1, batch)
            self.rows_total = min(self.rows_total, self.batch * self.slots)
        self.kv_peak_bytes = 0.0
        self.live: list[Batch] = []
        self.queue: queue.Queue = queue.Queue()
        threading.Thread(target=self.work, daemon=True).start()

    def limits(self) -> dict:
        gib = 2**30
        return {
            "gpu_total_gib": round(self.gpu_bytes / gib, 1),
            "gpu": self.torch.cuda.get_device_name(0),
            "attention": self.attention,
            "kv_budget_gib": round(self.gpu_bytes * KV_SHARE / gib, 1),
            "rows_total": self.rows_total,
            "batch": self.batch,
            "slots": self.slots,
        }

    def expired(self) -> bool:
        return self.stop_after is not None and time.monotonic() - self.started > self.stop_after

    def wall_clock_error(self) -> tuple[int, dict]:
        return 400, {
            "error": {
                "type": WALL_CLOCK,
                "message": f"牆鐘保護：滿 {self.stop_after:.0f} 秒，這一局沒有跑完",
                "stop_after_s": self.stop_after,
            }
        }

    def note_memory(self) -> str:
        live = sum(len(group.items) * group.mask.shape[1] for group in self.live) * self.kv_bytes_per_token
        self.kv_peak_bytes = max(self.kv_peak_bytes, live)
        gib = 2**30
        return (
            f"KV 現在 {live / gib:.1f} GB、尖峰 {self.kv_peak_bytes / gib:.1f} GB；"
            f"torch 配置峰值 {self.torch.cuda.max_memory_allocated() / gib:.1f} GB、保留峰值 {self.torch.cuda.max_memory_reserved() / gib:.1f} GB"
        )

    def encode(self, body: dict) -> tuple[str, int]:
        prompt = self.tokenizer.apply_chat_template(
            body["messages"],
            tools=body.get("tools"),
            add_generation_prompt=True,
            chat_template=self.template,
            tokenize=False,
        )
        return prompt, len(self.tokenizer(prompt, add_special_tokens=False)["input_ids"])

    def begin(self, items: list[dict]) -> Batch:
        encoded = [self.encode(item["body"]) for item in items]
        packed = self.tokenizer(
            [text for text, _ in encoded], add_special_tokens=False, padding=True, return_tensors="pt"
        )
        return Batch(
            items,
            packed["input_ids"].to("cuda"),
            packed["attention_mask"].to("cuda"),
            [length for _, length in encoded],
        )

    def generate(self, group: Batch, **inputs):
        with self.torch.inference_mode():
            return self.model.generate(
                **inputs,
                max_new_tokens=self.chunk,
                pad_token_id=self.tokenizer.pad_token_id,
                eos_token_id=self.tokenizer.eos_token_id,
                return_dict_in_generate=True,
                **sampling_kwargs([item["body"] for item in group.items]),
            )

    def advance(self, group: Batch) -> None:
        """一批生一段，寫完的列放走。"""
        torch = self.torch
        if group.cache is None:
            out = self.generate(group, input_ids=group.ids, attention_mask=group.mask)
            fresh = out.sequences[:, group.ids.shape[1] :]
        else:
            out = self.generate(group, input_ids=group.last, attention_mask=group.mask, past_key_values=group.cache)
            fresh = out.sequences[:, 1:]
        group.cache = out.past_key_values
        group.last = out.sequences[:, -1:]
        group.mask = torch.cat([group.mask, torch.ones_like(fresh, dtype=group.mask.dtype)], dim=1)
        for row, token_ids in enumerate(fresh.tolist()):
            group.tokens[row].extend(token_ids)
        eos, pad = self.tokenizer.eos_token_id, self.tokenizer.pad_token_id
        for row in list(group.waiting):
            stop = stopped(group.tokens[row], eos, pad, cap_of(group.items[row]["body"]))
            if stop is None:
                continue
            kept = group.tokens[row][:stop]
            text = self.tokenizer.decode(kept, skip_special_tokens=True)
            group.items[row]["reply"].put(
                (200, completion(group.items[row]["body"], text, kept, group.prompt_tokens[row]))
            )
            group.waiting.remove(row)

    def answer(self, items: list[dict], status: int, payload: dict) -> None:
        for item in items:  # 已經回過的（寫完的、已經拒絕的）不會再放第二次：放第二次會卡住
            with contextlib.suppress(queue.Full):
                item["reply"].put_nowait((status, payload))

    def refuse(self, items: list[dict]) -> None:
        self.answer(items, *self.wall_clock_error())

    def fail(self, items: list[dict], error: BaseException) -> None:
        self.answer(items, 500, {"error": {"message": f"{error!r}"[:300]}})

    def gather(self, pending: list[dict], wait_s: float) -> None:
        deadline = time.monotonic() + wait_s
        while len(pending) < self.batch and not self.expired():
            try:
                pending.append(self.queue.get(timeout=max(0.0, deadline - time.monotonic())))
            except queue.Empty:
                return

    def admit(self, active: list[Batch], pending: list[dict]) -> None:
        """把湊好的一批開始生：tokenize 或搬上 CUDA 丟例外的時候，這一批回 500，worker 活著。"""
        self.gather(pending, self.wait_s)
        if self.expired():
            self.refuse(pending)
            return
        try:
            active.append(self.begin(pending))
        except Exception as error:
            self.fail(pending, error)

    def work(self) -> None:  # 只有這一條執行緒碰模型
        active: list[Batch] = []
        self.live = active
        last_memory = None
        try:
            while True:
                if self.expired():  # 牆鐘到了：還沒寫完的、還在排隊的都不再生，一律回 400
                    self.refuse([item for group in active for item in group.items])
                    active.clear()
                    while True:
                        try:
                            self.refuse([self.queue.get_nowait()])
                        except queue.Empty:
                            break
                    time.sleep(0.2)
                    continue
                if len(active) < self.slots:
                    pending = []
                    if active:  # 前面那批還在等寫得長的，新的請求開另一批
                        if not self.queue.empty():
                            pending.append(self.queue.get_nowait())
                    else:
                        pending.append(self.queue.get())  # 沒有在生的就等下一個請求
                    if pending:
                        self.admit(active, pending)
                for group in list(active):
                    started = time.monotonic()
                    try:
                        self.advance(group)
                        done = f"{len(group.items) - len(group.waiting)} 比 {len(group.items)} 寫完"
                    except Exception as error:  # 這一批每一個還在等的都回 500，伺服器不停
                        waiting = [group.items[row] for row in group.waiting]
                        group.waiting = []
                        self.fail(waiting, error)
                        done = "這一批失敗，還在等的都回 500"
                    memory = self.note_memory()
                    sys.stderr.write(
                        f"[serve] 一批 {len(group.items)} 個，這一段 {time.monotonic() - started:.1f} 秒，{done}\n"
                    )
                    if memory != last_memory:
                        last_memory = memory
                        sys.stderr.write(f"[serve] 記憶體：{memory}\n")
                    sys.stderr.flush()
                    if not group.waiting:
                        active.remove(group)
        except BaseException as error:  # worker 真的死了：/health 跟 /v1/models 回 503，log 留原因
            self.alive = False
            sys.stderr.write(f"[serve] worker 停了：{error!r}\n")
            sys.stderr.flush()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("model")
    parser.add_argument("--name", required=True)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--batch", type=int, default=None, help="一批最多幾列；沒給就照顯示記憶體算")
    parser.add_argument("--wait-ms", type=int, default=200)
    parser.add_argument("--slots", type=int, default=2)
    parser.add_argument("--chunk", type=int, default=32)
    parser.add_argument(
        "--stop-after", type=float, default=None, help="牆鐘保護：伺服器啟動以後滿這麼多秒，就回 400、不再生"
    )
    parser.add_argument("--limits-file", default=None, help="把選到的 batch、slots、最多幾列同時在生寫成 JSON")
    parser.add_argument("--seed", type=int, default=None, help="取樣的亂數種子（啟動的時候下一次）")
    args = parser.parse_args()
    engine = Engine(
        args.model, args.name, args.batch, args.wait_ms, args.slots, args.chunk, args.stop_after, args.seed
    )
    limits = engine.limits()
    print("[serve] " + json.dumps(limits, ensure_ascii=False), flush=True)
    if args.limits_file:
        Path(args.limits_file).write_text(json.dumps(limits, ensure_ascii=False) + "\n", encoding="utf-8")

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *unused) -> None:
            pass

        def send(self, status: int, payload: dict) -> None:
            data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self) -> None:
            if self.path.rstrip("/") == "/v1/models":
                if not engine.alive:
                    self.send(503, {"error": {"message": "worker 停了"}})
                    return
                self.send(
                    200, {"object": "list", "data": [{"id": engine.name, "object": "model", "owned_by": "local"}]}
                )
            elif self.path.rstrip("/") in ("/health", ""):
                self.send(200 if engine.alive else 503, {"ok": engine.alive})
            else:
                self.send(404, {"error": {"message": "not found"}})

        def do_POST(self) -> None:
            if self.path.rstrip("/") != "/v1/chat/completions":
                self.send(404, {"error": {"message": "not found"}})
                return
            body = json.loads(self.rfile.read(int(self.headers.get("Content-Length") or 0)) or b"{}")
            if not engine.alive:
                self.send(503, {"error": {"message": "worker 停了"}})
                return
            if engine.expired():
                self.send(*engine.wall_clock_error())
                return
            reply: queue.Queue = queue.Queue(maxsize=1)
            engine.queue.put({"body": body, "reply": reply})
            try:
                status, payload = reply.get(timeout=float(body.get("timeout") or 600))
            except queue.Empty:  # 排隊超過請求自己的逾時：照逾時回
                self.send(504, {"error": {"message": "排隊超過請求的逾時", "type": "timeout"}})
                return
            self.send(status, payload)

    server = ThreadingHTTPServer((args.host, args.port), Handler)
    print(f"[serve] READY {engine.name} on {args.host}:{args.port}", flush=True)
    server.serve_forever()


if __name__ == "__main__":
    sys.exit(main())
