#!/usr/bin/env python
"""評審的映像檔（`hopper-1.3.0`）裡沒有 vLLM：用 transformers 的 `generate` 擋一個最小的 OpenAI 相容伺服器。

    python -m evidencego.serve_transformers <模型的路徑或 repo> --name <請求時用的模型名> --port 8000

只實作評測會用的兩個端點：`GET /v1/models`、`POST /v1/chat/completions`（`messages`、`tools`、`temperature`、
`max_tokens`）。模板用釘住的那一份（`evidencego/chat_templates/qwen3-instruct-2507.jinja`），跟訓練、vLLM 一樣。

一次生幾個：同時進來的請求湊成一批（最多 `--batch` 個，最多等 `--wait-ms` 毫秒），一次可以有好幾批輪流生
（`--slots`）。每一批分段生（`--chunk` 個 token 一段）：寫完的請求每一段結束就先放走，不必等同一批裡寫得最長的
那個。沒有 KV cache 跨請求留著，每一回合都重算整個對話。

取樣跟評測用的 vLLM 一樣，參數每一個都明寫（`sampling_kwargs`；溫度 0.7 是 top_p 0.8、top_k 20）：一批用同一個溫度，
所以一次評測只用一個溫度。
工具呼叫吃 Qwen3 的 `<tool_call>{"name": …, "arguments": {…}}</tool_call>`；被切斷、JSON 不完整的工具呼叫不救，
當一般的文字（vLLM 的 hermes 剖析器會救回來）。
"""

from __future__ import annotations

import argparse
import hashlib
import json
import queue
import re
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

TEMPLATE = Path(__file__).resolve().parent / "chat_templates" / "qwen3-instruct-2507.jinja"
TEMPLATE_SHA256 = "64f85b198065"
TOOL_CALL = re.compile(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", re.S)
TOP_P = 0.8  # 模型 generation_config.json 的值，vLLM 預設會讀它；評測的協定也是這三個數
TOP_K = 20


def check_template() -> str:
    text = TEMPLATE.read_text(encoding="utf-8")
    digest = hashlib.sha256(text.encode("utf-8")).hexdigest()
    if not digest.startswith(TEMPLATE_SHA256):
        raise SystemExit(f"模板的 sha256 是 {digest}，不是釘住的那一份（{TEMPLATE_SHA256}…）")
    return text


def sampling_kwargs(temperatures: list) -> dict:
    """跟評測用的 vLLM 一樣：溫度 0 是貪心；其他溫度是 temperature、top_p 0.8、top_k 20。

    主表那些輪的 vLLM 沒有給 top_k、top_p，vLLM 預設讀模型目錄的 generation_config.json（Qwen3-4B-Instruct-2507
    的是 temperature 0.7、top_k 20、top_p 0.8；server 的 log 有一行「overridden by the model's generation_config」），
    所以溫度 0.7 實際上是這三個數。這裡每一個都明寫，評審量到的才跟主表對得起來。
    """
    sampled = [float(t) for t in temperatures if t not in (None, 0)]
    if not sampled:
        return {"do_sample": False}
    return {"do_sample": True, "temperature": max(sampled), "top_p": TOP_P, "top_k": TOP_K}


def cap_of(body: dict) -> int:
    return int(body.get("max_tokens") or 512)


def parse_tool_calls(text: str) -> list[dict]:
    calls = []
    for match in TOOL_CALL.finditer(text):
        try:
            call = json.loads(match.group(1))
        except json.JSONDecodeError:
            continue
        calls.append(
            {
                "id": f"call_{len(calls)}_{int(time.time() * 1000) % 1000000:x}",
                "type": "function",
                "function": {
                    "name": call.get("name", ""),
                    "arguments": json.dumps(call.get("arguments", {}), ensure_ascii=False),
                },
            }
        )
    return calls


def completion(body: dict, text: str, token_ids: list[int], prompt_tokens: int) -> dict:
    calls = parse_tool_calls(text)
    content = TOOL_CALL.sub("", text).strip() or None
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
        self, model: str, name: str, batch: int, wait_ms: int, slots: int, chunk: int, stop_after: float | None
    ) -> None:
        # torch 跟 transformers 在這裡才 import：測試只 import 這個模組的純函式，機器上不必裝 torch
        import torch  # noqa: PLC0415
        from transformers import AutoModelForCausalLM, AutoTokenizer  # noqa: PLC0415

        self.torch = torch
        self.name = name
        self.batch = batch
        self.wait_s = wait_ms / 1000
        self.slots = slots
        self.chunk = chunk
        self.template = check_template()
        self.tokenizer = AutoTokenizer.from_pretrained(model)
        self.tokenizer.padding_side = "left"  # 新的 token 接在右邊，補的放左邊
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        self.model = AutoModelForCausalLM.from_pretrained(
            model, dtype="bfloat16", attn_implementation="flash_attention_2"
        )
        self.model.to("cuda").eval()
        config = self.model.config
        head_dim = getattr(config, "head_dim", None) or config.hidden_size // config.num_attention_heads
        # 一個 token 的 KV：K 跟 V、每一層、每一個 KV 的頭、bf16 兩個 bytes
        self.kv_bytes_per_token = 2 * config.num_hidden_layers * config.num_key_value_heads * head_dim * 2
        self.stop_after = stop_after
        self.first_request_at: float | None = None
        self.kv_peak_bytes = 0.0
        self.live: list[Batch] = []
        self.queue: queue.Queue = queue.Queue()
        threading.Thread(target=self.work, daemon=True).start()

    def expired(self) -> bool:
        """牆鐘保護：第一個請求進來以後滿 `--stop-after` 秒，就不再接新的回合（已經在生的照樣生完）。"""
        return (
            self.stop_after is not None
            and self.first_request_at is not None
            and time.monotonic() - self.first_request_at > self.stop_after
        )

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
        bodies = [item["body"] for item in group.items]
        with self.torch.inference_mode():
            return self.model.generate(
                **inputs,
                max_new_tokens=self.chunk,
                pad_token_id=self.tokenizer.pad_token_id,
                eos_token_id=self.tokenizer.eos_token_id,
                return_dict_in_generate=True,
                **sampling_kwargs([body.get("temperature") for body in bodies]),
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

    def gather(self, pending: list[dict], wait_s: float) -> None:
        deadline = time.monotonic() + wait_s
        while len(pending) < self.batch:
            try:
                pending.append(self.queue.get(timeout=max(0.0, deadline - time.monotonic())))
            except queue.Empty:
                return

    def work(self) -> None:  # 只有這一條執行緒碰模型
        active: list[Batch] = []
        self.live = active
        while True:
            if not active:
                pending = [self.queue.get()]
                self.gather(pending, self.wait_s)
                active.append(self.begin(pending))
            for group in list(active):
                started = time.monotonic()
                try:
                    self.advance(group)
                    done = f"{len(group.items) - len(group.waiting)} 比 {len(group.items)} 寫完"
                except Exception as error:  # 這一批每一個還在等的都回 500，伺服器不停
                    done = f"失敗：{error!r}"[:300]
                    for row in group.waiting:
                        group.items[row]["reply"].put((500, {"error": {"message": done}}))
                    group.waiting = []
                sys.stderr.write(
                    f"[serve] 一批 {len(group.items)} 個，這一段 {time.monotonic() - started:.1f} 秒，{done}\n"
                )
                sys.stderr.flush()
                memory = self.note_memory()
                if memory != getattr(self, "_last_memory", None):
                    self._last_memory = memory
                    sys.stderr.write(f"[serve] 記憶體：{memory}\n")
                    sys.stderr.flush()
                if not group.waiting:
                    active.remove(group)
            if len(active) < self.slots and not self.queue.empty():  # 前面那批還在等寫得長的，新的請求開另一批
                pending = [self.queue.get_nowait()]
                self.gather(pending, self.wait_s)
                active.append(self.begin(pending))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("model")
    parser.add_argument("--name", required=True)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--batch", type=int, default=32)  # 32 列乘 7000 個 token 的 KV 大約 32 GB
    parser.add_argument("--wait-ms", type=int, default=200)
    parser.add_argument("--slots", type=int, default=2)
    parser.add_argument("--chunk", type=int, default=32)
    parser.add_argument(
        "--stop-after",
        type=float,
        default=None,
        help="牆鐘保護：第一個請求進來以後滿這麼多秒，就回 400、不再接新的回合",
    )
    args = parser.parse_args()
    engine = Engine(args.model, args.name, args.batch, args.wait_ms, args.slots, args.chunk, args.stop_after)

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
                self.send(
                    200, {"object": "list", "data": [{"id": engine.name, "object": "model", "owned_by": "local"}]}
                )
            elif self.path.rstrip("/") in ("/health", ""):
                self.send(200, {"ok": True})
            else:
                self.send(404, {"error": {"message": "not found"}})

        def do_POST(self) -> None:
            if self.path.rstrip("/") != "/v1/chat/completions":
                self.send(404, {"error": {"message": "not found"}})
                return
            body = json.loads(self.rfile.read(int(self.headers.get("Content-Length") or 0)) or b"{}")
            engine.first_request_at = engine.first_request_at or time.monotonic()
            if engine.expired():
                self.send(
                    400,
                    {
                        "error": {
                            "type": "wall_clock",
                            "message": f"牆鐘保護：滿 {engine.stop_after:.0f} 秒，這一局沒有跑完",
                            "stop_after_s": engine.stop_after,
                        }
                    },
                )
                return
            reply: queue.Queue = queue.Queue(maxsize=1)
            engine.queue.put({"body": body, "reply": reply})
            status, payload = reply.get(timeout=float(body.get("timeout") or 600))
            self.send(status, payload)

    server = ThreadingHTTPServer((args.host, args.port), Handler)
    print(f"[serve] READY {engine.name} on {args.host}:{args.port}", flush=True)
    server.serve_forever()


if __name__ == "__main__":
    sys.exit(main())
