#!/usr/bin/env python
"""評審的映像檔（`hopper-1.3.0`）裡沒有 vLLM：用 transformers 的 `generate` 擋一個最小的 OpenAI 相容伺服器。

    python -m evidencego.serve_transformers <模型的路徑或 repo> --name <請求時用的模型名> --port 8000

只實作評測會用的兩個端點：`GET /v1/models`、`POST /v1/chat/completions`（`messages`、`tools`、`temperature`、
`max_tokens`）。模板用釘住的那一份（`evidencego/chat_templates/qwen3-instruct-2507.jinja`），跟訓練、vLLM 一樣。
同時進來的請求湊成一批一起生（最多 `--batch` 個，最多等 `--wait-ms` 毫秒）。一批用同一個溫度：一批裡有要取樣的
就整批取樣，所以一次評測只用一個溫度。工具呼叫吃 Qwen3 的 `<tool_call>{"name": …, "arguments": {…}}</tool_call>`。
沒有 KV cache 跨請求留著，每一回合都重算整個對話。取樣的參數每一個都明寫（`sampling_kwargs`）。
被切斷、JSON 不完整的工具呼叫不救，當一般的文字；vLLM 的 hermes 剖析器會救回來。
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


def check_template() -> str:
    text = TEMPLATE.read_text(encoding="utf-8")
    digest = hashlib.sha256(text.encode("utf-8")).hexdigest()
    if not digest.startswith(TEMPLATE_SHA256):
        raise SystemExit(f"模板的 sha256 是 {digest}，不是釘住的那一份（{TEMPLATE_SHA256}…）")
    return text


def sampling_kwargs(temperatures: list) -> dict:
    """跟評測用的 vLLM 一樣：溫度 0 是貪心，其他溫度取樣而且沒有 top_k、top_p 是 1.0。

    每一個都明寫。不帶的話 `generate` 會吃模型自己的 generation_config（Qwen3-4B-Instruct-2507 的是
    do_sample、temperature 0.7、top_k 20、top_p 0.8），評審量到的就跟我們的表對不起來。
    """
    sampled = [float(t) for t in temperatures if t not in (None, 0)]
    if not sampled:
        return {"do_sample": False}
    return {"do_sample": True, "temperature": max(sampled), "top_p": 1.0, "top_k": 0}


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


class Engine:
    def __init__(self, model: str, name: str, batch: int, wait_ms: int) -> None:
        # torch 跟 transformers 在這裡才 import：測試只 import 這個模組的純函式，機器上不必裝 torch
        import torch  # noqa: PLC0415
        from transformers import AutoModelForCausalLM, AutoTokenizer  # noqa: PLC0415

        self.torch = torch
        self.name = name
        self.batch = batch
        self.wait_s = wait_ms / 1000
        self.template = check_template()
        self.tokenizer = AutoTokenizer.from_pretrained(model)
        self.tokenizer.padding_side = "left"  # 新的 token 接在右邊，補的放左邊
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        self.model = AutoModelForCausalLM.from_pretrained(
            model, dtype="bfloat16", attn_implementation="flash_attention_2"
        )
        self.model.to("cuda").eval()
        self.queue: queue.Queue = queue.Queue()
        threading.Thread(target=self.work, daemon=True).start()

    def work(self) -> None:  # 只有這一條執行緒碰模型
        while True:
            batch = [self.queue.get()]
            deadline = time.monotonic() + self.wait_s
            while len(batch) < self.batch:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    break
                try:
                    batch.append(self.queue.get(timeout=remaining))
                except queue.Empty:
                    break
            started = time.monotonic()
            try:
                self.run(batch)
                done = "完成"
            except Exception as error:  # 這一批每一個都回 500，伺服器不停
                done = f"失敗：{error!r}"[:300]
                for item in batch:
                    item["reply"].put((500, {"error": {"message": done}}))
            sys.stderr.write(f"[serve] 一批 {len(batch)} 個，{time.monotonic() - started:.1f} 秒，{done}\n")
            sys.stderr.flush()

    def run(self, batch: list[dict]) -> None:
        torch = self.torch
        texts, lengths = [], []
        for item in batch:
            body = item["body"]
            prompt = self.tokenizer.apply_chat_template(
                body["messages"],
                tools=body.get("tools"),
                add_generation_prompt=True,
                chat_template=self.template,
                tokenize=False,
            )
            texts.append(prompt)
            lengths.append(len(self.tokenizer(prompt, add_special_tokens=False)["input_ids"]))
        encoded = self.tokenizer(texts, add_special_tokens=False, padding=True, return_tensors="pt")
        kwargs = sampling_kwargs([item["body"].get("temperature") for item in batch])
        with torch.inference_mode():
            out = self.model.generate(
                **encoded,
                max_new_tokens=max(cap_of(item["body"]) for item in batch),
                pad_token_id=self.tokenizer.pad_token_id,
                eos_token_id=self.tokenizer.eos_token_id,
                **kwargs,
            )
        new = out[:, encoded["input_ids"].shape[1] :].tolist()
        for row, item in enumerate(batch):
            token_ids = new[row]
            stop = next(
                (
                    i
                    for i, t in enumerate(token_ids)
                    if t in (self.tokenizer.pad_token_id, self.tokenizer.eos_token_id)
                ),
                len(token_ids),
            )
            text = self.tokenizer.decode(token_ids[:stop], skip_special_tokens=True)
            item["reply"].put((200, completion(item["body"], text, token_ids[:stop], lengths[row])))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("model")
    parser.add_argument("--name", required=True)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--wait-ms", type=int, default=200)
    args = parser.parse_args()
    engine = Engine(args.model, args.name, args.batch, args.wait_ms)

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
            reply: queue.Queue = queue.Queue(maxsize=1)
            engine.queue.put({"body": body, "reply": reply})
            status, payload = reply.get(timeout=float(body.get("timeout") or 600))
            self.send(status, payload)

    server = ThreadingHTTPServer((args.host, args.port), Handler)
    print(f"[serve] READY {engine.name} on {args.host}:{args.port}", flush=True)
    server.serve_forever()


if __name__ == "__main__":
    sys.exit(main())
