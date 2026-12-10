#!/usr/bin/env python
"""評審的映像檔（`hopper-1.3.0`）裡沒有 vLLM：用 transformers 的 `generate` 擋一個最小的 OpenAI 相容伺服器。

    python -m evidencego.serve_transformers <模型的路徑或 repo> --name <請求時用的模型名> --port 8000
    python -m evidencego.serve_transformers --forward http://主辦的端點 --name <模型名> --port 8000   # 只轉送、不載模型

只實作評測會用的三個端點：`GET /v1/models`、`GET /health`（worker 死掉回 503）、`POST /v1/chat/completions`
（`messages`、`tools`、`temperature`、`top_p`、`top_k`、`min_p`、`repetition_penalty`、`max_tokens`）。模板用釘住的那一份
（`evidencego/chat_templates/qwen3-instruct-2507.jinja`），跟訓練、vLLM 一樣。`--forward` 的模式什麼都不生，把請求原樣
轉給別的端點（主辦自己用 vLLM 服務的時候），只負責牆鐘。

取樣跟 vLLM 一樣的優先順序：請求有帶的參數照請求（`top_k` 是 -1 或 0 當作關掉），沒帶的不傳、讓 transformers 讀模型的
generation_config；溫度 0 是貪心。一批用同一組參數，所以一次評測只用一種設定。
工具呼叫照 vLLM 0.32 的 Hermes 剖析器的規則（`parse_assistant`）。

一次生幾個：啟動的時候看顯示記憶體的總量決定最多幾列同時在生，分成幾批（`--slots`）輪流，每批最多 `--batch` 列；
選到的值印出來，也可以寫進 `--limits-file`。同時進來的請求湊成一批（最多等 `--wait-ms` 毫秒），每一批分段生
（`--chunk` 個 token 一段），寫完的列先放走。沒有 KV cache 跨請求留著，每一回合都重算整個對話。
attention 依序試 flash_attention_2、sdpa、eager，每一種都先試生兩個 token，不行就換下一個（`load_model`）。

牆鐘保護（`--stop-after` 秒，從啟動算）：每一批生以前、生回來以後都驗期限。滿了以後新的、還在排隊的、還在生但還沒回的
一律回 400（`type` 是 `wall_clock`），不放行任何 200；HTTP 那一層等回應的時間也受同一個期限約束。worker 死掉時，
還在等的請求立刻回 503。每一批結束會印 KV 跟 GPU 記憶體的尖峰。
"""

# 在 job 的 log 裡跑的指令列工具：印出來的行就是介面
# ruff: noqa: T201, T203

from __future__ import annotations

import argparse
import collections
import contextlib
import hashlib
import json
import math
import queue
import re
import sys
import threading
import time
import urllib.error
import urllib.request
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from concurrent.futures import TimeoutError as FutureTimeout
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

TEMPLATE = Path(__file__).resolve().parent / "chat_templates" / "qwen3-instruct-2507.jinja"
TEMPLATE_SHA256 = "64f85b198065"
TOOL_CALL = re.compile(r"<tool_call>(.*?)</tool_call>|<tool_call>(.*)", re.S)
TOOL_CALL_START = "<tool_call>"
SAMPLING_KEYS = ("top_p", "top_k", "min_p", "repetition_penalty")
# 取樣參數的上下限：驗證跟換算都用這一份。float 裝不下的整數（top_k 給 10 的 400 次方）、NaN、無限大在 HTTP 那一層就回 400，
# 換算的時候才不會丟例外、讓 worker 跟著死（Sol 的審查）
SAMPLING_BOUNDS = {
    "temperature": (0.0, 1000.0),
    "top_p": (0.0, 1.0),
    "min_p": (0.0, 1.0),
    "repetition_penalty": (1e-6, 1000.0),
}
TOP_K_MAX = 2**31 - 1
MAX_TOKENS_MAX = 2**31 - 1
WALL_CLOCK = "wall_clock"
END_TOKENS = (151645, 151643)  # <|im_end|> 跟 <|endoftext|>：模型 generation_config 的兩個 eos
# 一列最壞的情況：提示加上 2048 個新生成的 token，留 8192 個 token 的 KV；KV 最多用到顯示記憶體的這個比例
ROW_TOKENS = 8192
KV_SHARE = 0.55
UPSTREAM_TIMEOUT_S = 600.0  # 轉送的時候等上游的上限（秒），再跟牆鐘取短的
ATTENTIONS = ("flash_attention_2", "sdpa", "eager")
Clock = Callable[[], float]


def check_template() -> str:
    text = TEMPLATE.read_text(encoding="utf-8")
    digest = hashlib.sha256(text.encode("utf-8")).hexdigest()
    if not digest.startswith(TEMPLATE_SHA256):
        raise SystemExit(f"模板的 sha256 是 {digest}，不是釘住的那一份（{TEMPLATE_SHA256}…）")
    return text


def _finite_number(value: object) -> float | None:
    """是數字（bool 不算）、換算成 float 不溢位、而且是有限的，才回那個 float；別的回 None。"""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    try:
        number = float(value)
    except OverflowError:
        return None
    return number if math.isfinite(number) else None


def _clamp(value: float, bounds: tuple[float, float]) -> float:
    return min(max(value, bounds[0]), bounds[1])


def patience_of(body: dict) -> float | None:
    """請求自己的逾時（秒）：沒給是 600；不是正的有限數字回 None（這一筆回 400）。"""
    value = body.get("timeout")
    if not value:
        return 600.0
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    return number if math.isfinite(number) and number > 0 else None


def sampling_kwargs(bodies: list[dict]) -> dict:
    """跟 vLLM 一樣：請求有帶的取樣參數照請求，沒帶的不傳（transformers 會讀模型的 generation_config）；溫度 0 是貪心。

    Halo 的評測每個請求都送 temperature、top_p 0.95、top_k -1、min_p 0.0、repetition_penalty 1.0。一批用第一個要取樣的
    請求的參數。數值夾在 SAMPLING_BOUNDS 裡，換算不了的當作沒帶：這個函式不丟例外（HTTP 那一層已經擋掉不合法的）。
    """
    sampled = [body for body in bodies if body.get("temperature") not in (None, 0)]
    if not sampled:
        return {"do_sample": False}
    body = sampled[0]
    temperature = _finite_number(body["temperature"])
    if temperature is None:  # 換算不了的溫度：當作貪心
        return {"do_sample": False}
    kwargs = {"do_sample": True, "temperature": _clamp(temperature, SAMPLING_BOUNDS["temperature"])}
    for key in SAMPLING_KEYS:
        number = None if body.get(key) is None else _finite_number(body[key])
        if number is None:
            continue
        if key == "top_k":
            kwargs[key] = 0 if number <= 0 else min(int(number), TOP_K_MAX)  # transformers 的 top_k 0 是關掉
        else:
            kwargs[key] = _clamp(number, SAMPLING_BOUNDS[key])
    return kwargs


def cap_of(body: dict) -> int:
    return int(body.get("max_tokens") or 512)


def parse_assistant(text: str) -> tuple[str | None, list[dict]]:
    """vLLM 0.32 的 Hermes 剖析器（`vllm/tool_parsers/hermes_tool_parser.py` 的 `extract_tool_calls`）逐行照做。

    沒有 `<tool_call>` 就整段是內文。有：每一段用 `json.loads`（JSON 完整、只缺收尾標籤的也算，截斷的時候會這樣），
    取 `name`（一定要是字串：vLLM 把它交給有型別的 FunctionCall，別的型別驗不過）跟 `arguments`（參數用 `json.dumps`
    轉回字串）；任何一段出任何錯，就整則原文當內文、零個呼叫。
    內文只取第一個 `<tool_call>` 之前的字，空的就是 None。
    """
    if TOOL_CALL_START not in text:
        return text, []
    try:
        calls = []
        for complete, open_ended in TOOL_CALL.findall(text):
            call = json.loads(complete if complete else open_ended)
            if not isinstance(call, dict) or not isinstance(call["name"], str):
                raise TypeError("name 一定要是字串")
            calls.append(
                {
                    "type": "function",
                    "function": {"name": call["name"], "arguments": json.dumps(call["arguments"], ensure_ascii=False)},
                }
            )
        content = text[: text.find(TOOL_CALL_START)]
        return (content if content else None), calls
    except Exception:  # JSON 壞掉、不是物件、少了 name 或 arguments、name 不是字串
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


def stopped(tokens: list[int], ends: tuple[int, ...], cap: int) -> int | None:
    """這一列寫完了就回傳它實際的長度（不含結束的 token，不超過上限），還沒寫完回 None。

    一段一段生的關係，結束的 token 可能落在上限之後才被看到（上限不是一段的倍數的時候）：那時回上限，不能超過 max_tokens。
    """
    for position, token in enumerate(tokens):
        if token in ends:
            return min(position, cap)
    return cap if len(tokens) >= cap else None


def sampling_key(body: dict) -> tuple:
    """一批只能有一組取樣參數（一批一起生）：參數一樣的才湊成一批，溫度 0 跟 0.7 不會混到。"""
    return tuple(sorted(sampling_kwargs([body]).items()))


def _same_sampling(body: dict, key: tuple) -> bool:
    """這一筆的取樣參數跟這一批一樣嗎；換算失敗的不跟任何一批同批（留在佇列裡，輪到它開頭的那一批時回 400）。"""
    try:
        return sampling_key(body) == key
    except Exception:
        return False


def sampling_problem(body: dict) -> str | None:
    """請求的取樣參數不合法就回一句原因（這一筆回 400），不讓它進到湊批把 worker 弄死、全部變 503。

    要是有限的數字（float 裝不下的整數、NaN、無限大都不行）、在 SAMPLING_BOUNDS 的上下限裡；max_tokens 是 1 到 MAX_TOKENS_MAX 的整數。
    """
    for key, (low, high) in SAMPLING_BOUNDS.items():
        value = body.get(key)
        if value is None:
            continue
        number = _finite_number(value)
        if number is None:
            return f"{key} 要是有限的數字，收到 {value!r:.40}"
        if not low <= number <= high:
            return f"{key} 要在 {low:g} 到 {high:g} 之間"
    top_k = body.get("top_k")
    if top_k is not None:
        number = _finite_number(top_k)
        if number is None or number != int(number):
            return "top_k 要是整數"
        if not -1 <= number <= TOP_K_MAX:
            return f"top_k 要是 -1（關掉）或 0 到 {TOP_K_MAX} 之間的整數"
    raw = body.get("max_tokens")
    number = None if isinstance(raw, bool) or raw is None else _finite_number(raw)
    if raw is not None and (number is None or number != int(number)):
        return "max_tokens 要是整數"  # 1.9、true、false、字串的 2 都不行；0 跟 0.0 仍然當作沒給
    cap = int(number or 512)
    if not 0 < cap <= MAX_TOKENS_MAX:
        return "max_tokens 要大於 0"
    if not isinstance(body.get("messages"), list):
        return "messages 要是陣列"
    return None


class Pending:
    """等著進批的請求。take(key) 只拿取樣參數跟這一批一樣的，不一樣的留給下一批。"""

    def __init__(self) -> None:
        self.items: collections.deque = collections.deque()
        self.wake = threading.Condition()

    def __len__(self) -> int:
        with self.wake:
            return len(self.items)

    def put(self, item: dict) -> None:
        with self.wake:
            self.items.append(item)
            self.wake.notify()

    def take(self, key: tuple | None = None, timeout: float | None = None) -> dict | None:
        with self.wake:
            deadline = None if timeout is None else time.monotonic() + timeout
            while True:
                for index, item in enumerate(self.items):
                    if key is None or _same_sampling(item["body"], key):
                        del self.items[index]
                        return item
                if deadline is not None and deadline <= time.monotonic():
                    return None
                self.wake.wait(None if deadline is None else max(0.0, deadline - time.monotonic()))


def row_budget(gpu_bytes: int, kv_bytes_per_token: int) -> int:
    """最多幾列同時在生：顯示記憶體乘 KV_SHARE，除以一列最壞的 KV。"""
    return max(1, int(gpu_bytes * KV_SHARE // (ROW_TOKENS * kv_bytes_per_token)))


def load_model(name: str, first: str | None = None):
    """依序試 flash_attention_2、sdpa、eager（`first` 給了就先試那一個），載進來以後先生兩個 token 確定那張卡真的跑得動，
    回傳（模型, 用到哪一個）。

    評審的硬體有 RTX 6000 PRO（Blackwell），flash_attn 在那張卡上可能沒有 kernel：載模型的時候不一定會丟例外，
    第一次生才會。所以每一種都先試生，不行就釋放、換下一個。
    """
    import torch  # noqa: PLC0415
    from transformers import AutoModelForCausalLM  # noqa: PLC0415

    order = ((first,) if first else ()) + tuple(kind for kind in ATTENTIONS if kind != first)
    for attention in order:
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


def loaded_revision(name: str, cache_dir: str | None = None) -> str | None:
    """從 Hub 載的模型，剛剛 `from_pretrained` 用的是快取裡 main 現在指到的 commit（它下載的時候寫 refs/main）。
    本機路徑沒有 revision；快取裡讀不到也是 None（總結就寫「沒有 revision」）。transformers 5.24 的 config 不記 commit
    （沒有 `_commit_hash`），所以不從模型物件拿。快取的位置跟 huggingface_hub 一樣：HF_HUB_CACHE，不然 HF_HOME/hub。"""
    import os  # noqa: PLC0415

    if os.path.isdir(name):
        return None
    if cache_dir is None:
        home = os.environ.get("HF_HOME") or os.path.join(os.path.expanduser("~"), ".cache", "huggingface")
        cache_dir = os.environ.get("HF_HUB_CACHE") or os.path.join(home, "hub")
    repo_dir = os.path.join(cache_dir, "models--" + name.replace("/", "--"))
    try:
        with open(os.path.join(repo_dir, "refs", "main"), encoding="utf-8") as handle:
            commit = handle.read().strip()
    except OSError:
        return None
    return commit if commit and os.path.isfile(os.path.join(repo_dir, "snapshots", commit, "config.json")) else None


class Deadline:
    """牆鐘：從 `started` 算滿 `stop_after` 秒就到期。時鐘可以換（測試用假時鐘）。"""

    def __init__(
        self, stop_after: float | None, clock: Clock = time.monotonic, started_at: float | None = None
    ) -> None:
        self.clock = clock
        self.stop_after = stop_after
        # started_at 是指令啟動的時刻（epoch 秒，配 time.time）：把載模型、等就緒以前用掉的時間也算進牆鐘
        self.started = clock() if started_at is None else started_at

    def expired(self) -> bool:
        return self.stop_after is not None and self.clock() - self.started > self.stop_after

    def remaining(self) -> float:
        """距到期還有幾秒；沒有設牆鐘的時候是無限大。"""
        if self.stop_after is None:
            return math.inf
        return max(0.0, self.stop_after - (self.clock() - self.started))

    def bounded(self, seconds: float) -> float:
        """等回應最多等幾秒：請求自己的逾時跟牆鐘取短的那個。"""
        return max(0.0, min(seconds, self.remaining()))

    def wall_clock_error(self) -> tuple[int, dict]:
        return 400, {
            "error": {
                "type": WALL_CLOCK,
                "message": "牆鐘保護：這一局沒有跑完"
                + (f"（滿 {self.stop_after:.0f} 秒）" if self.stop_after is not None else ""),
                "stop_after_s": self.stop_after,
            }
        }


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


class Engine(Deadline):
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
        clock: Clock = time.monotonic,
        started_at: float | None = None,
        attention: str | None = None,
    ) -> None:
        super().__init__(stop_after, clock, started_at)
        # torch 跟 transformers 在這裡才 import：測試只 import 這個模組的純函式，機器上不必裝 torch
        import torch  # noqa: PLC0415
        from transformers import AutoTokenizer  # noqa: PLC0415

        self.torch = torch
        self.name = name
        self.wait_s = wait_ms / 1000
        self.slots = max(1, slots)
        self.chunk = chunk
        self.template = check_template()
        self.alive = True
        self.pending: set[queue.Queue] = set()
        self.tokenizer = AutoTokenizer.from_pretrained(model)
        self.tokenizer.padding_side = "left"  # 新的 token 接在右邊，補的放左邊
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        self.model, self.attention = load_model(model, attention)
        self.model_name = model
        self.revision = loaded_revision(model)
        if seed is not None:  # 取樣的亂數種子（一次下在啟動的時候；一批一起生，沒辦法逐請求下種子）
            torch.manual_seed(seed)
        config = self.model.config
        head_dim = getattr(config, "head_dim", None) or config.hidden_size // config.num_attention_heads
        # 一個 token 的 KV：K 跟 V、每一層、每一個 KV 的頭、bf16 兩個 bytes
        self.kv_bytes_per_token = 2 * config.num_hidden_layers * config.num_key_value_heads * head_dim * 2
        self.gpu_bytes = torch.cuda.get_device_properties(0).total_memory
        affordable = row_budget(self.gpu_bytes, self.kv_bytes_per_token)  # KV 的預算容得下幾列
        if batch is None:
            self.batch = max(1, math.ceil(affordable / self.slots))
        else:
            self.batch = min(max(1, batch), max(1, math.ceil(affordable / self.slots)))  # 明寫的 batch 也不能超過預算
        self.rows_total = min(affordable, self.batch * self.slots)
        self.kv_peak_bytes = 0.0
        self.live: list[Batch] = []
        self.pending = Pending()
        self.waiters: set[queue.Queue] = set()  # 還沒回的請求：worker 死掉時立刻全部回 503
        self.lock = threading.Lock()  # 登記請求跟 worker 宣告死亡用同一把鎖，中間不留窗口
        threading.Thread(target=self.work, daemon=True).start()

    def limits(self) -> dict:
        gib = 2**30
        return {
            "mode": "generate",
            "gpu_total_gib": round(self.gpu_bytes / gib, 1),
            "gpu": self.torch.cuda.get_device_name(0),
            "attention": self.attention,
            "kv_budget_gib": round(self.gpu_bytes * KV_SHARE / gib, 1),
            "rows_total": self.rows_total,
            "batch": self.batch,
            "slots": self.slots,
            "model": self.model_name,
            "revision": self.revision,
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
                eos_token_id=list(END_TOKENS),
                return_dict_in_generate=True,
                **sampling_kwargs([item["body"] for item in group.items]),
            )

    def advance(self, group: Batch) -> None:
        """一批生一段，寫完的列放走。生回來以後先驗期限：過期就整批回 400，不放行任何 200。"""
        torch = self.torch
        if group.cache is None:
            out = self.generate(group, input_ids=group.ids, attention_mask=group.mask)
            first = True
        else:
            out = self.generate(group, input_ids=group.last, attention_mask=group.mask, past_key_values=group.cache)
            first = False
        if self.expired():
            self.refuse([group.items[row] for row in group.waiting])
            group.waiting = []
            return
        fresh = out.sequences[:, group.ids.shape[1] :] if first else out.sequences[:, 1:]
        group.cache = out.past_key_values
        group.last = out.sequences[:, -1:]
        group.mask = torch.cat([group.mask, torch.ones_like(fresh, dtype=group.mask.dtype)], dim=1)
        for row, token_ids in enumerate(fresh.tolist()):
            group.tokens[row].extend(token_ids)
        ends = (*END_TOKENS, self.tokenizer.pad_token_id)
        for row in list(group.waiting):
            stop = stopped(group.tokens[row], ends, cap_of(group.items[row]["body"]))
            if stop is None:
                continue
            kept = group.tokens[row][:stop]
            text = self.tokenizer.decode(kept, skip_special_tokens=True)
            response = completion(group.items[row]["body"], text, kept, group.prompt_tokens[row])
            if self.expired():  # 回應組好以後才查：decode 跟組回應跨過期限的那一筆也回 400，不放行 200
                break
            group.items[row]["reply"].put((200, response))
            group.waiting.remove(row)
        if self.expired():
            self.refuse([group.items[row] for row in group.waiting])
            group.waiting = []

    def answer(self, items: list[dict], status: int, payload: dict) -> None:
        for item in items:  # 已經回過的（寫完的、已經拒絕的）不會再放第二次：放第二次會卡住
            with contextlib.suppress(queue.Full):
                item["reply"].put_nowait((status, payload))

    def refuse(self, items: list[dict]) -> None:
        self.answer(items, *self.wall_clock_error())

    def fail(self, items: list[dict], error: BaseException) -> None:
        self.answer(items, 500, {"error": {"message": f"{error!r}"[:300]}})

    def drain(self) -> None:
        while True:
            item = self.pending.take(timeout=0)
            if item is None:
                return
            self.refuse([item])

    def gather(self, pending: list[dict], wait_s: float) -> None:
        """把取樣參數一樣的請求湊成一批，最多等 wait_s 秒；參數不一樣的留在佇列裡給下一批。"""
        try:
            key = sampling_key(pending[0]["body"])
        except Exception as error:  # 這一筆的取樣參數換算失敗：只回它 400，worker 活著
            self.answer(
                pending, 400, {"error": {"type": "invalid_request", "message": f"取樣參數不合法：{error!r}"[:200]}}
            )
            pending.clear()
            return
        deadline = self.clock() + wait_s
        while len(pending) < self.batch and not self.expired():
            item = self.pending.take(key, timeout=max(0.0, deadline - self.clock()))
            if item is None:
                return
            pending.append(item)

    def admit(self, active: list[Batch], pending: list[dict]) -> None:
        """把湊好的一批開始生：到期就回 400；tokenize 或搬上 CUDA 丟例外的時候，這一批回 500，worker 活著。"""
        self.gather(pending, self.wait_s)
        if not pending:  # 湊批的時候換算失敗，已經回掉了
            return
        if self.expired():
            self.refuse(pending)
            return
        try:
            active.append(self.begin(pending))
        except Exception as error:
            self.fail(pending, error)

    def tick(self, active: list[Batch]) -> None:
        """worker 的一輪：到期就全部回 400；否則有空位才開新的一批，然後每一批生一段（每一段生以前都驗期限）。"""
        if self.expired():  # 牆鐘到了：還沒回的、還在排隊的都不再生，一律回 400
            self.refuse([item for group in active for item in group.items if not item["reply"].full()])
            active.clear()
            self.drain()
            time.sleep(0.05)
            return
        if len(active) < self.slots:
            first = self.pending.take(timeout=None if not active else 0)  # 沒有在生的就等下一個請求
            if first is not None:
                self.admit(active, [first])
        last_memory = None
        for group in list(active):
            if self.expired():
                break  # 這一批還沒開始生：不留它，回到最前面全部回 400
            started = self.clock()
            try:
                self.advance(group)
                done = f"{len(group.items) - len(group.waiting)} 比 {len(group.items)} 寫完"
            except Exception as error:  # 這一批每一個還在等的都回 500，伺服器不停
                waiting = [group.items[row] for row in group.waiting]
                group.waiting = []
                self.fail(waiting, error)
                done = "這一批失敗，還在等的都回 500"
            memory = self.note_memory()
            sys.stderr.write(f"[serve] 一批 {len(group.items)} 個，這一段 {self.clock() - started:.1f} 秒，{done}\n")
            if memory != last_memory:
                last_memory = memory
                sys.stderr.write(f"[serve] 記憶體：{memory}\n")
            sys.stderr.flush()
            if not group.waiting:
                active.remove(group)
        if self.expired():  # 生到一半到期：還沒回的（這一輪沒輪到生的、生回來但是過期以後才寫完的）現在就回 400
            self.refuse([item for group in active for item in group.items if not item["reply"].full()])
            active.clear()
            self.drain()

    def work(self) -> None:  # 只有這一條執行緒碰模型
        active: list[Batch] = []
        self.live = active
        try:
            while True:
                self.tick(active)
        except BaseException as error:  # worker 真的死了：還沒回的（排隊的、在生的）立刻回 503
            with self.lock:
                self.alive = False
                waiting = list(self.waiters)
            self.answer(
                [{"reply": reply} for reply in waiting], 503, {"error": {"message": f"worker 停了：{error!r}"[:200]}}
            )
            sys.stderr.write(f"[serve] worker 停了：{error!r}\n")
            sys.stderr.flush()

    def handle(self, body: dict) -> tuple[int, dict]:
        """HTTP 那一層收到一個 chat 請求：先驗取樣參數（不合法只回這一筆 400），排隊、等回應。

        等的時間受請求自己的逾時跟牆鐘約束。登記跟看 worker 活不活在同一把鎖裡：worker 死掉的那一刻還沒登記的，
        進來就看到 503；已經登記的，worker 死的時候會回 503。
        """
        problem = sampling_problem(body)
        if problem:
            return 400, {"error": {"type": "invalid_request", "message": problem}}
        patience = patience_of(body)
        if patience is None:
            return 400, {"error": {"type": "invalid_request", "message": "timeout 要是正的秒數"}}
        reply: queue.Queue = queue.Queue(maxsize=1)
        with self.lock:
            if not self.alive:
                return 503, {"error": {"message": "worker 停了"}}
            if self.expired():
                return self.wall_clock_error()
            self.waiters.add(reply)
        self.pending.put({"body": body, "reply": reply})
        try:
            status, payload = reply.get(timeout=self.bounded(patience))
        except queue.Empty:
            if not self.alive:
                return 503, {"error": {"message": "worker 停了"}}
            return (
                self.wall_clock_error()
                if self.expired()
                else (504, {"error": {"message": "排隊超過請求的逾時", "type": "timeout"}})
            )
        finally:
            with self.lock:
                self.waiters.discard(reply)
        if status == 200 and self.expired():  # 回傳以前再查一次：排隊等到的 200 已經過期，就不放行
            return self.wall_clock_error()
        return status, payload


def _socket_of(response) -> object:
    """urllib 的回應底下那個 socket（CPython 的 HTTPResponse.fp 是 socket 的檔案物件；HTTPError 的 fp 才是 HTTPResponse）；
    拿不到回 None。"""
    inner = getattr(response, "fp", None)
    if hasattr(inner, "fp"):  # HTTPError：多包一層
        inner = inner.fp
    return getattr(getattr(inner, "raw", None), "_sock", None)


class Forwarder(Deadline):
    """不載模型，只把請求轉給別的端點，負責牆鐘：到期回 400，等上游的時間也受牆鐘約束。

    請求裡的 `model` 換成上游真正的名稱（`served_name`，可能是本機路徑或別名）；`/v1/models` 回我們這邊的名字
    （`name`），評測認的是這一個。
    """

    def __init__(
        self,
        upstream: str,
        name: str,
        stop_after: float | None,
        workers: int,
        clock: Clock = time.monotonic,
        started_at: float | None = None,
        served_name: str | None = None,
    ) -> None:
        super().__init__(stop_after, clock, started_at)
        self.upstream = upstream.rstrip("/")
        self.name = name
        self.served_name = served_name or name
        self.alive = True
        self.pool = ThreadPoolExecutor(max_workers=max(1, workers))

    def limits(self) -> dict:
        return {"mode": "forward", "upstream": self.upstream, "workers": self.pool._max_workers}

    def _read(self, response, limit: int | None = None) -> bytes | None:
        """把上游的回應一段一段讀完（limit 給了就最多讀那麼多 bytes）：socket 的逾時只管單一次讀，所以每讀一段就重設成
        剩餘的牆鐘（絕對期限），慢吞吞的上游拖不過牆鐘。到期了回 None。"""
        chunks = []
        size = 0
        while True:
            left = self.bounded(UPSTREAM_TIMEOUT_S)
            if left <= 0:
                return None
            sock = _socket_of(response)
            if sock is not None:
                sock.settimeout(left)
            chunk = response.read1(65536 if limit is None else max(1, min(65536, limit - size)))
            if not chunk:
                return b"".join(chunks)
            chunks.append(chunk)
            size += len(chunk)
            if limit is not None and size >= limit:
                return b"".join(chunks)

    def _error_body(self, error: urllib.error.HTTPError) -> tuple[int, dict] | None:
        """上游回 HTTP 錯誤的時候讀它的本文（也受期限約束，最多 4096 個 bytes）。到期回 None，呼叫的人回牆鐘的 400。"""
        try:
            with contextlib.closing(error):
                body = self._read(error, limit=4096)
        except (
            Exception
        ) as failure:  # 連線中斷、讀的時候逾時、本文被截斷（IncompleteRead）都要接：/v1/models 那一條沒有人接例外
            if self.expired():
                return None
            body = f"（上游的錯誤本文讀不到：{failure!r}）".encode()
        if body is None or self.expired():
            return None
        return error.code, {
            "error": {"type": "upstream", "status": error.code, "message": body.decode("utf-8", "replace")[:500]}
        }

    def _send(self, path: str, payload: dict | None) -> tuple[int, object]:
        """送給上游。到期了就回 (0, None)：送出去以前（序列化以後）、收完以後各查一次，回應收到一半到期也是 (0, None)。

        上游的 HTTP 狀態原樣回（主辦的端點回 404 就是 404，不改寫）；連不上、回的不是 JSON，回結構化的 502，不讓例外跑出去。
        """
        if self.expired():
            return 0, None
        data = None if payload is None else json.dumps(payload, ensure_ascii=False).encode("utf-8")
        if self.expired():  # 序列化以後、送出去以前再查一次
            return 0, None
        left = self.bounded(UPSTREAM_TIMEOUT_S)  # 剩不到一秒就等那不到一秒，不再墊到 1 秒
        if left <= 0:
            return 0, None
        request = urllib.request.Request(
            self.upstream + path,
            data=data,
            headers={"Content-Type": "application/json", "Authorization": "Bearer local"},
        )
        try:
            with urllib.request.urlopen(request, timeout=left) as response:
                body = self._read(response)
                if body is None or self.expired():  # 回應收到一半到期，或收完的時候已經過期：不放行
                    return 0, None
                return response.status, json.loads(body.decode("utf-8"))
        except urllib.error.HTTPError as error:
            answered = self._error_body(error)  # 本文慢慢送的話，到期就回牆鐘的 400，不回過期以後的上游狀態
            return (0, None) if answered is None else answered
        except OSError as error:  # 連不上、讀的時候逾時
            if self.expired():
                return 0, None
            return 502, {"error": {"type": "upstream", "message": f"上游連不上：{error!r}"[:200]}}
        except (
            Exception
        ) as error:  # 回的不是 JSON、狀態列壞掉、本文被截斷：任何沒料到的錯都回結構化的 502（/v1/models 沒有人接例外）
            return 502, {"error": {"type": "upstream", "message": f"上游的回應讀不了：{error!r}"[:200]}}

    def handle(self, body: dict) -> tuple[int, dict]:
        problem = sampling_problem(body)
        if problem:
            return 400, {"error": {"type": "invalid_request", "message": problem}}
        patience = patience_of(body)
        if patience is None:
            return 400, {"error": {"type": "invalid_request", "message": "timeout 要是正的秒數"}}
        if self.expired():
            return self.wall_clock_error()
        future = self.pool.submit(self._send, "/v1/chat/completions", {**body, "model": self.served_name})
        try:
            status, payload = future.result(timeout=self.bounded(patience))
        except FutureTimeout:
            future.cancel()  # 還在排隊沒送出去的取消；到期以後送出去以前也會再查一次
            return (
                self.wall_clock_error()
                if self.expired()
                else (504, {"error": {"message": "等上游超過請求的逾時", "type": "timeout"}})
            )
        except Exception as error:  # 任何沒料到的錯都回結構化的 502，不讓例外跑出 handler
            return 502, {"error": {"type": "upstream", "message": f"{error!r}"[:200]}}
        if status == 0 or self.expired():  # 送出去以前到期（0），或收完的時候已經過期：都不放行
            return self.wall_clock_error()
        return (
            (status, payload)
            if isinstance(payload, dict)
            else (502, {"error": {"type": "upstream", "message": str(payload)[:300]}})
        )

    def models(self) -> tuple[int, object]:
        """先確定上游連得上，再回我們這邊的名字（評測開始以前會核對模型名）。"""
        if self.expired():
            return self.wall_clock_error()
        status, payload = self._send("/v1/models", None)
        if status == 0:
            return self.wall_clock_error()
        if status != 200:  # 上游的 HTTP 狀態原樣回（404、401…）；我們這邊連不上才是 502。錯誤的內容是結構化的
            return (
                (status, payload)
                if isinstance(payload, dict)
                else (status, {"error": {"type": "upstream", "message": f"上游的 /v1/models 回 {status}"}})
            )
        return 200, {"object": "list", "data": [{"id": self.name, "object": "model", "owned_by": "upstream"}]}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("model", nargs="?", help="模型的路徑或 repo；--forward 的時候不用給")
    parser.add_argument("--name", required=True)
    parser.add_argument("--forward", default=None, help="不載模型，把請求原樣轉給這個端點（例如 http://主辦:8000）")
    parser.add_argument("--workers", type=int, default=32, help="--forward 的時候最多同時轉幾個請求")
    parser.add_argument(
        "--served-name", default=None, help="--forward 的時候上游真正的模型名稱（請求的 model 換成它）"
    )
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--batch", type=int, default=None, help="一批最多幾列；沒給就照顯示記憶體算")
    parser.add_argument("--wait-ms", type=int, default=200)
    parser.add_argument("--slots", type=int, default=2)
    parser.add_argument("--chunk", type=int, default=32)
    parser.add_argument(
        "--stop-after", type=float, default=None, help="牆鐘保護：啟動以後滿這麼多秒，就回 400、不再生"
    )
    parser.add_argument("--limits-file", default=None, help="把選到的 batch、slots、最多幾列同時在生寫成 JSON")
    parser.add_argument("--seed", type=int, default=None, help="取樣的亂數種子（啟動的時候下一次）")
    parser.add_argument(
        "--started-at", type=float, default=None, help="牆鐘從什麼時候算起（epoch 秒）：指令把自己啟動的時刻傳進來"
    )
    parser.add_argument(
        "--attention", default=None, help="先試這一種 attention（flash_attention_2、sdpa、eager），不行再換"
    )
    args = parser.parse_args()
    clock = time.time if args.started_at is not None else time.monotonic
    if args.attention and args.attention not in ATTENTIONS:
        raise SystemExit(f"--attention 只能是 {'、'.join(ATTENTIONS)}")
    if args.forward:
        engine = Forwarder(
            args.forward, args.name, args.stop_after, args.workers, clock, args.started_at, args.served_name
        )
    else:
        if not args.model:
            raise SystemExit("要給模型，或是 --forward")
        engine = Engine(
            args.model,
            args.name,
            args.batch,
            args.wait_ms,
            args.slots,
            args.chunk,
            args.stop_after,
            args.seed,
            clock,
            args.started_at,
            args.attention,
        )
    limits = engine.limits()
    print("[serve] " + json.dumps(limits, ensure_ascii=False), flush=True)
    if args.limits_file:
        Path(args.limits_file).write_text(json.dumps(limits, ensure_ascii=False) + "\n", encoding="utf-8")

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *unused) -> None:
            pass

        def send(self, status: int, payload) -> None:
            data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self) -> None:
            path = self.path.rstrip("/")
            if path == "/v1/models":
                if not engine.alive:
                    self.send(503, {"error": {"message": "worker 停了"}})
                elif isinstance(engine, Forwarder):
                    self.send(*engine.models())
                else:
                    self.send(
                        200, {"object": "list", "data": [{"id": engine.name, "object": "model", "owned_by": "local"}]}
                    )
            elif path in ("/health", ""):
                self.send(200 if engine.alive else 503, {"ok": engine.alive})
            else:
                self.send(404, {"error": {"message": "not found"}})

        def do_POST(self) -> None:
            if self.path.rstrip("/") != "/v1/chat/completions":
                self.send(404, {"error": {"message": "not found"}})
                return
            body = json.loads(self.rfile.read(int(self.headers.get("Content-Length") or 0)) or b"{}")
            self.send(*engine.handle(body))

    server = ThreadingHTTPServer((args.host, args.port), Handler)
    print(f"[serve] READY {engine.name} on {args.host}:{args.port}", flush=True)
    server.serve_forever()


if __name__ == "__main__":
    sys.exit(main())
