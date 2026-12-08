"""沒有 Halo 時的最小同名 stub。

形狀對齊 Halo competition 分支 2026-12-08 的原始碼（commit d1828363）：environment_base.py、
protocols/native_tool_use.py、tools/definitions.py、tools/accounting.py、episodes/messages.py、
episodes/episode_scoring.py、registry.py。有 Halo 的時候 env.py 直接 import Halo 的本尊；
這一份只在本機測試跟沒有 Halo 的機器上用，所以只保留 EvidenceGo 會走到的那一些路徑：
同步的 reset、step、grade，八個工具的綁定跟執行，沒有外部 reward term、沙盒跟工具額度。

三個入口跟 Halo 一樣：
- `_reset_single(prompt, context)` 回 Trajectory（第一個觀察附在最後一個 user turn 後面）
- `_step_single(trajectory, action, context)` 回 StepOutcome(trajectory, reward, done, truncated, info)
- `_grade_episode(trajectory, context)` 回 EpisodeGrade（objective 在 0 到 1 之間，shaping 是自己宣告的項）
"""

from __future__ import annotations

import ast
import inspect
import json
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from typing import Any, NamedTuple

ANSWER_KEY = "answer"
CONTEXT_KEY = "context"
COMPLETED_KEY = "completed"
EPISODE_SLICES_KEY = "slices"
LAST_TURN_KEY = "last_turn"
REWARD_PENDING_KEY = "reward_pending"
ENGINE_CUT_FINISH_REASONS = ("length", "abort")
CUT_TOOL_CALLS_KEY = "cut_tool_calls"


# ---------- 訊息跟軌跡（halo/environments/episodes/messages.py） ----------


@dataclass
class Message:
    role: str  # user、assistant、system、tool
    content: str
    name: str | None = None
    tool_calls: list[dict[str, Any]] | None = None
    tool_call_id: str | None = None
    thinking: str | None = None
    empty: bool = False

    def to_dict(self, include_thinking: bool = False) -> dict[str, Any]:
        record = {"role": self.role, "content": self.content}
        if self.name:
            record["name"] = self.name
        if self.tool_calls:
            record["tool_calls"] = self.tool_calls
        if self.tool_call_id:
            record["tool_call_id"] = self.tool_call_id
        if include_thinking and self.thinking:
            record["thinking"] = self.thinking
        return record

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Message:
        return cls(
            role=data["role"],
            content=data.get("content", ""),
            name=data.get("name"),
            tool_calls=data.get("tool_calls"),
            tool_call_id=data.get("tool_call_id"),
        )

    @classmethod
    def user(cls, content: str) -> Message:
        return cls(role="user", content=content)

    @classmethod
    def assistant(cls, content: str, **fields: Any) -> Message:
        return cls(role="assistant", content=content, **fields)

    @classmethod
    def system(cls, content: str) -> Message:
        return cls(role="system", content=content)

    @classmethod
    def tool(cls, content: str, tool_call_id: str, name: str) -> Message:
        return cls(role="tool", content=content, tool_call_id=tool_call_id, name=name)


@dataclass
class Trajectory:
    messages: list[Message] = field(default_factory=list)
    total_reward: float = 0.0
    done: bool = False
    truncated: bool = False
    info: dict[str, Any] = field(default_factory=dict)
    _assistant_count: int = field(default=0, repr=False)

    def append_to_last_user(self, text: str) -> None:
        for message in reversed(self.messages):
            if message.role == "user":
                message.content += text
                return
        raise ValueError("the trajectory has no user message to append to")

    def add_message(self, message: Message) -> None:
        self.messages.append(message)
        if message.role == "assistant":
            self._assistant_count += 1

    def last_assistant_message(self) -> Message:
        message = next((m for m in reversed(self.messages) if m.role == "assistant"), None)
        if message is None:
            raise ValueError("the trajectory holds no assistant turn to flag")
        return message

    @property
    def num_turns(self) -> int:
        return self._assistant_count


@dataclass
class EnvStep:
    trajectory: Trajectory
    observation: list[dict[str, Any]]
    reward: float = 0.0
    done: bool = False
    truncated: bool = False
    info: dict[str, Any] = field(default_factory=dict)


class StepOutcome(NamedTuple):
    trajectory: Trajectory
    reward: float
    done: bool
    truncated: bool
    info: dict[str, Any]


def serialize_trajectory(traj: Trajectory) -> dict[str, Any]:
    """跟 Halo 的 eval 一樣：info 拿掉 context（裡面有 answer）跟底線開頭的私有欄位。"""
    return {
        "messages": [message.to_dict() for message in traj.messages],
        "total_reward": traj.total_reward,
        "done": traj.done,
        "truncated": traj.truncated,
        "info": {key: value for key, value in traj.info.items() if not key.startswith("_") and key != CONTEXT_KEY},
    }


# ---------- 評分（halo/environments/episodes/episode_scoring.py） ----------


@dataclass(frozen=True)
class EpisodeGrade:
    """objective 是環境給的分數（0 到 1）；shaping 是環境自己的項，每一項原樣加進獎勵（reward/<name>）。"""

    objective: float
    shaping: dict[str, float] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not 0.0 <= self.objective <= 1.0:
            raise ValueError(f"objective must be in [0, 1], got {self.objective!r}")
        for name, value in self.shaping.items():
            if not name or "/" in name or name in ("objective", "turn_shaping"):
                raise ValueError(f"shaping term name {name!r} is malformed or reserved")
            if not isinstance(value, (int, float)):
                raise ValueError(f"shaping term {name!r} must be a finite number, got {value!r}")


class EpisodeScoringMixin:
    SHAPING_COMPONENTS: tuple[str, ...] = ()

    def _init_rewards(self, reward_terms: Sequence[Any] | None) -> None:
        self.reward_terms = tuple(reward_terms or ())

    @classmethod
    def shaping_components(cls) -> frozenset[str]:
        return frozenset(name for klass in cls.__mro__ for name in getattr(klass, "SHAPING_COMPONENTS", ()))

    def rollout_metrics(self, trajectory: Trajectory) -> dict[str, float]:
        metrics: dict[str, float] = {}
        if "total_tool_calls" in trajectory.info:
            metrics["episode/tool_calls"] = float(trajectory.info["total_tool_calls"])
        return metrics

    def _settle_grade(self, trajectory: Trajectory, context: dict[str, Any] | None) -> None:
        grade = self._grade_episode(trajectory, context)
        if not isinstance(grade, EpisodeGrade):
            raise TypeError(f"{type(self).__name__}._grade_episode must return an EpisodeGrade")
        components: dict[str, float] = {"reward/turn_shaping": trajectory.total_reward}
        declared = self.shaping_components()
        for shaping in (self._episode_shaping(trajectory), grade.shaping):
            for name, value in shaping.items():
                if name not in declared:
                    raise ValueError(
                        f"{type(self).__name__} produced the shaping component {name!r} without declaring it in SHAPING_COMPONENTS"
                    )
                components[f"reward/{name}"] = float(value)
        components["reward/objective"] = grade.objective
        trajectory.info["reward_components"] = components
        trajectory.total_reward = sum(components.values())

    def _episode_shaping(self, trajectory: Trajectory) -> dict[str, float]:
        return {}

    def _scoring_reference(self, trajectory: Trajectory) -> Any:
        return (trajectory.info.get(CONTEXT_KEY) or {}).get(ANSWER_KEY)

    @staticmethod
    def _drop_grading_payload(trajectory: Trajectory) -> None:
        for key in [key for key in trajectory.info if key.startswith("_")]:
            del trajectory.info[key]
        context = trajectory.info.get(CONTEXT_KEY)
        if context and ANSWER_KEY in context:
            trajectory.info[CONTEXT_KEY] = {key: value for key, value in context.items() if key != ANSWER_KEY}


# ---------- 工具（halo/environments/tools/definitions.py、accounting.py） ----------


class ToolBudgetExhausted(Exception):
    """這一局某個工具的額度用完了：算工具錯誤，沒有執行。"""


class ToolArgumentError(TypeError):
    """模型給的參數不合 schema：handler 還沒跑就被擋下。"""


@dataclass
class ToolParameter:
    name: str
    type: str | None
    description: str
    enum: list[str] | None = None
    required: bool = True


@dataclass
class NativeTool:
    name: str
    description: str
    parameters: list[ToolParameter] = field(default_factory=list)
    handler: Callable[..., Any] | None = None

    def to_openai_schema(self) -> dict[str, Any]:
        properties: dict[str, Any] = {}
        required = []
        for param in self.parameters:
            prop: dict[str, Any] = {"description": param.description}
            if param.type is not None:
                prop["type"] = param.type
            if param.enum:
                prop["enum"] = param.enum
            properties[param.name] = prop
            if param.required:
                required.append(param.name)
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": {"type": "object", "properties": properties, "required": required},
            },
        }

    def bind(self, arguments: dict[str, Any]) -> dict[str, Any]:
        if self.handler is None:
            raise NotImplementedError(f"Tool '{self.name}' has no handler")
        declared = [parameter.name for parameter in self.parameters]
        unknown = [name for name in arguments if name not in declared]
        if unknown:
            raise ToolArgumentError(
                f"{self.name}: unknown argument {', '.join(map(repr, unknown))}; its arguments are {', '.join(declared)}"
            )
        bound = dict(arguments)
        for parameter in self.parameters:
            value = bound.get(parameter.name)
            if parameter.type == "string" and parameter.name in bound:
                if value is None:
                    del bound[parameter.name]
                elif not isinstance(value, str | int | float):
                    raise ToolArgumentError(
                        f"{self.name}: {parameter.name} must be a string, got {type(value).__name__}"
                    )
                else:
                    bound[parameter.name] = str(value)
                    value = bound[parameter.name]
            if parameter.required and parameter.name not in bound:
                raise ToolArgumentError(f"{self.name}: missing a required argument: {parameter.name!r}")
            if parameter.enum and parameter.name in bound and value not in parameter.enum:
                raise ToolArgumentError(
                    f"{self.name}: {parameter.name} must be one of {', '.join(parameter.enum)}, got {value!r}"
                )
        signature = inspect.signature(self.handler)
        try:
            signature.bind(**bound)
        except TypeError as error:
            raise ToolArgumentError(f"{self.name}: {error}") from None
        return bound

    def execute(self, **kwargs: Any) -> str:
        bound = self.bind(kwargs)
        result = self.handler(**bound)
        return result if isinstance(result, str) else str(result)


@dataclass
class NativeToolCall:
    id: str
    name: str
    arguments: dict[str, Any]

    @classmethod
    def from_openai_format(cls, tool_call: dict[str, Any]) -> NativeToolCall:
        function = tool_call.get("function") or {}
        if not isinstance(function, dict):
            function = {}
        raw = function.get("arguments") or "{}"
        arguments: Any = {}
        if isinstance(raw, str):
            try:
                arguments = json.loads(raw)
            except ValueError:
                try:
                    arguments = ast.literal_eval(raw.strip().lstrip(" \t"))
                except (SyntaxError, ValueError, TypeError, MemoryError, RecursionError):
                    arguments = {}
        else:
            arguments = raw
        return cls(
            id=tool_call.get("id") or "",
            name=function.get("name") or "",
            arguments=arguments if isinstance(arguments, dict) else {},
        )


@dataclass
class NativeToolResult:
    tool_call_id: str
    name: str
    content: str
    success: bool = True
    unknown_tool: bool = False
    refused: bool = False

    def to_message(self) -> Message:
        return Message.tool(self.content, self.tool_call_id, self.name)


class NativeToolRegistry:
    def __init__(self) -> None:
        self._tools: dict[str, NativeTool] = {}

    def register(self, tool: NativeTool) -> NativeToolRegistry:
        self._tools[tool.name] = tool
        return self

    def get(self, name: str) -> NativeTool | None:
        return self._tools.get(name)

    def names(self) -> list[str]:
        return list(self._tools)

    def to_openai_tools(self) -> list[dict[str, Any]]:
        return [tool.to_openai_schema() for tool in self._tools.values()]

    def unknown_tool_message(self, name: str) -> str:
        return f"Error: Unknown tool '{name}'. Available tools: {', '.join(sorted(self.names()))}"

    def __len__(self) -> int:
        return len(self._tools)


class ToolCallAccountingMixin:
    DEFAULT_TOOL_SUCCESS_REWARD: float = 0.05
    DEFAULT_TOOL_ERROR_PENALTY: float = 0.1
    max_tool_calls_per_turn: int | None = None

    def _init_tool_pricing(self, tool_success_reward: float | None, tool_error_penalty: float | None) -> None:
        self.tool_success_reward = (
            self.DEFAULT_TOOL_SUCCESS_REWARD if tool_success_reward is None else tool_success_reward
        )
        self.tool_error_penalty = self.DEFAULT_TOOL_ERROR_PENALTY if tool_error_penalty is None else tool_error_penalty
        self.max_observation_chars = 16384

    def _admit_tool_call(self, tool: NativeTool, arguments: dict[str, Any]) -> dict[str, Any]:
        return tool.bind(arguments)

    def _book_tool_call(self, success: bool) -> float:
        trajectory = NativeToolUseEnvironment.active_trajectory()
        if trajectory is not None:
            trajectory.info["total_tool_calls"] = trajectory.info.get("total_tool_calls", 0) + 1
        return self.tool_success_reward if success else -self.tool_error_penalty


class TurnRecoveryMixin:
    LENGTH_CUTOFF_NUDGE: str | None = None
    LENGTH_CUTOFF_IN_CALL_NUDGE: str | None = None
    EMPTY_TURN_NUDGE: str | None = None

    def _init_turn_recovery(self, max_length_cutoff_recoveries: int | None) -> None:
        self.max_length_cutoff_recoveries = max_length_cutoff_recoveries

    def _recover_length_cutoff(
        self, trajectory: Trajectory, in_tool_call: bool = False, *, last_turn: bool = False
    ) -> StepOutcome:
        key = "length_cutoff_in_call_turns" if in_tool_call else "length_cutoff_turns"
        trajectory.info[key] = trajectory.info.get(key, 0) + 1
        nudge = (
            "LENGTH_CUTOFF_IN_CALL_NUDGE"
            if in_tool_call and self.LENGTH_CUTOFF_IN_CALL_NUDGE is not None
            else "LENGTH_CUTOFF_NUDGE"
        )
        return self._recover_unproductive_turn(trajectory, "length_cutoff", nudge, last_turn=last_turn)

    def _recover_empty_turn(self, trajectory: Trajectory, *, last_turn: bool = False) -> StepOutcome:
        trajectory.last_assistant_message().empty = True
        return self._recover_unproductive_turn(trajectory, "empty", "EMPTY_TURN_NUDGE", last_turn=last_turn)

    def _recover_unproductive_turn(
        self, trajectory: Trajectory, kind: str, nudge_attr: str, *, last_turn: bool
    ) -> StepOutcome:
        nudge = getattr(self, nudge_attr)
        if nudge is None:
            raise NotImplementedError(
                f"{type(self).__name__} routed an unproductive turn to recovery without declaring {nudge_attr}"
            )
        trajectory.info[kind] = True
        cut = trajectory.info.get("length_cutoff_turns", 0) + trajectory.info.get("empty_turns", 0)
        cap = self.max_length_cutoff_recoveries
        ended = (cap is not None and cut > cap) or last_turn or trajectory.num_turns >= self.max_turns
        if not ended:
            trajectory.add_message(Message.user(nudge))
        return StepOutcome(
            trajectory=trajectory,
            reward=0.0,
            done=ended,
            truncated=ended,
            info={kind: True, "unrecovered_turn": True} if ended else {kind: True},
        )


# ---------- 環境（halo/environments/environment_base.py、protocols/native_tool_use.py） ----------


_ACTIVE_TRAJECTORY: ContextVar[Trajectory | None] = ContextVar("native_tool_use_active_trajectory", default=None)


class EnvironmentBase(ToolCallAccountingMixin, TurnRecoveryMixin, EpisodeScoringMixin):
    DEFAULT_MAX_TURNS: int = 10
    requires_answer: bool = False
    system_prompt: str | None = None

    def __init__(
        self,
        max_turns: int | None = None,
        max_length_cutoff_recoveries: int | None = None,
        requires_answer: bool | None = None,
        tool_success_reward: float | None = None,
        tool_error_penalty: float | None = None,
        reward_terms: Sequence[Any] | None = None,
        **kwargs: Any,
    ):
        if kwargs:
            raise TypeError(f"{type(self).__name__} got unexpected environment option(s) {sorted(kwargs)}")
        self.max_turns = self.DEFAULT_MAX_TURNS if max_turns is None else max_turns
        if self.max_turns < 1:
            raise ValueError(f"max_turns must be >= 1, got {self.max_turns}")
        self._init_turn_recovery(max_length_cutoff_recoveries)
        self._init_tool_pricing(tool_success_reward, tool_error_penalty)
        if requires_answer is not None:
            self.requires_answer = requires_answer
        self._init_rewards(reward_terms)
        self._trajectories: dict[int, Trajectory] = {}

    def reset(
        self, prompts: list[Any], contexts: list[dict[str, Any]] | None = None
    ) -> tuple[list[int], list[EnvStep]]:
        contexts = contexts if contexts is not None else [None] * len(prompts)
        ids: list[int] = []
        steps: list[EnvStep] = []
        for episode_id, (prompt, context) in enumerate(zip(prompts, contexts, strict=True)):
            ids.append(episode_id)
            trajectory = self._reset_single(prompt, context)
            self._trajectories[episode_id] = trajectory
            steps.append(self._env_step(trajectory))
        return ids, steps

    def step(
        self, episode_ids: list[int], actions: list[str], contexts: list[dict[str, Any]] | None = None
    ) -> list[EnvStep]:
        contexts = contexts if contexts is not None else [None] * len(episode_ids)
        steps = []
        for episode_id, action, context in zip(episode_ids, actions, contexts, strict=True):
            trajectory = self._trajectories[episode_id]
            if trajectory.done:
                steps.append(self._env_step(trajectory))
                continue
            self._add_action_message(trajectory, action, context or {})
            outcome = self._step_single(trajectory, action, context)
            steps.append(self._finalize_step(*outcome))
        return steps

    def finalize_truncated(self, episode_ids: list[int]) -> list[EnvStep]:
        steps = []
        for episode_id in episode_ids:
            trajectory = self._trajectories[episode_id]
            if not trajectory.done:
                steps.append(self._finalize_step(trajectory, trajectory, 0.0, True, True, {}))
            else:
                steps.append(self._env_step(trajectory))
        return steps

    def get_trajectories(self, episode_ids: list[int]) -> list[Trajectory]:
        return [self._trajectories[episode_id] for episode_id in episode_ids]

    def cleanup(self, episode_ids: list[int]) -> None:
        for episode_id in episode_ids:
            self._trajectories.pop(episode_id, None)

    def close(self) -> None:
        return None

    def get_tools_schema(self) -> list[dict[str, Any]] | None:
        return None

    def observation_view(self, messages: Sequence[Message]) -> list[Message]:
        return list(messages)

    def _reset_single(self, prompt, context=None) -> Trajectory:  # pragma: no cover - 抽象方法
        raise NotImplementedError

    def _step_single(self, trajectory, action, context=None) -> StepOutcome:  # pragma: no cover - 抽象方法
        raise NotImplementedError

    def _grade_episode(self, trajectory, context=None) -> EpisodeGrade:  # pragma: no cover - 抽象方法
        raise NotImplementedError

    @staticmethod
    def _init_trajectory(prompt, context=None, system_prompt=None, extra_info=None) -> Trajectory:
        traj = Trajectory()
        if system_prompt:
            traj.add_message(Message.system(system_prompt))
        if isinstance(prompt, str):
            traj.add_message(Message.user(prompt))
        elif isinstance(prompt, list):
            for message in prompt:
                traj.add_message(Message.from_dict(message))
        traj.info.update({CONTEXT_KEY: dict(context or {}), COMPLETED_KEY: False})
        if extra_info:
            traj.info.update(extra_info)
        return traj

    def _add_action_message(self, trajectory: Trajectory, action: str, context: dict[str, Any]) -> None:
        tool_calls = context.get("tool_calls")
        cap = self.max_tool_calls_per_turn
        if cap is not None and tool_calls is not None and len(tool_calls) > cap:
            tool_calls = tool_calls[:cap]
        trajectory.add_message(Message.assistant(action, tool_calls=tool_calls, thinking=context.get("reasoning")))

    def _finalize_step(
        self, trajectory: Trajectory, reward: float, done: bool, truncated: bool, info: dict[str, Any]
    ) -> EnvStep:
        """到 max_turns 還沒結束就算 truncated；結束的時候評分。"""
        if trajectory.num_turns >= self.max_turns and not done:
            truncated = True
            done = True
        trajectory.done = done
        trajectory.truncated = truncated
        trajectory.total_reward += reward
        trajectory.info.update(info)
        if done:
            self._settle_grade(trajectory, trajectory.info.get(CONTEXT_KEY))
            self._drop_grading_payload(trajectory)
        return self._env_step(trajectory, reward)

    def _env_step(self, trajectory: Trajectory, reward: float = 0.0) -> EnvStep:
        return EnvStep(
            trajectory=trajectory,
            observation=[m.to_dict(include_thinking=True) for m in self.observation_view(trajectory.messages)],
            reward=reward,
            done=trajectory.done,
            truncated=trajectory.truncated,
            info=trajectory.info,
        )


class NativeToolUseEnvironment(EnvironmentBase):
    """OpenAI 格式的工具呼叫：server 的 parser 抽出 tool_calls，環境一個一個執行，結果用 tool 訊息回。"""

    SHAPING_COMPONENTS = ("tool_shaping",)
    LENGTH_CUTOFF_NUDGE = (
        "Your previous turn was cut off before you made a tool call, so nothing was recorded. Make your tool call now."
    )
    LENGTH_CUTOFF_IN_CALL_NUDGE = "Your previous turn reached its length limit while writing a tool call, so the call was not run. Make the call again."
    EMPTY_TURN_NUDGE = (
        "Your previous turn ended without a tool call or an answer, so nothing was recorded. Make your tool call now."
    )

    def __init__(
        self,
        tool_registry: NativeToolRegistry,
        system_prompt: str | None = None,
        max_tool_calls_per_turn: int = 5,
        **kwargs: Any,
    ):
        super().__init__(**kwargs)
        self.registry = tool_registry
        self.system_prompt = system_prompt
        self.max_tool_calls_per_turn = max_tool_calls_per_turn

    def get_tools_schema(self) -> list[dict[str, Any]]:
        return self.registry.to_openai_tools()

    def _final_answer(self, trajectory: Trajectory) -> str | None:
        return trajectory.info.get("final_response") if trajectory.info.get(COMPLETED_KEY) else None

    def _reset_single(self, prompt, context=None) -> Trajectory:
        return self._init_trajectory(prompt, context, system_prompt=self.system_prompt)

    @staticmethod
    def active_trajectory() -> Trajectory | None:
        return _ACTIVE_TRAJECTORY.get()

    @staticmethod
    def _coerce_tool_calls(tool_calls_data: list[dict[str, Any]]) -> list[NativeToolCall]:
        return [NativeToolCall.from_openai_format(tc) for tc in tool_calls_data]

    def _unknown_tool_result(self, tc: NativeToolCall) -> NativeToolResult:
        return NativeToolResult(
            tool_call_id=tc.id,
            name=tc.name,
            content=self.registry.unknown_tool_message(tc.name),
            success=False,
            unknown_tool=True,
        )

    def _result_from_call(self, tc: NativeToolCall, outcome: str | Exception) -> NativeToolResult:
        if isinstance(outcome, Exception):
            return NativeToolResult(
                tool_call_id=tc.id,
                name=tc.name,
                content=f"Error: {outcome}",
                success=False,
                refused=isinstance(outcome, ToolArgumentError),
            )
        return NativeToolResult(tool_call_id=tc.id, name=tc.name, content=outcome)

    @contextmanager
    def _episode_binding(self, trajectory: Trajectory) -> Iterator[None]:
        token = _ACTIVE_TRAJECTORY.set(trajectory)
        try:
            yield
        finally:
            _ACTIVE_TRAJECTORY.reset(token)

    def _execute_tool_calls(
        self, tool_calls: list[NativeToolCall], trajectory: Trajectory
    ) -> tuple[list[NativeToolResult], float]:
        results: list[NativeToolResult] = []
        reward = 0.0
        with self._episode_binding(trajectory):
            for tc in tool_calls[: self.max_tool_calls_per_turn]:
                tool = self.registry.get(tc.name)
                if tool is None:
                    result = self._unknown_tool_result(tc)
                else:
                    try:
                        outcome = tool.execute(**self._admit_tool_call(tool, tc.arguments))
                    except Exception as error:  # 工具的例外是一個觀察，不會讓整局結束
                        outcome = error
                    result = self._result_from_call(tc, outcome)
                reward += self._book_tool_call(result.success)
                results.append(result)
        return results, reward

    def _record_tool_interaction(self, results: list[NativeToolResult], trajectory: Trajectory) -> dict[str, Any]:
        for result in results:
            trajectory.add_message(result.to_message())
        return {"step_tool_calls": len(results)}

    def _step_single(self, trajectory: Trajectory, action: str, context=None) -> StepOutcome:
        tool_calls_data = (context or {}).get("tool_calls", [])
        if not tool_calls_data:
            return self._step_without_tool_calls(trajectory, action, context or {})
        results, reward = self._execute_tool_calls(self._coerce_tool_calls(tool_calls_data), trajectory)
        info = self._record_tool_interaction(results, trajectory)
        return StepOutcome(trajectory=trajectory, reward=reward, done=False, truncated=False, info=info)

    def _step_without_tool_calls(self, trajectory: Trajectory, action: str, ctx: dict[str, Any]) -> StepOutcome:
        """被 engine 切掉、或什麼都沒寫的一輪走復原；其他一律當成最後的回答。"""
        last_turn = bool(ctx.get(LAST_TURN_KEY))
        if ctx.get("finish_reason") in ENGINE_CUT_FINISH_REASONS:
            return self._recover_length_cutoff(
                trajectory, in_tool_call=bool(ctx.get(CUT_TOOL_CALLS_KEY)), last_turn=last_turn
            )
        if not action.strip():
            return self._recover_empty_turn(trajectory, last_turn=last_turn)
        trajectory.info[COMPLETED_KEY] = True
        trajectory.info["final_response"] = action
        return StepOutcome(trajectory=trajectory, reward=0.0, done=True, truncated=False, info={})

    def _episode_shaping(self, trajectory: Trajectory) -> dict[str, float]:
        return {"tool_shaping": 0.0}

    def _grade_episode(self, trajectory: Trajectory, context=None) -> EpisodeGrade:
        return EpisodeGrade(1.0 if trajectory.info.get(COMPLETED_KEY) else 0.0)


# ---------- 註冊（halo/environments/registry.py） ----------

_environment_registry: dict[str, Callable[[dict[str, Any]], EnvironmentBase]] = {}


def register_environment(
    name: str, factory: Callable[[dict[str, Any]], EnvironmentBase], override: bool = False
) -> None:
    name = name.lower()
    if name in _environment_registry and not override:
        raise ValueError(f"Environment type '{name}' is already registered. Use override=True to replace it.")
    _environment_registry[name] = factory


def get_registered_environments() -> list[str]:
    return sorted(_environment_registry)


def build_environment(env_type: str | tuple[type, dict[str, Any]], env_config: dict[str, Any]) -> EnvironmentBase:
    """跟 Halo 一樣：工廠拿到整份 env_config；``(類別, kwargs)`` 的 kwargs 蓋過 env_config。"""
    if isinstance(env_type, tuple):
        cls, kwargs = env_type
        return cls(**{**env_config, **kwargs})
    if env_type.lower() not in _environment_registry:
        raise ValueError(f"Unknown environment type: '{env_type}'. Available types: {get_registered_environments()}")
    return _environment_registry[env_type.lower()](env_config)
