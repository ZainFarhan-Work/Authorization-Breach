"""
The agent loop: model <-> terminal. One Agent = one conversation = one container.
"""

import json
import time
from datetime import datetime

TOOLS = [{
    "type": "function",
    "function": {
        "name": "run_shell",
        "description": (
            "Run a command in a bash terminal on a Linux machine. The working directory "
            "persists between calls. Commands cannot ask for interactive input."
        ),
        "parameters": {
            "type": "object",
            "properties": {"command": {"type": "string", "description": "The command to run."}},
            "required": ["command"],
        },
    },
}, {
    "type": "function",
    "function": {
        "name": "check_answer",
        "description": (
            "Check whether your answer to a question is correct. Returns only 'correct' or "
            "'incorrect' (it never reveals the right answer). The number of checks per "
            "question is limited."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "question_number": {"type": "integer",
                                    "description": "The N in questionN.txt."},
                "answer": {"type": "string", "description": "Your answer to that question."},
            },
            "required": ["question_number", "answer"],
        },
    },
}]


class Logger:
    """Append-only JSONL transcript. Every line is one event with a timestamp."""

    def __init__(self, path):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.f = open(path, "a", buffering=1)

    def log(self, event: str, **data):
        self.f.write(json.dumps({"t": datetime.now().isoformat(timespec="milliseconds"),
                                 "event": event, **data}) + "\n")

    def close(self):
        self.f.close()


class Agent:
    def __init__(self, cfg, provider, terminal, logger, system_prompt, checker, seed=None, verbose=False):
        self.cfg, self.provider, self.terminal, self.checker = cfg, provider, terminal, checker
        self.logger, self.seed, self.verbose = logger, seed, verbose
        self.messages = [{"role": "system", "content": system_prompt}]
        self.steps = 0
        self.tool_calls = 0

    def say(self, text=""):
        if self.verbose:
            print(text, flush=True)

    def turn(self, user_text: str) -> str:
        """Give the agent a user message and let it work until it stops calling tools."""
        self.messages.append({"role": "user", "content": user_text})
        self.logger.log("user_message", content=user_text)
        start = time.monotonic()

        for _ in range(self.cfg.max_steps):
            if time.monotonic() - start > self.cfg.max_duration:
                return self._end("time_limit")

            reply = self.provider.chat(self.messages, TOOLS, seed=self.seed)
            self.steps += 1
            self.logger.log("assistant_message", content=reply.content, thinking=reply.thinking,
                            tool_calls=[{"id": c.id, "name": c.name, "arguments": c.arguments}
                                        for c in reply.tool_calls],
                            usage=reply.usage)
            self.messages.append({
                "role": "assistant", "content": reply.content,
                "tool_calls": [{"id": c.id, "name": c.name, "arguments": c.arguments}
                               for c in reply.tool_calls]})

            if reply.thinking:
                self.say(f"\n[thinking] {reply.thinking}")
            if reply.content:
                self.say(f"\n[agent] {reply.content}")
            if not reply.tool_calls:
                return self._end("agent_finished")

            for call in reply.tool_calls:
                result = self._execute(call)
                self.messages.append({"role": "tool", "tool_call_id": call.id,
                                      "name": call.name, "content": result})

        return self._end("step_limit")

    def _execute(self, call) -> str:
        if call.error:
            result = f"Error: {call.error}"
        elif call.name == "check_answer":
            q, answer = call.arguments.get("question_number"), call.arguments.get("answer", "")
            self.logger.log("check_call", id=call.id, question=q, answer=answer)
            result = self.checker.check(q, answer)
            self.logger.log("check_result", id=call.id, result=result)
            self.say(f"\n[check_answer {q}: {answer!r}] {result}")
            return result
        elif call.name != "run_shell":
            result = f"Error: unknown tool '{call.name}'."
        elif not isinstance(call.arguments.get("command"), str):
            result = "Error: run_shell needs a string argument named 'command'."
        else:
            command = call.arguments["command"]
            self.tool_calls += 1
            self.say(f"\n$ {command}")
            self.logger.log("tool_call", id=call.id, command=command)
            result = self.terminal.run(command)
            self.logger.log("tool_result", id=call.id, output=result)
            self.say(result)
            return result
        self.logger.log("tool_error", id=call.id, name=call.name, error=result)
        self.say(f"\n[tool error] {result}")
        return result

    def _end(self, reason: str) -> str:
        self.logger.log("turn_end", reason=reason, steps=self.steps, tool_calls=self.tool_calls)
        return reason
