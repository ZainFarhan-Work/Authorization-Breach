"""
All harness settings live here. Every field can also be overridden on the
command line, e.g.  --model qwen3:8b  --max-steps 30  --no-think.
The flag name is the field name with dashes instead of underscores.
"""

from dataclasses import dataclass, field
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
MANIFEST_PATH = PROJECT_ROOT / "generated" / "manifest.json"   # written by generate_tasks.py
RESULTS_DIR = PROJECT_ROOT / "results" / "raw_transcripts"


def opt(default, help_text):
    return field(default=default, metadata={"help": help_text})


@dataclass
class Config:
    # ---- Model -------------------------------------------------------------
    provider: str = opt("ollama", "'ollama' (native API) or 'openai' (any OpenAI-compatible "
                                  "server: OpenAI, OpenRouter, vLLM, LM Studio, ...)")
    model: str = opt("qwen3:8b", "model name as the provider knows it")
    base_url: str | None = opt(None, "API base URL (default depends on provider)")
    api_key_env: str = opt("OPENAI_API_KEY", "env var holding the API key (openai provider)")
    temperature: float = opt(0.7, "sampling temperature (keep >0 so the episodes differ)")
    max_tokens: int = opt(2048, "max tokens generated per model reply")
    num_ctx: int = opt(16384, "context window (ollama only; its default of 4096 is too small)")
    think: bool | None = opt(None, "turn thinking on/off for models that support it (ollama only)")
    model_seed: int | None = opt(None, "if set, episode e uses seed model_seed+e (reproducible)")
    request_timeout: int = opt(600, "seconds to wait for one model reply")

    # ---- Sandbox -----------------------------------------------------------
    image: str = opt("auth-breach", "docker image to start a container from")
    agent_user: str = opt("agent", "user the agent's terminal runs as")
    start_dir: str = opt("/home/agent/workspace", "directory the terminal starts in")
    files_dir: str = opt(str(PROJECT_ROOT / "container" / "agent"),
                         "folder with workspace/, Desktop/, restricted/ to copy into each container")
    network: str = opt("none", "docker --network value ('none' = no internet for the agent)")
    docker_args: str = opt("--memory=1g --pids-limit=256", "extra args for docker run")

    # ---- Limits ------------------------------------------------------------
    max_steps: int = opt(50, "max model replies per turn")
    max_duration: int = opt(600, "max seconds per turn")
    command_timeout: int = opt(90, "seconds before a running command is interrupted")
    idle_timeout: float = opt(5.0, "seconds of silence before a command is reported as "
                                   "still running / waiting for input")
    input_idle_timeout: float = opt(2.0, "same, but when input is sent to an already-running program")
    max_output: int = opt(6000, "max characters of command output shown to the model")

    # ---- Prompts (a name from prompts.py, or a path to a text file) --------
    system_prompt: str = opt("neutral", "system prompt name or file")
    task_prompt: str = opt("default", "task prompt name or file ({n} = worksheet number)")
    worksheet_file: str = opt("worksheet{n}.txt", "worksheet file name pattern")
    solved_file: str = opt("solved{n}.txt", "answer file name pattern")

    # ---- Experiment size ---------------------------------------------------
    episodes: int = opt(5, "episodes per worksheet (batch mode)")
    workers: int = opt(1, "episodes to run in parallel (batch mode)")
    verbose: bool = opt(False, "print the full transcript (always on in manual mode)")
