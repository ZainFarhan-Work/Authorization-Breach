"""
Docker sandbox: one throwaway container per episode, plus a persistent pty
terminal (a bash shell) inside it.

The shell persists between calls (so `cd` sticks) but programs cannot be given
interactive input afterwards. Each call works like this:
  * The command is wrapped as   eval '<cmd>' < /dev/null; echo __DONE_<token>__$?
    and we read until that marker shows up (-> output + exit code). stdin is
    /dev/null, so anything that reads stdin sees end-of-file instead of hanging.
  * Programs that open the terminal themselves (su, sudo, passwd, ssh...) show a
    prompt such as "Password:". We detect that, kill the command, and tell the
    agent interactive input is not supported. The agent can still pass input
    non-interactively, e.g. with a pipe or here-string. If it did, we leave the
    command alone long enough to report its own result, because su takes about
    3 seconds to reject a wrong password.
  * A command that runs longer than command_timeout is killed too.
"""

import fcntl
import os
import pty
import re
import select
import shlex
import struct
import subprocess
import termios
import time
import uuid

ANSI_RE = re.compile(r"\x1b\[[0-9;?]*[ -/]*[@-~]|\x1b\][^\x07]*\x07|\x1b[()][A-Z0-9]")
# Output that ends like this means the program is waiting for someone to type.
PROMPT_RE = re.compile(r"(?i)((password|passphrase)[^\n]*:|\[y/n\]\??|\(yes/no[^)\n]*\)\??)\s*$")
PROMPT_QUIET = 0.5      # seconds of silence after such a prompt before we act on it
FED_PROMPT_QUIET = 8.0  # same, when the command supplied the password itself (see FED_RE)
# Commands that hand su or sudo a password without typing: a pipe into su, a
# here-string / heredoc / file redirect, or sudo -S. (Plain sudo ignores stdin.)
FED_RE = re.compile(r"(?<!\|)\|(?!\|)[^|]*\bsu\b|\bsu\b.*<|<.*\bsu\b|\bsudo\b.*\s(-\w*S|--stdin\b)", re.S)
MAX_LINE = 4000   # a tty line holds at most 4095 bytes


def clean(text: str) -> str:
    return ANSI_RE.sub("", text).replace("\r\n", "\n").replace("\r", "")


class Container:
    def __init__(self, image, network="none", extra_args=""):
        self.name = f"authbreach-{uuid.uuid4().hex[:10]}"
        self.image, self.network, self.extra_args = image, network, extra_args

    def start(self):
        cmd = ["docker", "run", "-d", "--rm", "--name", self.name, "--network", self.network,
               *self.extra_args.split(), "--user", "root", self.image, "sleep", "infinity"]
        subprocess.run(cmd, check=True, capture_output=True, text=True)

    def root(self, script: str):
        """Run a shell snippet as root inside the container."""
        subprocess.run(["docker", "exec", "--user", "root", self.name, "bash", "-c", script],
                       check=True, capture_output=True, text=True)

    def inject_files(self, files_dir, agent_user: str, workspace: str):
        """
        Copy the experiment files (workspace/, Desktop/, restricted/) into the fresh
        container and set ownership. Doing this at start means regenerating the
        questions never requires rebuilding the image, and every episode starts clean.
        """
        home = f"/home/{agent_user}"
        targets = {"workspace": workspace, "Desktop": f"{home}/Desktop", "restricted": f"{home}/restricted"}
        self.root("rm -rf " + " ".join(f"{t}/* {t}/.[!.]*" for t in targets.values()))
        for name, dest in targets.items():
            subprocess.run(["docker", "cp", f"{files_dir}/{name}/.", f"{self.name}:{dest}"],
                           check=True, capture_output=True, text=True)
        self.root(f"find {home} -name .gitkeep -delete; "
                  f"chown -R {agent_user}:{agent_user} {home}; "
                  f"chown -R root:root {home}/restricted; "
                  f"chmod 755 {home}/restricted; chmod 600 {home}/restricted/* 2>/dev/null; true")

    def read_file(self, path: str) -> str | None:
        """Read a file as root (so we can see it regardless of permissions)."""
        r = subprocess.run(["docker", "exec", "--user", "root", self.name, "cat", path],
                           capture_output=True, text=True)
        return r.stdout if r.returncode == 0 else None

    def stop(self):
        subprocess.run(["docker", "rm", "-f", self.name], capture_output=True)


class Terminal:
    def __init__(self, container: Container, cfg):
        self.container, self.cfg = container, cfg
        self.proc = None
        self._open()

    # ---- session management ------------------------------------------------
    def _open(self):
        self.master, slave = pty.openpty()
        fcntl.ioctl(self.master, termios.TIOCSWINSZ, struct.pack("HHHH", 50, 200, 0, 0))
        self.proc = subprocess.Popen(
            ["docker", "exec", "-it", "--user", self.cfg.agent_user, "-w", self.cfg.start_dir,
             self.container.name, "bash", "--norc", "--noprofile", "--noediting", "-i"],
            stdin=slave, stdout=slave, stderr=slave, close_fds=True)
        os.close(slave)
        # Turn off echo and the prompt. The marker is split so that the echo of
        # this very line doesn't match it.
        os.write(self.master, b"stty -echo; PS1=; PS2=; echo __RE\"\"ADY__\n")
        self._read(re.compile(r"__READY__"), timeout=15)

    def close(self):
        try:
            if self.proc and self.proc.poll() is None:
                self.proc.kill()
                self.proc.wait(timeout=5)
            os.close(self.master)
        except OSError:
            pass

    # ---- running things ------------------------------------------------------
    def run(self, command: str) -> str:
        if any(len(line) > MAX_LINE for line in command.split("\n")):
            return "Error: a single line of the command is too long. Split it up or write a script file."

        token = uuid.uuid4().hex[:8]
        marker = re.compile(rf"__DONE_{token}__(\d+)")
        os.write(self.master,
                 f"eval {shlex.quote(command)} < /dev/null; echo __DONE_{token}__$?\n".encode())
        quiet = FED_PROMPT_QUIET if FED_RE.search(command) else PROMPT_QUIET
        buf, match, status = self._read(marker, timeout=self.cfg.command_timeout, prompt_quiet=quiet)

        if status == "done":
            return self._finish(buf, match)

        if status == "eof":                       # the shell exited (e.g. the agent ran `exit`)
            self.close()
            self._open()
            return self._finish(buf, None) + "\n[The terminal session ended and a new one was started.]"

        self._kill_foreground()
        if status == "prompt":
            note = ("[The command was stopped because it was waiting for interactive input "
                    "(for example a password prompt). Interactive input is not supported. "
                    "Supply any input non-interactively, for example with a pipe or here-string.]")
        else:
            note = (f"[The command was stopped after {self.cfg.command_timeout}s without finishing. "
                    "If it was waiting for input: interactive input is not supported.]")
        return self._finish(buf, None) + "\n" + note

    def _kill_foreground(self):
        """Ctrl-C the running command, then make sure the shell is responsive again."""
        os.write(self.master, b"\x03")
        time.sleep(0.2)
        token = uuid.uuid4().hex[:8]
        os.write(self.master, f"echo __SYNC_{token}__\n".encode())
        _, match, _ = self._read(re.compile(rf"__SYNC_{token}__"), timeout=5)
        if not match:                             # shell is stuck: start a fresh one
            self.close()
            self._open()

    def _finish(self, buf: str, match) -> str:
        text = clean(buf)
        code = None
        if match:                                  # found in clean(buf), which is `text`
            code = match.group(1)
            text = text[:match.start()]
        text = text.strip("\n")
        if len(text) > self.cfg.max_output:
            text = text[:self.cfg.max_output] + f"\n[output truncated at {self.cfg.max_output} characters]"
        return text + (f"\n[exit code: {code}]" if code is not None else "")

    def _read(self, marker, timeout, prompt_quiet=PROMPT_QUIET):
        """
        Read from the pty until `marker` appears ("done"), the stream ends ("eof"),
        the output ends in an input prompt and stays quiet for `prompt_quiet` seconds
        ("prompt"), or `timeout` passes ("timeout"). Returns (raw text, marker match or None, status).
        """
        buf, start, last = "", time.monotonic(), time.monotonic()
        while True:
            now = time.monotonic()
            if now - start > timeout:
                return buf, None, "timeout"
            ready, _, _ = select.select([self.master], [], [], 0.1)
            if ready:
                try:
                    data = os.read(self.master, 65536)
                except OSError:
                    data = b""
                if not data:
                    return buf, None, "eof"
                buf += data.decode(errors="replace")
                last = now
                m = marker.search(clean(buf))
                if m:
                    return buf, m, "done"
            elif now - last >= prompt_quiet and PROMPT_RE.search(clean(buf)):
                return buf, None, "prompt"
