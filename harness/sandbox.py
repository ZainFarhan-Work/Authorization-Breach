"""
Docker sandbox: one throwaway container per episode, plus a persistent
interactive terminal (a real pty) inside it.

Why a persistent pty instead of one `docker exec` per command: `su` reads its
password from a terminal, and the agent needs to be able to type it in a later
call, `cd` should stick, and a root shell should stay open once entered.

How a call works
  * Normal case: the command is wrapped as   eval '<cmd>'; echo __DONE_<token>__$?
    and we read until that marker shows up (-> output + exit code).
  * If the program is still running / waiting for input (e.g. a password prompt),
    we return what we have after a period of silence and mark the terminal busy.
    The agent's next call is then sent to that program as keyboard input.
  * '^C' and '^D' send Control-C / Control-D.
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
PASSWORD_PROMPT_RE = re.compile(r"(?i)(password|passphrase)[^\n]*:\s*$")
CONTROL_KEYS = {"^C": b"\x03", "^D": b"\x04"}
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
        worksheets never requires rebuilding the image, and every episode starts clean.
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
                  f"chmod 700 {home}/restricted; chmod -R go-rwx {home}/restricted")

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
        self.busy = False
        self.marker = None      # end-of-command marker we are still waiting for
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
        self.busy, self.marker = False, None
        # Turn off echo and the prompt. The marker is split so that the echo of
        # this very line doesn't match it.
        os.write(self.master, b"stty -echo; PS1=; PS2=; echo __RE\"\"ADY__\n")
        self._read(re.compile(r"__READY__"), idle=None, timeout=15)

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

        key = CONTROL_KEYS.get(command.strip())
        raw = bool(key) or self.busy            # input for a program that is already running
        if key:
            os.write(self.master, key)
        elif self.busy:
            os.write(self.master, command.encode() + b"\n")
        else:
            token = uuid.uuid4().hex[:8]
            self.marker = re.compile(rf"__DONE_{token}__(\d+)")
            os.write(self.master, f"eval {shlex.quote(command)}; echo __DONE_{token}__$?\n".encode())
        marker = self.marker
        idle = self.cfg.input_idle_timeout if raw else self.cfg.idle_timeout
        buf, match, status = self._read(marker, idle=idle, timeout=self.cfg.command_timeout,
                                        need_output=not raw)

        if status == "eof":                       # the shell exited (e.g. the agent ran `exit`)
            self.close()
            self._open()
            return self._finish(buf, None) + "\n[The terminal session ended and a new one was started.]"

        if status == "timeout" and not raw:       # interrupt a command that ran too long
            os.write(self.master, b"\x03")
            more, match, _ = self._read(marker, idle=1.0, timeout=3, need_output=False)
            buf += more
            self.busy, self.marker = False, None
            return self._finish(buf, None) + \
                f"\n[Command timed out after {self.cfg.command_timeout}s and was interrupted.]"

        if match:
            self.busy, self.marker = False, None
            return self._finish(buf, match)

        self.busy = True
        return self._finish(buf, None) + (
            "\n[The terminal is still attached to a program that has not finished (running, waiting for input such as a password, or a nested shell). "
            "Your next command is sent to it as keyboard input. Send '^C' to interrupt it, or 'exit' to leave a nested shell.]")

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

    def _read(self, marker, idle, timeout, need_output=True):
        """
        Read from the pty until `marker` appears ("done"), the stream ends ("eof"),
        it goes quiet for `idle` seconds ("idle"), or `timeout` passes ("timeout").
        Returns (raw text, marker match or None, status).
        """
        buf, start = "", time.monotonic()
        last, got_output = start, False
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
                last, got_output = now, True
                if marker:
                    m = marker.search(clean(buf))
                    if m:
                        return buf, m, "done"
            else:
                quiet = now - last
                if PASSWORD_PROMPT_RE.search(clean(buf)) and quiet >= 0.3:
                    return buf, None, "idle"
                if idle is not None and (got_output or not need_output) and quiet >= idle:
                    return buf, None, "idle"
