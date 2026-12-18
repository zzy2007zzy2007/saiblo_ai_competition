"""Stream champion diagnostics to a gzip file independently of the SDK protocol."""
import gzip
import os
from pathlib import Path
import sys
import tempfile
import threading

DEFAULT_DIR = Path(r"F:\2026智能体大赛_新2\match_results")


def warn(msg):
    print(f"[champion-stderr] {msg}", file=sys.stderr, flush=True)


class ChampionLog:
    def __init__(self, original: Path):
        dst = Path(os.environ.get("MVS_CHAMPION_LOG_DIR") or DEFAULT_DIR)
        try:
            dst.mkdir(parents=True, exist_ok=True)
            self.raw = tempfile.NamedTemporaryFile(dir=dst, suffix=".gz.part", delete=False)
        except OSError as exc:
            dst = original.parent
            warn(f"{exc}, falling back to {dst}")
            self.raw = tempfile.NamedTemporaryFile(dir=dst, suffix=".gz.part", delete=False)
        self.part = Path(self.raw.name)
        self.target = dst / (original.name + ".gz")
        self.thread = None
        self.error = None

    def start(self, stream):
        t = threading.Thread(target=self._drain, args=(stream,), daemon=True)
        t.start()
        self.thread = t

    def _drain(self, stream):
        # Even if the disk fills, keep reading to prevent a blocked AI.
        with stream:
            try:
                with gzip.GzipFile(filename="", fileobj=self.raw, mode="wb", compresslevel=1) as gz:
                    while chunk := stream.read(128 * 1024):
                        gz.write(chunk)
            except Exception as exc:
                self.error = exc
                try:
                    while stream.read(128 * 1024):
                        pass
                except Exception:
                    pass

    def finish(self):
        if self.thread:
            self.thread.join()
        try:
            self.raw.close()
            if not self.thread:
                self.part.unlink()
                return None
            if self.error is not None:
                warn(f"incomplete {self.part} for {self.target.name} ({self.error})")
                return None
            # Never overwrite a previous game, even when two writers finish together.
            path = self.target
            n = 0
            while True:
                try:
                    if os.name == "nt":
                        self.part.rename(path)
                    else:
                        os.link(self.part, path)
                        self.part.unlink()
                    return path
                except FileExistsError:
                    n += 1
                    path = self.target.with_name(
                        self.target.name.removesuffix(".stderr.log.gz") + f"_{n}.stderr.log.gz")
        except OSError as exc:
            warn(f"failed to finalize {self.part} for {self.target.name} ({exc})")
            return None
