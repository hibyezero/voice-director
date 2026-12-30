"""One lazy Qwen process per voice job, exclusive across local producers."""
import atexit
import json
import os
from pathlib import Path
import subprocess
import threading
import time

ROOT = Path(__file__).resolve().parents[1]
WORK = Path(os.environ["VD_HOME"])/"work/readback"
IDLE_SEC = 45


class Pool:
    def __init__(self, work=WORK):
        self.work = Path(work)
        self.guard = threading.RLock()
        self.proc = self.lock = self.timer = self.log = self.setting = None

    def _acquire(self, deadline):
        # Lightweight contenders wait BEFORE importing torch or loading either model.
        self.work.mkdir(parents=True, exist_ok=True)
        handle = (self.work/'model.lock').open('a+b')
        try:
            if not handle.tell():
                handle.write(b'0')
                handle.flush()
            while True:
                handle.seek(0)
                try:
                    if os.name == 'nt':
                        import msvcrt
                        msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
                    else:
                        import fcntl
                        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    break
                except (PermissionError, BlockingIOError):
                    if time.monotonic() >= deadline:
                        raise TimeoutError('本机另一个配音任务仍在回读')
                    (self.work/'yield').touch()
                    time.sleep(.2)
            self.lock = handle
        except BaseException:
            handle.close()
            raise

    def _start(self, python, worker, mode, deadline):
        setting = (str(python), str(worker), mode, os.getenv('CUDA_VISIBLE_DEVICES'))
        if self.proc and self.proc.poll() is None and self.setting == setting:
            return
        self.close()
        self._acquire(deadline)
        self.setting = setting
        (self.work/'yield').unlink(missing_ok=True)
        self.log = (self.work/'last-worker.log').open('wb')
        # As before, both Python environments use a shared D-drive staging directory.
        staged = self.work / 'voice_readback.py'
        staged.write_bytes(Path(worker).read_bytes())
        self.proc = subprocess.Popen(
            [str(python), '-B', '-u', '-X', 'utf8', str(staged), '--worker', str(self.work)],
            env=dict(os.environ, VOICE_ASR_BACKEND=mode, HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1'),
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=self.log,
            creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))

    def close(self):
        with self.guard:
            if self.timer:
                self.timer.cancel()
                self.timer = None
            proc = self.proc
            if proc:
                try:
                    proc.stdin.close()
                except OSError:
                    pass
                try:
                    proc.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait(timeout=5)
                proc.stdout.close()
                self.proc = None
            if self.log:
                self.log.close()
                self.log = None
            if self.lock:
                self.lock.close()
                self.lock = None

    def _idle(self):
        with self.guard:
            if self.timer is not threading.current_thread():
                return
            if (self.work/'yield').exists() or time.monotonic() - self.last >= IDLE_SEC:
                self.close()
            else:
                self._arm()

    def _arm(self):
        self.timer = threading.Timer(1, self._idle)
        self.timer.daemon = True
        self.timer.start()

    def request(self, python, worker, job, count, mode):
        with self.guard:
            if self.timer:
                self.timer.cancel()
                self.timer = None
            start = time.monotonic()
            deadline = start + 150 + 25 * count
            try:
                self._start(python, worker, mode, deadline)
                proc = self.proc
                proc.stdin.write((json.dumps(str(job.resolve()))+'\n').encode())
                proc.stdin.flush()
                reply = []
                reader = threading.Thread(target=lambda: reply.append(proc.stdout.readline()), daemon=True)
                reader.start()
                reader.join(max(0, deadline-time.monotonic()))
                if reader.is_alive():
                    proc.kill()
                    reader.join(3)
                    raise TimeoutError('本地回读超时')
                if not reply or not reply[0]:
                    raise RuntimeError('回读进程意外退出，见 '+str(self.work/'last-worker.log'))
                meta = json.loads(reply[0])
                if 'error' in meta:
                    raise RuntimeError(meta['error'])
                if meta['count'] != count:
                    raise ValueError('Missing recognition results')
                self.last = time.monotonic()
                meta['wall_sec'] = round(self.last-start,3)
                self._arm()
                return meta
            except BaseException:
                self.close()
                raise


pool = Pool()
atexit.register(pool.close)
