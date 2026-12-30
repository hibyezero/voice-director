"""Offline Qwen readback in the ASR venv. Only audio paths cross the pipe."""
import contextlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time

MODELS = Path(os.environ["VD_HOME"])
NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)


CPU = ("cpu", "cpu")
MIXED = ("cuda:0", "cpu")
GPU = ("cuda:0", "cuda:0")
ASR_MIB, BOTH_MIB = 2800, 4500


def snapshot():
    """Compute use is telemetry only. The NVENC interlock is independent."""
    try:
        data = subprocess.check_output(
            ["nvidia-smi", "-i", "0", "--query-gpu=memory.free,utilization.encoder,utilization.gpu",
             "--format=csv,noheader,nounits"], timeout=4, creationflags=NO_WINDOW, text=True)
        free, enc, util = data.strip().split(",")
        return dict(free_mib=int(free), encoder=int(enc),
                    compute_pct=int(util) if util.strip().isdigit() else None)
    except (OSError, ValueError, subprocess.SubprocessError) as exc:
        return dict(probe_error=type(exc).__name__)


def devices(mode, *, current=None, wait=True, record=None):
    if mode not in ("auto", "cpu", "cuda"):
        raise ValueError("VOICE_ASR_BACKEND must be auto, cpu or cuda")
    record = {} if record is None else record
    if mode == "cpu" or os.environ.get("CUDA_VISIBLE_DEVICES", "0").strip() not in ("0", "0,"):
        record["reason"] = "cpu_requested" if mode == "cpu" else "cuda_hidden"
        return CPU
    for delay in ((0, .4, .8, 1.2) if wait else (0,)):
        if delay:
            time.sleep(delay)
        state = snapshot()
        record.setdefault("probes", []).append(state)
        if "probe_error" in state:
            record["reason"] = "probe_failed"
            return CPU
        free = state["free_mib"]
        if state["encoder"]:
            pair, reason = CPU, "nvenc_busy"
        elif current == GPU:
            # Free memory already excludes the two loaded models.
            pair, reason = GPU, "resident"
        elif current == MIXED:
            pair, reason = (GPU, "room_for_aligner") if free >= ASR_MIB else (MIXED, "resident_asr")
        elif free >= BOTH_MIB:
            pair, reason = GPU, "both_fit"
        elif free >= ASR_MIB:
            pair, reason = MIXED, "asr_only"
        else:
            pair, reason = CPU, "low_vram"
        if pair == GPU or current is not None:
            break
    record["reason"] = reason
    return pair


def load(pair):
    import torch
    from qwen_asr import Qwen3ASRModel
    def options(device):
        return dict(device_map=device, local_files_only=True,
                    dtype=torch.float16 if device.startswith("cuda") else torch.float32)
    model = Qwen3ASRModel.from_pretrained(
        str(MODELS / "Qwen3-ASR-0.6B"), max_new_tokens=180,
        forced_aligner=str(MODELS / "Qwen3-ForcedAligner-0.6B"),
        forced_aligner_kwargs=options(pair[1]), **options(pair[0]))
    return model


def transcribe(model, files, batch_size):
    import soundfile as sf
    out = []
    for i in range(0, len(files), batch_size):
        batch = files[i:i+batch_size]
        rs = model.transcribe(audio=[sf.read(p, dtype="float32") for p in batch],
                              language="Chinese", return_time_stamps=True)
        if len(rs) != len(batch):
            raise ValueError("ASR count mismatch")
        for r in rs:
            out.append(dict(heard=r.text, words=[[w.text, w.start_time, w.end_time]
                            for w in (r.time_stamps or [])]))
    return out


class Reader:
    model = None
    pair = None

    def process(self, job):
        files = json.loads(job.read_text(encoding="utf-8"))
        start = time.monotonic()
        mode = os.environ.get("VOICE_ASR_BACKEND", "auto")
        load_sec = 0.0
        fallback = None
        rows, routes = [], []
        reused = self.model is not None
        last_probe = float("-inf")
        while len(rows) < len(files):
            # Recheck between batches, including inside one long request.
            if not fallback and (not rows or time.monotonic()-last_probe >= 2):
                entry = dict(offset=len(rows))
                pair = devices(mode, current=self.pair, wait=self.model is None, record=entry)
                last_probe = time.monotonic()
                if not rows or pair != self.pair:
                    entry.update(asr=pair[0], aligner=pair[1])
                    routes.append(entry)
                if pair != self.pair:
                    if self.model is not None:
                        self.clear()
                    self.pair = pair
                    if not rows:
                        reused = False
            import torch
            if not rows:
                torch.set_num_threads(4)
            try:
                if self.model is None:
                    t = time.monotonic()
                    self.model = load(self.pair)
                    load_sec += time.monotonic()-t
                asr = str(self.model.model.device)
                align = str(self.model.forced_aligner.model.device)
                size = 3 if asr.startswith("cuda") else 6
                batch = files[len(rows):len(rows)+size]
                with torch.inference_mode():
                    result = transcribe(self.model, batch, size)
                if len(result) != len(batch):
                    raise ValueError("ASR count mismatch")
                rows.extend(result)
                continue
            except (RuntimeError, AssertionError, ImportError, ValueError, TypeError) as error:
                if fallback or self.pair == CPU or not any(
                        s in str(error).lower() for s in ("cuda","cublas","cudnn","device_map","accelerate","bfloat16","out of memory")):
                    raise
                fallback = str(error)[:200]
            # Drop exception references before freeing CUDA buffers. Retry only
            # the unprocessed tail; don't retry a failed GPU within this job.
            self.clear()
            self.pair = CPU
            routes.append(dict(offset=len(rows), asr="cpu", aligner="cpu", reason="cuda_error"))
            reused = False
        job.with_suffix(".result").write_text(json.dumps(rows, ensure_ascii=False), encoding="utf-8")
        return dict(pid=os.getpid(), requested=mode, asr=asr, aligner=align, routes=routes,
                    reused=reused, count=len(rows), fallback=fallback,
                    load_sec=round(load_sec,3), sec=round(time.monotonic()-start,3),
                    peak_mib=round(torch.cuda.max_memory_allocated()/2**20) if asr.startswith('cuda') else None)

    def clear(self):
        import gc, torch
        self.model = None
        self.pair = None
        gc.collect()
        if torch.cuda.is_initialized():
            torch.cuda.empty_cache()


def serve(stream):
    def offline(event, args):
        if event == "socket.connect":
            raise PermissionError("voice QA is local only")
    sys.addaudithook(offline)
    reader = Reader()
    channel = sys.stdout
    with contextlib.redirect_stdout(sys.stderr):
        for line in stream:
            try:
                job = Path(json.loads(line)).resolve()
                result = reader.process(job)
            except Exception as exc:
                result = {"error": type(exc).__name__ + ": " + str(exc)[:600]}
            print(json.dumps(result), file=channel, flush=True)
            if "error" in result:
                return 1
    return 0


if __name__ == "__main__":
    if sys.argv[1] == "--worker":
        tempfile.tempdir = sys.argv[2]
        sys.exit(serve(sys.stdin))
    job = Path(sys.argv[1]).resolve()
    tempfile.tempdir = str(job.parent)
    sys.exit(serve([json.dumps(str(job))]))
