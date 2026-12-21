"""Bounded one-GPU pilot for a modern decoder representation, not efficacy testing."""
import fcntl
import hashlib
import json
import logging
import os
from pathlib import Path
import platform
import resource
import signal
import subprocess
import sys
import time
from datetime import datetime, timezone

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
from master_research_audit import digest, save_json

STOP = False


def stop(signum, frame):
    global STOP
    STOP = True


def reserve_device():
    probe = subprocess.run(["nvidia-smi", "--query-gpu=index,uuid,memory.free", "--format=csv,noheader,nounits"], capture_output=True, text=True, check=True)
    processes = subprocess.run(["nvidia-smi", "--query-compute-apps=gpu_uuid,pid", "--format=csv,noheader,nounits"], capture_output=True, text=True, check=True)
    busy = {line.split(",")[0].strip() for line in processes.stdout.splitlines() if "," in line}
    lock_root = ROOT.parent / "TrajCode/full_corpus_run/logs"
    if not lock_root.is_dir():
        raise RuntimeError("Shared device lock location unavailable; do not bypass existing workers")
    for line in probe.stdout.splitlines():
        index, uuid, free = [part.strip() for part in line.split(",")]
        if uuid in busy or int(free) < 8192:
            continue
        lock = (lock_root / f"gpu_device_{platform.node()}_{index}.lock").open("a+")
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            lock.close()
            continue
        os.environ["CUDA_VISIBLE_DEVICES"] = uuid
        return uuid, lock
    raise RuntimeError("Allocated job has no idle, cooperatively unlocked visible device")


def main():
    out = ROOT / "results/master_20261221/04_representation_baselines/qwen_decoder_pilot"
    out.mkdir(parents=True, exist_ok=True)
    task_lock = (out / "run.lock").open("a+")
    fcntl.flock(task_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    logdir = ROOT / "logs/master_20261221"
    logdir.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s RepairPrint_decoder_pilot pid=%(process)d %(message)s",
                        handlers=[logging.StreamHandler(sys.stdout), logging.FileHandler(logdir / "decoder_pilot.log")])
    log = logging.getLogger(__name__)
    signal.signal(signal.SIGTERM, stop); signal.signal(signal.SIGINT, stop)
    config = dict(model="Qwen/Qwen2.5-Coder-1.5B-Instruct", revision="2e1fd397ee46e1388853d2af2c993145b0f1098a",
                  pooling="attention-mask-weighted last-hidden-state mean, L2 normalization", precision="float16 model / float32 pooling",
                  context_limits=[256,512], programs_per_language=2, languages=["python","java","c","cpp"], seed=3407,
                  purpose="readiness/measurement only; no target labels or classifier scores", script_sha256=digest(__file__))
    if (out / "complete.json").exists():
        saved = json.loads((out / "complete.json").read_text())
        if saved["configuration"] != config or not all((out / p).exists() and digest(out / p)==sha for p,sha in saved["outputs"].items()):
            raise RuntimeError("Completed pilot differs; preserve outputs and use a new run ID")
        log.info("Validated completed pilot; RUN_STATUS=SUCCESS")
        return
    save_json(out / "configuration.json", config)
    log.info("Queued pilot starting PBS_JOBID=%s python=%s config=%s", os.getenv("PBS_JOBID"), sys.executable, config)
    uuid, device_lock = reserve_device()
    import numpy as np
    import pyarrow.parquet as pq
    import torch
    from transformers import AutoModel, AutoTokenizer
    started = time.monotonic(); start_utc = datetime.now(timezone.utc).isoformat()
    torch.manual_seed(config["seed"])
    if not torch.cuda.is_available() or torch.cuda.device_count()!=1:
        raise RuntimeError("One-device CUDA visibility check failed")
    torch.cuda.reset_peak_memory_stats()
    tokenizer = AutoTokenizer.from_pretrained(config["model"], revision=config["revision"], local_files_only=True, trust_remote_code=False)
    model = AutoModel.from_pretrained(config["model"], revision=config["revision"], local_files_only=True,
                                     trust_remote_code=False, torch_dtype=torch.float16, attn_implementation="eager").eval().to("cuda:0")
    load_seconds = time.monotonic()-started
    selected, counts = [], {language:0 for language in config["languages"]}
    for batch in pq.ParquetFile(ROOT / "data/processed/codenet/records.parquet").iter_batches(columns=["sample_id","dataset_id","language","buggy_code"], batch_size=512):
        for row in batch.to_pylist():
            language=row["language"]
            if row["dataset_id"]=="codenet" and language in counts and counts[language]<2:
                selected.append(row);counts[language]+=1
        if all(value==2 for value in counts.values()):break
    if len(selected)!=8:raise RuntimeError("Pilot population incomplete")
    records=[]
    for ordinal,row in enumerate(selected):
        for length in config["context_limits"]:
            key=f"sample_{ordinal:02d}_context_{length}"
            marker=out/f"{key}.json"; array_path=out/f"{key}.npy"
            source_sha=hashlib.sha256(row["buggy_code"].encode()).hexdigest()
            if marker.exists():
                saved=json.loads(marker.read_text())
                if saved["source_sha256"]!=source_sha or digest(array_path)!=saved["embedding_sha256"]:raise RuntimeError("Invalid pilot checkpoint")
                records.append(saved);continue
            if STOP:raise SystemExit(143)
            inputs=tokenizer(row["buggy_code"],return_tensors="pt",truncation=True,max_length=length)
            inputs={name:value.to("cuda:0") for name,value in inputs.items()}
            tick=time.monotonic()
            with torch.inference_mode():
                hidden=model(**inputs).last_hidden_state.float()
                mask=inputs["attention_mask"].unsqueeze(-1)
                embedding=(hidden*mask).sum(1)/mask.sum(1).clamp_min(1)
                embedding=torch.nn.functional.normalize(embedding,p=2,dim=1).cpu().numpy()
            torch.cuda.synchronize()
            temporary=array_path.with_suffix(".part")
            with temporary.open("wb") as handle:np.save(handle,embedding);handle.flush();os.fsync(handle.fileno())
            os.replace(temporary,array_path)
            record=dict(sample_id=row["sample_id"],language=row["language"],source_sha256=source_sha,max_context=length,
                        input_tokens=int(inputs["attention_mask"].sum()),dimensions=int(embedding.shape[1]),inference_seconds=time.monotonic()-tick,
                        embedding_sha256=digest(array_path))
            save_json(marker,record);records.append(record)
            log.info("Checkpointed %s tokens=%d",key,record["input_tokens"])
    usage=resource.getrusage(resource.RUSAGE_SELF)
    save_json(out/"measurements.json",dict(configuration=config,records=records,model_load_seconds=load_seconds,
              wall_seconds=time.monotonic()-started,start_utc=start_utc,end_utc=datetime.now(timezone.utc).isoformat(),
              peak_gpu_allocated_bytes=torch.cuda.max_memory_allocated(),peak_gpu_reserved_bytes=torch.cuda.max_memory_reserved(),
              peak_host_rss_kib=usage.ru_maxrss,cpu_seconds=usage.ru_utime+usage.ru_stime,processed_examples=len(selected),embedding_batches=len(records),
              generated_tokens=0,selected_device_uuid=uuid,pbs_job_id=os.getenv("PBS_JOBID"),torch=torch.__version__,torch_cuda=torch.version.cuda,
              limitation="Ordered eight-program operational pilot; not representative throughput or baseline effectiveness"))
    outputs={p.name:digest(p) for p in out.iterdir() if p.is_file() and p.name not in {"run.lock","complete.json"}}
    save_json(out/"complete.json",dict(status="Completed",configuration=config,outputs=outputs,pbs_job_id=os.getenv("PBS_JOBID")))
    log.info("RUN_STATUS=SUCCESS")


if __name__=="__main__":
    try:main()
    except BaseException:
        logging.getLogger(__name__).exception("RUN_STATUS=INTERRUPTED" if STOP else "RUN_STATUS=FAILED")
        raise
