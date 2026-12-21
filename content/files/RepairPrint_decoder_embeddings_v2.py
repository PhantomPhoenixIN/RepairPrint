"""Numerically validated v2 decoder embeddings; original invalid cache preserved.

No labels are loaded or classifiers tuned here. This prepares a modern decoder
comparator; the separately pinned dedicated code embedding model remains pending.
"""
import fcntl
import hashlib
import json
import logging
import os
from pathlib import Path
import platform
import resource
import signal
import sys
import time
from datetime import datetime, timezone

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
from master_research_audit import digest, save_json

STOP = False


def on_signal(signum, frame):
    global STOP
    STOP = True


def main():
    out = ROOT / "cache/embeddings/master_20261221/qwen_decoder_512_v2"
    out.mkdir(parents=True, exist_ok=True)
    lock = (out / "run.lock").open("a+")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    logdir = ROOT / "logs/master_20261221"
    logdir.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s RepairPrint_decoder_embeddings pid=%(process)d %(message)s",
                        handlers=[logging.StreamHandler(sys.stdout), logging.FileHandler(logdir / "decoder_embeddings_v2.log")])
    log = logging.getLogger(__name__)
    signal.signal(signal.SIGTERM,on_signal);signal.signal(signal.SIGINT,on_signal)
    gate_path=ROOT/'results/master_20261221/04_representation_baselines/decoder_numerical_pilot_v2/finite_gate.complete.json'
    gate=json.loads(gate_path.read_text())
    if gate.get('status')!='Completed' or gate.get('dtype') not in ('bfloat16','float32'):raise RuntimeError('Numerical gate has not passed')
    config = dict(model="Qwen/Qwen2.5-Coder-1.5B-Instruct", revision="2e1fd397ee46e1388853d2af2c993145b0f1098a",
          context=512, pooling="attention-mask weighted mean last hidden state then L2 normalization", precision=gate['configuration'],numerical_gate_sha256=digest(gate_path),
          initial_batch_size=16, minimum_batch_size=1, shard_rows=512, seed=3407, source_only=True,
          implementation_sha256=digest(__file__), device_helper_sha256=digest(ROOT / "content/files/RepairPrint_decoder_pilot.py"),
          cohorts=["public","codenet"], pilot="results/master_20261221/04_representation_baselines/decoder_numerical_pilot_v2/finite_gate.complete.json")
    if not (ROOT / config["pilot"]).exists():raise RuntimeError("Pilot has not completed")
    old_config=out/"configuration.json"
    if old_config.exists() and json.loads(old_config.read_text())!=config:raise RuntimeError("Changed embedding configuration; use a new output version")
    save_json(old_config,config)
    log.info("Startup config=%s PBS_JOBID=%s python=%s host=%s",config,os.getenv("PBS_JOBID"),sys.executable,platform.node())
    uuid=os.environ["CUDA_VISIBLE_DEVICES"]
    if not os.getenv("REPAIRPRINT_GPU_LEASE_JOB"):raise RuntimeError("Persistent GPU lease required")
    import numpy as np
    import pyarrow as pa
    import pyarrow.parquet as pq
    import torch
    from transformers import AutoModel,AutoTokenizer
    started=time.monotonic();start_utc=datetime.now(timezone.utc).isoformat()
    torch.manual_seed(config["seed"])
    if not torch.cuda.is_available() or torch.cuda.device_count()!=1:raise RuntimeError("One allocated device required")
    torch.cuda.reset_peak_memory_stats()
    tokenizer=AutoTokenizer.from_pretrained(config["model"],revision=config["revision"],local_files_only=True,trust_remote_code=False)
    if tokenizer.pad_token_id is None:tokenizer.pad_token=tokenizer.eos_token
    model=AutoModel.from_pretrained(config["model"],revision=config["revision"],local_files_only=True,trust_remote_code=False,
                                    torch_dtype=getattr(torch,gate['dtype']),attn_implementation=gate['attention']).eval().to("cuda:0")
    batch_size=config["initial_batch_size"]
    newly_processed,new_tokens,total_rows,total_tokens=0,0,0,0
    all_outputs=[]
    for cohort in config["cohorts"]:
        source=ROOT/f"data/processed/{cohort}/records.parquet"
        source_sha=digest(source)
        folder=out/cohort;folder.mkdir(exist_ok=True)
        manifest=folder/"input.json"
        inputs=dict(source_file=str(source.relative_to(ROOT)),sha256=source_sha,rows=pq.ParquetFile(source).metadata.num_rows)
        if manifest.exists() and json.loads(manifest.read_text())!=inputs:raise RuntimeError("Input population changed")
        save_json(manifest,inputs)
        count=0
        for shard,batch in enumerate(pq.ParquetFile(source).iter_batches(columns=["sample_id","language","buggy_code"],batch_size=config["shard_rows"])):
            path=folder/f"{shard:06d}.parquet";marker=folder/f"{shard:06d}.json"
            records=batch.to_pylist()
            if marker.exists():
                saved=json.loads(marker.read_text())
                if saved["rows"]!=len(records) or digest(path)!=saved["sha256"]:raise RuntimeError("Invalid saved embedding shard")
                count+=saved["rows"];total_rows+=saved["rows"];total_tokens+=saved["tokens"]
                all_outputs.append(dict(path=str(path.relative_to(ROOT)),**saved));continue
            if STOP:raise SystemExit(143)
            embeddings=[];offset=0;shard_tokens=0;tick=time.monotonic()
            while offset<len(records):
                if STOP:raise SystemExit(143)
                current=records[offset:offset+batch_size]
                encoded=tokenizer([r["buggy_code"] for r in current],return_tensors="pt",padding=True,truncation=True,max_length=config["context"])
                try:
                    encoded={key:value.to("cuda:0") for key,value in encoded.items()}
                    with torch.inference_mode():
                        states=model(**encoded,use_cache=False).last_hidden_state.float()
                        mask=encoded["attention_mask"].unsqueeze(-1)
                        if not torch.isfinite(states[encoded["attention_mask"].bool()]).all():raise RuntimeError("Non-finite valid-token hidden state")
                        pooled=states.masked_fill(~mask.bool(),0).sum(1)/mask.sum(1).clamp_min(1)
                        vectors=torch.nn.functional.normalize(pooled,p=2,dim=1).cpu().numpy()
                        if not np.isfinite(vectors).all() or not np.allclose(np.linalg.norm(vectors,axis=1),1,atol=1e-5):raise RuntimeError("Invalid embedding vector; never impute neural failures")
                    token_counts=encoded["attention_mask"].sum(1).cpu().tolist()
                    for record,vector,tokens in zip(current,vectors,token_counts):
                        embeddings.append(dict(sample_id=record["sample_id"],language=record["language"],source_sha256=hashlib.sha256(record["buggy_code"].encode()).hexdigest(),tokens=int(tokens),embedding=vector.tolist()))
                    shard_tokens+=sum(token_counts);offset+=len(current)
                    del states,mask,pooled,vectors,encoded
                except torch.cuda.OutOfMemoryError:
                    if batch_size==1:raise
                    batch_size=max(1,batch_size//2)
                    log.warning("Recoverable CUDA OOM; reduce batch size to %d without dropping sources",batch_size)
                    torch.cuda.empty_cache()
            temporary=path.with_suffix(".part")
            pq.write_table(pa.Table.from_pylist(embeddings),temporary,compression="zstd");os.replace(temporary,path)
            if pq.ParquetFile(path).metadata.num_rows!=len(records):raise RuntimeError("Incomplete output shard")
            saved=dict(rows=len(records),tokens=shard_tokens,sha256=digest(path),inference_seconds=time.monotonic()-tick,batch_size=batch_size,dimensions=len(embeddings[0]["embedding"]))
            save_json(marker,saved);all_outputs.append(dict(path=str(path.relative_to(ROOT)),**saved))
            count+=len(records);total_rows+=len(records);newly_processed+=len(records);new_tokens+=shard_tokens;total_tokens+=shard_tokens
            log.info("Checkpoint cohort=%s shard=%d rows=%d/%d tokens=%d batch=%d",cohort,shard,count,inputs["rows"],shard_tokens,batch_size)
        if count!=inputs["rows"]:raise RuntimeError("Embedding cohort row count mismatch")
        save_json(folder/"complete.json",dict(status="Completed",configuration=config,input=inputs,rows=count))
    usage=resource.getrusage(resource.RUSAGE_SELF)
    duration=time.monotonic()-started
    receipt=dict(status="Completed",configuration=config,rows=total_rows,tokens=total_tokens,newly_processed_rows=newly_processed,new_input_tokens=new_tokens,
        shard_manifests=all_outputs,start_utc=start_utc,end_utc=datetime.now(timezone.utc).isoformat(),attempt_wall_seconds=duration,
        attempt_gpu_hours_interval=duration/3600,cpu_seconds=usage.ru_utime+usage.ru_stime,peak_host_rss_kib=usage.ru_maxrss,
        peak_gpu_allocated_bytes=torch.cuda.max_memory_allocated(),peak_gpu_reserved_bytes=torch.cuda.max_memory_reserved(),generated_tokens=0,
        pbs_job_id=os.getenv("PBS_JOBID"),device_uuid=uuid,torch=torch.__version__,torch_cuda=torch.version.cuda,
        limitation="Frozen representation cache only; no supervised effectiveness or contamination claim. Attempt timing is not cumulative across resumptions.")
    save_json(out/"complete.json",receipt)
    save_json(ROOT/"results/master_20261221/04_representation_baselines/qwen_decoder_full_receipt_v2.json",receipt)
    log.info("RUN_STATUS=SUCCESS rows=%d tokens=%d",total_rows,total_tokens)


if __name__=="__main__":
    try:main()
    except BaseException:
        logging.getLogger(__name__).exception("RUN_STATUS=INTERRUPTED" if STOP else "RUN_STATUS=FAILED")
        raise
