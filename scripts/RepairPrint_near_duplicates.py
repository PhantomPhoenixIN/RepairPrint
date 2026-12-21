"""Scalable identifier-normalized LSH candidates with exact token-shingle checks.

Approximate candidate generation does not certify absence of all near duplicates.
Every reported edge is verified using the actual five-token tuples.
"""
from collections import Counter,defaultdict
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime,timezone
import fcntl
import hashlib
import json
import logging
import os
from pathlib import Path
import resource
import sqlite3
import sys
import time
import zlib

import numpy as np
import pyarrow.parquet as pq
from repairprint.representation_v4 import extract,VERSION
from master_research_audit import digest,save_csv,save_json

ROOT=Path(__file__).resolve().parents[1]
CACHE=ROOT/"cache/master_20261221/near_duplicates"
OUT=ROOT/"results/master_20261221/03_data_integrity/near_duplicates"
LOG=logging.getLogger("RepairPrint_near_duplicates")
PRIME=np.uint64(4294967291)
RNG=np.random.default_rng(3407)
A=RNG.integers(1,int(PRIME),size=128,dtype=np.uint64)
B=RNG.integers(0,int(PRIME),size=128,dtype=np.uint64)


def prepare(item):
    index,row=item
    tokens=extract(row["buggy_code"],row["language"])[2]
    tuples={tuple(tokens[i:i+5]) for i in range(max(0,len(tokens)-4))}
    signature=np.full(128,np.iinfo(np.uint32).max,dtype=np.uint32)
    if tuples:
        hashes=np.fromiter((int.from_bytes(hashlib.blake2b(json.dumps(s,ensure_ascii=False,separators=(',',':')).encode(),digest_size=4).digest(),'little') for s in tuples),dtype=np.uint64)
        signature=np.min((hashes[:,None]*A[None,:]+B[None,:])%PRIME,axis=0).astype(np.uint32)
    payload=zlib.compress(json.dumps(tokens,ensure_ascii=False,separators=(',',':')).encode(),level=3)
    return index,row["sample_id"],row["split_group_id"],row["language"],row["dataset_id"],len(tuples),signature.tobytes(),payload


def main():
    CACHE.mkdir(parents=True,exist_ok=True);OUT.mkdir(parents=True,exist_ok=True)
    lock=(CACHE/"run.lock").open("a+");fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    logs=ROOT/"logs/master_20261221";logs.mkdir(parents=True,exist_ok=True)
    logging.basicConfig(level=logging.INFO,format="%(asctime)s %(levelname)s %(name)s pid=%(process)d %(message)s",
        handlers=[logging.StreamHandler(sys.stdout),logging.FileHandler(logs/"near_duplicates.log")])
    start=time.monotonic()
    config=dict(extractor=VERSION,shingle_width=5,signature_dimensions=128,bands=32,rows_per_band=4,seed=3407,thresholds=[.8,.9,.95],
        candidate_type="affine minhash LSH over deterministic 32-bit token-tuple digests",verification="exact Jaccard on actual five-token tuples; no hash-only edges",
        source_sha256=digest(__file__),scope="both entire processed cohorts; retain original components before adding verified edges",confirmation="exploratory leakage diagnostic")
    marker=OUT/"configuration.json"
    if marker.exists() and json.loads(marker.read_text())!=config:raise RuntimeError("Duplicate audit definition changed")
    save_json(marker,config)
    db=sqlite3.connect(CACHE/"scan.sqlite",timeout=60)
    db.execute("PRAGMA journal_mode=DELETE")
    db.execute("CREATE TABLE IF NOT EXISTS programs (id INTEGER PRIMARY KEY,sample TEXT,group_id TEXT,language TEXT,dataset TEXT,n INTEGER,signature BLOB,tokens BLOB)")
    db.execute("CREATE TABLE IF NOT EXISTS edges (i INTEGER,j INTEGER,similarity REAL,intersection_n INTEGER,union_n INTEGER,PRIMARY KEY(i,j))")
    db.execute("CREATE TABLE IF NOT EXISTS progress (key TEXT PRIMARY KEY,value INTEGER)")
    count=db.execute("SELECT count(*) FROM programs").fetchone()[0]
    index=0
    with ProcessPoolExecutor(max_workers=2) as pool:
        for cohort in ("public","codenet"):
            path=ROOT/f"data/processed/{cohort}/records.parquet"
            for batch in pq.ParquetFile(path).iter_batches(columns=["sample_id","split_group_id","language","dataset_id","buggy_code"],batch_size=512):
                rows=batch.to_pylist();items=[(index+j,row) for j,row in enumerate(rows) if index+j>=count]
                if items:
                    values=list(pool.map(prepare,items,chunksize=16))
                    db.executemany("INSERT INTO programs VALUES (?,?,?,?,?,?,?,?)",values);db.commit()
                    LOG.info("Normalized/tokenized rows=%d",index+len(rows))
                index+=len(rows)
    if db.execute("SELECT count(*) FROM programs").fetchone()[0]!=index:raise RuntimeError("Incomplete normalized population")
    records=list(db.execute("SELECT id,sample,group_id,language,dataset,n,signature FROM programs ORDER BY id"))
    ids=np.arange(index);sizes=np.array([r[5] for r in records]);signatures=np.vstack([np.frombuffer(r[6],dtype=np.uint32) for r in records])
    bands=defaultdict(list)
    for i in ids:
        if sizes[i]==0:continue
        for band in range(32):bands[band,signatures[i,band*4:band*4+4].tobytes()].append(int(i))
    LOG.info("LSH index built records=%d buckets=%d short_sources=%d",index,len(bands),int((sizes==0).sum()))
    from functools import lru_cache
    @lru_cache(maxsize=512)
    def shingles(i):
        payload=db.execute("SELECT tokens FROM programs WHERE id=?",(int(i),)).fetchone()[0]
        tokens=json.loads(zlib.decompress(payload))
        return {tuple(tokens[j:j+5]) for j in range(max(0,len(tokens)-4))}
    saved=db.execute("SELECT value FROM progress WHERE key='verified_through'").fetchone()
    begin=saved[0]+1 if saved else 0
    checked=0
    for i in range(begin,index):
        candidates=set()
        if sizes[i]:
            for band in range(32):
                candidates.update(j for j in bands[band,signatures[i,band*4:band*4+4].tobytes()] if j<i and min(sizes[i],sizes[j])>=.8*max(sizes[i],sizes[j]))
        if candidates:
            current=shingles(i)
            for j in sorted(candidates):
                other=shingles(j);intersection=len(current&other);union=len(current)+len(other)-intersection
                checked+=1
                if union and intersection/union>=.8:
                    db.execute("INSERT OR IGNORE INTO edges VALUES (?,?,?,?,?)",(i,j,intersection/union,intersection,union))
        db.execute("INSERT OR REPLACE INTO progress VALUES ('verified_through',?)",(i,))
        if i%128==0:
            db.commit();LOG.info("Exact verification through=%d/%d checked_this_attempt=%d edges=%d",i,index,checked,db.execute("SELECT count(*) FROM edges").fetchone()[0])
    db.commit()
    # A directly checked small real-source subset estimates diagnostic candidate
    # coverage; report zero-positive subsets without claiming perfect recall.
    sample=sorted(range(index),key=lambda i:hashlib.sha256(("duplicate_recall_v1:"+records[i][1]).encode()).digest())[:200]
    positives,found=0,0
    for pos,i in enumerate(sample):
        if sizes[i]==0:continue
        first=shingles(i)
        for j in sample[:pos]:
            if sizes[j]==0 or min(sizes[i],sizes[j])<.8*max(sizes[i],sizes[j]):continue
            second=shingles(j);shared=len(first&second);union=len(first)+len(second)-shared
            if union and shared/union>=.8:
                positives+=1
                found+=any(np.array_equal(signatures[i,b*4:b*4+4],signatures[j,b*4:b*4+4]) for b in range(32))
    save_json(OUT/"candidate_recall_diagnostic.json",dict(real_sources=200,exact_positive_pairs=positives,candidate_positive_pairs=found,
        recall=found/positives if positives else None,limitation="Small random-source closed subset; does not prove exhaustive candidate recall"))
    summaries=[]
    for threshold in config["thresholds"]:
        parent={r[2]:r[2] for r in records}
        def find(x):
            while parent[x]!=x:parent[x]=parent[parent[x]];x=parent[x]
            return x
        edge_count=0
        for i,j in db.execute("SELECT i,j FROM edges WHERE similarity>=?",(threshold,)):
            a,b=find(records[i][2]),find(records[j][2]);edge_count+=1
            if a!=b:parent[max(a,b)]=min(a,b)
        counts=Counter(find(r[2]) for r in records)
        rows=[dict(sample_id=r[1],original_component=r[2],augmented_component=find(r[2]),dataset=r[4],language=r[3],threshold=threshold) for r in records]
        save_csv(OUT/f"components_{threshold:.2f}.csv",rows)
        summaries.append(dict(threshold=threshold,records=index,verified_edges=edge_count,components=len(counts),largest_component=max(counts.values()),
            original_components=len(parent),short_sources_without_five_token_shingles=int((sizes==0).sum())))
    save_csv(OUT/"threshold_summary.csv",summaries)
    # Edges contain identifiers and similarity, not original source text.
    edge_rows=[dict(left=records[i][1],right=records[j][1],jaccard=s,intersection=common,union=union)
               for i,j,s,common,union in db.execute("SELECT i,j,similarity,intersection_n,union_n FROM edges")]
    save_csv(OUT/"verified_edges.csv",edge_rows,["left","right","jaccard","intersection","union"])
    usage=resource.getrusage(resource.RUSAGE_SELF)
    save_json(OUT/"complete.json",dict(status="Completed",configuration=config,records=index,verified_edges=len(edge_rows),
        wall_seconds=time.monotonic()-start,parent_cpu_seconds=usage.ru_utime+usage.ru_stime,parent_peak_rss_kib=usage.ru_maxrss,
        child_accounting="Separate worker CPU/memory not attributed; parent figures are not combined totals",gpu_hours=0,generated_tokens=0,
        pbs_job_id=os.getenv("PBS_JOBID"),completed_utc=datetime.now(timezone.utc).isoformat(),limitations="LSH is approximate; all reported edges exact, absence of an edge is not proof of dissimilarity"))
    LOG.info("RUN_STATUS=SUCCESS records=%d edges=%d",index,len(edge_rows))


if __name__=="__main__":
    try:main()
    except BaseException:
        LOG.exception("RUN_STATUS=FAILED")
        raise
