"""Matched four-trial development comparisons on existing grouped populations.

Exploratory historical-split analysis. New duplicate-sensitive populations and
other learner families remain separate studies, not silently pooled here.
"""
import argparse
from datetime import datetime,timezone
import csv
import fcntl
import json
import logging
import os
from pathlib import Path
import resource
import signal
import sys
import time
import warnings

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from sklearn.dummy import DummyClassifier
from sklearn.feature_extraction import DictVectorizer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score,balanced_accuracy_score,classification_report,confusion_matrix,f1_score,matthews_corrcoef,precision_score,recall_score
from sklearn.model_selection import GroupShuffleSplit
from repairprint.experiments import audit,choose,dense,matrix,split
from repairprint.representation import FAMILIES
from repairprint.representation_v4 import VERSION
from master_research_audit import digest,save_csv,save_json

ROOT=Path(__file__).resolve().parents[1]
LOG=logging.getLogger("RepairPrint_controlled_probes")
STOP=False


def stop(signum,frame):
    global STOP
    STOP=True


def embedding_matrix(cohort,records,out):
    root=ROOT/"cache/embeddings/master_20261221/qwen_decoder_512_v2"/cohort
    if not (root/"complete.json").exists():raise RuntimeError("Frozen decoder embeddings not complete")
    output=out/"decoder_float32.npy"
    metadata=out/"decoder_matrix.json"
    identity=[r["sample_id"] for r in records]
    identity_sha=__import__('hashlib').sha256(json.dumps(identity).encode()).hexdigest()
    if metadata.exists():
        saved=json.loads(metadata.read_text())
        if saved["identity_sha256"]!=identity_sha or digest(output)!=saved["sha256"]:raise RuntimeError("Invalid prepared embedding matrix")
        matrix=np.load(output,mmap_mode="r")
        if not np.isfinite(matrix).all():raise RuntimeError("Non-finite neural embeddings; imputation prohibited")
        return matrix
    index={sample:i for i,sample in enumerate(identity)}
    temp=output.with_suffix(".part")
    array=np.lib.format.open_memmap(temp,mode="w+",dtype=np.float32,shape=(len(records),1536))
    seen=set()
    for path in sorted(root.glob("[0-9]*.parquet")):
        table=pq.read_table(path,columns=["sample_id","embedding"])
        ids=table["sample_id"].to_pylist()
        values=table["embedding"].combine_chunks().values.to_numpy().reshape(len(ids),1536)
        for j,sample in enumerate(ids):
            if sample in index:
                if sample in seen:raise RuntimeError("Duplicate embedding identity")
                if not np.isfinite(values[j]).all() or not np.isclose(np.linalg.norm(values[j]),1,atol=1e-5):raise RuntimeError("Invalid neural embedding; imputation prohibited")
                array[index[sample]]=values[j];seen.add(sample)
    if len(seen)!=len(records):raise RuntimeError("Incomplete embedding population")
    array.flush();del array;os.replace(temp,output)
    save_json(metadata,dict(identity_sha256=identity_sha,sha256=digest(output),rows=len(records),dimensions=1536))
    return np.load(output,mmap_mode="r")


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--cohort",choices=("public","codenet"),required=True)
    cli.add_argument("--threshold",choices=("0.80","0.90","0.95"),required=True)
    cli.add_argument("--subset",choices=("all","parsable","no_syntax","single","logic_focused","failure_only","accepted_binary"),default="all")
    cli.add_argument("--methods",default="prior,surface,language,validity,missingness,normalized45,normalized70,token_tfidf,char_tfidf,raw_ast,qwen_decoder")
    args=cli.parse_args()
    dataset="debugbench" if args.cohort=="public" else "codenet"
    out=ROOT/f"results/master_20261221/05_classification/controlled_sensitivity_finite/{args.threshold}/{dataset}/{args.subset}"
    out.mkdir(parents=True,exist_ok=True)
    lock=(out/"run.lock").open("a+");fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    logdir=ROOT/"logs/master_20261221";logdir.mkdir(parents=True,exist_ok=True)
    logging.basicConfig(level=logging.INFO,format="%(asctime)s %(levelname)s %(name)s pid=%(process)d %(message)s",
        handlers=[logging.StreamHandler(sys.stdout),logging.FileHandler(logdir/f"controlled_sensitivity_{args.threshold}_{dataset}_{args.subset}.log")])
    signal.signal(signal.SIGTERM,stop);signal.signal(signal.SIGINT,stop)
    started=time.monotonic();start_utc=datetime.now(timezone.utc).isoformat()
    config=dict(cohort=args.cohort,subset=args.subset,threshold=args.threshold,
        components_sha256=digest(ROOT/f"results/master_20261221/03_data_integrity/near_duplicates/components_{args.threshold}.csv"),
        methods=args.methods.split(','),seeds=[42,123,2026,3407,7777],C_trials=[.01,.1,1.,10.],
        embedding_cache="qwen_decoder_512_v2",embedding_receipt_sha256=digest(ROOT/f"cache/embeddings/master_20261221/qwen_decoder_512_v2/{args.cohort}/complete.json") if "qwen_decoder" in args.methods.split(",") else None,
        learner="logistic regression max_iter600; equal four-C grouped-development budget",extractor=VERSION,selection="macro-F1 on grouped inner development; ties favor first trial",
        source_sha256=digest(__file__),analysis="exploratory LSH-augmented grouped sensitivity; thresholds fixed before results; approximate candidate recall limitation")
    path=out/"configuration.json"
    if path.exists() and json.loads(path.read_text())!=config:raise RuntimeError("Changed experiment configuration")
    save_json(path,config);LOG.info("START config=%s PBS_JOBID=%s python=%s",config,os.getenv("PBS_JOBID"),sys.executable)
    field="benchmark_category" if args.cohort=="public" else "execution_status"
    fields=["sample_id","dataset_id","language","problem_id","split_group_id","source_hash","normalized_source_hash","pair_hash",field,"repair_available","specification","buggy_code"]
    records=[r for r in pq.read_table(ROOT/f"data/processed/{args.cohort}/records.parquet",columns=fields).to_pylist()
        if r["dataset_id"]==dataset and r[field] and (args.cohort!="public" or (r["repair_available"] and r["specification"]))]
    group_file=ROOT/f"results/master_20261221/03_data_integrity/near_duplicates/components_{args.threshold}.csv"
    with group_file.open() as handle:components={r['sample_id']:r['augmented_component'] for r in csv.DictReader(handle)}
    for row in records:
        row['original_split_group_id']=row['split_group_id']
        row['split_group_id']=components[row['sample_id']]
    config['components_sha256']=digest(group_file)
    if path.exists() and json.loads(path.read_text())!=config:raise RuntimeError('Changed component map')
    save_json(path,config)
    if args.subset=="failure_only":records=[r for r in records if r[field]!="accepted"]
    if args.subset in ("no_syntax","single","logic_focused"):
        def label(r):return r[field].lower().replace('_',' ')
        if args.subset in ("no_syntax","logic_focused"):records=[r for r in records if "syntax" not in label(r)]
        if args.subset in ("single","logic_focused"):records=[r for r in records if "multiple" not in label(r)]
    needed={r["sample_id"] for r in records};by_id={}
    for batch in pq.ParquetFile(ROOT/f"data/processed_v4/{args.cohort}/features.parquet").iter_batches(columns=["sample_id","normalized","surface","tokens","raw"],batch_size=2048):
        for row in batch.to_pylist():
            if row["sample_id"] in needed:by_id[row["sample_id"]]=row
    if args.subset=="parsable":records=[r for r in records if by_id[r["sample_id"]]["normalized"]["parser_error"]==0]
    features=[by_id.pop(r["sample_id"]) for r in records];del by_id
    target=np.array([("accepted" if r[field]=="accepted" else "failed") if args.subset=="accepted_binary" else r[field] for r in records])
    labels=sorted(set(target))
    if len(labels)<2:
        save_json(out/"excluded.json",dict(status="Excluded with documented reason",reason="Fewer than two native target classes",configuration=config));return
    groups=np.array([r["split_group_id"] for r in records]);names=list(FAMILIES)
    numeric=matrix(features,names,"normalized")
    surface=matrix(features,["code_chars","code_lines","token_count"],"surface")
    validity=numeric[:,[names.index(name) for name in ("parser_error","recovery_region","missing_node")]]
    language=np.array([[float(r["language"]==language) for language in ("python","java","c","cpp")] for r in records])
    decoder=embedding_matrix(args.cohort,records,out) if "qwen_decoder" in config["methods"] else None

    def design(method,train,test):
        if method=="prior":return np.zeros((len(train),1)),np.zeros((len(test),1))
        if method in ("normalized45","normalized70","surface","language","validity","missingness","qwen_decoder"):
            array={"normalized45":numeric,"normalized70":numeric,"surface":surface,"language":language,"validity":validity,
                   "missingness":np.isnan(numeric).astype(np.float32),"qwen_decoder":decoder}[method]
            columns=choose(array[train],.90,45) if method=="normalized45" else np.arange(array.shape[1])
            return dense(array[train][:,columns],array[test][:,columns])
        if method=="raw_ast":
            dictionaries=[json.loads(row["raw"]) if isinstance(row["raw"],str) else row["raw"] for row in features]
            vector=DictVectorizer();return vector.fit_transform([dictionaries[i] for i in train]),vector.transform([dictionaries[i] for i in test])
        if method=="token_tfidf":
            vector=TfidfVectorizer(analyzer=lambda tokens:tokens,min_df=2,max_features=30000,sublinear_tf=True,dtype=np.float32)
            return vector.fit_transform([features[i]["tokens"] for i in train]),vector.transform([features[i]["tokens"] for i in test])
        if method=="char_tfidf":
            vector=TfidfVectorizer(analyzer="char",ngram_range=(3,5),min_df=2,max_features=30000,sublinear_tf=True,dtype=np.float32)
            return vector.fit_transform([records[i]["buggy_code"] for i in train]),vector.transform([records[i]["buggy_code"] for i in test])
        raise ValueError(method)

    results=[]
    for seed in config["seeds"]:
        train,test=split(groups,seed);audit(records,train,test)
        a,b=next(GroupShuffleSplit(n_splits=1,test_size=.2,random_state=seed+911).split(train,groups=groups[train]))
        fit,dev=train[a],train[b];audit(records,fit,dev)
        for method in config["methods"]:
            marker=out/f"{seed}_{method}.json";predpath=out/f"{seed}_{method}.parquet"
            if marker.exists():
                saved=json.loads(marker.read_text())
                if saved["configuration"]!=config or digest(predpath)!=saved["prediction_sha256"]:raise RuntimeError("Invalid completed fit checkpoint")
                results.append(saved["metrics"]);continue
            if STOP:raise SystemExit(143)
            tick=time.monotonic();fit_x,dev_x=design(method,fit,dev)
            trials=[];values=[1.] if method=="prior" else config["C_trials"]
            for C in values:
                if STOP:raise SystemExit(143)
                model=DummyClassifier(strategy="prior") if method=="prior" else LogisticRegression(C=C,max_iter=600)
                model.fit(fit_x,target[fit]);pred=model.predict(dev_x)
                trials.append(dict(C=C,development_macro_f1=f1_score(target[dev],pred,labels=labels,average="macro",zero_division=0)))
            best=max(trials,key=lambda row:row["development_macro_f1"])["C"]
            del fit_x,dev_x
            train_x,test_x=design(method,train,test)
            model=DummyClassifier(strategy="prior") if method=="prior" else LogisticRegression(C=best,max_iter=600)
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always");model.fit(train_x,target[train]);pred=model.predict(test_x)
            metric=dict(dataset=dataset,subset=args.subset,seed=seed,method=method,n_train=len(train),n_test=len(test),dimensions=train_x.shape[1],selected_C=best,
                macro_f1=f1_score(target[test],pred,labels=labels,average="macro",zero_division=0),weighted_f1=f1_score(target[test],pred,average="weighted",zero_division=0),
                accuracy=accuracy_score(target[test],pred),balanced_accuracy=balanced_accuracy_score(target[test],pred),mcc=matthews_corrcoef(target[test],pred),
                macro_precision=precision_score(target[test],pred,labels=labels,average="macro",zero_division=0),macro_recall=recall_score(target[test],pred,labels=labels,average="macro",zero_division=0),
                fit_select_predict_seconds=time.monotonic()-tick,fit_warning_count=len(caught))
            rows=[dict(sample_id=records[i]["sample_id"],group=groups[i],label=target[i],prediction=guess,seed=seed,method=method) for i,guess in zip(test,pred)]
            temp=predpath.with_suffix(".part");pq.write_table(pa.Table.from_pylist(rows),temp,compression="zstd");os.replace(temp,predpath)
            save_json(marker,dict(configuration=config,metrics=metric,development_trials=trials,prediction_sha256=digest(predpath),
                classes=classification_report(target[test],pred,labels=labels,output_dict=True,zero_division=0),labels=labels,
                confusion_matrix=confusion_matrix(target[test],pred,labels=labels).tolist(),warnings=[str(w.message) for w in caught]))
            results.append(metric);LOG.info("Checkpoint seed=%d method=%s macro_f1=%.6f C=%s",seed,method,metric["macro_f1"],best)
            del train_x,test_x,model
    save_csv(out/"per_seed.csv",results)
    usage=resource.getrusage(resource.RUSAGE_SELF)
    save_json(out/"complete.json",dict(status="Completed",configuration=config,rows=len(records),fits=len(results),labels=labels,
        start_utc=start_utc,end_utc=datetime.now(timezone.utc).isoformat(),wall_seconds=time.monotonic()-started,cpu_seconds=usage.ru_utime+usage.ru_stime,
        peak_host_rss_kib=usage.ru_maxrss,gpu_hours=0,generated_tokens=0,pbs_job_id=os.getenv("PBS_JOBID")))
    LOG.info("RUN_STATUS=SUCCESS fits=%d",len(results))


if __name__=="__main__":
    try:main()
    except BaseException:
        LOG.exception("RUN_STATUS=INTERRUPTED_OR_FAILED")
        raise
