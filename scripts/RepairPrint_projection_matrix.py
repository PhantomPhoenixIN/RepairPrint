"""Projected representation/learner controls with exact grouped development splits."""
import argparse
from datetime import datetime,timezone
import fcntl,hashlib,json,logging,os,resource,signal,time,warnings
import socket,sys
from pathlib import Path
import joblib
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from sklearn.decomposition import TruncatedSVD
from sklearn.ensemble import RandomForestClassifier,HistGradientBoostingClassifier
from sklearn.feature_extraction import DictVectorizer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score,balanced_accuracy_score,classification_report,confusion_matrix,f1_score,matthews_corrcoef,precision_score,recall_score
from sklearn.model_selection import GroupShuffleSplit
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC
from repairprint.experiments import audit,matrix,split
from repairprint.representation import FAMILIES
from RepairPrint_controlled_finite import embedding_matrix
from master_research_audit import digest,save_csv,save_json

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'results/master_20261222/projected_comparisons_v1'
CACHE=ROOT/'cache/master_20261222/projected_comparisons_v1'
STOP=False


def stop(signum,frame):
    global STOP
    STOP=True


def stable(value):return json.loads(json.dumps(value,sort_keys=True))
def checksum(value):return hashlib.sha256(json.dumps(stable(value),sort_keys=True).encode()).hexdigest()
def check_stop():
    if STOP:raise SystemExit(143)


def task_identity(arguments):
    protocol=ROOT/'research_execution/20261222/projected_comparison_protocol_v1.json'
    return stable(dict(arguments=arguments,protocol_sha256=digest(protocol),implementation_sha256=digest(__file__),
        sklearn=__import__('sklearn').__version__,numpy=np.__version__,scipy=__import__('scipy').__version__,
        pyarrow=pa.__version__,joblib=joblib.__version__))


def task_directory(arguments):return OUT/checksum(task_identity(arguments))[:16]


def atomic_model(path,payload):
    path.parent.mkdir(parents=True,exist_ok=True)
    temporary=path.with_suffix('.part');joblib.dump(payload,temporary,compress=0);os.replace(temporary,path)


def train_checkpoint(x,y,labels,learner,parameters,seed,path,identity,stop_after=None):
    """Trusted project checkpoints contain estimator, optimizer/RNG and progress."""
    identity=stable(identity)
    if path.exists():
        state=joblib.load(path)
        if state['identity']!=identity:raise RuntimeError('Checkpoint configuration changed')
        if state['complete']:return state
        model=state['model'];progress=state['progress']
    else:
        if learner=='logistic':model=LogisticRegression(max_iter=1000,random_state=seed,**parameters)
        elif learner=='linear_svm':model=LinearSVC(dual=False,max_iter=5000,random_state=seed,**parameters)
        elif learner=='forest':model=RandomForestClassifier(n_estimators=1,warm_start=True,n_jobs=2,random_state=seed,**parameters)
        elif learner=='hist_gb':model=HistGradientBoostingClassifier(max_iter=1,warm_start=True,early_stopping=False,random_state=seed,**parameters)
        elif learner=='mlp':model=MLPClassifier(hidden_layer_sizes=tuple(parameters['hidden_layer_sizes']),alpha=parameters['alpha'],
            solver='adam',learning_rate_init=.001,batch_size=256,max_iter=1,early_stopping=False,
            n_iter_no_change=101,tol=0,random_state=np.random.RandomState(seed))
        else:raise ValueError(learner)
        progress=0;state=dict(identity=identity,model=model,progress=0,complete=False,warnings=[])
    target=200 if learner in ['forest','hist_gb'] else 100 if learner=='mlp' else 1
    # A test-only smaller target can be selected through identity, never by observed scores.
    target=int(identity.get('training_target',target))
    calls=0
    while progress<target:
        check_stop()
        step=min(target,progress+(25 if learner=='forest' else 20 if learner=='hist_gb' else 1))
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            if learner=='mlp':model.partial_fit(x,y,classes=labels)
            else:
                if learner=='forest':model.n_estimators=step
                if learner=='hist_gb':model.max_iter=step
                model.fit(x,y)
        progress=step;calls+=1
        state.update(model=model,progress=progress,complete=progress==target,
            warnings=state['warnings']+[str(w.message) for w in caught])
        atomic_model(path,state)
        if stop_after and calls>=stop_after:return state
    return state


class Inputs:
    def __init__(self,cohort,representation):
        self.cohort=cohort;self.representation=representation
        dataset='debugbench' if cohort=='public' else 'codenet';field='benchmark_category' if cohort=='public' else 'execution_status'
        source=ROOT/f'data/processed/{cohort}/records.parquet'
        columns=['sample_id','dataset_id','language','problem_id','split_group_id','source_hash','normalized_source_hash','pair_hash',field,'repair_available','specification']
        if representation=='char_tfidf':columns.append('buggy_code')
        self.records=[]
        for row in pq.read_table(source,columns=columns).to_pylist():
            if row['dataset_id']==dataset and row[field] and (cohort!='public' or (row['repair_available'] and row['specification'])):
                row.pop('specification',None);self.records.append(row)
        self.labels=sorted({r[field] for r in self.records});self.y=np.asarray([r[field] for r in self.records])
        self.groups=np.asarray([r['split_group_id'] for r in self.records])
        self.identity=dict(records_sha256=digest(source),representation=representation,cohort=cohort)
        needed={r['sample_id'] for r in self.records}
        if representation=='qwen':
            folder=CACHE/cohort/'neural_input';folder.mkdir(parents=True,exist_ok=True)
            with (folder/'input.lock').open('a+') as lock:
                fcntl.flock(lock,fcntl.LOCK_EX)
                self.values=embedding_matrix(cohort,self.records,folder)
            self.identity['embedding_sha256']=digest(ROOT/f'cache/embeddings/master_20261221/qwen_decoder_512_v2/{cohort}/complete.json')
        elif representation=='char_tfidf':self.values=[r.pop('buggy_code') for r in self.records]
        else:
            feature=ROOT/f'data/processed_v4/{cohort}/features.parquet';self.identity['features_sha256']=digest(feature)
            column={'repairprint':'normalized','token_tfidf':'tokens','raw_ast':'raw'}[representation]
            mapping={}
            for batch in pq.ParquetFile(feature).iter_batches(columns=['sample_id',column],batch_size=2048):
                mapping.update({r['sample_id']:r[column] for r in batch.to_pylist() if r['sample_id'] in needed})
            if len(mapping)!=len(self.records):raise RuntimeError('Missing feature identities')
            values=[mapping.pop(r['sample_id']) for r in self.records]
            if representation=='repairprint':self.values=np.asarray([[np.nan if r[name] is None else r[name] for name in FAMILIES] for r in values],dtype=np.float32)
            elif representation=='raw_ast':self.values=[json.loads(r) if isinstance(r,str) else r for r in values]
            else:self.values=values

    def projected(self,train,evaluation,folder,seed,identity):
        folder.mkdir(parents=True,exist_ok=True)
        with (folder/'projection.lock').open('a+') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX)
            path=folder/'arrays.npz';marker=folder/'complete.json'
            identity=stable(dict(identity,inputs=self.identity,train_ids=[self.records[i]['sample_id'] for i in train],eval_ids=[self.records[i]['sample_id'] for i in evaluation]))
            key=checksum(identity)
            if marker.exists():
                saved=json.loads(marker.read_text())
                if saved['identity_sha256']!=key or digest(path)!=saved['sha256']:raise RuntimeError('Projection cache changed')
                with np.load(path) as arrays:return arrays['train'],arrays['evaluation']
            check_stop();tick=time.monotonic()
            rep=self.representation
            if rep in ['repairprint','qwen']:
                impute=SimpleImputer(strategy='median',keep_empty_features=True);scale=StandardScaler()
                a=scale.fit_transform(impute.fit_transform(self.values[train]));b=scale.transform(impute.transform(self.values[evaluation]))
                transform=dict(imputer=impute,scale=scale)
            else:
                vector=DictVectorizer(dtype=np.float32) if rep=='raw_ast' else TfidfVectorizer(analyzer=tuple if rep=='token_tfidf' else 'char',
                    ngram_range=(1,1) if rep=='token_tfidf' else (3,5),min_df=2,max_features=30000,sublinear_tf=True,dtype=np.float32)
                a=vector.fit_transform([self.values[i] for i in train]);b=vector.transform([self.values[i] for i in evaluation]);transform=dict(vectorizer=vector)
            rank=min(70,a.shape[1],max(1,a.shape[0]-1))
            svd=TruncatedSVD(n_components=rank,n_iter=5,random_state=seed)
            a=svd.fit_transform(a);b=svd.transform(b)
            latent=StandardScaler();a=latent.fit_transform(a);b=latent.transform(b)
            if rank<70:a=np.pad(a,((0,0),(0,70-rank)));b=np.pad(b,((0,0),(0,70-rank)))
            a,b=a.astype(np.float32),b.astype(np.float32)
            if not np.isfinite(a).all() or not np.isfinite(b).all():raise RuntimeError('Non-finite projected features')
            temporary=path.with_suffix('.part')
            with temporary.open('wb') as handle:np.savez(handle,train=a,evaluation=b)
            os.replace(temporary,path)
            atomic_model(folder/'projector.joblib',dict(**transform,svd=svd,latent_scale=latent))
            save_json(marker,dict(status='Completed',identity_sha256=key,sha256=digest(path),effective_components=rank,
                training_rows=len(train),evaluation_rows=len(evaluation),wall_seconds=time.monotonic()-tick,
                scope='Training-only projection; dimension equality is not equal information capacity'))
            return a,b


def metrics(y,pred,labels):
    return dict(macro_f1=f1_score(y,pred,labels=labels,average='macro',zero_division=0),weighted_f1=f1_score(y,pred,average='weighted',zero_division=0),
        accuracy=accuracy_score(y,pred),balanced_accuracy=balanced_accuracy_score(y,pred),mcc=matthews_corrcoef(y,pred),
        macro_precision=precision_score(y,pred,labels=labels,average='macro',zero_division=0),macro_recall=recall_score(y,pred,labels=labels,average='macro',zero_division=0))


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--cohort',choices=['public','codenet'],required=True)
    cli.add_argument('--representation',choices=['repairprint','token_tfidf','char_tfidf','raw_ast','qwen'],required=True)
    cli.add_argument('--learner',choices=['logistic','linear_svm','forest','hist_gb','mlp'],required=True)
    cli.add_argument('--dimensions',default='70');cli.add_argument('--seeds',default='42,123,2026,3407,7777')
    cli.add_argument('--hold-language',default='all',choices=['all','python','java','c','cpp'])
    cli.add_argument('--train-fraction',type=float,default=1.0);cli.add_argument('--pilot',action='store_true')
    args=cli.parse_args();dimensions=[int(v) for v in args.dimensions.split(',')];seeds=[int(v) for v in args.seeds.split(',')]
    if any(v not in [10,20,30,45,60,70] for v in dimensions) or args.train_fraction not in [.1,.25,.5,1.]:raise ValueError('Undeclared dimension/fraction')
    protocol=ROOT/'research_execution/20261222/projected_comparison_protocol_v1.json'
    definition=json.loads(protocol.read_text())
    if digest(protocol)!=protocol.with_suffix('.sha256').read_text().split()[0]:raise RuntimeError('Protocol changed')
    identity=task_identity(vars(args))
    key=checksum(identity)[:16]
    out=OUT/key;out.mkdir(parents=True,exist_ok=True)
    with (out/'run.lock').open('a+') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        logging.basicConfig(level=logging.INFO,format='%(asctime)s %(levelname)s RepairPrint_projection_matrix %(message)s',
            handlers=[logging.StreamHandler(),logging.FileHandler(ROOT/f'logs/master_20261221/projected_{key}.log')])
        signal.signal(signal.SIGTERM,stop);signal.signal(signal.SIGINT,stop)
        save_json(out/'configuration.json',identity)
        started=time.monotonic();start_utc=datetime.now(timezone.utc).isoformat()
        logging.info('Startup configuration=%s cwd=%s host=%s executable=%s python=%s PBS_JOBID=%s PBS_NCPUS=%s',
            identity,ROOT,socket.gethostname(),sys.executable,sys.version,os.getenv('PBS_JOBID'),os.getenv('PBS_NCPUS'))
        data=Inputs(args.cohort,args.representation)
        training_base=dict(protocol_sha256=digest(protocol),implementation_sha256=digest(__file__),inputs=data.identity,
            cohort=args.cohort,representation=args.representation,learner=args.learner,hold_language=args.hold_language,
            train_fraction=args.train_fraction,sklearn=identity['sklearn'],numpy=identity['numpy'])
        if args.hold_language!='all' and not any(r['language']==args.hold_language for r in data.records):
            save_json(out/'excluded.json',dict(status='Not applicable',reason='No native target-language records',configuration=identity));return
        final_seeds=[17,37,73] if args.learner in ['forest','mlp'] else [17]
        results=[]
        for outer_seed in seeds:
            train,test=split(data.groups,outer_seed)
            if args.hold_language!='all':
                train=np.asarray([i for i in train if data.records[i]['language']!=args.hold_language]);test=np.asarray([i for i in test if data.records[i]['language']==args.hold_language])
            if args.train_fraction<1:
                ranked=sorted(set(data.groups[train]),key=lambda g:hashlib.sha256(f'data-budget:{outer_seed}:{g}'.encode()).digest())
                selected=set(ranked[:max(2,int(np.ceil(args.train_fraction*len(ranked))))]);train=np.asarray([i for i in train if data.groups[i] in selected])
            audit(data.records,train,test)
            a,b=next(GroupShuffleSplit(n_splits=1,test_size=.2,random_state=outer_seed+911).split(train,groups=data.groups[train]))
            fit,dev=train[a],train[b];audit(data.records,fit,dev)
            projection_identity=dict(protocol_sha256=digest(protocol),implementation_sha256=digest(__file__),hold_language=args.hold_language,
                fraction=args.train_fraction,outer_seed=outer_seed)
            shared=CACHE/args.cohort/args.representation/str(outer_seed)/args.hold_language/str(args.train_fraction)
            fit_x,dev_x=data.projected(fit,dev,shared/'development',outer_seed,projection_identity)
            train_x,test_x=data.projected(train,test,shared/'test',outer_seed,projection_identity)
            for dimension in dimensions:
                configs=definition['configurations'][args.learner];trials=[]
                for trial,parameters in enumerate(configs):
                    check_stop()
                    model_identity=dict(training_base,outer_seed=outer_seed,dimension=dimension,parameters=parameters,init_seed=17,phase='development')
                    path=CACHE/'models'/checksum(model_identity)/'model.joblib'
                    state=train_checkpoint(fit_x[:,:dimension],data.y[fit],data.labels,args.learner,parameters,17,path,model_identity)
                    if not state['complete']:raise RuntimeError('Incomplete development model')
                    pred=state['model'].predict(dev_x[:,:dimension])
                    trials.append(dict(trial=trial,parameters=parameters,macro_f1=f1_score(data.y[dev],pred,labels=data.labels,average='macro',zero_division=0),warnings=state['warnings']))
                    del state
                selected=max(trials,key=lambda r:r['macro_f1'])
                for initialization in final_seeds:
                    directory=out/f'{outer_seed}/d{dimension}/init{initialization}';directory.mkdir(parents=True,exist_ok=True)
                    marker=directory/'complete.json';prediction=directory/'predictions.parquet'
                    if marker.exists():
                        saved=json.loads(marker.read_text())
                        if saved['configuration']!=identity or digest(prediction)!=saved['prediction_sha256']:raise RuntimeError('Changed fit result')
                        results.append(saved['metrics']);continue
                    check_stop();tick=time.monotonic()
                    model_identity=dict(training_base,outer_seed=outer_seed,dimension=dimension,parameters=selected['parameters'],init_seed=initialization,phase='final')
                    path=CACHE/'models'/checksum(model_identity)/'model.joblib'
                    preexisting=path.exists()
                    state=train_checkpoint(train_x[:,:dimension],data.y[train],data.labels,args.learner,selected['parameters'],initialization,path,model_identity)
                    if not state['complete']:raise RuntimeError('Incomplete final model')
                    pred=state['model'].predict(test_x[:,:dimension]);score=metrics(data.y[test],pred,data.labels)
                    score.update(cohort=args.cohort,representation=args.representation,learner=args.learner,dimension=dimension,outer_seed=outer_seed,
                        initialization_seed=initialization,n_train=len(train),n_test=len(test),hold_language=args.hold_language,train_fraction=args.train_fraction,
                        fit_predict_seconds=time.monotonic()-tick,fit_warning_count=len(state['warnings']))
                    score['checkpoint_preexisted']=preexisting
                    rows=[dict(sample_id=data.records[i]['sample_id'],group=data.groups[i],label=data.y[i],prediction=value) for i,value in zip(test,pred)]
                    temp=prediction.with_suffix('.part');pq.write_table(pa.Table.from_pylist(rows),temp,compression='zstd');os.replace(temp,prediction)
                    save_json(marker,dict(status='Completed',configuration=identity,inputs=data.identity,metrics=score,selected_parameters=selected['parameters'],
                        development_trials=trials,prediction_sha256=digest(prediction),model_sha256=digest(path),model_path=str(path.relative_to(ROOT)),labels=data.labels,
                        classes=classification_report(data.y[test],pred,labels=data.labels,output_dict=True,zero_division=0),
                        confusion_matrix=confusion_matrix(data.y[test],pred,labels=data.labels).tolist(),warnings=state['warnings']))
                    results.append(score);logging.info('Fit complete outer=%s dim=%s init=%s macroF1=%.6f',outer_seed,dimension,initialization,score['macro_f1'])
                    del state
        save_csv(out/'per_fit.csv',results);usage=resource.getrusage(resource.RUSAGE_SELF)
        save_json(out/'complete.json',dict(status='Completed',configuration=identity,inputs=data.identity,fits=len(results),rows=len(data.records),
            start_utc=start_utc,end_utc=datetime.now(timezone.utc).isoformat(),attempt_wall_seconds=time.monotonic()-started,
            cpu_seconds=usage.ru_utime+usage.ru_stime,peak_host_rss_kib=usage.ru_maxrss,gpu_hours=0,generated_tokens=0,pbs_job_id=os.getenv('PBS_JOBID'),
            scope='Projected control only; original full-capacity representations unchanged. Cached/initialization fits are not independent datasets'))
        logging.info('RUN_STATUS=SUCCESS fits=%s result=%s',len(results),out/'complete.json')


if __name__=='__main__':
    try:main()
    except BaseException:
        logging.exception('RUN_STATUS=INTERRUPTED_OR_FAILED')
        raise
