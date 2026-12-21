"""Acquire the preselected code embedding checkpoint cache-first, with hashes."""
from datetime import datetime,timezone
import json,logging,os,shutil,sys,time
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'scripts'))
from master_research_audit import digest,save_json


def main():
    logs=ROOT/'logs/master_20261221';logs.mkdir(parents=True,exist_ok=True)
    logging.basicConfig(level=logging.INFO,format='%(asctime)s %(levelname)s RepairPrint_model_acquisition %(message)s',handlers=[logging.StreamHandler(),logging.FileHandler(logs/'coderank_acquisition.log')])
    log=logging.getLogger(__name__);start=time.monotonic()
    revision='3c4b60807d71f79b43f3c4363786d9493691f8b1';repository='nomic-ai/CodeRankEmbed'
    receipt=ROOT/'results/master_20261221/04_representation_baselines/coderank_acquisition.complete.json'
    target=ROOT/f'content/models/coderankembed-{revision}'
    if receipt.exists():
        saved=json.loads(receipt.read_text())
        if all((target/name).is_file() and digest(target/name)==sha for name,sha in saved['checksums'].items()):
            log.info('Validated completed acquisition; RUN_STATUS=SUCCESS');return
        raise RuntimeError('Existing project model copy differs')
    scratch=os.getenv('TMPDIR')
    if not scratch or not Path(scratch).is_dir():raise RuntimeError('No validated job-local download cache')
    cache=Path(scratch)/'RepairPrint_coderank';cache.mkdir(exist_ok=True)
    os.environ['HF_HOME']=str(cache/'huggingface');os.environ['HF_HUB_OFFLINE']='0';os.environ['HF_HUB_ENABLE_HF_TRANSFER']='0';os.environ['HF_HUB_DOWNLOAD_TIMEOUT']='60'
    from huggingface_hub import snapshot_download,HfApi
    log.info('START repository=%s revision=%s cache=%s',repository,revision,cache)
    info=HfApi().model_info(repository,revision=revision,files_metadata=True,token=False,timeout=30)
    if info.sha!=revision:raise RuntimeError('Remote model revision mismatch')
    log.info('Remote revision verified; downloading snapshot')
    source=Path(snapshot_download(repository,revision=revision,cache_dir=str(cache/'hub'),token=False,max_workers=2,etag_timeout=30))
    files={str(p.relative_to(source)):digest(p) for p in source.rglob('*') if p.is_file()}
    if 'model.safetensors' not in files or 'modeling_hf_nomic_bert.py' not in files:raise RuntimeError('Incomplete model snapshot')
    for record in info.siblings:
        if getattr(record,'lfs',None) and record.rfilename in files:
            expected=record.lfs.sha256
            if files[record.rfilename]!=expected:raise RuntimeError('Remote weight checksum mismatch')
    target.parent.mkdir(parents=True,exist_ok=True)
    if target.exists():
        if any(not (target/name).is_file() or digest(target/name)!=sha for name,sha in files.items()):raise RuntimeError('Refusing to overwrite model copy')
    else:
        temporary=target.with_name(target.name+'.part')
        if temporary.exists():raise RuntimeError('Incomplete prior project copy requires review; cached download retained')
        shutil.copytree(source,temporary,symlinks=False)
        if any(digest(temporary/name)!=sha for name,sha in files.items()):raise RuntimeError('Project copy checksum mismatch')
        os.replace(temporary,target)
    save_json(receipt,dict(status='Completed',repository=repository,revision=revision,checksums=files,cached_snapshot=str(source),project_path=str(target),
        wall_seconds=time.monotonic()-start,pbs_job_id=os.getenv('PBS_JOBID'),completed_utc=datetime.now(timezone.utc).isoformat(),
        limitations='Acquisition only; custom source/dependency review and GPU model validation precede any efficacy result'))
    log.info('RUN_STATUS=SUCCESS files=%d target=%s',len(files),target)


if __name__=='__main__':
    try:main()
    except BaseException:logging.getLogger(__name__).exception('RUN_STATUS=FAILED');raise
