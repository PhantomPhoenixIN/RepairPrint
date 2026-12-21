"""Park only the intended old worker; expiry resumes it without releasing GPU."""
import argparse
import json
import os
from pathlib import Path
import time

from master_research_audit import save_json

ROOT=Path(__file__).resolve().parents[1]
BASE=ROOT/'artifacts/gpu_pool'


def main():
    cli=argparse.ArgumentParser();cli.add_argument('--old-job',required=True)
    cli.add_argument('--handoff',required=True);cli.add_argument('--park',required=True)
    args=cli.parse_args()
    if os.getenv('PBS_JOBID')!=args.old_job:raise RuntimeError('Wrong worker; no handoff action')
    folder=BASE/'handoffs'/args.handoff;folder.mkdir(parents=True,exist_ok=True)
    record=folder/f'{args.park}.json';completion=folder/f'{args.park}.complete.json'
    last_nonce=None;last_change=time.monotonic()
    while time.monotonic()-last_change<240:
        path=BASE/'handoff_challenge.json'
        challenge=json.loads(path.read_text()) if path.exists() else {}
        if challenge.get('handoff_id')==args.handoff:
            if challenge.get('cancel'):
                break
            nonce=challenge.get('nonce')
            if nonce!=last_nonce:last_nonce=nonce;last_change=time.monotonic()
        save_json(record,dict(status='Running',phase='parked',job_id=args.old_job,
            handoff_id=args.handoff,challenge_nonce=last_nonce,device_uuid=os.getenv('CUDA_VISIBLE_DEVICES')))
        time.sleep(1)
    save_json(record,dict(status='Completed',phase='expired_or_canceled',job_id=args.old_job,handoff_id=args.handoff))
    save_json(completion,dict(status='Completed',reason='Controller lease expired/canceled; original GPU remains retained'))


if __name__=='__main__':main()
