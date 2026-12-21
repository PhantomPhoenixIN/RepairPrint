"""Capture isolated javac diagnostics before accepting Java cohort exclusions."""
from concurrent.futures import ProcessPoolExecutor
import json,logging,os,platform,sys
from pathlib import Path
from tempfile import TemporaryDirectory
from repairprint.repair_benchmark import tasks
from repairprint.sandbox import isolated,JAVAC,JAVA_ENV,JDK,preflight
from master_research_audit import save_json

ROOT=Path(__file__).resolve().parents[1]


def probe(task):
    with TemporaryDirectory(prefix='repairprint_java_probe_') as temporary:
        work=Path(temporary)
        source=task['setup']+'\n'+task['fixed']+'\n'+task['tests']+'\nclass RepairPrintRunner {public static void main(String[] args) throws Exception { Main.main(args); }}\n'
        (work/'Main.java').write_text(source)
        code,out=isolated(work,[*JAVA_ENV,JAVAC,'-J-Xmx256m','-J-XX:ActiveProcessorCount=1','Main.java'],25,4*1024**3)
        return dict(sample_id=task['sample_id'],returncode=code,diagnostic=out[:6000],host=platform.node(),jdk=str(JDK))


if __name__=='__main__':
    logs=ROOT/'logs/master_20261221'
    logging.basicConfig(level=logging.INFO,format='%(asctime)s %(levelname)s RepairPrint_java_probe %(message)s',handlers=[logging.StreamHandler(),logging.FileHandler(logs/'java_runtime_probe.log')])
    preflight();selected=[t for t in tasks() if t['language']=='java'][:8]
    results=[probe(selected[0])]
    with ProcessPoolExecutor(max_workers=4) as pool:results.extend(pool.map(probe,selected))
    save_json(ROOT/f'results/master_20261221/08_program_repair/java_runtime_probe_{os.environ["PBS_JOBID"]}.json',dict(host=platform.node(),results=results))
    for row in results:logging.info('sample=%s code=%s diagnostic=%s',row['sample_id'],row['returncode'],row['diagnostic'])
    logging.info('RUN_STATUS=SUCCESS diagnostic_capture_only')
