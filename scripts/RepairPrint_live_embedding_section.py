"""Build live tables only from five-seed, independently replayed metric files."""
import csv
from datetime import datetime, timezone
import json
from pathlib import Path
from statistics import mean, stdev

from master_research_audit import digest, save_csv, save_json

ROOT=Path(__file__).resolve().parents[1]
SEEDS=[42,123,2026,3407,7777]


def main():
    replay=ROOT/'results/master_20261221/01_audit/controlled_prediction_replay_v2/verified_fits.csv'
    verified={}
    if replay.exists():
        with replay.open() as handle:verified={row['marker']:row['sha256'] for row in csv.DictReader(handle)}
    base=ROOT/'results/master_20261221/05_classification'
    definitions=[('RepairPrint (cap 45)','full source','normalized45','controlled'),
                 ('RepairPrint (70)','full source','normalized70','controlled'),
                 ('Normalized token TF--IDF','full source','token_tfidf','controlled'),
                 ('Character TF--IDF','full source','char_tfidf','controlled'),
                 ('Qwen decoder v2','512','qwen_decoder','controlled_finite'),
                 ('CodeRankEmbed','512','coderank','controlled_coderank/512'),
                 ('CodeRankEmbed','8192','coderank','controlled_coderank/8192')]
    entries=[];claims=[]
    for label,context,method,family in definitions:
        scores=[]
        for dataset in ['debugbench','codenet']:
            folder=base/family/dataset/'all';receipts=[];paths=[]
            for seed in SEEDS:
                marker=folder/f'{seed}_{method}.json'
                if str(marker.relative_to(ROOT)) not in verified or not marker.exists() or digest(marker)!=verified[str(marker.relative_to(ROOT))]:break
                receipt=json.loads(marker.read_text())
                if method=='qwen_decoder' and receipt['configuration'].get('embedding_cache')!='qwen_decoder_512_v2':raise RuntimeError('Invalid decoder version in live table')
                receipts.append(receipt);paths.append(str(marker.relative_to(ROOT)))
            if len(receipts)!=5:
                scores.append('--');continue
            values=[r['metrics']['macro_f1'] for r in receipts]
            cell=f'{mean(values):.3f} ({stdev(values):.3f})'
            scores.append(cell)
            claims.append(dict(representation=label,context=context,dataset=dataset,exact_numeric_cell=cell,
                interpretation='Native-target macro-F1 mean (sample SD) across overlapping partitions; no independent-replicate significance claim',
                verification='All five per-example metric checkpoints replayed; scientific interpretation requires author review',
                evidence=';'.join(paths),extractor='candidate v4',model_configurations=json.dumps([r['configuration'] for r in receipts],sort_keys=True)))
        if any(cell!='--' for cell in scores):entries.append((label,context,scores))
    lines=[r'\subsection{Live, numerically validated representation comparisons}',
        r'This table includes only complete five-partition endpoints whose prediction arithmetic has been replayed. Every nonconstant row uses four grouped development trials with the fixed logistic learner. Missing entries denote unfinished endpoints. Raw dimensions and context budgets differ; this is not a fixed-information-capacity comparison. Invalid decoder-v1 outputs never enter this table.',
        r'\begin{table*}[t]\centering\small',
        r'\caption{Available exploratory source-representation controls: mean native-target macro-$F_1$ (standard deviation). DebugBench injection categories and CodeNet execution statuses are different targets and are not pooled. All rows retain model, cache, seed and extractor provenance.}',
        r'\label{tab:live-embedding-controls}\begin{tabular}{llcc}\toprule Representation & Context & DebugBench & CodeNet\\\midrule']
    for label,context,scores in entries:lines.append(label+' & '+context+' & '+' & '.join(scores)+r'\\')
    lines+=[r'\bottomrule\end{tabular}\end{table*}']
    output=ROOT/'paper/master_embedding_evidence.tex';output.write_text('\n'.join(lines)+'\n')
    folder=ROOT/'research_execution/20261221/17_manuscript/live_embedding_claims';folder.mkdir(parents=True,exist_ok=True)
    save_csv(folder/'claims.csv',claims,['representation','context','dataset','exact_numeric_cell','interpretation','verification','evidence','extractor','model_configurations'])
    save_json(ROOT/'results/master_20261221/17_manuscript/live_embedding_section.json',dict(status='Completed',
        table_rows=len(entries),available_native_target_cells=len(claims),source_sha256=digest(__file__),output_sha256=digest(output),
        generated_utc=datetime.now(timezone.utc).isoformat(),scope='Available replay-verified table cells only; no final manuscript or all-experiment completion'))


if __name__=='__main__':main()
