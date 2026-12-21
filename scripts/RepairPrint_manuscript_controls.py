"""Generate a version-labeled draft section from valid controlled endpoints."""
from collections import defaultdict
import csv
from datetime import datetime, timezone
import json
from pathlib import Path
from statistics import mean, stdev

from master_research_audit import digest, save_json

ROOT = Path(__file__).resolve().parents[1]
SUBSETS = ['all', 'parsable', 'no_syntax', 'single', 'logic_focused']
METHODS = [('prior', 'Class prior'), ('surface', 'Surface (3)'), ('language', 'Language'),
           ('validity', 'Parser validity'), ('missingness', 'Missingness'),
           ('normalized45', 'RepairPrint (cap 45)'), ('normalized70', 'RepairPrint (70)'),
           ('token_tfidf', 'Token TF--IDF'), ('char_tfidf', 'Character TF--IDF'), ('raw_ast', 'Raw AST counts')]


def main():
    values, inputs = {}, []
    for subset in SUBSETS:
        folder = ROOT / f'results/master_20261221/05_classification/controlled/debugbench/{subset}'
        receipt = json.loads((folder / 'complete.json').read_text())
        if receipt['status'] != 'Completed' or receipt['fits'] != 55:
            raise RuntimeError('Incomplete exploratory run')
        with (folder / 'per_seed.csv').open() as handle:
            rows = list(csv.DictReader(handle))
        grouped = defaultdict(list)
        for row in rows:
            if row['method'] == 'qwen_decoder':
                continue  # Scientifically invalid v1; never silently summarize it.
            prediction = folder / f"{row['seed']}_{row['method']}.parquet"
            marker = json.loads(prediction.with_suffix('.json').read_text())
            if digest(prediction) != marker['prediction_sha256']:
                raise RuntimeError('Changed prediction artifact')
            grouped[row['method']].append(float(row['macro_f1']))
        for method, _ in METHODS:
            if len(grouped[method]) != 5:
                raise RuntimeError('Expected exactly five partitions')
        values[subset] = grouped
        inputs.append(dict(subset=subset, rows=receipt['rows'], labels=receipt['labels'],
                           receipt_sha256=digest(folder / 'complete.json'), scores_sha256=digest(folder / 'per_seed.csv')))
    lines = [r'\section{Additional exploratory controls: candidate v4}',
        r'These analyses extend the frozen historical studies; they are exploratory and do not retroactively constitute preregistration. The narrow Java numeric correction is candidate v4. Public features are byte-identical to v3.1, but these experiments add a matched four-trial development policy. Each representation uses the same grouped outer partition and a grouped inner development partition, with $C\in\{0.01,0.1,1,10\}$ for logistic regression. Vocabulary construction, scaling and feature selection use training data only. The class-prior control has no tuning.',
        r'\begin{table*}[t]\centering\small',
        r'\caption{Candidate-v4 DebugBench controls: mean macro-$F_1$ (standard deviation) over five grouped partitions. Outcomes and label populations differ between columns. The last column contains logic and reference errors; it is not logic-only diagnosis. Partition variation is descriptive, not five independent statistical replicates. Invalid decoder-v1 results are excluded.}',
        r'\label{tab:master_controlled_v4}',
        r'\begin{tabular}{lccccc}\toprule',
        r'Representation & All & Parsable & No syntax & Single defect & Logic/reference\\',
        r'Records (classes) & 4,156 (4) & 2,061 (4) & 3,397 (3) & 2,015 (3) & 1,256 (2)\\\midrule']
    for method, label in METHODS:
        cells = [f'{mean(values[subset][method]):.3f} ({stdev(values[subset][method]):.3f})' for subset in SUBSETS]
        lines.append(label + ' & ' + ' & '.join(cells) + r'\\')
    lines += [r'\bottomrule\end{tabular}\end{table*}',
        r'On all eligible records, the selected count representation and character TF--IDF have nearly identical mean scores. Character TF--IDF has the higher descriptive mean on parsable programs and on the logic/reference subset. Counts have the higher mean on syntax-excluded and single-defect populations. These differences do not establish superiority or causal effects of filtering: the eligible records, class sets and partition memberships change. Parser validity and missingness themselves carry substantial injection-category signal in several populations. Published injection labels remain the target; none of these controls independently verifies defect mechanisms.',
        r'\paragraph{Numerical invalidation.} An exhaustive audit found that all 256,273 vectors in the first decoder cache were NaN. The initial operational pilot checked files and dimensions but not finite values. Median imputation then produced constant classifier inputs. These decoder scores and their dependent contrasts are invalid evidence, rather than negative effectiveness results. The original artifacts remain preserved. A separate numerical pilot, finite/unit-vector gates, versioned extraction and dependent refits are required before reporting a decoder comparator. Test-executed prompt generation is a separate pipeline and does not consume this embedding cache.',
        r'\paragraph{Independent counts and spans.} A new 900-program Python sample excludes previously selected source identities and exact hashes and contains at most one source per existing component. CPython AST supplies independent byte-span references on 17 specified coordinates. Eight hundred programs pass both parsers; all 13,600 coordinate counts agree. Exact span vectors agree on 774/800 programs. Forty-three of 44 differing span pairs include trailing comments under tree-sitter while CPython ends at the final syntactic token; one other boundary difference remains unresolved. The frozen score is retained. Rare constructs have little support (for example, one yield span), so this is not full-registry or human validation.',
        r'\paragraph{Duplicate-sensitive populations.} Across 256,273 records, exact verification of LSH candidates finds 34,722 five-token-shingle edges at Jaccard 0.80. Augmented components number 3,430, 3,849 and 3,920 at thresholds 0.80, 0.90 and 0.95; the largest contains 74,202, 39,895 and 37,947 records, respectively. Original exact-alias components remain connected. A task-enriched, edge-independent diagnostic recovers all 181 positive pairs among 12,142 checked within-group pairs at 0.80. This is a closed-subset diagnostic, not proof of exhaustive corpus recall. Sources without five-token shingles and uncertain pretraining exposure remain separate limitations.',
        r'These controls support conditional interpretation rather than a single representation ranking. Paired task-component bootstrap contrasts are reported separately for fixed outer partitions; overlapping partitions are not treated as independent observations. Pointwise intervals and within-partition three-reference multiplicity controls do not license a global significance claim across all settings. Additional transfer, external developer-defect, real-program behavioral-witness and human-validation gates remain open.']
    controlled = ROOT / 'results/master_20261221/13_robustness/semantic_witnesses_v1/full.complete.json'
    if controlled.exists():
        receipt = json.loads(controlled.read_text())
        if receipt['status'] != 'Completed' or receipt['cases'] != 144 or receipt['variants'] != 1032:
            raise RuntimeError('Unexpected controlled-witness population')
        lines.append(r'\paragraph{Executed invariance and sensitivity.} A separately specified synthetic corpus contains 12 transformation families, three templates and four language counterparts: 144 canonical cases and 1,032 total variants. Each function has the explicit contract $x,y\in\{-3,\ldots,3\}$. All 49 input pairs are executed in the isolated runtime. Every canonical and harmless variant matches its mathematical reference, and every defect variant compiles, executes and differs on at least one contract input. Counts change for 6/36 defect pairs per language (operator replacement and boundary changes) and remain equal for the other 30. These frequencies describe this constructed roster, not real-defect prevalence or general detection sensitivity. Identifier renaming, comments, formatting and return parenthesization leave all tested vectors unchanged. An unused local and an equivalent conditional change vectors; equivalent for/while loops change Python vectors but leave the three braced-language vectors unchanged. Thus lexical invariance, structural invariance and behavioral sensitivity are distinct properties. The language counterparts and template repetitions are correlated, not 144 independently sampled faults.')
        inputs.append(dict(study='controlled finite-domain witnesses', receipt_sha256=digest(controlled)))
        figure = ROOT / 'paper/figures/controlled_witness_changes.pdf'
        if figure.exists():
            lines.append(r'\begin{figure*}[t]\centering\includegraphics[width=0.98\textwidth]{figures/controlled_witness_changes.pdf}\caption{Candidate-v4 vector changes under executed controlled transformations. Cells give changed/verified variants; the color encodes their fraction. Harmless transformations and behavioral changes have separate meanings. The finite-domain synthetic roster, template repetitions and language counterparts do not estimate independent real-world defect frequencies.}\label{fig:controlled-witness-changes}\end{figure*}')
            inputs.append(dict(study='controlled witness figure', sha256=digest(figure)))
    contracts = ROOT / 'results/master_20261221/12_information_loss/source_contract_conflicts_v2/complete.json'
    if contracts.exists():
        receipt = json.loads(contracts.read_text())
        if receipt['status'] != 'Completed' or receipt['source_groups_with_conflicting_correctness'] != 20:
            raise RuntimeError('Unexpected target-conditioned witness population')
        budget = ROOT / 'results/master_20261221/12_information_loss/controlled_witness_budget_v1'
        with (budget / 'summary.csv').open() as handle:
            budget_rows = list(csv.DictReader(handle))
        for row in budget_rows:
            expected_rate = {1: .78, 2: .92, 4: .98, 8: 1., 16: 1., 32: 1., 49: 1.}[int(row['budget'])]
            if abs(float(row['collision_separation_rate']) - expected_rate) > 1e-10:
                raise RuntimeError('Witness-budget text does not match observed results')
        lines.append(r'\paragraph{Source loss versus target non-identifiability.} The controlled corpus also contains 20 language-conditioned exact-source groups that are correct under one explicit task obligation and incorrect under another. This existence witness concerns even the full source, not merely count compression: the desired behavior is an additional condition. Separately, fixed hash-ranked behavioral input subsets distinguish 78\%, 92\% and 98\% of the constructed source-vector collision pairs with budgets of one, two and four observations, averaged over five input-choice seeds; eight observations distinguish all pairs in this roster. Each witness includes the input, observed output and specified expected result; correctness is evaluated relative to that explicit obligation. The exhaustive 49-input endpoint is guaranteed by corpus eligibility and is not an independent effectiveness result. These observations establish specific conditional separations, not a universal monotonic evidence hierarchy or transfer to real developer defects.')
        inputs.append(dict(study='source/contract conflicts', receipt_sha256=digest(contracts)))
        inputs.append(dict(study='witness budgets', receipt_sha256=digest(budget / 'complete.json')))
    output = ROOT / 'paper/master_controlled_evidence.tex'
    output.write_text('\n\n'.join(lines) + '\n')
    save_json(ROOT / 'results/master_20261221/17_manuscript/controlled_section.json', dict(status='Completed',
              scope='Generated exploratory evidence section only; entire manuscript is not submission-ready', inputs=inputs,
              output_sha256=digest(output), implementation_sha256=digest(__file__),
              generated_utc=datetime.now(timezone.utc).isoformat()))


if __name__ == '__main__':
    main()
