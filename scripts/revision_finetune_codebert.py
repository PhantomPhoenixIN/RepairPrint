"""Fine-tune cached CodeBERT on grouped DebugBench source-only classification."""
import csv
import hashlib
import json
import os
from pathlib import Path
import random
import subprocess
import sys
from contextlib import ExitStack

ROOT = Path(__file__).resolve().parents[1]
MODEL = ROOT.parent / "DeltaCode/content/models/codebert-99d7ef814601faaf7bdc2f774ffa7dade4f4d828"
COHORT = os.environ.get("RP_COHORT", "debugbench")
if COHORT not in ("debugbench", "codenet"):
    raise ValueError(COHORT)
OUT = ROOT / ("results/revision_v2/finetuned_codebert" if COHORT == "debugbench"
              else "results/revision_v2/finetuned_codebert_codenet")


def reserve_and_run():
    from deltacode.pbs import lock_idle_gpu
    with ExitStack() as locks:
        device = lock_idle_gpu(locks, min_free_mib=28000)
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=device)
        command = [sys.executable, __file__, "--train"]
        print("reserved GPU", device, flush=True)
        raise SystemExit(subprocess.run(command, env=env).returncode)


def main():
    import numpy as np
    import pyarrow.parquet as pq
    import torch
    from sklearn.metrics import f1_score
    from sklearn.model_selection import GroupShuffleSplit
    from sklearn.preprocessing import LabelEncoder
    from torch.utils.data import DataLoader, TensorDataset
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError("one reserved GPU must be visible")
    torch.set_num_threads(1)
    source_cohort = "public" if COHORT == "debugbench" else "codenet"
    records = pq.read_table(ROOT / "data/processed" / source_cohort / "records.parquet",
                            columns=["sample_id", "dataset_id", "buggy_code", "benchmark_category", "execution_status",
                                     "repair_available", "specification", "split_group_id",
                                     "problem_id", "source_hash", "normalized_source_hash", "pair_hash"]).to_pylist()
    if COHORT == "debugbench":
        records = [r for r in records if r["dataset_id"] == "debugbench" and r["benchmark_category"]
                   and r["repair_available"] and r["specification"]]
        target_key = "benchmark_category"
    else:
        records = [r for r in records if r["dataset_id"] == "codenet" and r["execution_status"]]
        target_key = "execution_status"
    from repairprint.experiments import audit, split
    groups = np.array([r["split_group_id"] for r in records])
    encoder = LabelEncoder().fit([r[target_key] for r in records])
    labels = encoder.transform([r[target_key] for r in records])
    tokenizer = AutoTokenizer.from_pretrained(MODEL, local_files_only=True, trust_remote_code=False)
    tokens = tokenizer([r["buggy_code"] for r in records], max_length=512, truncation=True,
                       padding="max_length", return_tensors="pt")
    input_ids, attention_mask = tokens["input_ids"], tokens["attention_mask"]
    seed_setting = os.environ.get("RP_SEEDS", "42")
    seed_list = [123, 2026, 3407, 7777] if seed_setting == "rest" else [int(x) for x in seed_setting.split(",")]
    OUT.mkdir(parents=True, exist_ok=True)
    model_sha = hashlib.sha256((MODEL / "model.safetensors").read_bytes()).hexdigest()
    for seed in seed_list:
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        train, test = split(groups, seed)
        audit(records, train, test)
        fit_rel, dev_rel = next(GroupShuffleSplit(n_splits=1, test_size=.25,
                                                  random_state=seed).split(train, groups=groups[train]))
        fit, dev = train[fit_rel], train[dev_rel]
        if set(groups[fit]) & set(groups[dev]):
            raise AssertionError("fit/development group overlap")
        def loader(indices, shuffle=False):
            index = torch.tensor(indices, dtype=torch.long)
            data = TensorDataset(input_ids[index], attention_mask[index],
                                 torch.tensor(labels[indices], dtype=torch.long))
            return DataLoader(data, batch_size=8, shuffle=shuffle, num_workers=0)
        fit_loader, dev_loader, test_loader = loader(fit, True), loader(dev), loader(test)
        model = AutoModelForSequenceClassification.from_pretrained(
            MODEL, num_labels=len(encoder.classes_), local_files_only=True,
            trust_remote_code=False, ignore_mismatched_sizes=True).cuda()
        optimizer = torch.optim.AdamW(model.parameters(), lr=2e-5, weight_decay=.01)
        scaler = torch.amp.GradScaler("cuda")
        destination = OUT / f"seed_{seed}"
        destination.mkdir(exist_ok=True)
        checkpoint = destination / "best_state.pt"
        history = []
        best = -1.0
        for epoch in range(1, 4):
            model.train()
            optimizer.zero_grad(set_to_none=True)
            total_loss = 0.0
            for step, (ids, mask, target) in enumerate(fit_loader, 1):
                ids, mask, target = ids.cuda(non_blocking=True), mask.cuda(non_blocking=True), target.cuda(non_blocking=True)
                with torch.amp.autocast("cuda", dtype=torch.float16):
                    loss = model(input_ids=ids, attention_mask=mask, labels=target).loss
                total_loss += float(loss.detach())
                scaler.scale(loss / 4).backward()
                if step % 4 == 0 or step == len(fit_loader):
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    scaler.step(optimizer)
                    scaler.update()
                    optimizer.zero_grad(set_to_none=True)
            predictions = predict(model, dev_loader, torch)
            dev_score = f1_score(labels[dev], predictions, labels=list(range(len(encoder.classes_))),
                                 average="macro", zero_division=0)
            history.append(dict(epoch=epoch, mean_fit_loss=total_loss / len(fit_loader), dev_macro_f1=dev_score))
            print(seed, epoch, dev_score, flush=True)
            if dev_score > best:
                best = dev_score
                torch.save(model.state_dict(), checkpoint)
                best_epoch = epoch
        model.load_state_dict(torch.load(checkpoint, map_location="cuda", weights_only=True))
        prediction = predict(model, test_loader, torch)
        test_score = f1_score(labels[test], prediction, labels=list(range(len(encoder.classes_))),
                              average="macro", zero_division=0)
        with (destination / "predictions.csv").open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=["sample_id", "target", "prediction"])
            writer.writeheader()
            for index, guess in zip(test, prediction):
                writer.writerow(dict(sample_id=records[index]["sample_id"],
                                     target=encoder.inverse_transform([labels[index]])[0],
                                     prediction=encoder.inverse_transform([guess])[0]))
        receipt = dict(seed=seed, cohort=COHORT, model="CodeBERT base fine-tuned", model_sha256=model_sha,
                       source_only=True, max_length=512, fit_rows=len(fit), dev_rows=len(dev),
                       train_rows=len(train), test_rows=len(test), best_epoch=best_epoch,
                       best_dev_macro_f1=best, test_macro_f1=test_score, history=history,
                       checkpoint_sha256=hashlib.sha256(checkpoint.read_bytes()).hexdigest())
        (destination / "receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")
        print("TEST", seed, test_score, flush=True)
        del model
        torch.cuda.empty_cache()


def predict(model, batches, torch):
    model.eval()
    output = []
    with torch.no_grad():
        for ids, mask, _ in batches:
            with torch.amp.autocast("cuda", dtype=torch.float16):
                logits = model(input_ids=ids.cuda(non_blocking=True),
                               attention_mask=mask.cuda(non_blocking=True)).logits
            output.extend(logits.argmax(dim=-1).cpu().tolist())
    return output


if __name__ == "__main__":
    reserve_and_run() if "--train" not in sys.argv else main()
