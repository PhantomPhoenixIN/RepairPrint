"""Read-only, bounded GPU embedding extraction with committed batch shards."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import time

import numpy as np
import pyarrow.parquet as pq
import torch
from transformers import AutoModel, AutoTokenizer, T5EncoderModel

def main():
    args = argparse.ArgumentParser()
    args.add_argument("encoder")
    args.add_argument("cohort", choices=("public", "codenet"))
    args.add_argument("length", type=int, choices=(256, 512))
    args.add_argument("device", type=int)
    args = args.parse_args()
    config = json.loads(Path("configs/experiments/encoders.json").read_text())[args.encoder]
    if torch.cuda.device_count() != 2 or os.environ.get("REPAIRPRINT_PBS_GPU_COUNT") != "2":
        raise RuntimeError("expected two visible devices on the exclusive two-GPU reservation")
    torch.cuda.set_device(args.device)
    device = torch.device(f"cuda:{args.device}")
    torch.set_num_threads(1)
    print(args, config, os.getenv("PBS_JOBID"), torch.__version__, torch.cuda.get_device_name(), flush=True)
    root = Path(os.getenv("REPAIRPRINT_MODEL_ROOT", "../DeltaCode/content/models"))
    location = root / f'{args.encoder}-{config["revision"]}'
    options = dict(local_files_only=True, trust_remote_code=False)
    tok = AutoTokenizer.from_pretrained(location, **options)
    factory = T5EncoderModel if config["mode"] == "t5_encoder" else AutoModel
    model = factory.from_pretrained(location, use_safetensors=True, **options).eval().half().to(device)
    field = "codenet" if args.cohort == "codenet" else "debugbench"
    data = pq.read_table(f"data/processed/{args.cohort}/records.parquet",
                         columns=["buggy_code", "sample_id", "source_hash", "dataset_id"],
                         filters=[("dataset_id", "=", field)]).to_pylist()
    identity = hashlib.sha256(json.dumps([config, args.length, [(r["sample_id"], r["source_hash"]) for r in data]],
                                        sort_keys=True).encode()).hexdigest()
    output = Path("cache/embeddings") / args.cohort / args.encoder / str(args.length) / identity
    output.mkdir(parents=True, exist_ok=True)
    batch_size = 48
    def encode(samples):
        if config["mode"] == "encoder_only":
            sequences = [[tok.cls_token, "<encoder-only>", tok.sep_token] +
                         tok.tokenize(sample)[:args.length - 4] + [tok.sep_token]
                         for sample in samples]
            ids = [tok.convert_tokens_to_ids(seq) for seq in sequences]
            length = max(map(len, ids))
            ids = torch.tensor([seq + [tok.pad_token_id] * (length - len(seq)) for seq in ids], device=device)
            mask = ids.ne(tok.pad_token_id)
            states = model(input_ids=ids, attention_mask=mask[:, None, :] & mask[:, :, None]).last_hidden_state
        else:
            inputs = tok(samples, padding=True, truncation=True, max_length=args.length, return_tensors="pt").to(device)
            mask = inputs.attention_mask
            states = model(**inputs).last_hidden_state
        return ((states.float() * mask.unsqueeze(-1)).sum(1) /
                mask.sum(1, keepdim=True).clamp_min(1)).cpu().numpy()
    started = time.monotonic()
    with torch.inference_mode():
        for offset in range(0, len(data), 512):
            shard, part = output / f"{offset:08d}.npz", data[offset:offset + 512]
            keys = [row["sample_id"] for row in part]
            if shard.exists():
                with np.load(shard, allow_pickle=False) as existing:
                    if existing["keys"].tolist() == keys and np.isfinite(existing["vectors"]).all():
                        continue
            embeddings = []
            cursor = 0
            while cursor < len(part):
                count = min(batch_size, len(part) - cursor)
                try:
                    embeddings.append(encode([row["buggy_code"] for row in part[cursor:cursor + count]]))
                except torch.cuda.OutOfMemoryError:
                    if batch_size <= 1:
                        raise
                    batch_size = max(1, batch_size // 2)
                    torch.cuda.empty_cache()
                    continue
                cursor += count
            temp = shard.with_suffix(".part.npz")
            np.savez(temp, keys=keys, vectors=np.concatenate(embeddings))
            temp.replace(shard)
            print("committed", offset, len(part), flush=True)
    receipt = Path(f"artifacts/jobs/{args.cohort}_{args.encoder}_{args.length}.json")
    receipt.parent.mkdir(parents=True, exist_ok=True)
    temp = receipt.with_suffix(".tmp")
    temp.write_text(json.dumps(dict(identity=identity, path=str(output), model_revision=config["revision"],
                                    samples=len(data), pbs_job=os.getenv("PBS_JOBID"), context=args.length,
                                    model_parameters=sum(p.numel() for p in model.parameters()),
                                    precision="fp16", gpu=torch.cuda.get_device_name(),
                                    peak_allocated_bytes=torch.cuda.max_memory_allocated(device),
                                    seconds=time.monotonic() - started)) + "\n")
    temp.replace(receipt)

if __name__ == "__main__":
    main()
