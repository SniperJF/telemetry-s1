"""Item 4: LoRA SFT (peft) of an instruct model on programmatic TRAIN-split targets, then merge into the base weights
so the unchanged vLLM offline path (VLLMClaimWriter) can evaluate it.

usage: python src/train_lora.py --data runs/X/sft/sft_train.jsonl --val runs/X/sft/sft_val.jsonl \
         --base models/Qwen2.5-7B-Instruct --out runs/X/lora_Qwen2.5-7B-Instruct \
         --merged-out models/Qwen2.5-7B-Instruct-lora-sft --epochs 2 --tag "lora_train Qwen2.5-7B-Instruct"
Smoke (CPU, no GPU hold): add --device cpu --max-steps 2 --max-examples 4 --max-len 384 --tokens-per-batch 768
Appends one line per invocation to H200_HOURS.log (only when --device cuda).

v2 stability fixes (PREREG_DEVIATIONS item 13; no hyperparameter change). LoRA v1 diverged at optimizer step 51: on a
right-padded micro-batch the PyTorch SDPA cuDNN backend (ScaledDotProductCudnnAttentionBackward0) returned NaN gradients
while the forward loss was finite; clip_grad_norm_ of a NaN norm is NaN and AdamW wrote NaN into every adapter weight.
  * the cuDNN SDPA backend is disabled (torch.backends.cuda.enable_cudnn_sdp(False); --allow-cudnn-sdp re-enables);
  * micro-batches with zero target tokens after the label shift are skipped;
  * a non-finite loss or non-finite total grad norm skips the optimizer step (grads zeroed; scheduler still advances so the
    LR schedule is identical); --max-bad-steps consecutive bad steps abort training (exit 3);
  * grads clipped to 1.0 (unchanged) only when finite; adapter weights are checked for finiteness at every log step;
  * the adapter / merged model are NOT saved if any adapter weight is non-finite or the final val loss is not finite
    (train_summary.json records refused_merge_reason, exit 3);
  * --smoke: no save/merge; exit 4 unless every step had a finite loss and finite grads and weights stay finite.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import shutil
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
TARGET_MODULES = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]


def log(*a):
    print(datetime.now().strftime("%H:%M:%S"), *a, flush=True)


def read_jsonl(p: Path, limit=None):
    out = []
    with p.open() as f:
        for line in f:
            out.append(json.loads(line))
            if limit and len(out) >= limit:
                break
    return out


def encode(tok, rec, max_len: int):
    prompt = tok.apply_chat_template(rec["messages"], tokenize=False, add_generation_prompt=True)
    p_ids = tok(prompt, add_special_tokens=False).input_ids
    t_ids = tok(rec["target"] + "<|im_end|>\n", add_special_tokens=False).input_ids
    ids = (p_ids + t_ids)[:max_len]
    labels = ([-100] * len(p_ids) + t_ids)[:max_len]
    n_target = sum(1 for x in labels if x != -100)
    return ids, labels, n_target, len(p_ids) + len(t_ids) > max_len


def make_batches(examples, tokens_per_batch: int, rng: random.Random):
    """Length-bucketed batches under a padded-token budget; order shuffled."""
    idx = sorted(range(len(examples)), key=lambda i: len(examples[i][0]))
    batches, cur, cur_max = [], [], 0
    for i in idx:
        L = len(examples[i][0])
        if cur and max(cur_max, L) * (len(cur) + 1) > tokens_per_batch:
            batches.append(cur)
            cur, cur_max = [], 0
        cur.append(i)
        cur_max = max(cur_max, L)
    if cur:
        batches.append(cur)
    rng.shuffle(batches)
    return batches


def collate(examples, ids_list, pad_id, device):
    L = max(len(examples[i][0]) for i in ids_list)
    inp = torch.full((len(ids_list), L), pad_id, dtype=torch.long)
    lab = torch.full((len(ids_list), L), -100, dtype=torch.long)
    att = torch.zeros((len(ids_list), L), dtype=torch.long)
    for r, i in enumerate(ids_list):
        ids, labels = examples[i][0], examples[i][1]
        inp[r, :len(ids)] = torch.tensor(ids)
        lab[r, :len(ids)] = torch.tensor(labels)
        att[r, :len(ids)] = 1
    return inp.to(device), att.to(device), lab.to(device)


@torch.no_grad()
def eval_loss(model, examples, tokens_per_batch, pad_id, device):
    if not examples:
        return None
    model.eval()
    tot, n = 0.0, 0
    for b in make_batches(examples, tokens_per_batch, random.Random(0)):
        inp, att, lab = collate(examples, b, pad_id, device)
        out = model(input_ids=inp, attention_mask=att, labels=lab)
        nt = int((lab[:, 1:] != -100).sum())
        tot += float(out.loss) * nt
        n += nt
    model.train()
    return tot / n if n else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--val", default=None)
    ap.add_argument("--base", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--merged-out", default=None)
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--alpha", type=int, default=32)
    ap.add_argument("--dropout", type=float, default=0.05)
    ap.add_argument("--max-len", type=int, default=6144)
    ap.add_argument("--tokens-per-batch", type=int, default=16384)
    ap.add_argument("--grad-accum", type=int, default=2)
    ap.add_argument("--warmup", type=float, default=0.03)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max-steps", type=int, default=None)
    ap.add_argument("--max-examples", type=int, default=None)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--log-every", type=int, default=10)
    ap.add_argument("--tag", default="lora_train")
    ap.add_argument("--no-merge", action="store_true")
    ap.add_argument("--max-bad-steps", type=int, default=5, help="abort after this many consecutive skipped (non-finite) steps")
    ap.add_argument("--allow-cudnn-sdp", action="store_true", help="re-enable the cuDNN SDPA backend (v1 behaviour)")
    ap.add_argument("--smoke", action="store_true", help="stability smoke test: no save/merge; exit 4 unless all steps finite")
    args = ap.parse_args()
    if not args.allow_cudnn_sdp and torch.cuda.is_available():
        torch.backends.cuda.enable_cudnn_sdp(False)
    log(f"SDPA backends: cudnn={torch.backends.cuda.cudnn_sdp_enabled()} flash={torch.backends.cuda.flash_sdp_enabled()} "
        f"mem_efficient={torch.backends.cuda.mem_efficient_sdp_enabled()} math={torch.backends.cuda.math_sdp_enabled()}")
    t_start = time.time()
    start_iso = datetime.now(timezone.utc).isoformat()
    device = torch.device(args.device if (args.device == "cpu" or torch.cuda.is_available()) else "cpu")
    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(args.seed)
    rng = random.Random(args.seed)

    from transformers import AutoTokenizer, AutoModelForCausalLM
    from peft import LoraConfig, get_peft_model

    tok = AutoTokenizer.from_pretrained(args.base)
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    train_recs = read_jsonl(Path(args.data), args.max_examples)
    val_recs = read_jsonl(Path(args.val), max(2, (args.max_examples or 10 ** 9) // 10)) if args.val and Path(args.val).exists() else []
    train_ex, n_trunc, n_drop = [], 0, 0
    for r in train_recs:
        ids, labels, n_t, trunc = encode(tok, r, args.max_len)
        n_trunc += int(trunc)
        if n_t == 0:
            n_drop += 1
            continue
        train_ex.append((ids, labels))
    val_ex = []
    for r in val_recs:
        ids, labels, n_t, _ = encode(tok, r, args.max_len)
        if n_t > 0:
            val_ex.append((ids, labels))
    lens = [len(e[0]) for e in train_ex]
    log(f"train examples {len(train_ex)} (truncated {n_trunc}, dropped {n_drop}); val {len(val_ex)}; "
        f"len mean {sum(lens) / max(1, len(lens)):.0f} max {max(lens) if lens else 0}; tokens/epoch {sum(lens)}")

    model = AutoModelForCausalLM.from_pretrained(args.base, dtype=dtype, attn_implementation="sdpa")
    model.config.use_cache = False
    model.to(device)
    model.gradient_checkpointing_enable()
    model.enable_input_require_grads()
    lcfg = LoraConfig(r=args.rank, lora_alpha=args.alpha, lora_dropout=args.dropout, target_modules=TARGET_MODULES,
                      task_type="CAUSAL_LM", bias="none")
    model = get_peft_model(model, lcfg)
    n_tr = sum(p.numel() for p in model.parameters() if p.requires_grad)
    n_all = sum(p.numel() for p in model.parameters())
    log(f"trainable params {n_tr / 1e6:.1f}M of {n_all / 1e9:.2f}B")
    model.train()

    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.0, betas=(0.9, 0.999))
    batches_per_epoch = len(make_batches(train_ex, args.tokens_per_batch, random.Random(0)))
    steps_per_epoch = math.ceil(batches_per_epoch / args.grad_accum)
    total_steps = steps_per_epoch * args.epochs
    stop_steps = min(total_steps, args.max_steps) if args.max_steps else total_steps
    if args.max_steps and not args.smoke:
        total_steps = stop_steps  # v1 semantics: --max-steps shortens the schedule; --smoke keeps the full-run LR schedule
    warm = max(1, int(args.warmup * total_steps))

    def lr_lambda(s):
        if s < warm:
            return (s + 1) / warm
        prog = (s - warm) / max(1, total_steps - warm)
        return 0.5 * (1 + math.cos(math.pi * min(1.0, prog)))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)
    log(f"batches/epoch {batches_per_epoch}, optimizer steps/epoch {steps_per_epoch}, total steps {total_steps}, warmup {warm}")
    logf = (out / "train_log.jsonl").open("w")
    step, micro, tokens_seen, done = 0, 0, 0, False
    run_loss, run_n = 0.0, 0
    val_hist = []
    n_skip_micro_zero, n_bad_steps, consec_bad, aborted = 0, 0, 0, None
    bad_events = []
    window_bad = False
    t0 = time.time()

    def params_finite():
        return all(bool(torch.isfinite(p).all()) for p in params)

    for epoch in range(args.epochs):
        for bi, b in enumerate(make_batches(train_ex, args.tokens_per_batch, random.Random(args.seed + epoch))):
            inp, att, lab = collate(train_ex, b, pad_id, device)
            n_tgt = int((lab[:, 1:] != -100).sum())
            micro += 1
            if n_tgt == 0:  # nothing to learn from; loss would be 0/0
                n_skip_micro_zero += 1
                bad_events.append({"kind": "zero_target_microbatch", "epoch": epoch, "batch": bi})
            else:
                outp = model(input_ids=inp, attention_mask=att, labels=lab)
                lv = outp.loss.detach().item()
                if math.isfinite(lv):
                    (outp.loss / args.grad_accum).backward()
                    run_loss += lv
                    run_n += 1
                else:
                    window_bad = True
                    bad_events.append({"kind": "nonfinite_loss", "epoch": epoch, "batch": bi, "step": step + 1})
                del outp
                tokens_seen += int(att.sum())
            if micro % args.grad_accum == 0:
                gn = torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=False)
                gnf = float(gn)
                if window_bad or not math.isfinite(gnf):
                    # skip the update: zero grads, keep the LR schedule aligned with the data position
                    opt.zero_grad(set_to_none=True)
                    n_bad_steps += 1
                    consec_bad += 1
                    bad_events.append({"kind": "skipped_step", "epoch": epoch, "step": step + 1, "grad_norm": gnf if math.isfinite(gnf) else str(gnf),
                                       "nonfinite_loss_in_window": window_bad})
                    log(f"WARNING step {step + 1}: non-finite {'loss' if window_bad else 'grad norm'} -> optimizer step skipped "
                        f"({consec_bad} consecutive, {n_bad_steps} total)")
                else:
                    opt.step()
                    opt.zero_grad(set_to_none=True)
                    consec_bad = 0
                sched.step()
                window_bad = False
                step += 1
                if consec_bad >= args.max_bad_steps:
                    aborted = f"{consec_bad} consecutive non-finite steps at step {step}"
                    log("ABORT:", aborted)
                    done = True
                    break
                if step % args.log_every == 0 or step == 1 or step == stop_steps:
                    el = time.time() - t0
                    pf = params_finite()
                    rec = {"step": step, "epoch": epoch, "loss": (run_loss / run_n) if run_n else None, "lr": sched.get_last_lr()[0],
                           "tokens_seen": tokens_seen, "tok_per_s": tokens_seen / el, "elapsed_s": el, "grad_norm": gnf,
                           "skipped_steps_total": n_bad_steps, "params_finite": pf}
                    logf.write(json.dumps(rec) + "\n"); logf.flush()
                    log(f"step {step}/{total_steps} ep {epoch} loss {rec['loss'] if rec['loss'] is None else round(rec['loss'], 4)} "
                        f"gn {gnf:.3f} lr {rec['lr']:.2e} {rec['tok_per_s']:.0f} tok/s skipped {n_bad_steps}")
                    run_loss, run_n = 0.0, 0
                    if not pf:
                        aborted = f"non-finite adapter weights at step {step}"
                        log("ABORT:", aborted)
                        done = True
                        break
                if step >= stop_steps:
                    done = True
                    break
        if aborted:
            break
        if args.smoke:
            break
        vl = eval_loss(model, val_ex, args.tokens_per_batch, pad_id, device)
        val_hist.append({"epoch": epoch, "step": step, "val_loss": vl})
        log(f"epoch {epoch} done; val loss {vl}")
        logf.write(json.dumps({"epoch_end": epoch, "step": step, "val_loss": vl}) + "\n"); logf.flush()
        if done:
            break
    logf.close()
    pf_end = params_finite()
    last_vl = val_hist[-1]["val_loss"] if val_hist else None
    refuse = []
    if aborted:
        refuse.append(f"aborted: {aborted}")
    if not pf_end:
        refuse.append("non-finite adapter weights at end of training")
    if not args.smoke and (last_vl is None or not math.isfinite(last_vl)):
        refuse.append(f"final val loss not finite ({last_vl})")
    refused_merge_reason = "; ".join(refuse) or None
    train_h = (time.time() - t_start) / 3600
    merged_info = None
    if args.smoke:
        log(f"SMOKE: steps {step}, skipped {n_bad_steps}, zero-target micro-batches {n_skip_micro_zero}, params finite {pf_end}; "
            "nothing saved")
    elif refused_merge_reason:
        log("REFUSING to save adapter / merged model:", refused_merge_reason)
    else:
        model.save_pretrained(out)
        tok.save_pretrained(out)
    if args.merged_out and not args.no_merge and not args.smoke and not refused_merge_reason:
        mo = Path(args.merged_out)
        if mo.exists():
            shutil.rmtree(mo)
        log("merging LoRA into base weights ->", mo)
        merged = model.merge_and_unload()
        bad_w = [n for n, p in merged.named_parameters() if not bool(torch.isfinite(p).all())]
        if bad_w:
            refused_merge_reason = f"non-finite merged weights in {len(bad_w)} tensors (e.g. {bad_w[:3]})"
            log("REFUSING to save merged model:", refused_merge_reason)
        else:
            merged.save_pretrained(mo, safe_serialization=True, max_shard_size="5GB")
            tok.save_pretrained(mo)
            for extra in ("generation_config.json",):
                src = Path(args.base) / extra
                if src.exists() and not (mo / extra).exists():
                    shutil.copy(src, mo / extra)
            merged_info = {"path": str(mo), "n_safetensors": len(list(mo.glob("*.safetensors")))}
            log("merged model saved", merged_info)
    summary = {"args": vars(args), "device": str(device), "dtype": str(dtype), "n_train_examples": len(train_ex),
               "n_val_examples": len(val_ex), "n_truncated": n_trunc, "n_dropped": n_drop, "tokens_per_epoch": sum(lens),
               "trainable_params": n_tr, "total_params": n_all, "steps": step, "total_steps_planned": total_steps, "stop_steps": stop_steps,
               "val_loss_history": val_hist, "train_wall_h": train_h, "total_wall_h": (time.time() - t_start) / 3600,
               "merged": merged_info, "refused_merge_reason": refused_merge_reason, "aborted": aborted,
               "nonfinite_steps_skipped": n_bad_steps, "zero_target_microbatches_skipped": n_skip_micro_zero,
               "bad_events": bad_events[:200], "params_finite_end": pf_end, "smoke": args.smoke,
               "cudnn_sdp_enabled": torch.backends.cuda.cudnn_sdp_enabled(), "data_sha256": hashlib.sha256(Path(args.data).read_bytes()).hexdigest(),
               "start_utc": start_iso, "end_utc": datetime.now(timezone.utc).isoformat()}
    json.dump(summary, open(out / "train_summary.json", "w"), indent=1, default=str)
    if device.type == "cuda":
        with open(ROOT / "H200_HOURS.log", "a") as hf:
            hf.write(f"{start_iso}\t{summary['end_utc']}\t{summary['total_wall_h']:.3f}h\t{args.tag} n_examples={len(train_ex)} "
                     f"steps={step} epochs={args.epochs} merged={bool(merged_info)} skipped_steps={n_bad_steps}"
                     f"{' smoke' if args.smoke else ''}{' REFUSED' if refused_merge_reason else ''}\n")
    log("done", out, f"{summary['total_wall_h']:.3f}h")
    if args.smoke:
        ok = (not aborted) and pf_end and n_bad_steps == 0 and step >= stop_steps
        log("SMOKE", "PASS" if ok else "FAIL")
        sys.exit(0 if ok else 4)
    if refused_merge_reason:
        sys.exit(3)


if __name__ == "__main__":
    main()
