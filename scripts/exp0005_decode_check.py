"""EXP-0005 diagnosis: is the `pi0_fast` decode path itself sound? (No effect on any metric; reads a checkpoint.)

On LIBERO demo frames rendered as in the mixture (`exp0005_dtype_check.frames`), fp32:
  1. Model facts: are `lm_head` and `embed_tokens` one tensor in memory (base model), the text embedding scale,
     whether `embed_tokens` changed from the base after loading the adapter.
  2. Three greedy decodes per frame:
     `kv`      LeRobot's default (`sample_actions_fast_kv_cache`: BOS in the bidirectional prefix, KV cache),
     `nokv`    LeRobot's `sample_actions_fast` (same layout, full recompute each step): KV-cache parity,
     `bos_tr`  full recompute with the training layout (BOS first token of the causal FAST segment, as
               `embed_prefix_fast(..., fast_action_tokens=...)` in `forward`): effect of the BOS mask asymmetry.
     Per frame: tokens identical to `kv`, first diverging position, max |logit diff| to `kv` over the shared prefix
     of generated tokens, decoded chunk (normalized), L1 to the demo per dim.
  3. Per-frame chunks of all variants and the demo are saved (rot-x/y: bias vs roughness, see `summary`).

  PYTHONPATH=src uv run --project vlm python scripts/exp0005_decode_check.py --ckpt <.../pretrained_model> \
    --mixture <mixture dir> --out <json> [--tasks 0 2 4 6 8] [--stride 20]
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

# Initialize CUDA before robosuite / MuJoCo (EGL rendering) is imported (JOURNAL 2026-11-08).
if torch.cuda.is_available():
    torch.cuda.init()

sys.path.insert(0, str(Path(__file__).parent))
from exp0005_dtype_check import frames  # noqa: E402
from exp0005_slow_only import load_policy  # noqa: E402

from lerobot.utils.constants import OBS_LANGUAGE_ATTENTION_MASK, OBS_LANGUAGE_TOKENS  # noqa: E402


def model_facts(policy, ckpt):
    from lerobot.policies.pi0_fast.modeling_pi0_fast import PI0FastPolicy
    from peft import PeftConfig

    pg = policy.model.paligemma_with_expert.paligemma
    emb = pg.model.language_model.embed_tokens
    head = pg.lm_head
    head_w = head.modules_to_save["default"].weight if hasattr(head, "modules_to_save") else head.weight
    emb_w = emb.modules_to_save["default"].weight if hasattr(emb, "modules_to_save") else emb.weight
    base = PI0FastPolicy.from_pretrained(PeftConfig.from_pretrained(ckpt).base_model_name_or_path)
    bpg = base.model.paligemma_with_expert.paligemma
    b_emb, b_head = bpg.model.language_model.embed_tokens.weight, bpg.lm_head.weight
    fast = slice(254976, 257024)
    facts = {
        "base_tied_same_tensor": b_emb.data_ptr() == b_head.data_ptr(),
        "base_emb_equals_head": bool(torch.equal(b_emb, b_head)),
        "embed_scale": float(getattr(emb, "embed_scale", torch.tensor(float("nan")))),
        "embed_type": type(emb).__name__,
        "lm_head_wrapped": hasattr(head, "modules_to_save"),
        "embed_wrapped": hasattr(emb, "modules_to_save"),
        "embed_max_change_vs_base": float((emb_w.detach().cpu() - b_emb.detach().cpu()).abs().max()),
        "lm_head_fast_rows_max_change": float((head_w.detach().cpu()[fast] - b_head.detach().cpu()[fast]).abs().max()),
        "embed_vs_trained_head_fast_rows_max_diff": float(
            (emb_w.detach().cpu()[fast] - head_w.detach().cpu()[fast]).abs().max()),
    }
    del base
    return facts


@torch.no_grad()
def decode_logits(m, images, img_masks, tokens, masks, end_id, max_steps, bos_in_fast):
    """Greedy decode with full recompute. Returns (tokens (L,), logits per step (L, V) on CPU, float32)."""
    tok = m._require_paligemma_tokenizer()
    lm_head = m.paligemma_with_expert.paligemma.lm_head
    bos = torch.full((1, 1), tok.bos_token_id, dtype=torch.long, device=tokens.device)
    if bos_in_fast:
        fast = bos
    else:
        tokens = torch.cat([tokens, bos], 1)
        masks = torch.cat([masks, torch.ones_like(bos, dtype=torch.bool)], 1)
        fast = torch.zeros((1, 0), dtype=torch.long, device=tokens.device)
    from lerobot.policies.pi0_fast.modeling_pi0_fast import prepare_attention_masks_4d

    out_t, out_l = [], []
    for _ in range(max_steps):
        if fast.shape[1]:
            embs, pad, att, _, _ = m.embed_prefix_fast(images, img_masks, tokens, masks, fast_action_tokens=fast,
                                                       fast_action_masks=torch.ones_like(fast, dtype=torch.bool))
        else:
            embs, pad, att, _, _ = m.embed_prefix_fast(images, img_masks, tokens, masks)
        (h, _), _ = m.paligemma_with_expert.forward(
            attention_mask=prepare_attention_masks_4d(att, dtype=embs.dtype), position_ids=torch.cumsum(pad, 1) - 1,
            past_key_values=None, inputs_embeds=[embs, None], use_cache=False, adarms_cond=[None, None])
        logits = lm_head(h[:, -1:]).float()[0, 0]
        nxt = logits.argmax()
        out_t.append(int(nxt))
        out_l.append(logits.cpu())
        # Generated tokens form the causal FAST segment; with bos_in_fast=False it follows the BOS-terminated
        # bidirectional prefix, which is LeRobot's no-cache layout (`sample_actions_fast`).
        fast = torch.cat([fast, nxt.view(1, 1)], 1)
        if int(nxt) == end_id:
            break
    return np.array(out_t), torch.stack(out_l)


@torch.no_grad()
def kv_logits(m, images, img_masks, tokens, masks, gen):
    """Logits LeRobot's KV-cache path assigns at each step, teacher-forced on the given generated tokens."""
    from lerobot.policies.pi0_fast.modeling_pi0_fast import prepare_attention_masks_4d

    tok = m._require_paligemma_tokenizer()
    lm_head = m.paligemma_with_expert.paligemma.lm_head
    bos = torch.full((1, 1), tok.bos_token_id, dtype=torch.long, device=tokens.device)
    tokens = torch.cat([tokens, bos], 1)
    masks = torch.cat([masks, torch.ones_like(bos, dtype=torch.bool)], 1)
    embs, pad, att, _, _ = m.embed_prefix_fast(images, img_masks, tokens, masks)
    (h, _), pkv = m.paligemma_with_expert.forward(
        attention_mask=prepare_attention_masks_4d(att, dtype=embs.dtype), position_ids=torch.cumsum(pad, 1) - 1,
        past_key_values=None, inputs_embeds=[embs, None], use_cache=True, adarms_cond=[None, None])
    out = [lm_head(h[:, -1:]).float()[0, 0].cpu()]
    for t in gen[:-1]:
        e = m.paligemma_with_expert.embed_language_tokens(torch.tensor([[int(t)]], device=tokens.device))
        pad = torch.cat([pad, torch.ones((1, 1), dtype=torch.bool, device=pad.device)], 1)
        (h, _), pkv = m.paligemma_with_expert.forward(
            attention_mask=prepare_attention_masks_4d(pad.unsqueeze(1), dtype=e.dtype),
            position_ids=(pad.sum(1, keepdim=True) - 1).long(), past_key_values=pkv, inputs_embeds=[e, None],
            use_cache=True, adarms_cond=[None, None])
        out.append(lm_head(h[:, -1:]).float()[0, 0].cpu())
    return torch.stack(out)


def to_chunk(policy, post, toks):
    from lerobot.utils.constants import ACTION

    ad = policy.config.output_features[ACTION].shape[0]
    t = torch.zeros((1, policy.config.max_decoding_steps), dtype=torch.long, device="cuda")
    t[0, : len(toks)] = torch.as_tensor(toks)
    try:
        c = policy.detokenize_actions(t, action_horizon=policy.config.n_action_steps, action_dim=ad)
    except AssertionError:
        return None
    return np.stack([post(c[:, j])[0].float().cpu().numpy()[:7] for j in range(c.shape[1])])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--mixture", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--tasks", type=int, nargs="+", default=[0, 2, 4, 6, 8])
    ap.add_argument("--stride", type=int, default=20)
    a = ap.parse_args()
    mix = json.loads((Path(a.mixture) / "mixture_stats.json").read_text())
    policy, pre, post, info = load_policy(a.ckpt, "float32")
    info["facts"] = model_facts(policy, a.ckpt)
    print(json.dumps(info), flush=True)
    m = policy.model
    end_id = m._require_paligemma_tokenizer().convert_tokens_to_ids("|")
    rows = []
    for suite, stem, t, batch, rec in frames(mix, ("libero_spatial", "libero_object"), a.tasks, a.stride):
        b = pre(batch)
        images, img_masks = policy._preprocess_images(b)
        tokens, masks = b[OBS_LANGUAGE_TOKENS], b[OBS_LANGUAGE_ATTENTION_MASK]
        kv = m.sample_actions_fast_kv_cache(images, img_masks, tokens, masks,
                                            max_decoding_steps=policy.config.max_decoding_steps).cpu().numpy()[0]
        kv = kv[: (np.argmax(kv == end_id) + 1) if (kv == end_id).any() else len(kv)]
        row = {"suite": suite, "task": stem, "step": t, "rec": rec[:, :7].round(4).tolist(), "n_tok": {"kv": len(kv)}}
        l_kv = kv_logits(m, images, img_masks, tokens, masks, kv)
        chunks = {"kv": to_chunk(policy, post, kv)}
        for name, bos_in_fast in (("nokv", False), ("bos_tr", True)):
            toks, logits = decode_logits(m, images, img_masks, tokens, masks, end_id, len(kv) + 20, bos_in_fast)
            n = min(len(toks), len(kv))
            same = toks[:n] == kv[:n]
            first_div = int(np.argmin(same)) if not same.all() else n
            row[name] = {"identical": bool(len(toks) == len(kv) and same.all()), "first_div": first_div,
                         "max_logit_diff": float((logits[: first_div + 1] - l_kv[: first_div + 1]).abs().max())
                         if first_div < len(l_kv) else float((logits[:n] - l_kv[:n]).abs().max())}
            row["n_tok"][name] = len(toks)
            chunks[name] = to_chunk(policy, post, toks)
        for name, c in chunks.items():
            row[f"chunk_{name}"] = None if c is None else c.round(4).tolist()
            if c is not None:
                k = min(len(c), len(rec))
                row.setdefault("l1", {})[name] = np.abs(c[:k] - rec[:k, :7]).mean(0).round(4).tolist()
        print(json.dumps({k: row[k] for k in ("suite", "task", "step", "n_tok", "nokv", "bos_tr", "l1")
                          if k in row}), flush=True)
        rows.append(row)

    def stat(name):
        cs = [(np.array(r[f"chunk_{name}"]), np.array(r["rec"])) for r in rows if r[f"chunk_{name}"] is not None]
        k = [min(len(c), len(d)) for c, d in cs]
        err = [c[:n] - d[:n] for (c, d), n in zip(cs, k)]
        return {"frames": len(cs),
                "l1": np.mean([np.abs(e).mean(0) for e in err], 0).round(4).tolist(),
                "mean_signed_err": np.mean([e.mean(0) for e in err], 0).round(4).tolist(),
                "abs_mean_err_per_frame": np.mean([np.abs(e.mean(0)) for e in err], 0).round(4).tolist(),
                "pred_rough": np.mean([np.abs(np.diff(c[:n], 2, 0)).mean(0) for (c, _), n in zip(cs, k)], 0)
                .round(4).tolist(),
                "demo_rough": np.mean([np.abs(np.diff(d[:n], 2, 0)).mean(0) for (_, d), n in zip(cs, k)], 0)
                .round(4).tolist(),
                "pred_std_over_time": np.mean([c[:n].std(0) for (c, _), n in zip(cs, k)], 0).round(4).tolist(),
                "demo_std_over_time": np.mean([d[:n].std(0) for (_, d), n in zip(cs, k)], 0).round(4).tolist()}

    summary = {name: stat(name) for name in ("kv", "nokv", "bos_tr")}
    for name in ("nokv", "bos_tr"):
        summary[name]["identical_to_kv"] = float(np.mean([r[name]["identical"] for r in rows]))
        summary[name]["max_logit_diff"] = float(np.max([r[name]["max_logit_diff"] for r in rows]))
        summary[name]["median_first_div"] = float(np.median([r[name]["first_div"] for r in rows]))
    out = {"ckpt": a.ckpt, "policy": info, "summary": summary, "rows": rows}
    print(json.dumps({"facts": info["facts"], "summary": summary}, indent=1))
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
