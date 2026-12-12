"""Pilot: does hidden-state divergence between failed and successful rollouts
show where a failed solution stops being recoverable? GSM8K + a small Qwen3.

usage: python pilot.py {gen,feats,mc,analyze,all,selftest} [options]
Each stage caches its output in --out, so an interrupted run can be resumed.
"""
import argparse, json, os, pickle, random, re
import numpy as np

SUFFIX = "\n\nSolve step by step. Separate steps with a blank line. Put the final answer in \\boxed{}."


# ---- grading and step splitting ----

def last_boxed(text):
    i = text.rfind("\\boxed{")
    if i < 0:
        return None
    i += len("\\boxed{")
    depth, j = 1, i
    while j < len(text) and depth:
        depth += (text[j] == "{") - (text[j] == "}")
        j += 1
    return text[i:j - 1] if depth == 0 else None


def to_num(s):
    if s is None:
        return None
    s = re.sub(r"\\text\{[^}]*\}", "", s)
    for junk in (",", "$", "\\%", "%", "\\!"):
        s = s.replace(junk, "")
    m = re.findall(r"-?\d+(?:\.\d+)?", s)
    return float(m[-1]) if m else None


def is_correct(resp, gold):
    a = to_num(last_boxed(resp))
    return a is not None and abs(a - gold) < 1e-4


def split_steps(resp, min_chars=0):
    # blocks separated by blank lines, as (start, end) char offsets.
    # with min_chars set, neighbouring blocks get merged until each is long enough
    spans, pos = [], 0
    for m in re.finditer(r"\n\s*\n", resp):
        if resp[pos:m.start()].strip():
            spans.append((pos, m.start()))
        pos = m.end()
    if resp[pos:].strip():
        spans.append((pos, len(resp)))
    if min_chars > 0 and spans:
        merged = []
        for a, b in spans:
            if merged and merged[-1][1] - merged[-1][0] < min_chars:
                merged[-1] = (merged[-1][0], b)
            else:
                merged.append((a, b))
        if len(merged) > 1 and merged[-1][1] - merged[-1][0] < min_chars // 2:
            merged[-2:] = [(merged[-2][0], merged[-1][1])]
        spans = merged
    return spans


def mixed(g):
    oks = [r["ok"] for r in g["rollouts"]]
    return any(oks) and not all(oks)


# ---- statistics (numpy only) ----

def unit(x):
    return x / (np.linalg.norm(x, axis=-1, keepdims=True) + 1e-8)


def prep(groups):
    allv = np.concatenate([r["vecs"].astype(np.float32) for g in groups for r in g["rollouts"]], 0)
    mu = allv.mean(0)
    for g in groups:
        for r in g["rollouts"]:
            r["z"] = unit(r["vecs"].astype(np.float32) - mu)


def profile(F, S_list, mode):
    # divergence of every step of failed rollout F from the successful rollouts
    nf = len(F)
    out = np.zeros(nf)
    if mode == "nn":
        for s in S_list:
            out += 1 - (F @ s.T).max(1)
        return out / len(S_list)
    for k in range(nf):
        p = k / max(nf - 1, 1)
        picks = np.stack([s[int(round(p * (len(s) - 1)))] for s in S_list])
        if mode == "pairwise_pos":
            out[k] = (1 - picks @ F[k]).mean()
        elif mode == "centroid_pos":
            c = picks.mean(0)
            c /= np.linalg.norm(c) + 1e-8
            out[k] = 1 - F[k] @ c
        else:
            raise ValueError(mode)
    return out


def rankdata(a):
    a = np.asarray(a, float)
    o = np.argsort(a, kind="mergesort")
    s = a[o]
    r = np.empty(len(a))
    i = 0
    while i < len(a):
        j = i
        while j + 1 < len(a) and s[j + 1] == s[i]:
            j += 1
        r[o[i:j + 1]] = (i + j) / 2
        i = j + 1
    return r


def spearman(x, y):
    rx, ry = rankdata(x), rankdata(y)
    if rx.std() == 0 or ry.std() == 0:
        return float("nan")
    return float(np.corrcoef(rx, ry)[0, 1])


def step_level_test(items, n_perm=2000, seed=0):
    # items: (divergence profile, smoothed success profile) per failed rollout.
    # correlate divergence at step k with low success after keeping steps 0..k,
    # average over rollouts, and compare against shuffling the divergence
    # profiles between rollouts that have the same number of steps
    rng = np.random.default_rng(seed)
    items = [(np.asarray(D, float), np.asarray(p, float)) for D, p in items if len(D) >= 4]
    if len(items) < 8:
        return None

    def zr(v):
        r = rankdata(v)
        return (r - r.mean()) / r.std() if r.std() > 0 else np.full(len(v), np.nan)

    by_n, pos = {}, []
    for D, p in items:
        n = len(D)
        by_n.setdefault(n, []).append((zr(D[:n - 1]), zr(-p[1:n])))
        pos.append(spearman(np.arange(n - 1), -p[1:n]))
    ZX = {n: np.stack([a for a, _ in l]) for n, l in by_n.items()}
    ZY = {n: np.stack([b for _, b in l]) for n, l in by_n.items()}

    def stat(perm):
        rho = np.concatenate([(ZX[n][perm[n]] * ZY[n]).mean(1) for n in ZX])
        return float(np.nanmean(rho))

    obs = stat({n: np.arange(len(ZX[n])) for n in ZX})
    null = np.array([stat({n: rng.permutation(len(ZX[n])) for n in ZX}) for _ in range(n_perm)])
    return {"n_rollouts": len(items), "mean_rho": obs,
            "null_mean": float(np.nanmean(null)), "null_sd": float(np.nanstd(null)),
            "p_one_sided": float((null >= obs).mean()),
            "position_only_rho": float(np.nanmean(pos))}


def relbin(n, B=5):
    return np.minimum((np.arange(n) / max(n - 1, 1) * B).astype(int), B - 1)


def calibrator(ctrl_profs, B=5):
    # early steps look divergent even between two successful rollouts, so every
    # profile gets z-scored per position bin against the successful-vs-successful control
    mu, sd = np.zeros(B), np.ones(B)
    for b in range(B):
        v = np.concatenate([D[relbin(len(D), B) == b] for D in ctrl_profs]) if ctrl_profs else np.array([])
        if len(v) > 1:
            mu[b], sd[b] = v.mean(), max(v.std(), 1e-6)
    return lambda D: (D - mu[relbin(len(D), B)]) / sd[relbin(len(D), B)]


def auc(pos, neg):
    pos, neg = np.asarray(pos), np.asarray(neg)
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    return float((pos[:, None] > neg[None, :]).mean() + 0.5 * (pos[:, None] == neg[None, :]).mean())


def strat_auc(fv, fn, cv, cn, nb=3):
    # auc inside length strata, averaged (failed traces tend to be longer)
    fv, fn, cv, cn = map(np.asarray, (fv, fn, cv, cn))
    edges = np.quantile(np.concatenate([fn, cn]), np.linspace(0, 1, nb + 1))
    vals, wts = [], []
    for i in range(nb):
        lo, hi = edges[i], edges[i + 1]
        fm = (fn >= lo) & ((fn < hi) if i < nb - 1 else (fn <= hi))
        cm = (cn >= lo) & ((cn < hi) if i < nb - 1 else (cn <= hi))
        if fm.sum() >= 5 and cm.sum() >= 5:
            vals.append(auc(fv[fm], cv[cm]))
            wts.append(min(fm.sum(), cm.sum()))
    return float(np.average(vals, weights=wts)) if vals else float("nan")


def iso_dec(p):
    # non-increasing isotonic fit (pool adjacent violators)
    blocks = []
    for v in -np.asarray(p, float):
        blocks.append([v, 1])
        while len(blocks) > 1 and blocks[-2][0] > blocks[-1][0]:
            v2, w2 = blocks.pop()
            v1, w1 = blocks.pop()
            blocks.append([(v1 * w1 + v2 * w2) / (w1 + w2), w1 + w2])
    return -np.concatenate([[b[0]] * b[1] for b in blocks])


def pit_from_p(p, min_drop, pit_def="iso"):
    p = iso_dec(p) if pit_def == "iso" else np.asarray(p, float)
    drops = p[:-1] - p[1:]
    j = int(np.argmax(drops))
    return j, float(drops[j]), bool(drops[j] >= min_drop)


def localize(D, tau, rule):
    if rule == "thr":
        above = np.where(D > tau)[0]
        return int(above[0]) if len(above) else int(np.argmax(D))
    if rule == "inc":
        return int(np.argmax(np.diff(D, prepend=D[0])))
    if rule == "max":
        return int(np.argmax(D))
    raise ValueError(rule)


def analyze(groups, mc, modes=("centroid_pos", "pairwise_pos", "nn"), min_drop=0.4,
            seed=0, quiet=False, pit_def="iso"):
    rng = np.random.default_rng(seed)
    prep(groups)
    report = {}
    say = (lambda *a: None) if quiet else print
    for mode in modes:
        fail_prof, ctrl_profs = {}, []
        for g in groups:
            S = [r for r in g["rollouts"] if r["ok"]]
            Fl = [r for r in g["rollouts"] if not r["ok"] and len(r["z"]) >= 3]
            if not S or not Fl:
                continue
            for r in Fl:
                fail_prof[(g["pid"], r["ri"])] = profile(r["z"], [s["z"] for s in S], mode)
            if len(S) >= 2:  # control: each successful rollout against the other successful ones
                for a, r in enumerate(S):
                    if len(r["z"]) < 3:
                        continue
                    others = [s["z"] for b, s in enumerate(S) if b != a]
                    ctrl_profs.append(profile(r["z"], others, mode))

        cal = calibrator(ctrl_profs)
        fail_prof = {k: cal(D) for k, D in fail_prof.items()}
        ctrl_z = [cal(D) for D in ctrl_profs]
        fail_max = [D.max() for D in fail_prof.values()]
        fail_mean = [D.mean() for D in fail_prof.values()]
        ctrl_max = [D.max() for D in ctrl_z]
        ctrl_mean = [D.mean() for D in ctrl_z]
        ctrl_vals = np.concatenate(ctrl_z).tolist() if ctrl_z else []
        fail_n = [len(D) for D in fail_prof.values()]
        ctrl_n = [len(D) for D in ctrl_z]
        rep = {"n_failed": len(fail_max), "n_control": len(ctrl_max),
               "auc_mean_length_stratified": strat_auc(fail_mean, fail_n, ctrl_mean, ctrl_n),
               "auc_max_failed_vs_control": auc(fail_max, ctrl_max),
               "auc_mean_failed_vs_control": auc(fail_mean, ctrl_mean)}
        tau = float(np.quantile(ctrl_vals, 0.9)) if ctrl_vals else float("inf")
        rep["tau_z_ctrl_q90"] = tau

        rows = []
        for key, D in fail_prof.items():
            lab = mc.get(f"{key[0]}:{key[1]}")
            if lab is None:
                continue
            j, drop, has = pit_from_p(lab["p"], min_drop, pit_def)
            rows.append((D, len(D), j, drop, has, lab["p"]))
        rep["n_mc_labeled"] = len(rows)
        rep["n_with_pit"] = sum(r[4] for r in rows)
        use = [r for r in rows if r[4]]

        if use:
            def score(pred):
                guess = [(pred(D, n), j, n) for D, n, j, _, _, _ in use]
                return {"norm_err": float(np.mean([abs(g_ - j) / max(n - 1, 1) for g_, j, n in guess])),
                        "hit_pm1": float(np.mean([abs(g_ - j) <= 1 for g_, j, n in guess])),
                        "hit_exact": float(np.mean([g_ == j for g_, j, n in guess]))}

            loc = {"div_threshold": score(lambda D, n: localize(D, tau, "thr")),
                   "div_argmax_increase": score(lambda D, n: localize(D, tau, "inc")),
                   "div_argmax": score(lambda D, n: localize(D, tau, "max")),
                   "length_f0.5": score(lambda D, n: int(round(0.5 * (n - 1))))}
            # best fixed fraction, picked on these same labels, so it flatters the baseline
            best_f, best = None, None
            for f in np.linspace(0.05, 0.95, 19):
                s = score(lambda D, n, f=f: int(round(f * (n - 1))))
                if best is None or s["hit_pm1"] > best["hit_pm1"]:
                    best_f, best = float(f), s
            loc[f"length_best_f{best_f:.2f}"] = best
            rr = [score(lambda D, n, sd_=rng.integers(0, 10**9): int(np.random.default_rng(sd_).integers(0, n)))
                  for _ in range(20)]
            loc["random"] = {k: float(np.mean([x[k] for x in rr])) for k in rr[0]}
            rep["localizers"] = loc
            rep["frac_thr_picks_first_step"] = float(np.mean([localize(D, tau, "thr") == 0 for D, *_ in use]))

        st = step_level_test([(r[0], iso_dec(r[5])) for r in rows]) if rows else None
        rep["step_level"] = st
        report[mode] = rep

        say(f"\n== {mode} ==")
        say(f"failed {rep['n_failed']}, control {rep['n_control']} | AUC failed>control: "
            f"max {rep['auc_max_failed_vs_control']:.3f}, mean {rep['auc_mean_failed_vs_control']:.3f}, "
            f"mean (length-stratified) {rep['auc_mean_length_stratified']:.3f}  (0.5 = no difference)")
        if "localizers" in rep:
            say(f"MC-labeled {rep['n_mc_labeled']}, clear pit (drop >= {min_drop}) {rep['n_with_pit']}, "
                f"threshold rule picks step 0 in {rep['frac_thr_picks_first_step']:.2f}")
            say(f"  {'localizer':<26}{'norm_err':>9}{'hit+-1':>8}{'exact':>8}")
            for k, v in rep["localizers"].items():
                say(f"  {k:<26}{v['norm_err']:>9.3f}{v['hit_pm1']:>8.3f}{v['hit_exact']:>8.3f}")
        else:
            say("no MC labels yet (run the mc stage)")
        if st:
            say(f"step-level, {st['n_rollouts']} rollouts with >= 4 steps: rho {st['mean_rho']:+.3f}, "
                f"null {st['null_mean']:+.3f} +- {st['null_sd']:.3f}, one-sided p {st['p_one_sided']:.4f} "
                f"(position alone: {st['position_only_rho']:+.3f})")
    return report


# ---- selftest on synthetic data with a planted pit ----

def synth(null=False, ngroups=80, d=64, seed=0, shift_norm=6.0):
    rng = np.random.default_rng(seed)
    groups, mc = [], {}
    for gi in range(ngroups):
        n = int(rng.integers(6, 12))
        base = np.cumsum(rng.normal(0, 0.3, (n, d)), 0)
        j0 = int(rng.integers(2, n - 1))
        shift = rng.normal(0, 1, d)
        shift *= shift_norm / np.linalg.norm(shift)
        rolls = []
        for ri in range(8):
            ok = ri < 4
            v = base + rng.normal(0, 0.5, (n, d))
            if not ok and not null:
                v[j0:] += shift
            rolls.append({"ri": ri, "ok": ok, "vecs": v.astype(np.float16)})
            if not ok:
                p = np.full(n + 1, 0.85)
                p[j0 + 1:] = 0.1
                p[n] = 0.0
                mc[f"{gi}:{ri}"] = {"p": p.tolist()}
        groups.append({"pid": gi, "rollouts": rolls})
    return groups, mc


def cmd_selftest(args):
    g, mc = synth(null=False)
    rep = analyze(g, mc, quiet=True)["centroid_pos"]
    a = rep["auc_max_failed_vs_control"]
    h = rep["localizers"]["div_argmax_increase"]["hit_pm1"]
    print(f"planted pit: AUC {a:.3f}, argmax-increase hit+-1 {h:.3f} (both should be high)")
    assert a > 0.85 and h > 0.6, "missed a planted pit"

    g, mc = synth(null=True, seed=1)
    rep = analyze(g, mc, quiet=True)["centroid_pos"]
    a0 = rep["auc_max_failed_vs_control"]
    h0 = rep["localizers"]["div_argmax_increase"]["hit_pm1"]
    r0 = rep["localizers"]["random"]["hit_pm1"]
    print(f"no divergence: AUC {a0:.3f} (should be near 0.5), hit+-1 {h0:.3f} vs random {r0:.3f}")
    assert 0.3 < a0 < 0.7, "null AUC should be near 0.5"

    g, mc = synth(null=False, seed=2)
    st = analyze(g, mc, quiet=True)["centroid_pos"]["step_level"]
    g0, mc0 = synth(null=True, seed=3)
    st0 = analyze(g0, mc0, quiet=True)["centroid_pos"]["step_level"]
    print(f"step-level: planted rho {st['mean_rho']:+.3f} p {st['p_one_sided']:.4f} | "
          f"null rho {st0['mean_rho']:+.3f} p {st0['p_one_sided']:.3f}")
    assert st["p_one_sided"] < 0.01 and st["mean_rho"] > 0.2, "step-level test missed the planted signal"
    assert st0["p_one_sided"] > 0.02, "step-level test fired on the null"
    print("selftest ok")


# ---- model stages (torch and transformers are imported only here) ----

def load_model(args):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(args.model)
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    try:  # newer transformers wants dtype=, older ones torch_dtype=
        model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16, device_map="cuda")
    except (TypeError, ValueError):
        model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=torch.bfloat16, device_map="cuda")
    model.eval()
    return model, tok


def sample(model, tok, prompts, max_new, temp, bs):
    import torch
    outs = [None] * len(prompts)
    order = sorted(range(len(prompts)), key=lambda i: len(prompts[i]))
    for s in range(0, len(order), bs):
        idx = order[s:s + bs]
        enc = tok([prompts[i] for i in idx], return_tensors="pt", padding=True).to(model.device)
        with torch.no_grad():
            gen = model.generate(**enc, max_new_tokens=max_new, do_sample=True, temperature=temp,
                                 top_p=0.95, top_k=0, pad_token_id=tok.pad_token_id)
        txt = tok.batch_decode(gen[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)
        for i, t in zip(idx, txt):
            outs[i] = t
    return outs


def chat_prompt(tok, q):
    return tok.apply_chat_template([{"role": "user", "content": q + SUFFIX}],
                                   tokenize=False, add_generation_prompt=True, enable_thinking=False)


def cmd_gen(args):
    path = os.path.join(args.out, "rollouts.json")
    if os.path.exists(path):
        print("rollouts.json already there, skipping gen")
        return
    from datasets import load_dataset
    ds = load_dataset("openai/gsm8k", "main", split="test").shuffle(seed=args.seed).select(range(args.n_problems))
    model, tok = load_model(args)
    prompts, meta = [], []
    for pid, ex in enumerate(ds):
        gold = float(ex["answer"].split("####")[-1].strip().replace(",", ""))
        p = chat_prompt(tok, ex["question"])
        meta.append({"pid": pid, "q": ex["question"], "gold": gold, "prompt_text": p})
        prompts += [p] * args.G
    outs = sample(model, tok, prompts, args.max_new, args.temp, args.bs)
    groups = []
    for pid, m in enumerate(meta):
        rolls = []
        for ri in range(args.G):
            resp = outs[pid * args.G + ri]
            rolls.append({"ri": ri, "resp": resp, "ok": is_correct(resp, m["gold"]), "steps": split_steps(resp)})
        groups.append({**m, "rollouts": rolls})
    json.dump(groups, open(path, "w"))
    acc = np.mean([r["ok"] for g in groups for r in g["rollouts"]])
    print(f"gen done: accuracy {acc:.3f}, mixed groups {sum(mixed(g) for g in groups)}/{len(groups)}")


def cmd_feats(args):
    import torch
    path = os.path.join(args.out, f"feats{args.tag}.pkl")
    if os.path.exists(path):
        print(f"{os.path.basename(path)} already there, skipping feats")
        return
    groups = json.load(open(os.path.join(args.out, "rollouts.json")))
    model, tok = load_model(args)
    L = int(args.layer_frac * model.config.num_hidden_layers)
    print(f"pooling layer {L} of {model.config.num_hidden_layers}")
    out = []
    for g in groups:
        if not mixed(g):
            continue
        rolls = []
        for r in g["rollouts"]:
            steps = split_steps(r["resp"], args.min_step_chars)
            if len(steps) < 2:
                continue
            enc = tok(g["prompt_text"] + r["resp"], return_tensors="pt", return_offsets_mapping=True,
                      truncation=True, max_length=args.max_len)
            offs = enc.pop("offset_mapping")[0].numpy()
            with torch.no_grad():
                hs = model.model(**{k: v.to(model.device) for k, v in enc.items()},
                                 output_hidden_states=True).hidden_states[L][0]
            h = hs.float().cpu().numpy()
            base = len(g["prompt_text"])
            vecs = []
            for a, b in steps:
                idx = np.where((offs[:, 0] >= a + base) & (offs[:, 0] < b + base))[0]
                if len(idx) == 0:
                    idx = np.array([max(int(np.searchsorted(offs[:, 0], b + base) - 1), 0)])
                vecs.append(h[idx].mean(0))
            rolls.append({"ri": r["ri"], "ok": r["ok"], "vecs": np.stack(vecs).astype(np.float16)})
        out.append({"pid": g["pid"], "rollouts": rolls})
    pickle.dump(out, open(path, "wb"))
    print(f"feats done, {len(out)} mixed groups")


def cmd_mc(args):
    groups = json.load(open(os.path.join(args.out, "rollouts.json")))
    path = os.path.join(args.out, f"mc{args.tag}.json")
    mc = json.load(open(path)) if os.path.exists(path) else {}
    model, tok = load_model(args)
    todo = []
    for g in groups:
        if not mixed(g):
            continue
        pass_rate = float(np.mean([r["ok"] for r in g["rollouts"]]))
        for r in g["rollouts"]:
            st = split_steps(r["resp"], args.min_step_chars)
            if not r["ok"] and len(st) >= 3:
                todo.append((g, r, pass_rate, st))
    random.Random(args.seed).shuffle(todo)
    todo = todo[:args.max_failed]
    print(f"labeling {len(todo)} failed rollouts, {args.mc_samples} samples per prefix")
    for t, (g, r, pr, steps) in enumerate(todo):
        key = f"{g['pid']}:{r['ri']}"
        if key in mc:
            continue
        n = len(steps)
        prompts = []
        for k in range(1, n):  # keep the first k steps, resample the rest
            prompts += [g["prompt_text"] + r["resp"][:steps[k][0]]] * args.mc_samples
        outs = sample(model, tok, prompts, args.max_new, args.temp, args.bs)
        p = [pr]
        for k in range(1, n):
            cont = outs[(k - 1) * args.mc_samples:k * args.mc_samples]
            p.append(float(np.mean([is_correct(r["resp"][:steps[k][0]] + c, g["gold"]) for c in cont])))
        p.append(0.0)
        mc[key] = {"p": p}
        json.dump(mc, open(path, "w"))
        print(f"  [{t + 1}/{len(todo)}] {key} p={['%.2f' % x for x in p]}")


def cmd_analyze(args):
    groups = pickle.load(open(os.path.join(args.out, f"feats{args.tag}.pkl"), "rb"))
    mp = os.path.join(args.out, f"mc{args.tag}.json")
    mc = json.load(open(mp)) if os.path.exists(mp) else {}
    rep = analyze(groups, mc, min_drop=args.min_drop, seed=args.seed, pit_def=args.pit_def)
    rp = os.path.join(args.out, f"report{args.tag}.json")
    json.dump(rep, open(rp, "w"), indent=1)
    print(f"\nsaved {rp}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stage", choices=["gen", "feats", "mc", "analyze", "all", "selftest"])
    ap.add_argument("--model", default="Qwen/Qwen3-1.7B")
    ap.add_argument("--out", default="out")
    ap.add_argument("--n_problems", type=int, default=200)
    ap.add_argument("--G", type=int, default=8, help="rollouts per problem")
    ap.add_argument("--max_new", type=int, default=512)
    ap.add_argument("--max_len", type=int, default=1024)
    ap.add_argument("--temp", type=float, default=0.8)
    ap.add_argument("--bs", type=int, default=32, help="generation batch size, lower it on CUDA OOM")
    ap.add_argument("--layer_frac", type=float, default=0.6)
    ap.add_argument("--mc_samples", type=int, default=4)
    ap.add_argument("--max_failed", type=int, default=120, help="how many failed rollouts to label")
    ap.add_argument("--min_drop", type=float, default=0.4, help="smallest success drop that counts as a pit")
    ap.add_argument("--pit_def", choices=["iso", "raw"], default="iso", help="iso: smooth the success profile first")
    ap.add_argument("--min_step_chars", type=int, default=0, help="merge blocks into steps of at least this many chars")
    ap.add_argument("--tag", default="", help="suffix for feats/mc/report files")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    if args.stage == "selftest":
        return cmd_selftest(args)
    os.makedirs(args.out, exist_ok=True)
    if args.stage == "gen":
        cmd_gen(args)
    elif args.stage == "feats":
        cmd_feats(args)
    elif args.stage == "mc":
        cmd_mc(args)
    elif args.stage == "analyze":
        cmd_analyze(args)
    else:
        cmd_gen(args)
        cmd_feats(args)
        print("\n-- before MC labels --")
        cmd_analyze(args)
        cmd_mc(args)
        print("\n-- with MC labels --")
        cmd_analyze(args)


if __name__ == "__main__":
    main()
