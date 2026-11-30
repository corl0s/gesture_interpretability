"""R1: two-choice pointing on real same-scene pairs (YouRefIt), the real-image analogue of E0.

For a pair (frame x: person points at a; frame y: same scene, points at b), both frames get the
SAME question:
  "Which object is the person pointing at? A) <target_1>  B) <target_2>. Answer with A or B."
(the A/B order is randomised per pair, fixed within the pair). Score LD = logP(correct letter) -
logP(other letter). Metrics as in E0: acc, both_correct, pair_follows_cue (LD moves toward the new
target when only the pointing changes). With people_<split>.json, adds a person-masked prior.
Rows keep everything needed to reuse the pairs for patching (R3) and steering (R4).
Evidence: behavioural.
"""
import json
import os
import random
import re
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from tqdm import tqdm

from deixis.common import base_parser, load_vlm, out_dir, save_json
from deixis.yourefit import DEFAULT_ZIP, YouRefIt, mask_box, same_scene_pairs, sample
from b4_finetune import add_lora

Q = ("Which object is the person pointing at?\nA) {A}\nB) {B}\nAnswer with A or B.")


def main():
    p = base_parser(__doc__)
    p.add_argument("--zip", default=DEFAULT_ZIP)
    p.add_argument("--split", default="test")
    p.add_argument("--n", type=int, default=1000, help="pairs to sample (0 = all)")
    p.add_argument("--max_side", type=int, default=1024)
    p.add_argument("--people", default="")
    p.add_argument("--lora", default="", help="lora.pt from b4_finetune")
    p.add_argument("--reft", default="", help="reft.pt from b4_reft (applied at image / after-image text positions)")
    p.add_argument("--prompt", choices=("ab", "gesture"), default="ab",
                   help="ab: lettered choice; gesture: the synthetic-training wording 'Is the hand pointing at the X or "
                        "the Y?' + forced prefix 'The hand is pointing at the', scored by first-token LD (full-name "
                        "logprob sum when both names share a first token)")
    p.add_argument("--out_tag", default="", help="suffix for output filenames (e.g. _dir8k)")
    args = p.parse_args()
    if args.lora and args.reft:
        p.error("use --lora or --reft, not both")
    people = json.load(open(args.people)) if args.people and os.path.exists(args.people) else {}

    vlm = load_vlm(args)
    if args.lora:
        ls = torch.load(args.lora, weights_only=False)
        mods = add_lora(vlm.model.model.language_model, ls["rank"], ls["alpha"], layers=ls.get("layers"))
        assert len(mods) == len(ls["A"]), (len(mods), len(ls["A"]))
        for m, A, B in zip(mods, ls["A"], ls["B"]):
            m.A.data.copy_(A.to(m.A.device))
            m.B.data.copy_(B.to(m.B.device))
        print(f"loaded LoRA {args.lora}: {len(mods)} modules")
    bank = None
    if args.reft:
        from b4_reft import ReFTBank, reft_hooks
        saved = torch.load(args.reft, map_location="cpu", weights_only=False)
        bank = ReFTBank(saved["layers"], saved["pos"], saved["rank"], saved["d"], saved.get("share_pos", False))
        bank.load_state_dict({k: v for k, v in saved["state_dict"].items() if not k.endswith(".base")})
        bank.text_scope = saved.get("text_scope", "all")
        bank.to(vlm.device).eval()
        print(f"loaded ReFT {args.reft}: layers {bank.layers}, pos {bank.pos}, rank {bank.rank}, scope {bank.text_scope}")
    vlm.answer_aliases = {}
    if args.prompt == "ab":
        vlm.check_answer_vocab(["A", "B"])
    od = out_dir(args, "r1_yourefit")
    yr = YouRefIt(args.zip)
    pairs = sample(same_scene_pairs(yr.refs(args.split)), args.n or None, args.seed)
    rng = random.Random(args.seed + 7)

    def run(enc, all_logits=False):
        kw = {} if all_logits else {"logits_to_keep": 1}
        with torch.no_grad():
            if bank is None:
                return vlm.model(**enc.inputs, use_cache=False, **kw).logits[0].float()
            with reft_hooks(vlm, bank, enc):
                return vlm.model(**enc.inputs, use_cache=False, **kw).logits[0].float()

    GPREFIX = "The hand is pointing at the"

    def name_score(img, q, name):
        ids = vlm.tok.encode(" " + name, add_special_tokens=False)
        lg = run(vlm.encode(img, q, prefix=GPREFIX + " " + name), all_logits=True)
        lp = torch.log_softmax(lg[-len(ids) - 1:-1], -1)
        return float(lp[torch.arange(len(ids), device=lp.device), torch.tensor(ids, device=lp.device)].sum())

    def ld(img, q, correct):
        """correct: a letter (ab) or (correct_name, other_name) (gesture)."""
        if args.prompt == "ab":
            lg = run(vlm.encode(img, q))[-1]
            other = "B" if correct == "A" else "A"
            return vlm.answer_logprob(lg, correct) - vlm.answer_logprob(lg, other)
        c, o = correct
        tc = vlm.tok.encode(" " + c, add_special_tokens=False)[0]
        to = vlm.tok.encode(" " + o, add_special_tokens=False)[0]
        if tc != to:  # the training regime: last position of the forced prefix
            lp = torch.log_softmax(run(vlm.encode(img, q, prefix=GPREFIX))[-1], -1)
            return float(lp[tc] - lp[to])
        return name_score(img, q, c) - name_score(img, q, o)

    rows = []
    for k, (a, b) in enumerate(tqdm(pairs, desc="R1")):
        a_first = rng.random() < 0.5
        if args.prompt == "ab":
            q = Q.format(A=a.target if a_first else b.target, B=b.target if a_first else a.target)
            let_a, let_b = ("A", "B") if a_first else ("B", "A")
        else:
            # YouRefIt targets carry articles/capitals ("a book", "the Chair"); the template already says "the".
            na, nb = (re.sub(r"(?i)^(a|an|the)\s+", "", t.strip()).lower() for t in (a.target, b.target))
            first, second = (na, nb) if a_first else (nb, na)
            q = f"Is the hand pointing at the {first} or the {second}?"
            let_a, let_b = (na, nb), (nb, na)
        ix, sx = yr.image(a, args.max_side)
        iy, sy = yr.image(b, args.max_side)
        row = {"pair": k, "scene": a.scene, "id_x": a.id, "id_y": b.id, "target_x": a.target, "target_y": b.target,
               "letter_x": let_a, "question": q,
               "ld_x": ld(ix, q, let_a),   # >0: frame x answered correctly (its own target a)
               "ld_y": ld(iy, q, let_b)}   # >0: frame y answered correctly (b)
        if a.id in people and b.id in people and people[a.id] and people[b.id]:
            mx = mask_box(ix, [v * sx for v in people[a.id]["box"]])
            my = mask_box(iy, [v * sy for v in people[b.id]["box"]])
            row["prior_ld_x_masked"] = ld(mx, q, let_a)
            row["prior_ld_y_masked"] = ld(my, q, let_b)
        rows.append(row)
    save_json(rows, os.path.join(od, f"{args.split}_rows{args.out_tag}.json"))
    n = len(rows)
    # follows cue: logP(a)-logP(b) is higher in frame x (points at a) than in frame y (points at b)
    summ = {"n_pairs": n,
            "acc": sum((r["ld_x"] > 0) + (r["ld_y"] > 0) for r in rows) / (2 * n),
            "both_correct": sum(r["ld_x"] > 0 and r["ld_y"] > 0 for r in rows) / n,
            "pair_follows_cue": sum(r["ld_x"] + r["ld_y"] > 0 for r in rows) / n}
    m = [r for r in rows if "prior_ld_x_masked" in r]
    if m:
        summ["masked_acc"] = sum((r["prior_ld_x_masked"] > 0) + (r["prior_ld_y_masked"] > 0) for r in m) / (2 * len(m))
        summ["masked_pair_follows_cue"] = sum(r["prior_ld_x_masked"] + r["prior_ld_y_masked"] > 0 for r in m) / len(m)
        summ["n_masked"] = len(m)
    save_json(summ, os.path.join(od, f"{args.split}_summary{args.out_tag}.json"))
    print(json.dumps(summ, indent=1))


if __name__ == "__main__":
    main()
