"""Input gradients of the fixed-class B2 fused logit, with the visual stream held fixed."""
import ast
import copy
import hashlib
import inspect
import math
from pathlib import Path
import random
import sys
import textwrap
import types
from typing import Any

import numpy as np
import torch


HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "full_validation"))
import rtx_validation as legacy

base = legacy.base
read, sha256 = base.read, base.sha256
TOL = 2e-5
SIZE = 4000


def selector_from(path):
    tree = ast.parse(path.read_text(encoding="utf-8-sig"))
    select, = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "_select_audio_chunks"]
    space = {"np": np, "random": random, "Any": Any}
    exec(compile(ast.Module(body=[select], type_ignores=[]), str(path), "exec"), space)
    return space[select.name]


def input_differentiable_function(function):
    """Keep the checkpoint's exact arithmetic. Remove its training-time no_grad context."""
    tree = ast.parse(textwrap.dedent(inspect.getsource(function)))
    node, = tree.body
    guards = [item for item in node.body if isinstance(item, ast.With)]
    if len(guards) != 1 or ast.unparse(guards[0].items[0].context_expr) != "torch.no_grad()":
        raise ValueError(f"Unexpected analysis guard in {function.__name__}")
    pos = node.body.index(guards[0])
    node.body[pos:pos+1] = guards[0].body
    scope = dict(function.__globals__)
    exec(compile(tree, inspect.getsourcefile(function), "exec"), scope)
    return scope[function.__name__]


def gradient_head(production):
    """Analysis-only local copy; the ordinary head still evaluates all interventions."""
    from avemotion.dynamic_oof_fusion import _modality_logit_stats

    model = copy.deepcopy(production)
    descriptors = model._compute_descriptors.__func__
    scope = dict(descriptors.__globals__)
    scope["_modality_logit_stats"] = input_differentiable_function(_modality_logit_stats)
    identical_body = types.FunctionType(descriptors.__code__, scope, descriptors.__name__,
                                        descriptors.__defaults__, descriptors.__closure__)
    model._compute_descriptors = types.MethodType(identical_body, model)
    model._compute_ood_scores = types.MethodType(input_differentiable_function(model._compute_ood_scores.__func__), model)
    return model.eval()


def wave_hash(wave):
    return hashlib.sha256(np.asarray(wave, dtype="<f4").tobytes()).hexdigest()


def digest_delta(actual, expected):
    return float(np.abs(np.asarray(actual) - np.asarray(expected)).max())


class Engine:
    def __init__(self, repo, device="cuda"):
        self.repo, self.device = Path(repo).resolve(), device
        self.classes, _, self.rows = legacy.runtime(self.repo, device)
        from avemotion.dynamic_oof_fusion import build_stage2_oof_model
        self.audio = base.original.load_frozen_audio(self.repo, self.classes).to(device).eval().requires_grad_(False)
        self.audio_checkpoint, self.audio_sha = base.fit_checkpoint(self.repo, "audio")
        self.visual_sha = read(self.repo / Path(base.CHECKPOINTS["visual"]).with_name("fit_summary.json"))["checkpoint_sha256"]
        self.head_sha = sha256(self.repo / base.CHECKPOINT)
        if self.head_sha != read(self.repo / base.CHECKPOINT.with_name("fit_summary.json"))["checkpoint_sha256"]:
            raise ValueError("Wrong Stage-2 checkpoint")
        ck = torch.load(self.repo / base.CHECKPOINT, map_location="cpu", weights_only=True, mmap=True)
        self.head = build_stage2_oof_model(ck["arch"], audio_dim=ck["audio_dim"], visual_dim=ck["visual_dim"],
                                           num_classes=ck["num_classes"], **ck["config"])
        self.head.load_state_dict(ck["state_dict"], strict=True)
        self.head.eval().requires_grad_(False)
        self.gradient_head = gradient_head(self.head)
        self.original_frozen_flag = self.audio.backbone_frozen
        source = self.repo / base.original.LEGACY
        self.normalize, self.modify = base.original.legacy_operators(source)
        self.select = selector_from(source)
        self.selector_file_sha = sha256(source)

    def fused(self, x, vision, analysis=False):
        self.audio.backbone_frozen = False if analysis else self.original_frozen_flag
        out = self.audio({"audio": x, "audio_mask": torch.ones_like(x, dtype=torch.bool)})
        logits, embed = out["logits"].float().cpu(), out["backbone_embed"].float().cpu()
        vl, ve = vision
        payload = {"logits_a": logits, "penult_a": embed,
                   "logits_v": vl.expand(len(x), -1), "penult_v": ve.expand(len(x), -1)}
        head = self.gradient_head if analysis else self.head
        return head(payload)["logits"].float(), logits, embed

    def gradient(self, clean, vision, index, check):
        x = torch.from_numpy(clean).unsqueeze(0).to(self.device).requires_grad_()
        with torch.enable_grad():
            fused, logits, embed = self.fused(x, vision, analysis=True)
            value = fused[0, index]
            g, gl, ge = torch.autograd.grad(value, (x, logits, embed))
        grad = g[0].detach().cpu().numpy()
        if not np.isfinite(grad).all() or not np.any(grad != 0):
            raise ValueError("No valid gradient from fused logit to normalized waveform")
        signed = float(value.detach())
        numeric = {"audio_logits_vjp_l1": float(gl.abs().sum()), "audio_embedding_vjp_l1": float(ge.abs().sum()),
                   "gradient_l1": float(g.abs().sum()), "directional": None}
        for key in ("audio_logits_vjp_l1", "audio_embedding_vjp_l1", "gradient_l1"):
            if not math.isfinite(numeric[key]):
                raise ValueError(f"Non-finite {key}")
        with torch.inference_mode():
            ordinary = self.fused(x.detach(), vision)[0]
            difference = float((fused.detach() - ordinary).abs().max())
            if difference > 1e-4:
                raise ValueError(f"Frozen analysis and production logits differ by {difference}")
            numeric["analysis_vs_production_logit_max"] = difference
            if check:
                direction = x.new_tensor(np.sign(grad))[None, :]
                analytic = float(np.sum(grad.astype(np.float64) * np.sign(grad)))
                results = []
                for eps in (3e-5, 1e-4, 3e-4):
                    plus = float(self.fused(x.detach() + eps * direction, vision)[0][0, index])
                    minus = float(self.fused(x.detach() - eps * direction, vision)[0][0, index])
                    slope = (plus-minus)/(2*eps)
                    results.append({"step": eps, "plus_logit": plus, "minus_logit": minus, "slope": slope,
                                    "relative_error": abs(slope-analytic)/max(abs(analytic), 1e-12)})
                numeric["directional"] = {"analytic": analytic, "direction": "sign of input gradient on valid samples",
                                          "steps": results, "passed": min(r["relative_error"] for r in results) <= 0.08
                                          and sum(r["slope"] > 0 for r in results) >= 2}
        return grad, ordinary.softmax(-1)[0].tolist(), signed, numeric

    def window_record(self, wave, grad, force_windows):
        selected = self.select(wave, np.abs(grad), random.Random(2026))
        starts = list(range(0, len(wave) - SIZE + 1, SIZE))
        scores = [float(np.abs(grad[s:s+SIZE]).sum()) for s in starts]
        rms = [float(np.sqrt(np.mean(wave[s:s+SIZE]**2) + 1e-12)) for s in starts]
        itop = int(np.argmax(scores))
        imatch = min((i for i in range(len(rms)) if i != itop), key=lambda i: abs(rms[i]-rms[itop]))
        chosen = (selected["top"][0], selected["match"][0])
        if chosen != (starts[itop], starts[imatch]):
            raise ValueError("Candidate listing disagrees with historical selection implementation")
        gaps = sorted(scores, reverse=True)
        gradient = {"starts": starts, "scores": scores, "rms": rms, "top_index": itop, "match_index": imatch,
                    "gradient_sha256": wave_hash(grad), "relative_top_gap": (gaps[0]-gaps[1])/max(gaps[0],1e-20)}
        if force_windows is not None:
            indices = [starts.index(force_windows[k]["start_sample"]) for k in ("top","match")]
            if indices[0] == indices[1] or any(force_windows[k]["end_sample"] != starts[i]+SIZE
                                               for k,i in zip(("top","match"), indices)):
                raise ValueError("Forced comparison windows fall outside the frozen grid")
            itop, imatch = indices
        windows = {}
        for k,i in (("top",itop),("match",imatch)):
            start, end = starts[i], starts[i]+SIZE
            windows[k] = {"start_sample":start, "end_sample":end, "start_s":start/16000, "end_s":end/16000,
                          "historical_rms":rms[i], "rms":float(np.sqrt(np.mean(wave[start:end]**2)))}
        gap = abs(rms[itop]-rms[imatch])/max(rms[itop],1e-8)
        windows.update(match_relative_error=gap, within_15pct_rms_gap=gap<=0.15, duration_samples=SIZE)
        return windows, gradient

    def run(self, row, check_gradient=False, force_windows=None):
        receipt, npz = base.input_receipt(row)
        folder = base.folder(row)
        old_fusion, old_audio, visual = [read(folder / (b + ".json")) for b in ("fusion","audio","visual")]
        sid, idx = row["sample_id"], row["fixed_class_index"]
        for b, s, expected in (("audio",old_audio,self.audio_sha),("visual",visual,self.visual_sha),
                               ("fusion",old_fusion,self.head_sha)):
            if (s["sample_id"] != sid or s["classes"] != self.classes or
                    s["prepared_sha256"] != receipt["rebuilt_npz_sha256"] or s["checkpoint_sha256"] != expected):
                raise ValueError(f"{sid}: {b} provenance differs")
            if b != "fusion" and sha256(folder / (b + ".json")) != old_fusion["stage1_artifacts_sha256"][b]:
                raise ValueError(f"{sid}: stale {b} file")
        if old_fusion["windows"] != receipt["windows"] or old_fusion["fixed_class"] != self.classes[idx]:
            raise ValueError("Historical windows/class disagree with the full fold")
        with np.load(npz, allow_pickle=False) as data:
            wave = data["audio"].astype(np.float32)
        if len(wave) != row["audio_samples"] or len(wave) < 16000:
            raise ValueError("Incomplete input wave")
        clean = self.normalize(wave)
        vision = tuple(torch.tensor(visual["clean"][k]).reshape(1,-1) for k in ("logits","backbone_embed"))
        grad, fresh, logit, numeric = self.gradient(clean, vision, idx, check_gradient)
        clean_probs = old_fusion["conditions"]["clean"]["learnable_probs"]
        drift = digest_delta(fresh, clean_probs)
        if drift > TOL:
            raise ValueError(f"{sid}: clean fused probability differs by {drift}")
        numeric.update(fresh_clean_probs=fresh, selected_clean_logit=logit, fresh_vs_stored_clean_max=drift)
        windows, gradient = self.window_record(wave, grad, force_windows)
        conditions = {}
        original_windows = receipt["windows"]
        prior = {}
        for name, old in old_audio["conditions"].items():
            role = old.get("window")
            address = original_windows[role]["start_sample"] if role else None
            key = (old["input_sha256"], address, old["mode"], old.get("seed"))
            prior[key] = name
        with torch.inference_mode():
            for pair in legacy.inputs(wave, windows, self.normalize, self.modify):
                novel = []
                for name, values, metadata in pair:
                    token = wave_hash(values)
                    role = metadata.get("window")
                    start = windows[role]["start_sample"] if role else None
                    ref_name = prior.get((token,start,metadata["mode"],metadata.get("seed")))
                    conditions[name] = {**metadata, "input_sha256":token, "source":"new_B2_forward", "source_condition":ref_name}
                    if ref_name is None:
                        novel.append((name,values))
                    else:
                        conditions[name].update(source="AVREPLAY-006",learnable_probs=old_fusion["conditions"][ref_name]["learnable_probs"])
                if novel:
                    x = torch.from_numpy(np.stack([v for _,v in novel])).to(self.device)
                    probs = self.fused(x, vision)[0].softmax(-1).tolist()
                    for (name,_), vector in zip(novel,probs,strict=True):
                        if not np.isfinite(vector).all():
                            raise ValueError(f"{sid} {name}: nonfinite fused probability")
                        conditions[name]["learnable_probs"] = vector
        for condition in conditions.values():
            condition["fixed_class_drop"] = clean_probs[idx] - condition["learnable_probs"][idx]
        return {"schema_version":1,"sample_id":sid,"split":receipt["split"],"actor":row["speaker"],
                "classes":self.classes,"fixed_class":self.classes[idx],"fixed_class_index":idx,
                "prepared_sha256":receipt["rebuilt_npz_sha256"],"b1_fusion_sha256":sha256(folder/"fusion.json"),
                "checkpoint_sha256":self.head_sha,"audio_checkpoint_sha256":self.audio_sha,
                "visual_checkpoint_sha256":self.visual_sha,"visual_output_sha256":old_fusion["stage1_artifacts_sha256"]["visual"],
                "selector_file_sha256":self.selector_file_sha,"device":self.device,"precision":"fp32",
                "gradient":gradient,"windows":windows,"numeric":numeric,"conditions":conditions}
