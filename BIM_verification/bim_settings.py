"""BIM 설정 비교 실험.

experiment.py와 같은 모델(results/model.pt), 같은 시험 사진 529장, 같은 측정 방식으로
BIM의 보폭(alpha)과 반복 횟수(steps)만 바꿔 가며 등급 하락과 처리 시간을 비교한다.

  1. team    : 팀 기본 설정. 보폭 eps/5, 5회 (experiment.py의 bim과 같아야 함)
  2. kurakin : Kurakin 등(2016) 원논문 설정. 보폭 1/255, 반복 min(eps+4, 1.25*eps)회
  3. steps   : eps=4/255에서 반복 횟수 1, 3, 10, 20회 (보폭 = eps/반복 횟수)

실행 순서: python prepare.py → results/model.pt 준비 → python bim_settings.py
결과는 results_bim_settings/ 에 저장된다.
"""

import argparse
import csv
import json
import platform
import random
import statistics
import sys
import time

import numpy as np
import torch
import torchvision

import experiment as ex
from prepare import CACHE, LABELS

OUT = ex.ROOT / "results_bim_settings"
EPS_LIST = (1, 2, 4, 8)
STEP_SWEEP = (1, 3, 10, 20)
SWEEP_EPS = 4
CUT_TOL = 1e-6  # 부동소수점 오차보다 큰 값만 '울타리에 잘림'으로 센다


def conditions():
    rows = []
    for e in EPS_LIST:
        rows.append(("team", e, e / 5, 5))
    for e in EPS_LIST:
        rows.append(("kurakin", e, 1.0, int(min(e + 4, 1.25 * e))))
    for n in STEP_SWEEP:
        rows.append(("steps", SWEEP_EPS, SWEEP_EPS / n, n))
    return rows


def bim_general(model, original, labels, eps, alpha, steps, stats=None):
    """experiment.bim과 같은 계산에 보폭과 반복 횟수만 인자로 받는다."""
    current = original
    lower, upper = (original - eps).clamp(0, 1), (original + eps).clamp(0, 1)
    for _ in range(steps):
        stepped = current + alpha * ex.gradient_sign(model, current, labels)
        if stats is not None:
            eps_only = torch.maximum(
                original - eps, torch.minimum(original + eps, stepped)
            )
            stats["cut"] += int(((eps_only - stepped).abs() > CUT_TOL).sum())
            stats["total"] += stepped.numel()
        current = torch.maximum(lower, torch.minimum(upper, stepped)).detach()
    return current


def run(model, rgb, y, eps, alpha, steps, stats=None, timed=True):
    device = rgb.device
    preds, duration = [], 0.0
    max_delta = torch.zeros((), device=device)
    low = torch.ones((), device=device)
    high = torch.zeros((), device=device)
    for original, labels in zip(rgb.split(ex.BATCH), y.split(ex.BATCH)):
        ex.synchronize(device)
        start = time.perf_counter()
        changed = bim_general(model, original, labels, eps, alpha, steps, stats)
        with torch.no_grad():
            pred = model(changed).argmax(1)
        ex.synchronize(device)
        duration += time.perf_counter() - start
        max_delta = torch.maximum(max_delta, (changed - original).abs().max())
        low = torch.minimum(low, changed.min())
        high = torch.maximum(high, changed.max())
        preds.append(pred)
    assert float(max_delta) <= eps + 2e-6 and float(low) >= 0 and float(high) <= 1
    return torch.cat(preds).cpu().numpy(), duration * 1000 / len(rgb), float(max_delta)


def main(repeats):
    OUT.mkdir(exist_ok=True)
    random.seed(ex.SEED)
    np.random.seed(ex.SEED)
    torch.manual_seed(ex.SEED)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    rows = json.loads((CACHE / "manifest.json").read_text(encoding="utf-8"))
    pixels = (
        torch.from_numpy(np.load(CACHE / "pixels.npy"))
        .permute(0, 3, 1, 2)
        .contiguous()
        .to(device)
    )
    y = torch.tensor([LABELS.index(r["label"]) for r in rows], device=device)
    test = torch.tensor(
        [i for i, r in enumerate(rows) if r["included"] and r["split"] == "test"],
        device=device,
    )
    model = ex.DamageNet(pretrained=False).to(device)
    ckpt = torch.load(ex.OUT / "model.pt", map_location=device, weights_only=True)
    model.load_state_dict(ckpt["weights"])
    model.eval().requires_grad_(False)

    rgb = ex.inputs(pixels, test)
    labels = y[test]
    actual = labels.cpu().numpy()
    clean = ex.predict(model, pixels, test)
    eligible = (actual == 2) & (clean == 2)
    assert eligible.any()
    ids = test.cpu().tolist()
    detailed = [
        {"image_id": rows[i]["image_id"], "true": int(a), "clean": int(p)}
        for i, a, p in zip(ids, actual, clean)
    ]

    # 측정 전 워밍업 (experiment.py와 같은 방식)
    for n in [ex.BATCH, len(test) % ex.BATCH or ex.BATCH]:
        with torch.enable_grad():
            _ = bim_general(model, rgb[:n], labels[:n], 1 / 255, 1 / 255, 1)

    summary = []
    for setting, e, a, n in conditions():
        eps = e / 255
        # team/steps는 experiment.bim과 같은 연산 순서(eps / 반복 횟수)로 계산해 결과가 비트 단위로 같게 한다
        alpha = eps / n if setting in ("team", "steps") else a / 255
        times = []
        stats = {"cut": 0, "total": 0}
        if repeats == 0:
            # 빠른 모드: 한 번만 실행하고 시간은 기록하지 않는다 (CPU 등 시간 비교가 무의미한 환경용)
            first, _, linf = run(model, rgb, labels, eps, alpha, n, stats=stats)
            times = [float("nan")]
        else:
            for repeat in range(repeats):
                pred, ms, delta = run(model, rgb, labels, eps, alpha, n)
                times.append(ms)
                if repeat == 0:
                    first, linf = pred.copy(), delta
                else:
                    assert np.array_equal(first, pred)
            pred, _, _ = run(model, rgb, labels, eps, alpha, n, stats=stats)
            assert np.array_equal(first, pred)
        key = f"{setting}_e{e}_s{n}"
        for row, value in zip(detailed, first):
            row[key] = int(value)
        none, mild, severe = np.bincount(first[eligible], minlength=3).tolist()
        result = {
            "setting": setting,
            "eps_over_255": e,
            "alpha_over_255": round(a, 4),
            "steps": n,
            "total_step_over_eps": round(a * n / e, 3),
            "eligible": int(eligible.sum()),
            "to_little_none": none,
            "to_mild": mild,
            "stayed_severe": severe,
            "downgraded": none + mild,
            "downgraded_pct": 100 * (none + mild) / eligible.sum(),
            "ms_per_image": statistics.median(times),
            "measured_linf": linf,
            "eps_cut_pct": 100 * stats["cut"] / max(1, stats["total"]),
            "all_test_macro_f1": ex.scores(actual, first)["macro_f1"],
        }
        summary.append(result)
        print(
            f"{setting:8s} eps={e}/255 alpha={a:.3g}/255 steps={n:2d} | "
            f"downgraded {none + mild}/{int(eligible.sum())} "
            f"(mild {mild}, little/no {none}) | {result['ms_per_image']:.3f} ms/img | "
            f"eps-cut {result['eps_cut_pct']:.2f}%",
            flush=True,
        )

    # 팀 기본 설정이 기존 results/predictions.csv의 bim 열과 같은지 확인
    check = {}
    old_path = ex.OUT / "predictions.csv"
    if old_path.exists():
        with old_path.open(encoding="utf-8-sig", newline="") as f:
            old = {r["image_id"]: r for r in csv.DictReader(f)}
        for e in EPS_LIST:
            same = sum(
                1
                for r in detailed
                if r["image_id"] in old
                and int(old[r["image_id"]][f"bim_{e}"]) == r[f"team_e{e}_s5"]
            )
            check[f"bim_{e}"] = f"{same}/{len(detailed)}"
        print("team setting vs results/predictions.csv:", check, flush=True)

    ex.OUT = OUT  # save_json / save_csv가 새 폴더에 쓰도록
    ex.save_csv("conditions.csv", summary)
    ex.save_csv("predictions.csv", detailed)
    ex.save_json(
        "summary.json",
        {
            "device": torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU",
            "torch": str(torch.__version__),
            "torchvision": str(torchvision.__version__),
            "python": sys.version.split()[0],
            "system": platform.system(),
            "checkpoint_epoch": ckpt.get("epoch"),
            "eligible": int(eligible.sum()),
            "conditions": [list(c) for c in conditions()],
            "team_vs_original_bim": check,
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--repeats",
        type=int,
        default=3,
        help="시간 측정 반복 횟수 (기본 3, experiment.py와 같음). 0이면 시간 측정 없이 한 번만 실행",
    )
    main(parser.parse_args().repeats)
