#!/usr/bin/env python3
"""復元誤差の計器が「歯を持っている」ことを、散文でなく repo の中で確かめる。

各変異 (実装を壊す / 配線を外す) を 1 つずつ入れて計器の試験を走らせ、**どの試験が
red になったか**を `scripts/metrics_mutation_record.tsv` と突き合わせる。

    scripts/metrics_mutations.py            記録と突き合わせる (既定、変異を全部走らせる)
    scripts/metrics_mutations.py --record   記録を書き直す (変異や試験を足した時だけ)
    scripts/metrics_mutations.py --list     変異の一覧を出すだけ (走らせない)
    scripts/metrics_mutations.py --verify-record
        記録の**形**だけを cargo なしで確かめる (全 push で走らせる用)

⚠️⚠️ `--verify-record` は「変異が今も red である」ことを確かめ**ない** 確かめるのは
記録が表と 1 対 1 に対応していて空でないことだけ 重い本体は path filter で絞るので、
**本体が走らなかった push を「変異は red」と読んではいけない** 走らなかったことは
「測り直していない」であって「通った」ではない

⚠️ 原本は**メモリに持って**書き戻し、sha256 で復元を照合する `git show HEAD:<file>` から
復元してはいけない: 同じ file の未 commit の変更を黙って捨てることになる。

⚠️ 「0 件比較して成功」を作らない: 変異が 0 件、試験が 0 本、記録が空、目印が 1 箇所で
ない、復元に失敗した、変異前が green でない、のいずれでも fail する。

⚠️ 生き残りは 2 通りに分けて扱う: 表の `expect` が `survived` の物は**宣言された穴**で、
理由を添えて記録に残す (黙って塞ぐより、書いてある穴の方が価値がある)。宣言していない
生き残りは fail。宣言した物が red になったら**記録が古い**ので、これも fail する。

⚠️ `cargo test` に試験名の filter を渡さない。`--test <名> --lib <filter>` の形は
filter が全 target に掛かるので、統合側が 0 本になって静かに歯を失う。
"""

from __future__ import annotations

import argparse
import hashlib
import os
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RECORD = ROOT / "scripts" / "metrics_mutation_record.tsv"
METRICS = "src/metrics.rs"

# 計器が走る 2 つの target。filter を渡さずに両方走らせ、件数を突き合わせる。
CARGO = [
    "cargo",
    "test",
    "--locked",
    "--no-fail-fast",
    "--lib",
    "--test",
    "round_trip_meter",
    "--no-default-features",
    "--features",
    "std",
]

# (識別子, 種別, 期待, 壊す物, 置換前, 置換後, その変異を load-bearing にしている見本)
MUTATIONS: list[tuple[str, str, str, str, str, str, str]] = [
    (
        "envelope-db-factor",
        "implementation",
        "red",
        "帯域の dB を 10*log10 でなく 20*log10 にする (電力を振幅として読む)",
        "let r_db = if r > 0.0 {\n            (10.0 * r.log10()).max(floor)",
        "let r_db = if r > 0.0 {\n            (20.0 * r.log10()).max(floor)",
        "電力 10 倍の対 同じ信号どうしでは 0 のままなので恒等式では見えない",
    ),
    (
        "rectangular-window",
        "implementation",
        "red",
        "Hann 窓を矩形窓にする",
        "(0.5 - 0.5 * phase.cos()) as f32",
        "(0.5 - 0.5 * phase.cos()).mul_add(0.0, 1.0) as f32",
        "定数の frame (閉形式が bin 0 = N/2、bin 1 = -N/4 を固定している)",
    ),
    (
        "cents-natural-log",
        "implementation",
        "red",
        "cent を底 2 でなく自然対数で計算する",
        "Some((1200.0 * (f64::from(f_test) / f64::from(f_ref)).log2()) as f32)",
        "Some((1200.0 * (f64::from(f_test) / f64::from(f_ref)).ln()) as f32)",
        "1 octave = 1200 cent を上下両方向で固定している対",
    ),
    (
        "harmonic-search-raw-power",
        "implementation",
        "red",
        "倍音探索を log でなく生の電力で採点する (強い formant 1 本が勝つ)",
        "score += log_at(k - 1).max(log_at(k)).max(log_at(k + 1));",
        "score += power[k - 1].max(power[k]).max(power[k + 1]);",
        "⚠️ 120 Hz の見本だけ 173 / 210 / 287.5 Hz は通る (700 Hz の formant が "
        "120 Hz の第 6 倍音に乗り、140 Hz の第 5 倍音とも一致するため)",
    ),
    (
        "zero-count-passes",
        "implementation",
        "red",
        "比較件数 0 を通過として扱う",
        '_ if got == 0 => (\n                    false,\n                    "compared nothing; a term that compared nothing did not pass".to_string(),\n                ),',
        '_ if got == 0 => (\n                    true,\n                    "compared nothing; a term that compared nothing did not pass".to_string(),\n                ),',
        "1 frame に満たない信号と、無音を codec の出力の代わりに入れた対照",
    ),
    (
        "gate-is-a-majority",
        "implementation",
        "red",
        "連言を項の多数決にする (1 項の不合格を他項の余裕が埋め合わせる)",
        "let pass = terms.iter().all(|t| t.pass);",
        "let pass = terms.iter().filter(|t| t.pass).count() * 2 > terms.len();",
        "10 項のうち 1 項だけが不可能な閾値を持つ報告 (9 項が通るので多数決は通る)",
    ),
    (
        "voicing-sides-collapsed",
        "implementation",
        "red",
        "有声・無声の母数を両方とも frame 数にする (誤り側の 2 つを 1 つの率に潰す)",
        "report.envelope_lsd_db = TermStat::from_values(&lsd);",
        "report.false_voiced.population = frames;\n    report.false_unvoiced.population = frames;\n    report.envelope_lsd_db = TermStat::from_values(&lsd);",
        "全 frame が有声の見本 (片側の母数が本当に空になる)",
    ),
    (
        "gate-drops-the-floor",
        "implementation",
        "red",
        "gate が下限を見ない (上限だけの片側に戻る)",
        "                    (None, Some(f)) => (v >= f, format!(\"{v:.4} against a floor of {f:.4}\")),",
        "                    (None, Some(f)) => (true, format!(\"{v:.4} against a floor of {f:.4}\")),",
        "frame 境界の段差が入力より一様に小さい復元 (上限だけなら通る)",
    ),
    (
        "constrained-always-true",
        "implementation",
        "red",
        "閾値の無い項も「縛られている」と報告する (measured_only が空になる)",
        "constrained: ceiling.is_some() || floor.is_some(),",
        "constrained: true,",
        "距離の閾値を 1 つも宣言していない gate の判定",
    ),
    (
        "envelope-ignores-test",
        "wiring",
        "red",
        "包絡の距離が test 側を読まない (参照を自分と比べる)",
        "    front.power_spectrum(test)?;\n    front.band_energies(&mut test_bands);",
        "    front.power_spectrum(reference)?;\n    front.band_energies(&mut test_bands);",
        "⚠️ 上限だけでは原理的に見えない形 (写しは任意の上限を通る) "
        "無音・雑音との分離が見本",
    ),
    (
        "f0-ignores-test",
        "wiring",
        "red",
        "F0 の推定が test 側でなく参照側の frame を読む",
        "let te = estimate_f0(&mut front, tf, config.f0_min, config.f0_max)?;",
        "let te = estimate_f0(&mut front, rf, config.f0_min, config.f0_max)?;",
        "参照が有声で復元が無声の対 (雑音を復元の代わりに入れた対照)",
    ),
    (
        "voicing-copies-reference",
        "wiring",
        "red",
        "復元側の有声判定を参照側から写す",
        "let tv = te.is_some_and(|e| e.harmonic_fraction > config.voicing_threshold);",
        "let tv = rv;",
        "参照が有声で復元が無声の対 両側が一致する見本では恒等",
    ),
    (
        "boundary-ignores-test",
        "wiring",
        "red",
        "frame 境界の段差が test 側でなく参照側を読む",
        "tb.push((test[b] - test[b - 1]).abs() / tm);",
        "tb.push((reference[b] - reference[b - 1]).abs() / rm);",
        "⚠️ 入力より一様に平らな復元 下限を入れて初めて red になる "
        "(上限だけの時期はこの変異が生き残っていた)",
    ),
    (
        "vuv-step-ignores-test",
        "wiring",
        "red",
        "有声無声境界の level 段差が復元を一切見ない (参照だけで恒等に 0 を返す)",
        "vuv.push(((t1 - t0) - (r1 - r0)).abs());",
        "let _ = (t0, t1);\n            vuv.push(((r1 - r0) - (r1 - r0)).abs());",
        "⚠️ **件数の assert だけでは原理的に見えない** 恒等に 0 を返す項は、"
        "0 に近いことを要求する厳密な assert も通る ⇒ **段差を持つ見本に対して "
        "0 でないことを要求する assert** が歯 (自分自身との比較で 0、codec に対して "
        "非 0、という 2 方向の対が必要)",
    ),
    (
        "vuv-step-ignores-reference",
        "wiring",
        "red",
        "有声無声境界の level 段差を、参照自身の段差と比べずに出す",
        "vuv.push(((t1 - t0) - (r1 - r0)).abs());",
        "let _ = (r0, r1);\n            vuv.push((t1 - t0).abs());",
        "⚠️ **段差を持つ見本でだけ red になる** 3 区間が同じ level の見本では "
        "参照の段差が 0 なので引き算が恒等になり、この変異は生き残る "
        "(無声区間を 1/4 の振幅にした見本と、自分自身との比較が 0 である assert が歯)",
    ),
]

FAILED = re.compile(r"^test (\S+) \.\.\. FAILED$", re.MULTILINE)


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def run_tests() -> tuple[int, int, set[str]]:
    """(走った数, 落ちた数, 落ちた試験の名前) を `test result:` 行から読む。"""
    proc = subprocess.run(
        CARGO, cwd=ROOT, capture_output=True, text=True, check=False,
        env={**os.environ, "CARGO_TERM_COLOR": "never"},
    )
    out = proc.stdout + proc.stderr
    passed = failed = 0
    for line in out.splitlines():
        if line.startswith("test result:"):
            parts = line.replace(";", "").split()
            passed += int(parts[parts.index("passed") - 1])
            failed += int(parts[parts.index("failed") - 1])
    if "error[" in out or "error: could not compile" in out:
        failed = max(failed, 1)
    return passed, failed, set(FAILED.findall(out))


def verify_record() -> int:
    """記録の形だけを確かめる (cargo を走らせない)。

    ⚠️ これは「変異が今も red である」ことの確認ではない 本体が走らなかった push で
    この検査だけが通っても、変異の状態については何も言えない。
    """
    if not RECORD.exists():
        print(f"metrics_mutations: {RECORD.relative_to(ROOT)} が無い", file=sys.stderr)
        return 1
    lines = [ln for ln in RECORD.read_text(encoding="utf-8").splitlines() if ln.strip()]
    if not lines or not lines[0].startswith("#"):
        print("metrics_mutations: 記録に見出し行が無い", file=sys.stderr)
        return 1
    rows = [ln.split("\t") for ln in lines[1:]]
    if not rows:
        print("metrics_mutations: 記録が空: 何も確かめていない", file=sys.stderr)
        return 1
    if len(rows) != len(MUTATIONS):
        print(
            f"metrics_mutations: 記録の行数 {len(rows)} が変異の数 {len(MUTATIONS)} と違う",
            file=sys.stderr,
        )
        return 1
    bad = 0
    for row, (ident, kind, expect, *_rest) in zip(rows, MUTATIONS):
        if len(row) != 4:
            print(f"metrics_mutations: 列が 4 でない行: {row}", file=sys.stderr)
            bad += 1
            continue
        got_ident, got_kind, got_verdict, got_red = row
        if got_ident != ident or got_kind != kind:
            print(
                f"metrics_mutations: 記録の {got_ident}/{got_kind} が表の {ident}/{kind} と違う",
                file=sys.stderr,
            )
            bad += 1
        if got_verdict != expect:
            print(
                f"metrics_mutations: {ident}: 記録は {got_verdict}、表の宣言は {expect}",
                file=sys.stderr,
            )
            bad += 1
        if got_verdict == "red" and got_red == "-":
            print(
                f"metrics_mutations: {ident}: red なのに red になった試験が 1 本も無い",
                file=sys.stderr,
            )
            bad += 1
    if bad:
        return 1
    print(
        f"metrics_mutations: 記録の形は正しい ({len(rows)} mutations, "
        f"{sum(1 for r in rows if r[2] == 'red')} red, "
        f"{sum(1 for r in rows if r[2] == 'survived')} declared survivor(s)) "
        "⚠️ 変異を走らせていないので、今も red かは確かめていない"
    )
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--record", action="store_true", help="記録を書き直す")
    ap.add_argument("--list", action="store_true", help="変異の一覧だけ出す")
    ap.add_argument(
        "--verify-record",
        action="store_true",
        help="記録の形だけを cargo なしで確かめる (変異は走らせない)",
    )
    args = ap.parse_args()

    if not MUTATIONS:
        print("metrics_mutations: 変異が 0 件: 何も確かめていない", file=sys.stderr)
        return 1

    if args.verify_record:
        return verify_record()

    if args.list:
        for ident, kind, expect, what, _, _, why in MUTATIONS:
            print(f"{ident}\t{kind}\t{expect}\t{what}\t{why}")
        return 0

    target = ROOT / METRICS
    original = target.read_text(encoding="utf-8")
    before = digest(target)

    base_passed, base_failed, _ = run_tests()
    print(f"baseline: {base_passed} passed, {base_failed} failed", flush=True)
    if base_failed or base_passed == 0:
        print(
            "metrics_mutations: 変異を入れる前が green でないか、試験が 0 本",
            file=sys.stderr,
        )
        return 1

    rows: list[tuple[str, str, str, str]] = []
    undeclared: list[str] = []
    stale: list[str] = []
    try:
        for ident, kind, expect, what, old, new, _why in MUTATIONS:
            if original.count(old) != 1:
                print(
                    f"metrics_mutations: {ident}: 目印が {original.count(old)} 箇所 (1 でない)",
                    file=sys.stderr,
                )
                return 1
            target.write_text(original.replace(old, new, 1), encoding="utf-8")
            passed, failed, red = run_tests()
            target.write_text(original, encoding="utf-8")
            if digest(target) != before:
                print(f"metrics_mutations: {ident}: 復元に失敗した", file=sys.stderr)
                return 1
            verdict = "red" if failed else "survived"
            if verdict == "survived" and expect != "survived":
                undeclared.append(ident)
            if verdict == "red" and expect == "survived":
                stale.append(ident)
            print(
                f"{verdict:9} {ident} ({what}) passed={passed} failed={failed} {sorted(red)}",
                flush=True,
            )
            rows.append((ident, kind, verdict, ",".join(sorted(red)) or "-"))
    finally:
        target.write_text(original, encoding="utf-8")

    lines = ["# mutation\tkind\tverdict\tthe tests that went red"]
    lines += ["\t".join(r) for r in rows]
    text = "\n".join(lines) + "\n"

    if args.record:
        RECORD.write_text(text, encoding="utf-8")
        print(f"metrics_mutations: wrote {RECORD.relative_to(ROOT)} ({len(rows)} mutations)")
        return 1 if undeclared or stale else 0

    if not RECORD.exists():
        print(
            f"metrics_mutations: {RECORD.relative_to(ROOT)} が無い (--record で作る)",
            file=sys.stderr,
        )
        return 1
    recorded = RECORD.read_text(encoding="utf-8")
    if recorded != text:
        print("metrics_mutations: 記録と実測が食い違う", file=sys.stderr)
        print("--- 記録 ---", file=sys.stderr)
        print(recorded, file=sys.stderr)
        print("--- 実測 ---", file=sys.stderr)
        print(text, file=sys.stderr)
        return 1
    if undeclared:
        print(f"metrics_mutations: 宣言していない生き残り: {undeclared}", file=sys.stderr)
        return 1
    if stale:
        print(
            f"metrics_mutations: 生き残ると宣言した変異が red になった (記録が古い): {stale}",
            file=sys.stderr,
        )
        return 1
    declared = [m[0] for m in MUTATIONS if m[2] == "survived"]
    print(
        f"metrics_mutations: {len(rows)} mutations, "
        f"{len(rows) - len(declared)} red, {len(declared)} declared survivor(s), "
        "matching the record"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
