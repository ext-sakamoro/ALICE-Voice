# Changelog

All notable changes to ALICE-Voice will be documented in this file.

## [Unreleased]

### Changed
- 依存: alice-text の要求を 4 にした (4.0.0 の Cargo.lock) 既定の feature を外し `codec` を明示する
- 依存: alice-text の要求を `>=3, <5` (既定の feature) にした 3.0.0 と 4.0.0 のどちらでも build できる (4.0.0 では既定の `codec` が圧縮の API を有効にする)
- CI: 試験の step を `cargo test --lib --tests` にした (以前は `--lib` だけで、`tests/integration_tests.rs` はどの workflow でも走っていなかった) preflight を作り直した
- CI: 公開文の検査 (`scripts/public_text.sh` / `.github/workflows/public-text.yml` / `scripts/test_public_text.py`) を ALICE-Audit の版にそろえ、検査器の pin を ALICE-Law a5824065 に上げた 枝の最初の push はその push が新しく公開する commit だけを読む
- Python の `emotion_encode` / `emotion_decode` は作り物の値 (常に "Neutral"、固定のピッチ、無音) を返す代わりに `NotImplementedError` を出す ALICE-Voice にはまだ感情の推定も合成も無い
- Python の `VoiceCodec` は未知の `quality` を黙って medium にせず `ValueError`、`sample_rate` 0 と空の音声は `ValueError`
- lock: alice-text を main の a43d216 に上げ (chrono を外し日時は alice-ephemeris の暦、保存する payload は同じ)、chrono が lock から消えた (RUSTSEC-2026-0543) 同じ更新で alice-det-math / alice-serial / alice-zip も main の commit に、alice-ephemeris が入る
- 依存: alice-text の要求を `"3"` にした (3.0.0、payload は alice-serial の bincode1 で byte は同じ、多言語表の map は順序付き) lock は alice-text 3.0.0 / alice-serial を main の commit に上げ (alice-zip と alice-det-math も main に)、bincode が lock から消えた この crate は 3.0.0 で build と試験が通る (`std,ml,codec,db,text`、73 件)
- 依存: alice-text の要求を `">=2.0.0, <4"` に広げる (ALICE-Text 3.0.0 への移行の橋、解決は 2 のまま) Text 3.0.0 は保存する payload を alice-serial の bincode1 で書き (byte は同じ)、多言語表の map を順序付きにする この crate は 3.0.0 で build と試験が通る (`std,ml,codec,db,text`、73 件)
- 依存: feature `db` の alice-db を 0.7 に (展開は上限付き、blob の圧縮値に長さを記録、config は non_exhaustive)、lock の alice-text を fd1cfc4 に (v1 の LZMA は宣言長と decoder の上限まで) この crate は config を struct literal で作らないので code の変更なし lock: alice-db f045d85、alice-zip 6c5fc8b、alice-det-math 6269efc、alice-serial 38f306c
- Cargo.lock: alice-db を main に取り直し、alice-db が前に rev で引いていた alice-serial も ALICE-Serial の main branch から (同じ commit 16b34eb) になった
- Cargo.lock を追跡する (git の branch で引く alice-* の commit を lock が決める) CI の試験は `--locked`
- 依存: `alice-ml` / `alice-codec` / `alice-text` を git の固定 rev から git の main (version 0.4 / 0.2 / 2) に、`alice-db` を crates.io の 0.5 から git の main (0.6) に替えた CI: bridge の試験 (`--features std,ml,codec,db,text`) と、Cargo.lock の alice-* が全部 git から来ること (path / registry 0 件、alice-det-math は高々 1 つ) の検査を足した
- CI: `scripts/feature_check.py` が optional feature ごとの clippy に加えて `cargo test --lib --features <名前>` を走らせ、最後に全 feature を同時に有効にした clippy (`--all-targets`) と test を走らせる 一緒に有効にできない feature は `.github/feature-check-apart.txt` に理由付きで書く (self-test 16 通り)

### Fixed

- `benches/codec_bench.rs` が ARM でしか無い `alice_voice::simd::arm` を引いており、x86_64 で bench が compile できなかった 全 target にある `alice_voice::simd` から引く
- `db` feature の試験: store を開けない時に何も確かめずに通っていた 開けなければ失敗し、書いた pitch / gain / voicing を範囲で読み戻して比べる 保存先は固定の `/tmp` でなく一時 dir

### Added
- 試験 `scripts/test_python_bindings.py`: `python` 拡張を実行中の python 用に debug で build して import し、登録した名前の export と version、codec の quality と rate の検査、200 Hz の純音のピッチ (5 % 以内)、parameter の往復、感情の関数が `NotImplementedError` を出すことを確かめる 8 本 (試験 0 本は失敗) `src/python.rs` の pyclass に `align_of <= 16` の compile 時 assert
- CI: `python` job (runner の python3 で `python` feature の clippy と上の試験、numpy は venv に入れる)
- `text` feature: `SpeechHints` / `VoiceMode` / `analyze_for_speech` / `compress_transcript` / `codec_config_from_hints` (ALICE-Text の `voice` feature から移した) transcript を ALICE-Text で圧縮した統計から codec の層 (例外率 0.3 未満で `Parametric`) と品質 (圧縮率 0.3 未満 `High` / 0.6 未満 `Medium` / それ以外 `Low`) を勧める 2 つの関数は同じ判定を共有する 試験: 境界の両側、音素数の切り上げ、2 つの関数の一致と圧縮した transcript の復元、品質ごとの codec の設定
- CI: `scripts/feature_check.py` が optional feature を 1 つずつ `cargo clippy --lib --features <名前> -- -D warnings` で build する (Cargo.toml の `[features]` から読む、その feature の code だけが出す警告 (捨てた `Result` など) も失敗にする、build した数が 0 なら失敗、self-test 11 通り) CI でまだ空の stub に対して build する feature は理由付きで `.github/feature-check-pending.txt` に書き、`PENDING` と出す 手元の preflight は実物の sibling で全 feature を build する (`scripts/preflight.local.sh`)

### Changed
- 依存: `alice-text` (feature `text`) を ALICE-Text の commit `ab5d154` (2.0.0) の git で取る path の sibling が無くなったので、CI で空の stub を作る `.github/make-stubs.py` と その step、`text` を保留にしていた `.github/feature-check-pending.txt`、手元だけで全 feature を build していた `scripts/preflight.local.sh` を削除した CI の feature ごとの build は `text` も実物で build する
- 依存: `alice-ml` を ALICE-ML の commit `d2ce77f` (0.4.0)、`alice-codec` を ALICE-Codec の commit `c96278e` (0.1.3) の git で取る (sibling の path でなくなり、CI でも実物を build する)
- CI: `--features db` だけを build していた step は feature ごとの build に含めた
- CI: 公開する文面の検査 (`Public text` workflow、`scripts/public_text.sh`) を追加 ALICE-Law の `scripts/public_text_check.py` を `.github/public-text-pin` の revision で取得し、SHA-256 が一致した時だけ使って、HEAD の全 tracked file (path と本文) と送った commit (message・追加行・追加 path) を読む 何も比較できなければ失敗する preflight でも走る

### Fixed
- `codec` feature: `codec_bridge` が alice-codec の `quantize_buffer` / `to_symbols` / `from_symbols` / `dequantize_buffer` の `Result` を捨てていた (どれもバッファの長さが等しいので起きないが、捨てずに理由を書いた `expect` にした)
- `text` feature: `compress_voice_transcript` / `decompress_voice_transcript` が `ALICEText::new()` を mode なしで呼んでいて `--features text` が compile できなかった (`EncodingMode::Pattern` を渡し、圧縮は `mut` の encoder で行う)
- `simd`: x86_64 など ARM 以外の target で `simd::scalar` が存在しない `arm` module を参照して compile できなかった問題を修正 (共通の整数演算 4 関数を `simd::common` へ移し両 backend から再 export)
- `simd`: scalar backend (ARM 以外) と 32-bit ARM の fallback の出力を aarch64 NEON と bit 一致させた 出力が変わるのは scalar の `q16_cosine_similarity_neon` (結果が 2^16 倍になっていた scale の誤りと整数平方根による差) と、scalar / 32-bit ARM の `q16_lpc_filter_neon` (order 4 以上で tap ごとに丸めていたため 1-2 LSB ずれていた) aarch64 の出力は変わらない (NEON の 64-bit 和の最後の加算を wrapping にしたが release build の値は同じで、debug build で overflow 時に panic しなくなる)

- `simd`: aarch64 の `q16_lpc_filter_neon` が order 33 以上で長さ 32 の stack 上の係数 buffer の範囲外を読み書きしていた問題を修正 (safe な公開 API から到達する範囲外書き込み) order 32 を超える場合は共通の定義で計算し、結果は他の order と同じ規則になる

### Changed
- Licence: `MIT OR Apache-2.0` → `LicenseRef-Proprietary`
- `db` feature: `alice-db` を sibling の path 依存 (`0.2.0-beta.1`) から crates.io の `0.5` に変更し、`alice-db/fs` を有効にする (`AliceDB::open` は alice-db 0.5 で `fs` feature 配下) `fs` が無いと `--features db` が compile できない

### Security
- serde_json を 1.0.157 へ (RUSTSEC-2026-0649 / 0650 / 0659、Cargo.lock、他の依存は動かしていない)
- serde / serde_core / serde_derive を 1.0.229 から 1.0.230 へ (1.0.229 が取り下げられた、Cargo.lock、他の依存は動かしていない)
- `pyo3` / `numpy` を 0.28 から 0.29 に更新 pyo3 0.28 の RUSTSEC-2026-0176 (`PyList` / `PyTuple` の iterator の `nth` / `nth_back` で範囲外を読む) と RUSTSEC-2026-0177 (`PyCFunction::new_closure` の closure に `Sync` 制約が無い) は 0.29 で修正済 この crate の `src/python.rs` はどちらの API も使っていないが、依存に脆弱な版を含めないために更新した `src/python.rs` の変更は無い

### Added
- CI: x86_64 と aarch64 の build / test job と、scalar と NEON の結果を bit 単位で比べる test
- `simd` の 4 kernel (mul_4x / dot / cosine / LPC) の出力を aarch64 NEON で記録した digest と照合する test (全 target で実行、x86_64 の scalar backend も固定する)
- `simd` の golden と scalar / NEON の比較に、Q16 の shift の直前の和の下位 16 bit が 0xFFFF になる入力を追加 (切り捨てを丸めに変えると結果が変わる入力、乱数入力では 2^-16 の確率でしか現れない) golden の digest を aarch64 NEON で再記録

## [0.1.1] - 2026-03-04

### Added
- `ffi` — 20 `extern "C"` FFI functions (VoiceCodec, ParametricParams, SpeakerEmbedding)
- Unity C# bindings (`bindings/unity/AliceVoice.cs`) — 20 DllImport + RAII classes
- UE5 C++ header (`bindings/ue5/AliceVoice.h`) — 20 extern C + RAII wrappers

### Fixed
- `cargo fmt` trailing whitespace in source files

## [0.1.0] - 2026-02-23

### Added
- `codec/lpc` — LPC analysis (Levinson-Durbin), zero-copy view, Q16.16 fixed-point, DPS
- `codec/formant` — Formant extraction from LPC roots
- `codec/pitch` — Pitch detection (autocorrelation + harmonic product spectrum)
- `layers/spectral` — L1 Spectral layer (FFT/DCT coefficients, 10-50x compression)
- `layers/parametric` — L2 Parametric layer (LPC + Formants + Pitch, 100-600x compression)
- `api` — `VoiceCodec` unified L1/L2 encoding and decoding
- `types` — `SpeakerEmbedding` (fixed-size, Copy), `VoiceActivity`, `VoiceFrameHeader`
- `simd` — SIMD utility helpers
- `python` — PyO3 + NumPy bindings (feature-gated: `python`)
- `ml_bridge` — ALICE-ML ternary inference integration (feature-gated: `ml`)
- `codec_bridge` — ALICE-Codec wavelet + rANS integration (feature-gated: `codec`)
- `db_bridge` — ALICE-DB voice metrics persistence (feature-gated: `db`)
- `text_bridge` — ALICE-Text transcript metadata (feature-gated: `text`)
- Feature flags: `std`, `python`, `ml`, `codec`, `db`, `text`, `no_std`
- 43 unit tests
