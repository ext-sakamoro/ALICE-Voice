//! Runs the reconstruction-error meter over the parametric round trip and
//! prints every term with its comparison count.
//!
//! This lives in `tests/` rather than in `examples/` for two reasons. The CI
//! and the preflight both run `cargo test --lib --tests`, which does not build
//! an example, so a meter placed in `examples/` would stop being compiled the
//! moment it broke. And an integration test is a separate crate, so calling the
//! meter from here is also the check that its types can be built from outside
//! `alice-voice` at all.
//!
//! Run it on its own with the numbers shown:
//!
//! ```text
//! cargo test --locked --test round_trip_meter --no-default-features --features std -- --nocapture
//! ```

use alice_voice::metrics::{
    boundaries_from_voicing, cents, probe, rms_db, round_trip_report, FidelityGate, FrameLayout,
    RoundTripConfig, RoundTripReport, Separation,
};

const SR: u32 = 16_000;
/// The codec's own frame length at 16 kHz: `voice_to_params` uses 64 ms.
const FRAME: usize = 1024;
const HOP: usize = FRAME / 2;
/// Twenty frames by construction.
const FRAMES: usize = 20;
const LEN: usize = FRAME + HOP * (FRAMES - 1);
/// The probe's pitch. 16000/210 is 76.19 samples, deliberately not a whole
/// number, so that any quantisation of the period in the synthesis shows up.
const F0: f32 = 210.0;
const PROBE_RMS: f32 = 0.2;

fn print_report(name: &str, r: &RoundTripReport) {
    println!("--- {name} ---");
    println!("  frames compared                     {}", r.frames);
    println!(
        "  envelope band LSD (dB)              n={:<4} mean {:>9.3}  max {:>9.3}",
        r.envelope_lsd_db.count, r.envelope_lsd_db.mean, r.envelope_lsd_db.max
    );
    println!(
        "  F0 error, signed (cents)            n={:<4} mean {:>9.2}  rms {:>9.2}",
        r.f0_cent.count, r.f0_cent.mean, r.f0_cent.rms
    );
    println!(
        "  F0 error, absolute (cents)          n={:<4} mean {:>9.2}  max {:>9.2}",
        r.f0_cent_abs.count, r.f0_cent_abs.mean, r.f0_cent_abs.max
    );
    println!(
        "  voiced frames                       reference {}, reconstruction {}",
        r.ref_voiced, r.test_voiced
    );
    println!(
        "  false voiced                        {}/{} = {}",
        r.false_voiced.wrong,
        r.false_voiced.population,
        r.false_voiced
            .rate()
            .map_or_else(|| "no population".to_string(), |v| format!("{v:.4}"))
    );
    println!(
        "  false unvoiced                      {}/{} = {}",
        r.false_unvoiced.wrong,
        r.false_unvoiced.population,
        r.false_unvoiced
            .rate()
            .map_or_else(|| "no population".to_string(), |v| format!("{v:.4}"))
    );
    println!(
        "  frame-boundary step, reconstruction n={:<4} mean {:>9.3}  max {:>9.3} (multiples of its own median step)",
        r.boundary_step_test.count, r.boundary_step_test.mean, r.boundary_step_test.max
    );
    println!(
        "  frame-boundary step, reference      n={:<4} mean {:>9.3}  max {:>9.3}",
        r.boundary_step_ref.count, r.boundary_step_ref.mean, r.boundary_step_ref.max
    );
    println!(
        "  voiced/unvoiced level step (dB)     n={:<4} mean {:>9.3}  max {:>9.3}",
        r.vuv_step_db.count, r.vuv_step_db.mean, r.vuv_step_db.max
    );
}

fn print_gate(name: &str, gate: &FidelityGate, r: &RoundTripReport) {
    let outcome = gate.check(r);
    println!("--- gate: {name} ---");
    for t in &outcome.terms {
        println!(
            "  [{}] {:<30} n={:<4} {}",
            if t.pass { "pass" } else { "FAIL" },
            t.term,
            t.count,
            t.note
        );
    }
    println!(
        "  conjunction: {}{}",
        if outcome.pass { "pass" } else { "FAIL" },
        if outcome.pass {
            String::new()
        } else {
            format!(" (failing terms: {:?})", outcome.failures())
        }
    );
}

/// The whole meter over a stationary voiced probe, with the counts asserted
/// against the numbers the frame layout gives.
#[test]
fn voiced_probe_round_trip() {
    let config = RoundTripConfig::on_codec_layout(FrameLayout::new(FRAME, HOP), SR).unwrap();
    let reference = probe::voiced(SR, LEN, F0, PROBE_RMS);

    let params = alice_voice::voice_to_params(&reference, SR).expect("analysis");
    let decoded = alice_voice::params_to_voice(&params, SR);

    println!();
    println!(
        "probe: {LEN} samples at {SR} Hz, F0 {F0} Hz (period {:.4} samples), rms {PROBE_RMS}",
        f64::from(SR) / f64::from(F0)
    );
    println!(
        "codec: {} analysis frames, {} samples decoded, reference rms {:.2} dB, decoded rms {:.2} dB",
        params.len(),
        decoded.len(),
        rms_db(&reference).unwrap(),
        rms_db(&decoded).unwrap_or(f32::NEG_INFINITY)
    );

    let report = round_trip_report(&reference, &decoded, &config, &[]).unwrap();
    print_report("codec output against the probe", &report);

    // Counts, against what the layout gives rather than against zero.
    assert_eq!(params.len(), FRAMES, "the codec analysed every frame");
    assert_eq!(decoded.len(), LEN, "overlap-add returns the same length");
    assert_eq!(report.frames, FRAMES);
    assert_eq!(report.envelope_lsd_db.count, FRAMES);
    assert_eq!(report.boundary_step_test.count, FRAMES - 1);
    assert_eq!(report.boundary_step_ref.count, FRAMES - 1);
    assert_eq!(
        report.false_voiced.population + report.false_unvoiced.population,
        FRAMES
    );
    assert_eq!(
        report.ref_voiced, FRAMES,
        "the probe is periodic in every frame, so the reference must read voiced throughout; \
         it read {} of {FRAMES}",
        report.ref_voiced
    );

    // A pitch error can only be read where both sides are voiced, so the
    // count is the derived quantity here, not a bound.
    let expected_f0_count = FRAMES - report.false_unvoiced.wrong;
    assert_eq!(
        report.f0_cent.count, expected_f0_count,
        "the pitch term must compare every frame voiced on both sides"
    );

    // What the frame layout and the probe fix, and nothing more.
    let gate = FidelityGate::new().expecting_counts(
        Some(FRAMES),
        Some(expected_f0_count),
        Some(FRAMES - 1),
        // This probe is voiced throughout, so it has no voiced/unvoiced
        // boundary to measure. Declaring zero is how that is said out loud;
        // leaving it undeclared would fail, as it must.
        Some(0),
    );
    print_gate(
        "counts only; no distance threshold is derived yet",
        &gate,
        &report,
    );
    assert!(
        gate.check(&report).pass,
        "the counts are what the layout gives"
    );

    println!("  per-frame F0 (Hz), reference then reconstruction:");
    for i in 0..FRAMES {
        println!(
            "    frame {i:>2}  ref {:>8.2} (periodicity {:.3})   test {:>8.2} (periodicity {:.3}){}",
            report.ref_f0[i],
            report.ref_periodicity[i],
            report.test_f0[i],
            report.test_periodicity[i],
            match (report.ref_f0[i], report.test_f0[i]) {
                (r, t) if r > 0.0 && t > 0.0 => {
                    cents(t, r).map_or_else(String::new, |c| format!("   {c:+8.1} cents"))
                }
                _ => String::new(),
            }
        );
    }
}

/// Silence and noise put in place of the codec's output, on every term that has
/// a direction. A near-silent reconstruction scores well on several distance
/// measures, so the terms are only usable once they tell these apart.
#[test]
fn silence_and_noise_do_not_pass_for_the_codec() {
    let config = RoundTripConfig::on_codec_layout(FrameLayout::new(FRAME, HOP), SR).unwrap();
    let reference = probe::voiced(SR, LEN, F0, PROBE_RMS);

    let params = alice_voice::voice_to_params(&reference, SR).expect("analysis");
    let decoded = alice_voice::params_to_voice(&params, SR);

    let r_codec = round_trip_report(&reference, &decoded, &config, &[]).unwrap();
    let r_silence = round_trip_report(&reference, &probe::silence(LEN), &config, &[]).unwrap();
    let r_noise = round_trip_report(
        &reference,
        &probe::unvoiced(SR, LEN, 9_001, PROBE_RMS),
        &config,
        &[],
    )
    .unwrap();

    println!();
    for (name, r) in [
        ("codec", &r_codec),
        ("silence", &r_silence),
        ("noise only", &r_noise),
    ] {
        assert_eq!(
            r.envelope_lsd_db.count, FRAMES,
            "the {name} arm must compare every frame"
        );
        println!(
            "{name:<12} envelope {:>8.3} dB   voiced frames {:>2}/{FRAMES}   false unvoiced {}/{}   F0 comparisons {}",
            r.envelope_lsd_db.mean,
            r.test_voiced,
            r.false_unvoiced.wrong,
            r.false_unvoiced.population,
            r.f0_cent.count
        );
    }

    let envelope = Separation::new(
        r_codec.envelope_lsd_db.mean,
        r_silence.envelope_lsd_db.mean,
        r_noise.envelope_lsd_db.mean,
    );
    println!(
        "envelope separation: codec {:.3} < silence {:.3} and < noise {:.3} dB -> {}",
        envelope.codec,
        envelope.silence,
        envelope.noise,
        envelope.separates()
    );
    assert!(
        envelope.separates(),
        "the envelope term does not separate the codec from a degenerate output"
    );

    // Silence carries no pitch and no voicing at all. That is the separation
    // on those two terms, and it is why a count of zero has to fail: a gate
    // reading only "mean cents" would see silence as flawless.
    assert_eq!(r_silence.f0_cent.count, 0);
    assert_eq!(r_silence.test_voiced, 0);
    let silence_gate = FidelityGate::new().with_max_f0_cent_rms(1e9);
    let outcome = silence_gate.check(&r_silence);
    assert!(
        !outcome.pass,
        "silence must not pass a gate, however loose the limit"
    );
    println!("silence against a 1e9-cent limit: {:?}", outcome.failures());

    // Noise mistakes the voicing of every frame; the codec does not.
    println!(
        "false-unvoiced frames: codec {}, noise {}",
        r_codec.false_unvoiced.wrong, r_noise.false_unvoiced.wrong
    );
    assert!(r_noise.false_unvoiced.wrong > r_codec.false_unvoiced.wrong);
}

/// The level step across a voiced/unvoiced boundary, next to the step the
/// excitation's own normalisation predicts in closed form.
#[test]
fn voiced_unvoiced_boundary_level_step() {
    let config = RoundTripConfig::on_codec_layout(FrameLayout::new(FRAME, HOP), SR).unwrap();

    // Segment joins are placed on frame starts: with 50 % overlap exactly one
    // frame straddles each join, and the frames either side of it are pure.
    const SEG: usize = HOP * 7;
    let (reference, joins) = probe::voiced_unvoiced_voiced(SR, SEG, F0, PROBE_RMS);
    let frames = 1 + (reference.len() - FRAME) / HOP;
    // The straddling frame at each join, derived from the layout.
    let mixed: Vec<usize> = joins.iter().map(|&s| s / HOP - 1).collect();
    assert_eq!(mixed, vec![6, 13], "the joins land where the layout says");

    let params = alice_voice::voice_to_params(&reference, SR).expect("analysis");
    let decoded = alice_voice::params_to_voice(&params, SR);
    let report = round_trip_report(&reference, &decoded, &config, &mixed).unwrap();

    println!();
    println!(
        "voiced/unvoiced/voiced probe: 3 x {SEG} samples, all at rms {PROBE_RMS}, {frames} frames"
    );
    print_report("codec output against the probe", &report);

    assert_eq!(report.vuv_step_db.count, mixed.len(), "both joins measured");

    // The two excitations are normalised differently: a unit pulse train of
    // period p has mean square 1/p, uniform noise on [-1, 1) has 1/3, and the
    // synthesis multiplies both by the same gain. The step that follows from
    // that alone is a closed form.
    let period = f64::from(SR) / f64::from(F0);
    let excitation_step_db = 10.0 * (period / 3.0).log10();
    let gain_voiced = params[5].lpc.gain;
    let gain_unvoiced = params[9].lpc.gain;
    let gain_step_db = 20.0 * f64::from(gain_unvoiced / gain_voiced).log10();
    println!("  closed form for the excitation normalisation:");
    println!("    period {period:.4} samples -> 10*log10(period/3) = {excitation_step_db:+.2} dB");
    println!(
        "    frame 5 gain {gain_voiced:.4} (voiced), frame 9 gain {gain_unvoiced:.4} (unvoiced) \
         -> {gain_step_db:+.2} dB"
    );
    println!(
        "    sum {:+.2} dB; this omits the vocal-tract filter's own gain, which differs between \
         the two segments and is not derived here",
        excitation_step_db + gain_step_db
    );

    // The undiluted step, between the last wholly voiced frame and the first
    // wholly unvoiced one, which the overlapping frames at the join average
    // away.
    let pure_voiced = 5usize;
    let pure_unvoiced = 7usize;
    let step = |levels: &[Option<f32>]| {
        levels[pure_unvoiced].and_then(|a| levels[pure_voiced].map(|b| a - b))
    };
    println!(
        "  level of frame {pure_voiced} to frame {pure_unvoiced} (both wholly inside a segment): \
         reference {:+.2} dB, reconstruction {:+.2} dB",
        step(&report.ref_level_db).unwrap(),
        step(&report.test_level_db).unwrap()
    );

    // The reference's own voicing changes where the probe does, which is the
    // check that the supplied boundaries are the real ones.
    let ref_voicing: Vec<bool> = report.ref_f0.iter().map(|&f| f > 0.0).collect();
    let found = boundaries_from_voicing(&ref_voicing);
    println!("  reference voicing changes at frame boundaries {found:?} (supplied {mixed:?})");
    assert!(
        !found.is_empty(),
        "the reference's own voicing must change somewhere in a voiced/unvoiced probe"
    );
}

/// A count of zero passes only where zero was declared. This is the one hole in
/// "zero comparisons fail", and it is a hole a reader can see: it is written in
/// the gate, not defaulted.
#[test]
fn a_declared_zero_count_is_the_only_zero_that_passes() {
    let config = RoundTripConfig::on_codec_layout(FrameLayout::new(FRAME, HOP), SR).unwrap();
    let reference = probe::voiced(SR, LEN, F0, PROBE_RMS);
    let params = alice_voice::voice_to_params(&reference, SR).expect("analysis");
    let decoded = alice_voice::params_to_voice(&params, SR);
    let report = round_trip_report(&reference, &decoded, &config, &[]).unwrap();
    assert_eq!(report.vuv_step_db.count, 0, "no boundary was supplied");

    let undeclared = FidelityGate::new();
    assert!(
        undeclared.check(&report).failures().contains(&"count/vuv"),
        "an undeclared count of zero must fail"
    );

    let declared = FidelityGate::new().expecting_counts(None, None, None, Some(0));
    assert!(
        !declared.check(&report).failures().contains(&"count/vuv"),
        "a declared count of zero is the probe saying it does not exercise the term"
    );

    let wrong = FidelityGate::new().expecting_counts(None, None, None, Some(2));
    assert!(
        wrong.check(&report).failures().contains(&"count/vuv"),
        "a count of zero against an expectation of two must fail"
    );
}
