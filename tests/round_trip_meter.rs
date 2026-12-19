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
    let (reference, joins) = probe::voiced_unvoiced_voiced(SR, SEG, F0, PROBE_RMS, PROBE_RMS);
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

/// The level-step term measures the reconstruction's step **against the step
/// the reference itself makes**, and this is the test that says so.
///
/// ⚠️ The equal-level probe cannot say it. There the reference's own step is
/// zero, so subtracting it is an identity and a meter that forgot the
/// subtraction reads exactly the same number. The sample that makes the
/// subtraction observable is a probe whose own segments differ in level, and
/// the assertion that pins it is exact rather than a tolerance: comparing a
/// signal with itself, the excess over the reference's own step is identically
/// zero, whatever that step is.
#[test]
fn the_level_step_term_is_measured_against_the_reference_not_the_output() {
    let config = RoundTripConfig::on_codec_layout(FrameLayout::new(FRAME, HOP), SR).unwrap();
    const SEG: usize = HOP * 7;
    // The unvoiced segment is a quarter of the amplitude of the voiced ones,
    // so the probe itself steps by 20*log10(1/4) = -12.04 dB at each join.
    const UNVOICED_RMS: f32 = PROBE_RMS / 4.0;
    let (reference, joins) = probe::voiced_unvoiced_voiced(SR, SEG, F0, PROBE_RMS, UNVOICED_RMS);
    let mixed: Vec<usize> = joins.iter().map(|&s| s / HOP - 1).collect();

    println!();
    let self_report = round_trip_report(&reference, &reference, &config, &mixed).unwrap();
    assert_eq!(
        self_report.vuv_step_db.count,
        mixed.len(),
        "both joins measured"
    );
    let own_step = self_report.ref_level_db[7].unwrap() - self_report.ref_level_db[5].unwrap();
    println!(
        "the probe's own level step across the first join is {own_step:+.2} dB          (frames 5 to 7, both wholly inside a segment)"
    );
    assert!(
        own_step < -6.0,
        "the probe must make a real level step of its own, or the subtraction this test is          about is an identity and the test proves nothing; it stepped {own_step:+.2} dB"
    );
    println!(
        "compared with itself, the excess over that step is max {:.6} dB over {} boundaries",
        self_report.vuv_step_db.max, self_report.vuv_step_db.count
    );
    assert!(
        self_report.vuv_step_db.max < 1e-4,
        "a signal compared with itself has no excess level step at any boundary, whatever the          signal's own step is; it read {:.6} dB",
        self_report.vuv_step_db.max
    );

    // And the term still reads the codec's own contribution on this probe.
    //
    // ⚠️ This magnitude is asserted, not only printed. Without it the pair of
    // assertions above is satisfied by a term that reads the reference alone
    // and returns identically zero: the exactness assertion asks for near-zero,
    // so a term that is always zero passes it, and a count says nothing about a
    // value. Asserting zero and asserting non-zero on two different inputs is
    // what makes "it looked at the reconstruction" checkable at all.
    let params = alice_voice::voice_to_params(&reference, SR).expect("analysis");
    let decoded = alice_voice::params_to_voice(&params, SR);
    let report = round_trip_report(&reference, &decoded, &config, &mixed).unwrap();
    println!(
        "against the codec on the same probe: excess level step n={} mean {:.3} max {:.3} dB",
        report.vuv_step_db.count, report.vuv_step_db.mean, report.vuv_step_db.max
    );
    assert_eq!(report.vuv_step_db.count, mixed.len());
    assert!(
        report.vuv_step_db.max > 1.0,
        "this codec normalises the voiced and the unvoiced excitation differently, so its \
         excess level step at a voiced/unvoiced boundary is decibels, not a rounding error; \
         a term reading identically zero here never looked at the reconstruction. It read \
         {:.6} dB",
        report.vuv_step_db.max
    );
}

/// The frame-boundary term is bounded on both sides, and the floor is the one
/// that catches this codec.
///
/// The floor is not a number anyone chose: it is the quietest frame boundary
/// the *input* produces, measured at the same sample positions. A
/// reconstruction flatter than that is flatter than the input ever is.
#[test]
fn the_frame_boundary_floor_catches_what_a_ceiling_cannot() {
    let config = RoundTripConfig::on_codec_layout(FrameLayout::new(FRAME, HOP), SR).unwrap();
    let reference = probe::voiced(SR, LEN, F0, PROBE_RMS);
    let params = alice_voice::voice_to_params(&reference, SR).expect("analysis");
    let decoded = alice_voice::params_to_voice(&params, SR);
    let report = round_trip_report(&reference, &decoded, &config, &[]).unwrap();

    println!();
    println!(
        "frame-boundary step ratio over {} boundaries:\n  reference      min {:.4} mean {:.4} max {:.4}\n  reconstruction min {:.4} mean {:.4} max {:.4}",
        report.boundary_step_test.count,
        report.boundary_step_ref.min,
        report.boundary_step_ref.mean,
        report.boundary_step_ref.max,
        report.boundary_step_test.min,
        report.boundary_step_test.mean,
        report.boundary_step_test.max,
    );

    // The floor goes on the mean, not on the smallest ratio. The smallest is
    // not usable as a floor: a frame boundary can land on a stationary point of
    // the waveform by coincidence of phase, so the clean input's own smallest
    // ratio runs *below* the defective reconstruction's. This assertion is what
    // records that, so the choice of statistic is not just a comment.
    assert!(
        report.boundary_step_ref.min < report.boundary_step_test.min,
        "the input's smallest boundary ratio ({:.4}) is expected to run below the \
         reconstruction's ({:.4}), which is why the floor is not placed on the smallest",
        report.boundary_step_ref.min,
        report.boundary_step_test.min
    );

    // The floor is the centre the construction fixes rather than a number
    // anyone chose: each signal's boundary steps are divided by that same
    // signal's median interior step, so a signal whose boundaries are not
    // special has a mean ratio near one.
    let floor = 1.0f32;
    let ceiling = report.boundary_step_ref.max;
    assert!(
        report.boundary_step_ref.mean >= floor,
        "the input itself must clear the floor the construction centres on, or it is the floor \
         that is wrong and not the reconstruction; the input read {:.4}",
        report.boundary_step_ref.mean
    );
    println!(
        "floor from the construction: {floor:.4} (the input reads {:.4}, the reconstruction {:.4}); ceiling from the input: {ceiling:.4}",
        report.boundary_step_ref.mean, report.boundary_step_test.mean
    );

    // A ceiling alone passes. That is the whole point.
    let ceiling_only = FidelityGate::new()
        .expecting_counts(None, None, None, Some(0))
        .with_max_boundary_step_ratio(ceiling);
    let one_sided = ceiling_only.check(&report);
    println!(
        "with a ceiling only: {} (failures {:?})",
        if one_sided.pass { "pass" } else { "FAIL" },
        one_sided.failures()
    );
    assert!(
        one_sided.pass,
        "a ceiling alone passes this reconstruction, which is why the floor is needed"
    );

    // Adding the floor catches it.
    let two_sided = ceiling_only.with_min_boundary_step_ratio(floor);
    let outcome = two_sided.check(&report);
    println!(
        "with both sides: {} (failures {:?})",
        if outcome.pass { "pass" } else { "FAIL" },
        outcome.failures()
    );
    assert!(
        !outcome.pass,
        "the reconstruction is systematically flatter at its frame boundaries than a signal \
         without frame structure is, so a two-sided bound must fail it"
    );
    assert!(outcome.failures().contains(&"boundary/step_ratio_mean"));
    assert!(
        !outcome.failures().contains(&"boundary/step_ratio_max"),
        "and it is the floor that catches it, not the ceiling"
    );
}

/// An honest summary has to be as cheap to print as a flattering one.
#[test]
fn measured_only_is_the_dual_of_failures() {
    let config = RoundTripConfig::on_codec_layout(FrameLayout::new(FRAME, HOP), SR).unwrap();
    let reference = probe::voiced(SR, LEN, F0, PROBE_RMS);
    let params = alice_voice::voice_to_params(&reference, SR).expect("analysis");
    let decoded = alice_voice::params_to_voice(&params, SR);
    let report = round_trip_report(&reference, &decoded, &config, &[]).unwrap();

    let counts_only = FidelityGate::new().expecting_counts(
        Some(FRAMES),
        Some(report.f0_cent.count),
        Some(FRAMES - 1),
        Some(0),
    );
    let outcome = counts_only.check(&report);
    println!();
    println!(
        "verdict        {}",
        if outcome.pass { "pass" } else { "FAIL" }
    );
    println!("failures       {:?}", outcome.failures());
    println!("checked        {:?}", outcome.checked());
    println!("measured only  {:?}", outcome.measured_only());

    assert!(outcome.pass, "the counts are what the layout gives");
    assert!(outcome.failures().is_empty());
    // Every distance term passed without anything bounding it, and the summary
    // has to be able to say so.
    assert_eq!(
        outcome.measured_only(),
        vec![
            "envelope/lsd_db_mean",
            "f0/cent_rms",
            "voicing/false_voiced_rate",
            "voicing/false_unvoiced_rate",
            "boundary/step_ratio_max",
            "boundary/step_ratio_mean",
            "vuv/level_step_db_max",
        ],
        "a verdict of pass with seven unbounded terms must be visible as such"
    );
    assert_eq!(
        outcome.checked(),
        vec!["count/envelope", "count/f0", "count/boundary", "count/vuv"],
        "only the counts were actually checked"
    );
    assert_eq!(
        outcome.measured_only().len() + outcome.checked().len() + outcome.failures().len(),
        outcome.terms.len(),
        "every term is in exactly one of the three lists"
    );
}
