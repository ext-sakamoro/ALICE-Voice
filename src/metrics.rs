//! Reconstruction-error instruments for the parametric round trip.
//!
//! The codec has a reference available at measurement time (the input signal),
//! so every quantity here is a distance between an input and its
//! reconstruction.
//!
//! # Why these terms and not a generic metric list
//!
//! The parametric layer's known weaknesses concentrate at two places: the frame
//! boundary, because the synthesis filter and the de-emphasis each start from
//! rest once per frame, and the voiced/unvoiced boundary, because the pulse
//! train and the noise excitation are normalised differently. A frame-averaged
//! spectral distance erases both. The terms are therefore chosen per weakness:
//!
//! | Term | What it is sensitive to |
//! |------|-------------------------|
//! | [`RoundTripReport::envelope_lsd_db`] | the spectral envelope, averaged over a frame |
//! | [`RoundTripReport::f0_cent`] | the pitch, including any quantisation of the period |
//! | [`RoundTripReport::false_voiced`] / [`RoundTripReport::false_unvoiced`] | the two sides of the binary voicing decision, counted apart |
//! | [`RoundTripReport::boundary_step_test`] | the step across a frame boundary, against the input's own steps |
//! | [`RoundTripReport::vuv_step_db`] | the level step across a voiced/unvoiced boundary |
//!
//! # Rules this module follows
//!
//! - **The gate is conjunctive.** [`FidelityGate::check`] requires every term
//!   with a threshold to clear that threshold on its own. Terms are never
//!   summed or weighted into one score, because a weighted sum lets one term's
//!   failure be paid for by another term's margin.
//! - **Every term carries its comparison count** ([`TermStat::count`]), and a
//!   count of zero fails. A term that compared nothing is not a term that
//!   passed. Where the expected count is known it is compared as a number, not
//!   as "more than zero".
//! - **The estimators are independent of the codec's own analysis.** F0 and
//!   periodicity are read off the spectrum (a frequency-domain family), not
//!   from [`crate::codec::pitch::PitchDetector`] (a time-lag family), and the
//!   envelope comes from band-smoothed periodograms, not from
//!   [`crate::codec::lpc::LpcAnalyzer`]. An error shared by the thing measured
//!   and the thing measuring it cancels and cannot be seen.
//! - **An identity test is not enough.** Every scale here is pinned against a
//!   closed form whose factor does *not* sit on both sides: the transform of a
//!   constant through a periodic Hann window (exactly `N/2` at bin 0 and
//!   `-N/4` at bin 1), an octave being exactly 1200 cents, a doubling of
//!   amplitude being exactly `20*log10(2)` dB, and a tenfold power being
//!   exactly 10 dB of band distortion.
//! - **A threshold that has not been derived is left undeclared.** `None` in
//!   [`FidelityGate`] means measured and printed but not gated.
//!
//! # Units
//!
//! Decibels here are power decibels: `10*log10(power)`, equivalently
//! `20*log10(amplitude)`. Cents are `1200*log2(ratio)`.

use crate::types::{VoiceError, VoiceResult};
use serde::{Deserialize, Serialize};

// =============================================================================
// Declared constants
// =============================================================================

/// Number of triangular mel bands used for the envelope distance.
pub const ENVELOPE_BANDS: usize = 20;

/// Lowest edge of the band set, in Hz.
pub const ENVELOPE_LOW_HZ: f32 = 50.0;

/// Harmonics counted by the periodicity statistic.
pub const HARMONICS_COUNTED: usize = 8;

/// Periodicity above which a frame is called voiced.
///
/// This is a decision boundary, not a tolerance. It is only valid while it lies
/// strictly between the periodicity a fully periodic probe reaches and the
/// periodicity noise reaches; the test
/// `periodicity_separates_a_periodic_probe_from_noise` measures both anchors,
/// re-derives the boundary with [`decision_boundary`], and fails if this
/// constant has drifted outside them.
pub const VOICING_DECISION: f32 = 0.5;

/// Declared dynamic range for the envelope distance, in decibels.
///
/// A band more than this far below the loudest band of the *reference* frame is
/// read as sitting at that floor on both sides, which keeps a silent
/// reconstruction from producing an unbounded distortion while still leaving it
/// far from a working one. This number is a declared convention; it is not
/// derived from anything, and no envelope threshold is declared on top of it.
pub const ENVELOPE_FLOOR_DB: f32 = 60.0;

// =============================================================================
// Scalar conversions (each pinned by a closed form in the tests)
// =============================================================================

/// Interval between two frequencies in cents, 1200 to the octave.
///
/// `None` unless both frequencies are strictly positive.
#[must_use]
pub fn cents(f_test: f32, f_ref: f32) -> Option<f32> {
    if f_test > 0.0 && f_ref > 0.0 {
        Some((1200.0 * (f64::from(f_test) / f64::from(f_ref)).log2()) as f32)
    } else {
        None
    }
}

/// Root-mean-square level of a block, in power decibels.
///
/// `None` for an empty or all-zero block, so that "no level at all" stays
/// distinguishable from "a level of 0 dB".
#[must_use]
pub fn rms_db(x: &[f32]) -> Option<f32> {
    if x.is_empty() {
        return None;
    }
    let sum: f64 = x.iter().map(|&v| f64::from(v) * f64::from(v)).sum();
    if sum <= 0.0 {
        return None;
    }
    let rms = (sum / x.len() as f64).sqrt();
    Some((20.0 * rms.log10()) as f32)
}

/// Median of a signal's absolute first difference.
///
/// This is the scale a frame-boundary step is measured against: the step the
/// signal takes from one sample to the next when nothing is wrong. `None` when
/// the signal is too short or does not move at all.
#[must_use]
pub fn median_abs_step(x: &[f32]) -> Option<f32> {
    if x.len() < 2 {
        return None;
    }
    let mut d: Vec<f32> = x.windows(2).map(|w| (w[1] - w[0]).abs()).collect();
    d.sort_by(f32::total_cmp);
    let m = d[d.len() / 2];
    if m > 0.0 {
        Some(m)
    } else {
        None
    }
}

/// Place a decision boundary between two measured anchors.
///
/// `periodic_min` is the lowest periodicity a periodic probe reached and
/// `noise_max` the highest noise reached. The boundary is their geometric mean,
/// which only means anything when the two are actually apart: `None` says they
/// are not, and that no boundary may be placed between them.
#[must_use]
pub fn decision_boundary(periodic_min: f32, noise_max: f32) -> Option<f32> {
    if periodic_min > noise_max && noise_max > 0.0 {
        Some((f64::from(periodic_min) * f64::from(noise_max)).sqrt() as f32)
    } else {
        None
    }
}

/// Share of a counted band that the harmonic bins occupy when the signal has no
/// periodicity at all.
///
/// Three bins are counted per harmonic (a peak and its two neighbours), so a
/// signal whose energy is spread evenly over a band of `band_bins` bins puts
/// `3*harmonics/band_bins` of it on the harmonics. This is the floor the
/// periodicity statistic is read against.
#[must_use]
pub fn noise_harmonic_fraction(harmonics: usize, band_bins: usize) -> f32 {
    if band_bins == 0 {
        1.0
    } else {
        (3 * harmonics) as f32 / band_bins as f32
    }
}

// =============================================================================
// Frame layout
// =============================================================================

/// How a signal is cut into analysis frames.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct FrameLayout {
    /// Frame length in samples.
    pub frame_size: usize,
    /// Advance between consecutive frames in samples.
    pub hop: usize,
}

impl FrameLayout {
    /// A layout of `frame_size` samples advancing by `hop`.
    #[must_use]
    pub const fn new(frame_size: usize, hop: usize) -> Self {
        Self { frame_size, hop }
    }

    /// Number of complete frames in a signal of `n` samples.
    #[must_use]
    pub const fn frame_count(&self, n: usize) -> usize {
        if n < self.frame_size || self.hop == 0 {
            0
        } else {
            1 + (n - self.frame_size) / self.hop
        }
    }

    /// First sample index of frame `i`.
    #[must_use]
    pub const fn frame_start(&self, i: usize) -> usize {
        i * self.hop
    }
}

// =============================================================================
// Per-term statistics
// =============================================================================

/// The distribution of one term over its comparisons.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct TermStat {
    /// Number of comparisons actually made.
    pub count: usize,
    /// Arithmetic mean of the values.
    pub mean: f32,
    /// Root mean square of the values.
    pub rms: f32,
    /// Largest value.
    pub max: f32,
    /// Smallest value.
    pub min: f32,
}

impl TermStat {
    /// Summarise a set of per-comparison values.
    #[must_use]
    pub fn from_values(values: &[f32]) -> Self {
        if values.is_empty() {
            return Self::default();
        }
        let n = values.len();
        let sum: f64 = values.iter().map(|&v| f64::from(v)).sum();
        let sq: f64 = values.iter().map(|&v| f64::from(v) * f64::from(v)).sum();
        Self {
            count: n,
            mean: (sum / n as f64) as f32,
            rms: (sq / n as f64).sqrt() as f32,
            max: values.iter().copied().fold(f32::NEG_INFINITY, f32::max),
            min: values.iter().copied().fold(f32::INFINITY, f32::min),
        }
    }
}

/// One side of a two-sided error count.
///
/// The two sides of a voicing error are different failures with different
/// causes; a single number cannot say which of them happened.
#[derive(Debug, Clone, Copy, Default, Serialize, Deserialize)]
pub struct SideStat {
    /// Frames on this side of the reference decision (the denominator).
    pub population: usize,
    /// Frames of that population the reconstruction got wrong (the numerator).
    pub wrong: usize,
}

impl SideStat {
    /// Error rate on this side, or `None` when the population is empty.
    ///
    /// An empty population means the probe never exercised this side. That is a
    /// property of the probe, not a rate of zero.
    #[must_use]
    pub fn rate(&self) -> Option<f32> {
        if self.population == 0 {
            None
        } else {
            Some(self.wrong as f32 / self.population as f32)
        }
    }
}

// =============================================================================
// Spectral front end
// =============================================================================

/// Frequency in mel, in the `2595*log10(1 + f/700)` form.
fn hz_to_mel(f: f64) -> f64 {
    2595.0 * (1.0 + f / 700.0).log10()
}

/// Inverse of [`hz_to_mel`].
fn mel_to_hz(m: f64) -> f64 {
    700.0 * (10f64.powf(m / 2595.0) - 1.0)
}

/// Windowed periodogram and the quantities read off it.
///
/// Holds the window, the twiddle tables and the band weights so that a long
/// signal is analysed without reallocating per frame.
#[derive(Debug, Clone)]
pub struct SpectralFrontEnd {
    n: usize,
    sample_rate: u32,
    /// Periodic Hann window; its sum over `n` points is exactly `n/2`.
    window: Vec<f32>,
    cos_table: Vec<f64>,
    sin_table: Vec<f64>,
    /// Per band: the first bin, then the weight of each bin from there up.
    bands: Vec<(usize, Vec<f32>)>,
    scratch: Vec<f64>,
    power: Vec<f64>,
}

impl SpectralFrontEnd {
    /// Build a front end for frames of `n` samples at `sample_rate`.
    ///
    /// # Errors
    ///
    /// Returns [`VoiceError::BufferTooSmall`] if `n` is under four samples,
    /// which cannot carry a band set, or [`VoiceError::InvalidSampleRate`] for
    /// a rate of zero.
    pub fn new(n: usize, sample_rate: u32) -> VoiceResult<Self> {
        if n < 4 {
            return Err(VoiceError::BufferTooSmall { need: 4, got: n });
        }
        if sample_rate == 0 {
            return Err(VoiceError::InvalidSampleRate(sample_rate));
        }
        let window: Vec<f32> = (0..n)
            .map(|j| {
                let phase = 2.0 * std::f64::consts::PI * j as f64 / n as f64;
                (0.5 - 0.5 * phase.cos()) as f32
            })
            .collect();
        let cos_table: Vec<f64> = (0..n)
            .map(|j| (2.0 * std::f64::consts::PI * j as f64 / n as f64).cos())
            .collect();
        let sin_table: Vec<f64> = (0..n)
            .map(|j| (2.0 * std::f64::consts::PI * j as f64 / n as f64).sin())
            .collect();

        let half = n / 2;
        let bin_hz = f64::from(sample_rate) / n as f64;
        let mel_lo = hz_to_mel(f64::from(ENVELOPE_LOW_HZ));
        let mel_hi = hz_to_mel(f64::from(sample_rate) / 2.0);
        let edges: Vec<f64> = (0..=ENVELOPE_BANDS + 1)
            .map(|i| {
                let m = (mel_hi - mel_lo).mul_add(i as f64 / (ENVELOPE_BANDS + 1) as f64, mel_lo);
                mel_to_hz(m) / bin_hz
            })
            .collect();

        let mut bands = Vec::with_capacity(ENVELOPE_BANDS);
        for b in 0..ENVELOPE_BANDS {
            let (lo, mid, hi) = (edges[b], edges[b + 1], edges[b + 2]);
            let lo_bin = lo.floor().max(0.0) as usize;
            let hi_bin = (hi.ceil() as usize).min(half);
            let mut weights = Vec::new();
            for k in lo_bin..=hi_bin {
                let x = k as f64;
                let w = if x <= mid {
                    (x - lo) / (mid - lo)
                } else {
                    (hi - x) / (hi - mid)
                };
                weights.push(w.clamp(0.0, 1.0) as f32);
            }
            bands.push((lo_bin, weights));
        }

        Ok(Self {
            n,
            sample_rate,
            window,
            cos_table,
            sin_table,
            bands,
            scratch: vec![0.0; n],
            power: vec![0.0; half + 1],
        })
    }

    /// Frame length this front end expects.
    #[must_use]
    pub const fn frame_len(&self) -> usize {
        self.n
    }

    /// Width of one bin, in Hz.
    #[must_use]
    pub fn bin_hz(&self) -> f64 {
        f64::from(self.sample_rate) / self.n as f64
    }

    /// Periodogram of a frame over bins `0..=n/2`, through a Hann window.
    ///
    /// The transform is unnormalised: a constant signal of value `c` gives
    /// `(c*n/2)^2` at bin 0 and `(c*n/4)^2` at bin 1. That is the closed form
    /// the scale test pins, and it is a scale the measure cannot hide, because
    /// the window and the transform appear on only one side of it.
    ///
    /// # Errors
    ///
    /// Returns [`VoiceError::BufferTooSmall`] if the frame is not exactly
    /// [`Self::frame_len`] samples.
    pub fn power_spectrum(&mut self, frame: &[f32]) -> VoiceResult<&[f64]> {
        if frame.len() != self.n {
            return Err(VoiceError::BufferTooSmall {
                need: self.n,
                got: frame.len(),
            });
        }
        for (dst, (&s, &w)) in self
            .scratch
            .iter_mut()
            .zip(frame.iter().zip(self.window.iter()))
        {
            *dst = f64::from(s) * f64::from(w);
        }
        for k in 0..self.power.len() {
            let mut re = 0.0f64;
            let mut im = 0.0f64;
            for j in 0..self.n {
                let v = self.scratch[j];
                let idx = (k * j) % self.n;
                re += v * self.cos_table[idx];
                im -= v * self.sin_table[idx];
            }
            self.power[k] = re.mul_add(re, im * im);
        }
        Ok(&self.power)
    }

    /// Band energies of the periodogram currently held.
    fn band_energies(&self, out: &mut Vec<f64>) {
        out.clear();
        for (lo, weights) in &self.bands {
            let mut acc = 0.0f64;
            for (i, &w) in weights.iter().enumerate() {
                let k = lo + i;
                if k < self.power.len() {
                    acc += f64::from(w) * self.power[k];
                }
            }
            out.push(acc);
        }
    }
}

// =============================================================================
// Envelope distance
// =============================================================================

/// Band-smoothed log-spectral distortion between two frames, in decibels.
///
/// Both frames go through the same front end; band energies are converted with
/// `10*log10` and compared band by band, and the result is the root mean square
/// of the differences. `floor_db` is the declared dynamic range described at
/// [`ENVELOPE_FLOOR_DB`].
///
/// `None` when the reference frame carries no energy in any band, because then
/// there is nothing for the reconstruction to be a distortion from.
///
/// # Errors
///
/// Returns [`VoiceError::BufferTooSmall`] if either frame does not match the
/// front end's frame length.
pub fn envelope_lsd_db(
    front: &mut SpectralFrontEnd,
    reference: &[f32],
    test: &[f32],
    floor_db: f32,
) -> VoiceResult<Option<f32>> {
    let mut ref_bands = Vec::with_capacity(ENVELOPE_BANDS);
    let mut test_bands = Vec::with_capacity(ENVELOPE_BANDS);
    front.power_spectrum(reference)?;
    front.band_energies(&mut ref_bands);
    front.power_spectrum(test)?;
    front.band_energies(&mut test_bands);

    let peak = ref_bands.iter().copied().fold(0.0f64, f64::max);
    if peak <= 0.0 {
        return Ok(None);
    }
    let floor = 10.0f64.mul_add(peak.log10(), -f64::from(floor_db));

    let mut acc = 0.0f64;
    for (&r, &t) in ref_bands.iter().zip(test_bands.iter()) {
        let r_db = if r > 0.0 {
            (10.0 * r.log10()).max(floor)
        } else {
            floor
        };
        let t_db = if t > 0.0 {
            (10.0 * t.log10()).max(floor)
        } else {
            floor
        };
        let d = r_db - t_db;
        acc += d * d;
    }
    Ok(Some((acc / ENVELOPE_BANDS as f64).sqrt() as f32))
}

// =============================================================================
// Pitch and periodicity, read off the spectrum
// =============================================================================

/// What the spectral estimator reads from one frame.
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct F0Estimate {
    /// Fundamental frequency in Hz.
    pub f0_hz: f32,
    /// Share of the counted band's energy carried by the harmonics of `f0_hz`.
    ///
    /// For a signal with no periodicity this tends to
    /// [`noise_harmonic_fraction`].
    pub harmonic_fraction: f32,
    /// Harmonics that went into the least-squares fit of `f0_hz`.
    pub harmonics_fitted: usize,
    /// Bins in the counted band, the denominator of `harmonic_fraction`.
    pub band_bins: usize,
}

/// Refine the frequency of a spectral peak at bin `k` by fitting a parabola
/// through the log powers of `k` and its two neighbours.
///
/// Returns the frequency in Hz. The log is taken first because a Gaussian-like
/// main lobe is a parabola in the log domain, which is what makes the fit place
/// the peak to a fraction of a bin.
fn refine_peak_hz(power: &[f64], k: usize, bin_hz: f64) -> f64 {
    let l0 = power[k - 1].max(1e-300).log10();
    let l1 = power[k].max(1e-300).log10();
    let l2 = power[k + 1].max(1e-300).log10();
    let denom = 2.0f64.mul_add(-l1, l0 + l2);
    let delta = if denom.abs() > 1e-12 {
        (0.5 * (l0 - l2) / denom).clamp(-0.5, 0.5)
    } else {
        0.0
    };
    (k as f64 + delta) * bin_hz
}

/// Estimate F0 and periodicity from a frame's spectrum.
///
/// All of it is in the frequency domain, which makes it a different family from
/// the time-lag estimator the codec itself uses:
///
/// 1. A harmonic search on the bin grid scores each candidate by the **sum of
///    log powers** at its first few harmonics. The log matters: a sum of raw
///    powers is won by whichever candidate happens to have one multiple landing
///    on the strongest formant, so a 120 Hz voice with a 700 Hz formant reads
///    as 140 Hz on its fifth harmonic. A sum of logs is a product of powers and
///    requires every counted harmonic to be present.
/// 2. The grid estimate is then sharpened by a least-squares fit over the
///    refined positions of the harmonics, `f0 = sum(h*f_h) / sum(h*h)`, in two
///    passes. The first pass uses only the harmonics whose predicted bin is
///    certain to be within one bin of the true one: a grid estimate is off by
///    at most half a bin, a search window is one bin wide, so `h` up to 3 is
///    safe. The second pass, starting from an estimate good to a fraction of a
///    bin, can use them all. A harmonic whose refined peak is nearer to a
///    neighbouring harmonic than to its own is dropped.
/// 3. Periodicity is the share of the counted band carried by those harmonics.
///
/// Fitting high harmonics and dividing down divides the absolute error down
/// with it, which is what makes a cent-level reading possible from a bin grid
/// tens of hertz wide.
///
/// `None` for a frame with no energy, or one whose band is too narrow to count.
///
/// # Errors
///
/// Returns [`VoiceError::BufferTooSmall`] if the frame does not match the front
/// end's frame length.
pub fn estimate_f0(
    front: &mut SpectralFrontEnd,
    frame: &[f32],
    f0_min: f32,
    f0_max: f32,
) -> VoiceResult<Option<F0Estimate>> {
    let bin_hz = front.bin_hz();
    let power = front.power_spectrum(frame)?.to_vec();
    let half = power.len() - 1;
    let peak_power = power.iter().copied().fold(0.0f64, f64::max);
    if peak_power <= 0.0 {
        return Ok(None);
    }
    // A floor 120 dB under the frame's strongest bin, so that an absent
    // harmonic contributes a large negative term instead of minus infinity.
    let log_floor = (peak_power * 1e-12).log10();
    let log_at = |k: usize| power[k].max(peak_power * 1e-12).log10().max(log_floor);

    // 1. Harmonic search on the bin grid, on log powers.
    let kf_lo = ((f64::from(f0_min) / bin_hz).ceil() as usize).max(1);
    let kf_hi = ((f64::from(f0_max) / bin_hz).floor() as usize).min(half / 2);
    if kf_lo > kf_hi {
        return Ok(None);
    }
    let mut best_kf = kf_lo;
    let mut best_score = f64::NEG_INFINITY;
    for kf in kf_lo..=kf_hi {
        let mut score = 0.0f64;
        let mut counted = 0usize;
        for h in 1..=5usize {
            let k = h * kf;
            if k + 1 > half {
                break;
            }
            score += log_at(k - 1).max(log_at(k)).max(log_at(k + 1));
            counted += 1;
        }
        if counted == 0 {
            continue;
        }
        let score = score / counted as f64;
        if score > best_score {
            best_score = score;
            best_kf = kf;
        }
    }
    let mut f0 = best_kf as f64 * bin_hz;

    // 2. Two least-squares passes over the refined harmonic positions.
    let mut fitted = 0usize;
    for &h_max in &[3usize, HARMONICS_COUNTED] {
        let mut num = 0.0f64;
        let mut den = 0.0f64;
        let mut used = 0usize;
        for h in 1..=h_max {
            let predicted = h as f64 * f0;
            let kp = (predicted / bin_hz).round() as usize;
            if kp < 1 || kp + 1 > half {
                break;
            }
            // Local maximum within one bin of the prediction.
            let mut kk = kp;
            for k in [kp - 1, kp + 1] {
                if power[k] > power[kk] {
                    kk = k;
                }
            }
            if kk < 1 || kk + 1 > half || power[kk] <= 0.0 {
                continue;
            }
            let f_h = refine_peak_hz(&power, kk, bin_hz);
            // Drop a peak that is nearer to a neighbouring harmonic than to
            // this one: it is not the harmonic that was being looked for.
            if (f_h - predicted).abs() >= 0.5 * f0 {
                continue;
            }
            num += h as f64 * f_h;
            den += (h * h) as f64;
            used += 1;
        }
        if den > 0.0 {
            f0 = num / den;
            fitted = used;
        }
    }
    if f0 <= 0.0 || fitted == 0 {
        return Ok(None);
    }

    // 4. Periodicity: the share of the counted band carried by the harmonics.
    let band_hi_hz = (HARMONICS_COUNTED as f64 + 0.5) * f0;
    let band_hi_bin = ((band_hi_hz / bin_hz).round() as usize).min(half);
    if band_hi_bin < 3 {
        return Ok(None);
    }
    let band_total: f64 = power[..=band_hi_bin].iter().sum();
    if band_total <= 0.0 {
        return Ok(None);
    }
    let mut harmonic_sum = 0.0f64;
    for hh in 1..=HARMONICS_COUNTED {
        let k = ((hh as f64 * f0) / bin_hz).round() as usize;
        if k == 0 || k + 1 > band_hi_bin {
            break;
        }
        harmonic_sum += power[k - 1] + power[k] + power[k + 1];
    }

    Ok(Some(F0Estimate {
        f0_hz: f0 as f32,
        harmonic_fraction: (harmonic_sum / band_total) as f32,
        harmonics_fitted: fitted,
        band_bins: band_hi_bin + 1,
    }))
}

// =============================================================================
// Settings
// =============================================================================

/// Settings one round trip is measured under.
///
/// Built with [`RoundTripConfig::try_new`] or with the documented preset
/// [`RoundTripConfig::on_codec_layout`]. The fields stay readable so a caller
/// can print what it measured under, and [`RoundTripConfig::validate`] is
/// applied by [`round_trip_report`] before anything is measured, so an
/// inconsistent setting fails rather than quietly producing a degenerate
/// report.
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct RoundTripConfig {
    /// How both signals are cut into frames.
    pub layout: FrameLayout,
    /// Sample rate of both signals, in Hz.
    pub sample_rate: u32,
    /// Lowest F0 the estimator will consider, in Hz.
    pub f0_min: f32,
    /// Highest F0 the estimator will consider, in Hz.
    pub f0_max: f32,
    /// Periodicity above which a frame is called voiced; see
    /// [`VOICING_DECISION`].
    pub voicing_threshold: f32,
    /// Declared dynamic range for the envelope distance; see
    /// [`ENVELOPE_FLOOR_DB`].
    pub lsd_floor_db: f32,
}

impl RoundTripConfig {
    /// Settings with every value given.
    ///
    /// # Errors
    ///
    /// Returns [`VoiceError::InvalidSampleRate`] or
    /// [`VoiceError::BufferTooSmall`] for a layout or rate that cannot be
    /// analysed, [`VoiceError::PitchError`] for an F0 range or a voicing
    /// boundary that is not usable, and [`VoiceError::LpcError`] for a
    /// non-positive dynamic range.
    pub fn try_new(
        layout: FrameLayout,
        sample_rate: u32,
        f0_min: f32,
        f0_max: f32,
        voicing_threshold: f32,
        lsd_floor_db: f32,
    ) -> VoiceResult<Self> {
        let cfg = Self {
            layout,
            sample_rate,
            f0_min,
            f0_max,
            voicing_threshold,
            lsd_floor_db,
        };
        cfg.validate()?;
        Ok(cfg)
    }

    /// Settings for a signal analysed on the codec's own frame layout, with
    /// this module's declared constants and a 60-500 Hz search, which is the
    /// span [`crate::codec::pitch::PitchDetector`] itself uses.
    ///
    /// # Errors
    ///
    /// As [`RoundTripConfig::try_new`].
    pub fn on_codec_layout(layout: FrameLayout, sample_rate: u32) -> VoiceResult<Self> {
        Self::try_new(
            layout,
            sample_rate,
            60.0,
            500.0,
            VOICING_DECISION,
            ENVELOPE_FLOOR_DB,
        )
    }

    /// Check the settings are usable together.
    ///
    /// # Errors
    ///
    /// As [`RoundTripConfig::try_new`].
    pub fn validate(&self) -> VoiceResult<()> {
        if self.sample_rate == 0 {
            return Err(VoiceError::InvalidSampleRate(self.sample_rate));
        }
        if self.layout.frame_size < 4 || self.layout.hop == 0 {
            return Err(VoiceError::BufferTooSmall {
                need: 4,
                got: self.layout.frame_size,
            });
        }
        if !(self.f0_min > 0.0 && self.f0_max > self.f0_min) {
            return Err(VoiceError::PitchError(format!(
                "F0 range {} to {} Hz is not an interval",
                self.f0_min, self.f0_max
            )));
        }
        if self.f0_max * 2.0 > self.sample_rate as f32 {
            return Err(VoiceError::PitchError(format!(
                "F0 maximum {} Hz is not below the Nyquist frequency of {} Hz",
                self.f0_max,
                self.sample_rate as f32 / 2.0
            )));
        }
        if !(self.voicing_threshold > 0.0 && self.voicing_threshold < 1.0) {
            return Err(VoiceError::PitchError(format!(
                "voicing boundary {} is not a share between 0 and 1",
                self.voicing_threshold
            )));
        }
        if self.lsd_floor_db <= 0.0 {
            return Err(VoiceError::LpcError(format!(
                "dynamic range {} dB is not positive",
                self.lsd_floor_db
            )));
        }
        Ok(())
    }
}

// =============================================================================
// The report
// =============================================================================

/// Everything one round trip measured, term by term.
///
/// Produced by [`round_trip_report`]; nothing outside this crate builds one.
#[derive(Debug, Clone, Default)]
pub struct RoundTripReport {
    /// Frames both signals had in common.
    pub frames: usize,
    /// Band-smoothed log-spectral distortion per frame, in decibels.
    pub envelope_lsd_db: TermStat,
    /// Signed pitch error in cents, over frames voiced on both sides.
    pub f0_cent: TermStat,
    /// Absolute pitch error in cents, over the same frames.
    pub f0_cent_abs: TermStat,
    /// Frames the reference called voiced.
    pub ref_voiced: usize,
    /// Frames the reconstruction called voiced.
    pub test_voiced: usize,
    /// Reference-unvoiced frames the reconstruction called voiced.
    pub false_voiced: SideStat,
    /// Reference-voiced frames the reconstruction called unvoiced.
    pub false_unvoiced: SideStat,
    /// Step across each frame boundary in the reconstruction, as a multiple of
    /// that signal's own median sample-to-sample step.
    pub boundary_step_test: TermStat,
    /// The same quantity on the reference, at the same sample positions.
    pub boundary_step_ref: TermStat,
    /// Level step across each supplied voiced/unvoiced boundary, in decibels,
    /// in excess of the step the reference makes at that same boundary.
    pub vuv_step_db: TermStat,
    /// Per-frame F0 of the reference in Hz, zero where unvoiced.
    pub ref_f0: Vec<f32>,
    /// Per-frame F0 of the reconstruction in Hz, zero where unvoiced.
    pub test_f0: Vec<f32>,
    /// Per-frame periodicity of the reference.
    pub ref_periodicity: Vec<f32>,
    /// Per-frame periodicity of the reconstruction.
    pub test_periodicity: Vec<f32>,
    /// Per-frame level of the reference in decibels, `None` where silent.
    pub ref_level_db: Vec<Option<f32>>,
    /// Per-frame level of the reconstruction in decibels, `None` where silent.
    pub test_level_db: Vec<Option<f32>>,
}

/// Measure one round trip.
///
/// `vuv_boundaries` names the frame indices `i` at which the probe is known to
/// change between voiced and unvoiced between frame `i` and frame `i + 1`. For
/// a synthetic probe these come from how the probe was built; for a recorded
/// signal take them from the reference's own decisions with
/// [`boundaries_from_voicing`].
///
/// # Errors
///
/// Returns whatever [`RoundTripConfig::validate`] rejects.
pub fn round_trip_report(
    reference: &[f32],
    test: &[f32],
    config: &RoundTripConfig,
    vuv_boundaries: &[usize],
) -> VoiceResult<RoundTripReport> {
    config.validate()?;

    let common = reference.len().min(test.len());
    let frames = config.layout.frame_count(common);
    let mut report = RoundTripReport {
        frames,
        ..RoundTripReport::default()
    };
    if frames == 0 {
        return Ok(report);
    }

    let mut front = SpectralFrontEnd::new(config.layout.frame_size, config.sample_rate)?;

    let mut lsd = Vec::with_capacity(frames);
    let mut cent = Vec::new();
    let mut cent_abs = Vec::new();
    let mut ref_voicing = Vec::with_capacity(frames);
    let mut test_voicing = Vec::with_capacity(frames);

    for i in 0..frames {
        let s = config.layout.frame_start(i);
        let e = s + config.layout.frame_size;
        let rf = &reference[s..e];
        let tf = &test[s..e];

        if let Some(d) = envelope_lsd_db(&mut front, rf, tf, config.lsd_floor_db)? {
            lsd.push(d);
        }

        let re = estimate_f0(&mut front, rf, config.f0_min, config.f0_max)?;
        let te = estimate_f0(&mut front, tf, config.f0_min, config.f0_max)?;
        let rv = re.is_some_and(|e| e.harmonic_fraction > config.voicing_threshold);
        let tv = te.is_some_and(|e| e.harmonic_fraction > config.voicing_threshold);

        report
            .ref_f0
            .push(if rv { re.map_or(0.0, |e| e.f0_hz) } else { 0.0 });
        report
            .test_f0
            .push(if tv { te.map_or(0.0, |e| e.f0_hz) } else { 0.0 });
        report
            .ref_periodicity
            .push(re.map_or(0.0, |e| e.harmonic_fraction));
        report
            .test_periodicity
            .push(te.map_or(0.0, |e| e.harmonic_fraction));

        if rv && tv {
            if let (Some(r), Some(t)) = (re, te) {
                if let Some(c) = cents(t.f0_hz, r.f0_hz) {
                    cent.push(c);
                    cent_abs.push(c.abs());
                }
            }
        }
        ref_voicing.push(rv);
        test_voicing.push(tv);
        report.ref_level_db.push(rms_db(rf));
        report.test_level_db.push(rms_db(tf));
    }

    report.ref_voiced = ref_voicing.iter().filter(|&&v| v).count();
    report.test_voiced = test_voicing.iter().filter(|&&v| v).count();
    for (&rv, &tv) in ref_voicing.iter().zip(test_voicing.iter()) {
        if rv {
            report.false_unvoiced.population += 1;
            if !tv {
                report.false_unvoiced.wrong += 1;
            }
        } else {
            report.false_voiced.population += 1;
            if tv {
                report.false_voiced.wrong += 1;
            }
        }
    }

    report.envelope_lsd_db = TermStat::from_values(&lsd);
    report.f0_cent = TermStat::from_values(&cent);
    report.f0_cent_abs = TermStat::from_values(&cent_abs);

    // Frame-boundary steps, each against its own signal's median step.
    let mut tb = Vec::new();
    let mut rb = Vec::new();
    if let (Some(rm), Some(tm)) = (
        median_abs_step(&reference[..common]),
        median_abs_step(&test[..common]),
    ) {
        for i in 1..frames {
            let b = config.layout.frame_start(i);
            if b == 0 || b >= common {
                continue;
            }
            rb.push((reference[b] - reference[b - 1]).abs() / rm);
            tb.push((test[b] - test[b - 1]).abs() / tm);
        }
    }
    report.boundary_step_test = TermStat::from_values(&tb);
    report.boundary_step_ref = TermStat::from_values(&rb);

    // Level step across each supplied boundary, in excess of the reference's.
    let mut vuv = Vec::new();
    for &i in vuv_boundaries {
        if i + 1 >= frames {
            continue;
        }
        if let (Some(r0), Some(r1), Some(t0), Some(t1)) = (
            report.ref_level_db[i],
            report.ref_level_db[i + 1],
            report.test_level_db[i],
            report.test_level_db[i + 1],
        ) {
            // ⚠️ The `.abs()` is what makes this term non-negative, and that is
            // load-bearing for the audit in [`FidelityGate`]: a term folded to a
            // magnitude has zero at the end of its range, so it takes no floor
            // and its dual is a wiring mutation instead. Were this residual left
            // signed, it would want a floor as much as a ceiling.
            vuv.push(((t1 - t0) - (r1 - r0)).abs());
        }
    }
    report.vuv_step_db = TermStat::from_values(&vuv);

    Ok(report)
}

/// Frame indices at which a voicing sequence changes.
#[must_use]
pub fn boundaries_from_voicing(voicing: &[bool]) -> Vec<usize> {
    voicing
        .windows(2)
        .enumerate()
        .filter_map(|(i, w)| if w[0] == w[1] { None } else { Some(i) })
        .collect()
}

// =============================================================================
// The gate
// =============================================================================

/// Per-term thresholds and expected comparison counts.
///
/// [`FidelityGate::new`] is the honest empty state: nothing declared, so
/// nothing but the comparison counts is gated. A threshold stays undeclared
/// until a value for it has been derived; it is never filled with a plausible
/// number. Build one with the `with_` and `expecting_` methods, which exist
/// because the struct is `#[non_exhaustive]` and so cannot be written as a
/// literal from outside this crate.
///
/// # Why most of these are ceilings, and what guards the other direction
///
/// A ceiling alone passes anything that makes a distance *smaller* than it
/// should be, and the smallest a distance can be is what a measurement of a
/// signal against itself returns. So for each ceiling the question is: what
/// would a defect that shrinks this distance look like, and what catches it?
///
/// | Term | A defect that shrinks it | What catches it |
/// |---|---|---|
/// | `max_envelope_lsd_db` | the distance is measured against the reference instead of the reconstruction, reading 0 dB | **not a floor**: a distance is non-negative, so zero is an end of its range. The wiring mutation `envelope-ignores-test` plus the separation from silence and from noise is what catches it |
/// | `max_f0_cent_rms` | the reconstruction's F0 is read off the reference's frame, reading 0 cents | **not a floor**: a root mean square is non-negative, so zero is an end of its range. The mutation `f0-ignores-test` |
/// | `max_false_voiced_rate` / `max_false_unvoiced_rate` | the reconstruction's voicing is copied from the reference, so both rates read 0 | **not a floor**: a count over a population cannot go below zero. The mutation `voicing-copies-reference`, and the empty-population rule, which makes an unexercised side `None` rather than zero |
/// | `max_boundary_step_ratio` | the output is *flatter* at its frame boundaries than the input, which is this codec's actual defect | ⚠️ **a floor**, [`FidelityGate::min_boundary_step_ratio`]. Zero is *not* an end of this term's useful range: the quantity is centred on one by construction, so both directions are departures |
/// | `max_vuv_step_db` | the term reads the reference alone and returns identically zero | **not a floor**: zero is an end of this term's range. Two assertions on two inputs catch it, because one alone does not: compared with itself the excess must be *exactly* zero, and against the codec on a probe with a real level step it must be *non-zero*. The mutations `vuv-step-ignores-test` (returns zero) and `vuv-step-ignores-reference` (inflates it) |
///
/// So one of the five wants a floor and four do not. ⚠️ The property that
/// decides it is **not** "the ideal value is zero" — it is that **zero is an
/// extreme of the term's range**, so there is nothing on the far side of it for
/// a floor to exclude. The four qualify only because each is already folded to
/// a non-negative magnitude: a distance, a root mean square, two rates over a
/// population, and an absolute difference — the `.abs()` in
/// [`round_trip_report`] is what puts the last one there. A **signed** residual
/// whose ideal is also zero would want a floor as much as a ceiling, so adding
/// one and reading "no floor" off this table would be wrong; check the fold
/// before applying the rule.
///
/// For the four, the dual is a wiring mutation, because the failure being
/// guarded against is a measurement that never looked at the reconstruction at
/// all and returned the bottom of its range. Every mutation named above is in
/// `scripts/metrics_mutation_record.tsv` with the tests it turns red.
#[derive(Debug, Clone, Default)]
#[non_exhaustive]
pub struct FidelityGate {
    /// Expected comparison count for the envelope term; a differing count
    /// fails, not only a count of zero.
    ///
    /// `Some(0)` is the one way a count of zero passes, and it says in writing
    /// that the probe does not exercise this term. An undeclared count that
    /// comes back zero always fails.
    pub expect_envelope_count: Option<usize>,
    /// Expected comparison count for the pitch term.
    pub expect_f0_count: Option<usize>,
    /// Expected comparison count for the frame-boundary term.
    pub expect_boundary_count: Option<usize>,
    /// Expected comparison count for the voiced/unvoiced boundary term.
    pub expect_vuv_count: Option<usize>,
    /// Upper bound on the mean envelope distance, in decibels.
    pub max_envelope_lsd_db: Option<f32>,
    /// Upper bound on the root-mean-square pitch error, in cents.
    pub max_f0_cent_rms: Option<f32>,
    /// Upper bound on the false-voiced rate.
    pub max_false_voiced_rate: Option<f32>,
    /// Upper bound on the false-unvoiced rate.
    pub max_false_unvoiced_rate: Option<f32>,
    /// Upper bound on the largest frame-boundary step ratio.
    pub max_boundary_step_ratio: Option<f32>,
    /// Lower bound on the *mean* frame-boundary step ratio.
    ///
    /// The dual of the bound above, and the one that catches the defect this
    /// codec actually has. A synthesis filter that starts each frame from rest
    /// makes the output *flatter* at its frame boundaries than the input is,
    /// not jumpier, so the ratio goes toward zero and sails under any ceiling.
    ///
    /// The quantity is centred on one by construction, not by choice: each
    /// signal's boundary steps are divided by that same signal's median
    /// interior step, so a signal whose boundaries are not special has a mean
    /// ratio near one. How far below one is still acceptable is **not**
    /// derived, which is why this stays `None` in a committed gate; the test
    /// `the_frame_boundary_floor_catches_what_a_ceiling_cannot` declares it at
    /// the construction's centre to show the term has a tooth at all.
    pub min_boundary_step_ratio: Option<f32>,
    /// Upper bound on the excess level step at a voiced/unvoiced boundary, in
    /// decibels.
    pub max_vuv_step_db: Option<f32>,
}

impl FidelityGate {
    /// A gate with nothing declared: only the comparison counts are gated.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            expect_envelope_count: None,
            expect_f0_count: None,
            expect_boundary_count: None,
            expect_vuv_count: None,
            max_envelope_lsd_db: None,
            max_f0_cent_rms: None,
            max_false_voiced_rate: None,
            max_false_unvoiced_rate: None,
            max_boundary_step_ratio: None,
            min_boundary_step_ratio: None,
            max_vuv_step_db: None,
        }
    }

    /// Declare the comparison count each term must make.
    #[must_use]
    pub const fn expecting_counts(
        mut self,
        envelope: Option<usize>,
        f0: Option<usize>,
        boundary: Option<usize>,
        vuv: Option<usize>,
    ) -> Self {
        self.expect_envelope_count = envelope;
        self.expect_f0_count = f0;
        self.expect_boundary_count = boundary;
        self.expect_vuv_count = vuv;
        self
    }

    /// Declare an upper bound on the mean envelope distance, in decibels.
    #[must_use]
    pub const fn with_max_envelope_lsd_db(mut self, v: f32) -> Self {
        self.max_envelope_lsd_db = Some(v);
        self
    }

    /// Declare an upper bound on the root-mean-square pitch error, in cents.
    #[must_use]
    pub const fn with_max_f0_cent_rms(mut self, v: f32) -> Self {
        self.max_f0_cent_rms = Some(v);
        self
    }

    /// Declare an upper bound on the false-voiced rate.
    #[must_use]
    pub const fn with_max_false_voiced_rate(mut self, v: f32) -> Self {
        self.max_false_voiced_rate = Some(v);
        self
    }

    /// Declare an upper bound on the false-unvoiced rate.
    #[must_use]
    pub const fn with_max_false_unvoiced_rate(mut self, v: f32) -> Self {
        self.max_false_unvoiced_rate = Some(v);
        self
    }

    /// Declare an upper bound on the largest frame-boundary step ratio.
    #[must_use]
    pub const fn with_max_boundary_step_ratio(mut self, v: f32) -> Self {
        self.max_boundary_step_ratio = Some(v);
        self
    }

    /// Declare a lower bound on the smallest frame-boundary step ratio.
    ///
    /// See [`FidelityGate::min_boundary_step_ratio`] for why this dual exists.
    #[must_use]
    pub const fn with_min_boundary_step_ratio(mut self, v: f32) -> Self {
        self.min_boundary_step_ratio = Some(v);
        self
    }

    /// Declare an upper bound on the excess level step at a voiced/unvoiced
    /// boundary, in decibels.
    #[must_use]
    pub const fn with_max_vuv_step_db(mut self, v: f32) -> Self {
        self.max_vuv_step_db = Some(v);
        self
    }

    /// Apply the gate to a report, term by term.
    #[must_use]
    pub fn check(&self, report: &RoundTripReport) -> GateOutcome {
        let mut terms: Vec<TermOutcome> = Vec::new();

        let mut count_term = |name: &'static str, got: usize, want: Option<usize>| {
            let (pass, note) = match want {
                // A count of zero passes only where zero was written down
                // beforehand, which is how a probe says it does not exercise
                // this term at all. Everything else about a count of zero
                // fails, including an undeclared one.
                Some(0) if got == 0 => (
                    true,
                    "compared nothing, as the declared count of zero says this probe does not \
                     exercise the term"
                        .to_string(),
                ),
                _ if got == 0 => (
                    false,
                    "compared nothing; a term that compared nothing did not pass".to_string(),
                ),
                Some(w) if w != got => (false, format!("expected {w} comparisons, made {got}")),
                Some(w) => (true, format!("made the expected {w} comparisons")),
                None => (
                    true,
                    format!("made {got} comparisons; no expected count declared"),
                ),
            };
            terms.push(TermOutcome {
                term: name,
                count: got,
                value: None,
                threshold: None,
                floor: None,
                constrained: want.is_some(),
                pass,
                note,
            });
        };

        count_term(
            "count/envelope",
            report.envelope_lsd_db.count,
            self.expect_envelope_count,
        );
        count_term("count/f0", report.f0_cent.count, self.expect_f0_count);
        count_term(
            "count/boundary",
            report.boundary_step_test.count,
            self.expect_boundary_count,
        );
        count_term("count/vuv", report.vuv_step_db.count, self.expect_vuv_count);

        // A term is bounded above, below, or both. A one-sided upper bound
        // passes anything that makes the distance smaller than it should be,
        // including a measurement that compared a signal with itself, so a
        // term whose ideal value is not zero is bounded on both sides.
        let mut bound = |name: &'static str,
                         value: Option<f32>,
                         ceiling: Option<f32>,
                         floor: Option<f32>,
                         count: usize| {
            let (pass, note) = match value {
                None if ceiling.is_some() || floor.is_some() => (
                    false,
                    "a threshold is declared but the term produced no value".to_string(),
                ),
                None => (true, "no threshold derived; measured only".to_string()),
                Some(v) => match (ceiling, floor) {
                    (None, None) => (true, format!("{v:.4}; no threshold derived, measured only")),
                    (Some(c), None) => (v <= c, format!("{v:.4} against a ceiling of {c:.4}")),
                    (None, Some(f)) => (v >= f, format!("{v:.4} against a floor of {f:.4}")),
                    (Some(c), Some(f)) => {
                        (v <= c && v >= f, format!("{v:.4} inside [{f:.4}, {c:.4}]"))
                    }
                },
            };
            terms.push(TermOutcome {
                term: name,
                count,
                value,
                threshold: ceiling,
                floor,
                constrained: ceiling.is_some() || floor.is_some(),
                pass,
                note,
            });
        };

        bound(
            "envelope/lsd_db_mean",
            (report.envelope_lsd_db.count > 0).then_some(report.envelope_lsd_db.mean),
            self.max_envelope_lsd_db,
            None,
            report.envelope_lsd_db.count,
        );
        bound(
            "f0/cent_rms",
            (report.f0_cent.count > 0).then_some(report.f0_cent.rms),
            self.max_f0_cent_rms,
            None,
            report.f0_cent.count,
        );
        bound(
            "voicing/false_voiced_rate",
            report.false_voiced.rate(),
            self.max_false_voiced_rate,
            None,
            report.false_voiced.population,
        );
        bound(
            "voicing/false_unvoiced_rate",
            report.false_unvoiced.rate(),
            self.max_false_unvoiced_rate,
            None,
            report.false_unvoiced.population,
        );
        // Two terms, not one, and on two different statistics. A ceiling on
        // the largest ratio catches a jump at a single boundary. A floor on
        // the mean catches the opposite defect, a reconstruction systematically
        // flatter at its frame boundaries than a signal without frame
        // structure would be; that is the one an upper bound cannot see.
        //
        // ⚠️ The floor is on the mean and not on the smallest ratio. The
        // smallest is useless as a floor: a boundary can land on a stationary
        // point of the waveform by coincidence of phase, so a clean input's own
        // smallest ratio runs below a defective reconstruction's. Measured on
        // the voiced probe: the input's smallest ratio is 0.0070 against the
        // reconstruction's 0.0104, while the means are 1.3369 against 0.0461.
        bound(
            "boundary/step_ratio_max",
            (report.boundary_step_test.count > 0).then_some(report.boundary_step_test.max),
            self.max_boundary_step_ratio,
            None,
            report.boundary_step_test.count,
        );
        bound(
            "boundary/step_ratio_mean",
            (report.boundary_step_test.count > 0).then_some(report.boundary_step_test.mean),
            None,
            self.min_boundary_step_ratio,
            report.boundary_step_test.count,
        );
        bound(
            "vuv/level_step_db_max",
            (report.vuv_step_db.count > 0).then_some(report.vuv_step_db.max),
            self.max_vuv_step_db,
            None,
            report.vuv_step_db.count,
        );

        let pass = terms.iter().all(|t| t.pass);
        GateOutcome { pass, terms }
    }
}

/// One term's verdict.
#[derive(Debug, Clone)]
pub struct TermOutcome {
    /// Name of the term.
    pub term: &'static str,
    /// Comparisons the term made.
    pub count: usize,
    /// The value compared, if the term produced one.
    pub value: Option<f32>,
    /// The ceiling it was compared against, if one is declared.
    pub threshold: Option<f32>,
    /// The floor it was compared against, if one is declared.
    pub floor: Option<f32>,
    /// Whether anything actually bound this term: a declared expected count
    /// for a count term, or a declared ceiling or floor for a value term.
    ///
    /// A term that passed with this `false` was measured and printed, not
    /// checked. [`GateOutcome::measured_only`] lists them.
    pub constrained: bool,
    /// Whether the term passed.
    pub pass: bool,
    /// Why, in one line.
    pub note: String,
}

/// The gate's verdict over all terms.
///
/// Terms are not combined into a score: `pass` is the conjunction of the terms'
/// own verdicts, so no term's margin can pay for another term's failure.
#[derive(Debug, Clone)]
pub struct GateOutcome {
    /// Whether every term passed.
    pub pass: bool,
    /// One entry per term, in a fixed order.
    pub terms: Vec<TermOutcome>,
}

impl GateOutcome {
    /// Names of the terms that failed.
    #[must_use]
    pub fn failures(&self) -> Vec<&'static str> {
        self.terms
            .iter()
            .filter(|t| !t.pass)
            .map(|t| t.term)
            .collect()
    }

    /// Names of the terms that passed without anything bounding them.
    ///
    /// The dual of [`GateOutcome::failures`], and it exists so that an honest
    /// one-line summary costs the same as a flattering one. A caller with only
    /// a failure list prints "passed" for a verdict in which half the terms
    /// were merely measured; with both lists it can say which.
    #[must_use]
    pub fn measured_only(&self) -> Vec<&'static str> {
        self.terms
            .iter()
            .filter(|t| t.pass && !t.constrained)
            .map(|t| t.term)
            .collect()
    }

    /// Names of the terms that passed and were actually bounded.
    #[must_use]
    pub fn checked(&self) -> Vec<&'static str> {
        self.terms
            .iter()
            .filter(|t| t.pass && t.constrained)
            .map(|t| t.term)
            .collect()
    }
}

// =============================================================================
// Separation from a degenerate reconstruction
// =============================================================================

/// What one term reads for a reconstruction, for silence and for noise.
///
/// A near-silent reconstruction scores well on several distance measures, so a
/// term is only usable once it has been shown to tell these three apart.
#[derive(Debug, Clone, Copy)]
pub struct Separation {
    /// The value for the codec's own output.
    pub codec: f32,
    /// The value for silence in place of the codec's output.
    pub silence: f32,
    /// The value for noise in place of the codec's output.
    pub noise: f32,
}

impl Separation {
    /// Collect the three values of one term.
    #[must_use]
    pub const fn new(codec: f32, silence: f32, noise: f32) -> Self {
        Self {
            codec,
            silence,
            noise,
        }
    }

    /// Whether the codec's value is strictly below both degenerate values.
    #[must_use]
    pub fn separates(&self) -> bool {
        self.codec < self.silence && self.codec < self.noise
    }
}

// =============================================================================
// Probe signals
// =============================================================================

/// Deterministic probe signals the meter is calibrated and checked against.
///
/// These are inputs to the meter, not fixtures of any codec path: nothing in
/// [`crate::api`] or [`crate::layers`] reads them.
pub mod probe {
    /// Two-pole resonator, applied with a state that carries across the whole
    /// signal so that the probe itself has no frame structure.
    fn resonate(x: &mut [f32], sample_rate: u32, centre_hz: f32, bandwidth_hz: f32) {
        let r = (-std::f64::consts::PI * f64::from(bandwidth_hz) / f64::from(sample_rate)).exp();
        let theta = 2.0 * std::f64::consts::PI * f64::from(centre_hz) / f64::from(sample_rate);
        let a1 = 2.0 * r * theta.cos();
        let a2 = -r * r;
        let gain = (1.0 - r) * 2.0f64.mul_add(-(r * theta.cos()), 1.0 + r * r).sqrt();
        let mut y1 = 0.0f64;
        let mut y2 = 0.0f64;
        for s in x.iter_mut() {
            let y = a2.mul_add(y2, a1.mul_add(y1, gain * f64::from(*s)));
            y2 = y1;
            y1 = y;
            *s = y as f32;
        }
    }

    /// Scale a block to a target root-mean-square amplitude.
    fn normalise(x: &mut [f32], target_rms: f32) {
        let sum: f64 = x.iter().map(|&v| f64::from(v) * f64::from(v)).sum();
        if sum <= 0.0 {
            return;
        }
        let rms = (sum / x.len() as f64).sqrt();
        let g = (f64::from(target_rms) / rms) as f32;
        for v in x.iter_mut() {
            *v *= g;
        }
    }

    /// A stationary voiced probe: a harmonic series at exactly `f0_hz` with a
    /// `1/h` amplitude envelope, through two resonators.
    ///
    /// The excitation is built from harmonics rather than from placed pulses so
    /// that its period is exactly `sample_rate / f0_hz` with no rounding of its
    /// own. Any pitch error the meter then reads belongs to the codec.
    #[must_use]
    pub fn voiced(sample_rate: u32, len: usize, f0_hz: f32, target_rms: f32) -> Vec<f32> {
        let nyquist = f64::from(sample_rate) / 2.0;
        let harmonics = (nyquist / f64::from(f0_hz)).floor() as usize;
        let mut x = vec![0.0f32; len];
        for (n, v) in x.iter_mut().enumerate() {
            let t = n as f64 / f64::from(sample_rate);
            let mut acc = 0.0f64;
            for h in 1..=harmonics {
                let f = h as f64 * f64::from(f0_hz);
                acc += (2.0 * std::f64::consts::PI * f * t).sin() / h as f64;
            }
            *v = acc as f32;
        }
        resonate(&mut x, sample_rate, 700.0, 80.0);
        resonate(&mut x, sample_rate, 1220.0, 100.0);
        normalise(&mut x, target_rms);
        x
    }

    /// A stationary unvoiced probe: white noise through a high resonator.
    #[must_use]
    pub fn unvoiced(sample_rate: u32, len: usize, seed: u32, target_rms: f32) -> Vec<f32> {
        let mut x = white(len, seed);
        resonate(&mut x, sample_rate, 4200.0, 1500.0);
        normalise(&mut x, target_rms);
        x
    }

    /// Flat white noise in `[-1, 1)` from a linear congruential sequence.
    #[must_use]
    pub fn white(len: usize, seed: u32) -> Vec<f32> {
        let mut s = seed | 1;
        (0..len)
            .map(|_| {
                s = s.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                ((s >> 8) as f32 / 8_388_608.0) - 1.0
            })
            .collect()
    }

    /// Silence.
    #[must_use]
    pub fn silence(len: usize) -> Vec<f32> {
        vec![0.0; len]
    }

    /// A voiced / unvoiced / voiced probe, with the level of each kind of
    /// segment given separately.
    ///
    /// With `voiced_rms == unvoiced_rms` the probe itself makes no level step
    /// at a join, so whatever step the meter reads there was introduced by the
    /// codec. ⚠️ That also makes the meter's subtraction of the reference's own
    /// step an identity, so a probe of that shape cannot tell whether the
    /// subtraction happens at all. The second shape, with the two levels
    /// deliberately apart, is the one that can: see
    /// `the_level_step_term_is_measured_against_the_reference_not_the_output`.
    ///
    /// Returns the signal and the sample indices of the two joins.
    #[must_use]
    pub fn voiced_unvoiced_voiced(
        sample_rate: u32,
        segment_len: usize,
        f0_hz: f32,
        voiced_rms: f32,
        unvoiced_rms: f32,
    ) -> (Vec<f32>, [usize; 2]) {
        let a = voiced(sample_rate, segment_len, f0_hz, voiced_rms);
        let b = unvoiced(sample_rate, segment_len, 777, unvoiced_rms);
        let c = voiced(sample_rate, segment_len, f0_hz, voiced_rms);
        let mut out = Vec::with_capacity(segment_len * 3);
        out.extend_from_slice(&a);
        out.extend_from_slice(&b);
        out.extend_from_slice(&c);
        (out, [segment_len, segment_len * 2])
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const SR: u32 = 16_000;

    fn layout() -> FrameLayout {
        FrameLayout::new(1024, 512)
    }

    fn cfg() -> RoundTripConfig {
        RoundTripConfig::on_codec_layout(layout(), SR).expect("settings are consistent")
    }

    // =========================================================================
    // Scale, pinned by closed forms whose factor is not on both sides
    // =========================================================================

    /// The transform of a constant through a periodic Hann window is known in
    /// closed form: `N/2` at bin 0, `-N/4` at bins one away, nothing else. A
    /// wrong factor in the window or the transform moves these, and unlike a
    /// round-trip identity the factor cannot cancel.
    #[test]
    fn dft_of_a_constant_through_hann_matches_the_closed_form() {
        let n = 64usize;
        let mut front = SpectralFrontEnd::new(n, SR).unwrap();
        let frame = vec![1.0f32; n];
        let power = front.power_spectrum(&frame).unwrap().to_vec();

        let expect0 = (n as f64 / 2.0).powi(2);
        let expect1 = (n as f64 / 4.0).powi(2);
        // The window is stored as `f32`, so each weight carries a relative
        // error of at most half an `f32` step. A sum of non-negative terms
        // keeps that relative bound, and squaring it for the power doubles it,
        // which puts the bound at one `f32` step. Anything larger is an error
        // in the factor, not in the storage.
        let tol = f64::from(f32::EPSILON);
        assert!(
            (power[0] - expect0).abs() / expect0 < tol,
            "bin 0 read {} against {expect0}, outside {tol:e}",
            power[0]
        );
        assert!(
            (power[1] - expect1).abs() / expect1 < tol,
            "bin 1 read {} against {expect1}, outside {tol:e}",
            power[1]
        );
        // Every other bin is empty in exact arithmetic. What leaks into them is
        // the `f32` window's own error: an amplitude of at most half an `f32`
        // step times the direct component, so a power of at most the square of
        // that. A wrong window shape or a wrong transform factor leaks orders
        // of magnitude more than this.
        let leak = expect0 * tol * tol;
        let mut compared = 0usize;
        for (k, &p) in power.iter().enumerate().skip(2) {
            assert!(
                p < leak,
                "bin {k} should be empty, read {p} against a leak bound of {leak:e}"
            );
            compared += 1;
        }
        assert_eq!(compared, n / 2 - 1, "every bin above the first two is read");
    }

    /// An octave is exactly 1200 cents and a semitone exactly 100. This pins
    /// the logarithm's base and the factor 1200, neither of which a
    /// ratio-of-ratios identity would pin.
    #[test]
    fn cents_are_pinned_to_the_octave() {
        assert!((cents(400.0, 200.0).unwrap() - 1200.0).abs() < 1e-3);
        assert!((cents(200.0, 400.0).unwrap() + 1200.0).abs() < 1e-3);
        let semitone = 2f32.powf(1.0 / 12.0);
        assert!((cents(200.0 * semitone, 200.0).unwrap() - 100.0).abs() < 1e-2);
        assert!(cents(0.0, 200.0).is_none());
        assert!(cents(200.0, 0.0).is_none());
    }

    /// Doubling an amplitude is exactly `20*log10(2)` dB. This separates a
    /// power decibel from an amplitude decibel, the error a self-consistent
    /// implementation keeps.
    #[test]
    fn rms_db_is_a_power_decibel() {
        let a = vec![0.25f32; 100];
        let b = vec![0.5f32; 100];
        let d = rms_db(&b).unwrap() - rms_db(&a).unwrap();
        assert!((d - 6.020_6).abs() < 1e-3, "doubling read {d} dB");
        assert!(rms_db(&[1.0f32; 10]).unwrap().abs() < 1e-5);
        assert!(rms_db(&[]).is_none());
        assert!(rms_db(&[0.0, 0.0]).is_none());
    }

    /// Ten times the power is exactly 10 dB of distortion in every band, so the
    /// envelope distance must read 10.000 dB. A `20*log10` on power would read
    /// 20, and no shared factor can hide it because only one side is scaled.
    #[test]
    fn envelope_distance_reads_a_tenfold_power_as_ten_decibels() {
        let n = 256usize;
        let mut front = SpectralFrontEnd::new(n, SR).unwrap();
        let a = probe::voiced(SR, n, 210.0, 0.2);
        let scale = 10f32.sqrt(); // ten times the power
        let b: Vec<f32> = a.iter().map(|&v| v * scale).collect();
        let d = envelope_lsd_db(&mut front, &a, &b, 200.0).unwrap().unwrap();
        assert!((d - 10.0).abs() < 1e-3, "tenfold power read {d} dB");

        let z = envelope_lsd_db(&mut front, &a, &a, ENVELOPE_FLOOR_DB)
            .unwrap()
            .unwrap();
        assert!(z.abs() < 1e-4, "distance against itself read {z}");
    }

    /// The estimator must read back a frequency it was given, to a fraction of
    /// a cent, or it cannot be used to measure cents at all.
    #[test]
    fn f0_estimator_reads_back_a_known_frequency() {
        let n = 1024usize;
        let mut front = SpectralFrontEnd::new(n, SR).unwrap();
        // Every frequency is read and reported before anything is asserted, so
        // that a failure names which of them the estimator gets wrong rather
        // than stopping at the first.
        let mut readings = Vec::new();
        for &f0 in &[120.0f32, 173.0, 210.0, 287.5] {
            let x = probe::voiced(SR, n, f0, 0.2);
            let e = estimate_f0(&mut front, &x, 60.0, 500.0)
                .unwrap()
                .expect("the probe is periodic");
            let err = cents(e.f0_hz, f0).unwrap();
            println!(
                "f0 {f0:>7} Hz read as {:>9.4} Hz with {} harmonics fitted, {err:+8.2} cents off",
                e.f0_hz, e.harmonics_fitted
            );
            readings.push((f0, e.f0_hz, err));
        }
        assert_eq!(readings.len(), 4, "every frequency is compared");
        // A fifth of a semitone. The estimator has to be well inside the error
        // it is meant to measure, and the integer-period quantisation it is
        // pointed at is 1731/period cents, which is 22.7 cents at 210 Hz.
        let worst = readings
            .iter()
            .map(|&(_, _, e)| e.abs())
            .fold(0.0f32, f32::max);
        let wrong: Vec<_> = readings
            .iter()
            .filter(|&&(_, _, e)| e.abs() >= 3.0)
            .collect();
        assert!(
            wrong.is_empty(),
            "the estimator is off by 3 cents or more at {wrong:?} (worst reading {worst:.2} cents)"
        );
    }

    /// Periodicity must separate a periodic probe from noise, and the declared
    /// decision boundary must lie between the two. The boundary is re-derived
    /// here from the measurement rather than trusted.
    #[test]
    fn periodicity_separates_a_periodic_probe_from_noise() {
        let n = 1024usize;
        let mut front = SpectralFrontEnd::new(n, SR).unwrap();
        let mut periodic_min = f32::INFINITY;
        let mut noise_max = f32::NEG_INFINITY;
        let mut band_bins = 0usize;
        let mut compared = 0usize;
        for &f0 in &[120.0f32, 210.0, 300.0] {
            let v = probe::voiced(SR, n, f0, 0.2);
            let e = estimate_f0(&mut front, &v, 60.0, 500.0).unwrap().unwrap();
            periodic_min = periodic_min.min(e.harmonic_fraction);
            band_bins = e.band_bins;
            compared += 1;
        }
        for seed in [1u32, 7, 99] {
            let u = probe::unvoiced(SR, n, seed, 0.2);
            let e = estimate_f0(&mut front, &u, 60.0, 500.0).unwrap().unwrap();
            noise_max = noise_max.max(e.harmonic_fraction);
            compared += 1;
        }
        assert_eq!(compared, 6, "three periodic and three noise frames");
        let derived = decision_boundary(periodic_min, noise_max).unwrap_or_else(|| {
            panic!("periodic {periodic_min} does not separate from noise {noise_max}")
        });
        println!(
            "periodicity anchors: periodic probes reach at least {periodic_min:.4}, noise reaches \
             at most {noise_max:.4} (the counted band holds {} bins, where an unperiodic signal \
             would put {:.4} of its energy on the harmonics); the boundary derived from these two \
             is {derived:.4}, the declared one is {VOICING_DECISION}",
            band_bins,
            noise_harmonic_fraction(HARMONICS_COUNTED, band_bins)
        );
        assert!(
            VOICING_DECISION > noise_max && VOICING_DECISION < periodic_min,
            "the declared boundary {VOICING_DECISION} is outside the measured range \
             ({noise_max} to {periodic_min}); the derived boundary would be {derived}"
        );
    }

    // =========================================================================
    // Counts
    // =========================================================================

    /// Comparison counts must equal what the layout says, not merely be
    /// non-zero: a partial count and a full count are different results.
    #[test]
    fn comparison_counts_match_the_layout() {
        let len = 1024 + 512 * 6; // seven frames by construction
        assert_eq!(layout().frame_count(len), 7);

        let reference = probe::voiced(SR, len, 210.0, 0.2);
        let test = reference.clone();
        let report = round_trip_report(&reference, &test, &cfg(), &[2]).unwrap();

        assert_eq!(report.frames, 7);
        assert_eq!(report.envelope_lsd_db.count, 7);
        assert_eq!(
            report.f0_cent.count, 7,
            "identical signals are voiced alike"
        );
        assert_eq!(report.boundary_step_test.count, 6, "one fewer than frames");
        assert_eq!(report.boundary_step_ref.count, 6);
        assert_eq!(report.vuv_step_db.count, 1, "one boundary was supplied");
        assert_eq!(
            report.false_voiced.population + report.false_unvoiced.population,
            7
        );
    }

    /// A term that compared nothing fails, whatever its value would have been.
    #[test]
    fn a_term_that_compared_nothing_fails() {
        let short = probe::voiced(SR, 512, 210.0, 0.2); // under one frame
        let report = round_trip_report(&short, &short, &cfg(), &[]).unwrap();
        assert_eq!(report.frames, 0);

        let outcome = FidelityGate::new().check(&report);
        assert!(!outcome.pass, "an empty report must not pass an empty gate");
        for name in ["count/envelope", "count/f0", "count/boundary", "count/vuv"] {
            assert!(
                outcome.failures().contains(&name),
                "{name} should have failed: {:?}",
                outcome.failures()
            );
        }
    }

    /// A count short of the expected one fails even though it is not zero.
    #[test]
    fn a_short_count_fails_against_an_expected_count() {
        let len = 1024 + 512 * 6;
        let x = probe::voiced(SR, len, 210.0, 0.2);
        let report = round_trip_report(&x, &x, &cfg(), &[]).unwrap();
        let gate = FidelityGate::new().expecting_counts(Some(8), None, None, None);
        let outcome = gate.check(&report);
        assert!(!outcome.pass);
        assert!(outcome.failures().contains(&"count/envelope"));
    }

    /// The gate is a conjunction: one failing term fails the whole gate even
    /// when every other term sits far inside its limit.
    #[test]
    fn one_failing_term_fails_the_gate() {
        let len = 1024 + 512 * 6;
        let x = probe::voiced(SR, len, 210.0, 0.2);
        let report = round_trip_report(&x, &x, &cfg(), &[2]).unwrap();

        let generous = FidelityGate::new()
            .with_max_envelope_lsd_db(1.0)
            .with_max_f0_cent_rms(1.0)
            .with_max_boundary_step_ratio(1e9)
            .with_max_vuv_step_db(1e9);
        assert!(generous.check(&report).pass, "a signal against itself");

        // No distance can be negative, so this term cannot pass.
        let one_impossible = generous.with_max_envelope_lsd_db(-1.0);
        let outcome = one_impossible.check(&report);
        assert!(!outcome.pass);
        assert_eq!(outcome.failures(), vec!["envelope/lsd_db_mean"]);
    }

    /// Settings that cannot be analysed are refused rather than silently
    /// producing an empty report.
    #[test]
    fn inconsistent_settings_are_refused() {
        assert!(RoundTripConfig::on_codec_layout(layout(), 0).is_err());
        assert!(RoundTripConfig::on_codec_layout(FrameLayout::new(2, 1), SR).is_err());
        assert!(RoundTripConfig::on_codec_layout(FrameLayout::new(1024, 0), SR).is_err());
        assert!(
            RoundTripConfig::try_new(layout(), SR, 500.0, 60.0, 0.5, 60.0).is_err(),
            "an inverted F0 range"
        );
        assert!(
            RoundTripConfig::try_new(layout(), SR, 60.0, 500.0, 1.5, 60.0).is_err(),
            "a voicing boundary outside zero to one"
        );
        assert!(
            RoundTripConfig::try_new(layout(), 800, 60.0, 500.0, 0.5, 60.0).is_err(),
            "an F0 maximum above the Nyquist frequency"
        );
    }

    // =========================================================================
    // Voicing, two-sided
    // =========================================================================

    /// The two sides of the voicing error are counted against their own
    /// populations. All-voiced against all-unvoiced must read a false-unvoiced
    /// rate of exactly one and no false-voiced rate at all, because there is no
    /// unvoiced population for a rate to be over.
    #[test]
    fn voicing_error_has_two_independent_sides() {
        let len = 1024 + 512 * 6;
        let voiced = probe::voiced(SR, len, 210.0, 0.2);
        let noise = probe::white(len, 4242);

        let report = round_trip_report(&voiced, &noise, &cfg(), &[]).unwrap();
        assert_eq!(report.ref_voiced, 7, "the probe is voiced throughout");
        assert_eq!(report.false_unvoiced.population, 7);
        assert_eq!(report.false_unvoiced.wrong, 7, "noise is not voiced");
        assert!((report.false_unvoiced.rate().unwrap() - 1.0).abs() < 1e-6);
        assert_eq!(report.false_voiced.population, 0);
        assert!(
            report.false_voiced.rate().is_none(),
            "an empty population is not a rate of zero"
        );

        let report = round_trip_report(&noise, &voiced, &cfg(), &[]).unwrap();
        assert_eq!(report.false_voiced.population, 7);
        assert_eq!(report.false_voiced.wrong, 7);
        assert_eq!(report.false_unvoiced.population, 0);
    }

    // =========================================================================
    // Separation from a degenerate reconstruction
    // =========================================================================

    /// Silence and noise must both be further from the probe than the codec's
    /// own output is. Without this a near-silent output can score well and the
    /// term says nothing.
    #[test]
    fn the_codec_separates_from_silence_and_from_noise() {
        let len = 1024 + 512 * 6;
        let reference = probe::voiced(SR, len, 210.0, 0.2);
        let config = cfg();

        let params = crate::api::voice_to_params(&reference, SR).expect("analysis");
        let decoded = crate::api::params_to_voice(&params, SR);
        assert!(
            decoded.len() >= config.layout.frame_size,
            "the codec produced {} samples",
            decoded.len()
        );

        let r_codec = round_trip_report(&reference, &decoded, &config, &[]).unwrap();
        let r_silence = round_trip_report(&reference, &probe::silence(len), &config, &[]).unwrap();
        let r_noise = round_trip_report(&reference, &probe::white(len, 31), &config, &[]).unwrap();

        for (name, r) in [
            ("codec", &r_codec),
            ("silence", &r_silence),
            ("noise", &r_noise),
        ] {
            assert!(
                r.envelope_lsd_db.count > 0,
                "the {name} arm compared no frames"
            );
        }

        let env = Separation::new(
            r_codec.envelope_lsd_db.mean,
            r_silence.envelope_lsd_db.mean,
            r_noise.envelope_lsd_db.mean,
        );
        assert!(
            env.separates(),
            "the envelope distance does not separate: codec {:.3}, silence {:.3}, noise {:.3} dB",
            env.codec,
            env.silence,
            env.noise
        );

        // Silence has no pitch and no voicing at all, which is the separation
        // on those terms.
        assert_eq!(r_silence.f0_cent.count, 0);
        assert_eq!(r_silence.test_voiced, 0);
        assert!(
            r_noise.false_unvoiced.wrong > r_codec.false_unvoiced.wrong,
            "noise got {} frames wrong against the codec's {}",
            r_noise.false_unvoiced.wrong,
            r_codec.false_unvoiced.wrong
        );
    }
}
