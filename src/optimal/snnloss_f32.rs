//! Supervised SNN objective functions (f32 flavour)
extern crate arrayfire;
use arrayfire::{Array, Dim4};

const EPS: f32 = 1e-9;

// --- helper ---------------------------------------------------------------
pub fn spike_counts(spikes: &Array<f32>) -> Array<f32> {
    arrayfire::sum(spikes, 2)
}

// --- 1) Rate-coded soft-max cross-entropy -------------------------------
pub fn rate_softmax_ce(
    spikes:  &Array<f32>,   // [out, batch, T, 1]
    targets: &Array<f32>,   // one-hot [out, batch, 1, 1]
) -> f32 {
    // logits = spike counts
    let mut logits = spike_counts(spikes);               // [out, batch, 1, 1]

    // numerical stability
    let max_per_batch = arrayfire::max(&logits, 0);
    logits = logits - max_per_batch;

    let exp_logits = arrayfire::exp(&logits);
    let sum_exp    = arrayfire::sum(&exp_logits, 0) + EPS;
    let probs      = arrayfire::div(&exp_logits, &sum_exp, true);

    let log_p  = arrayfire::log(&(probs + EPS));
    let ce_mat = -arrayfire::mul(targets, &log_p, false);
   let (sum_ce, _) = arrayfire::sum_all(&ce_mat);              // scalar
    let batch = targets.dims()[1] as f32;
    sum_ce as f32 / batch
}

/// dCE / d(logits)
pub fn rate_softmax_ce_grad(
    spikes:  &Array<f32>,
    targets: &Array<f32>,
) -> Array<f32> {
    let logits         = {
        let mut tmp = spike_counts(spikes);
        let max_b   = arrayfire::max(&tmp, 0);
        tmp - max_b
    };
    let exp_logits = arrayfire::exp(&logits);
    let sum_exp    = arrayfire::sum(&exp_logits, 0) + EPS;
    let probs      = arrayfire::div(&exp_logits, &sum_exp, true);

    let batch = targets.dims()[1] as f32;
    (probs - targets) / batch
}

// --- 2) Rate-coded mean-squared-error -----------------------------------
pub fn rate_mse(
    spikes:        &Array<f32>, // [out, batch, T, 1]
    target_counts: &Array<f32>, // [out, batch, 1, 1]
) -> f32 {
    // 1) count spikes over time
    let counts = spike_counts(spikes);
    let diff   = counts - target_counts;

    // 2) elementwise square via scalar exponent
    let sq = arrayfire::pow(&diff, &2.0f32, true);
    // 3) mean_all::<f32> gives (f32, _), so cast down
    let (mse64, _) = arrayfire::mean_all::<f32>(&sq);
    mse64 as f32
}


pub fn rate_mse_grad(
    spikes:         &Array<f32>,
    target_counts:  &Array<f32>,
) -> Array<f32> {
    let counts = spike_counts(spikes);
    let batch  = counts.dims()[1] as f32;
    (2.0 / batch) * (counts - target_counts)
}
