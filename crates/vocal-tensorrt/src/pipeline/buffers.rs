use crate::{CudaBuffer, NativeBuildError, PinnedHostRing};

pub(super) struct AcousticInputBuffers {
    pub(super) waveform: CudaBuffer,
    pub(super) waveform_host_ring: PinnedHostRing,
    pub(super) control_host_ring: PinnedHostRing,
    pub(super) audio_host_ring: PinnedHostRing,
    pub(super) threshold: CudaBuffer,
    pub(super) hubert_features: CudaBuffer,
}

pub(super) struct StageBuffers {
    pub(super) pitchf_raw: CudaBuffer,
    pub(super) rmvpe_magnitude: CudaBuffer,
    pub(super) p_len: CudaBuffer,
    pub(super) sid: CudaBuffer,
    pub(super) feats: CudaBuffer,
    pub(super) pitch: CudaBuffer,
    pub(super) pitchf: CudaBuffer,
}

pub(super) struct RmvpeDebugBuffers {
    pub(super) mel: CudaBuffer,
    pub(super) bottleneck: CudaBuffer,
    pub(super) unet: CudaBuffer,
    pub(super) gru: CudaBuffer,
    pub(super) logits: CudaBuffer,
}

pub(super) struct SynthState {
    pub(super) rnd: CudaBuffer,
    pub(super) nsf_noise: CudaBuffer,
    pub(super) audio: CudaBuffer,
    // A few development artifacts exposed an optional shape-driven
    // `return_length` input. Keep this small compatibility buffer so those
    // plans can still be loaded; current realtime plans use compile-time
    // static tail geometry and never bind it.
    pub(super) synth_return_length: CudaBuffer,
    pub(super) synth_tail_controls: bool,
    pub(super) synth_tail_mode: bool,
    // Reused host staging for the Synth stochastic latent/source inputs.
    // RVC samples both tensors from a standard normal distribution on every
    // inference; keeping the vectors allocated avoids allocator churn while
    // the PRNG state advances between callbacks.
    pub(super) host_rnd_active: Vec<f32>,
    pub(super) host_noise: Vec<f32>,
    pub(super) random_state: u64,
    pub(super) last_sid: Option<i32>,
    pub(super) last_p_len: Option<i32>,
    pub(super) last_synth_return_length: Option<i32>,
}

impl SynthState {
    pub(super) fn upload_excitation(
        &mut self,
        latent: usize,
        synth_frames: usize,
        up: usize,
        uses_f0: bool,
    ) -> Result<(), NativeBuildError> {
        self.host_rnd_active
            .resize(latent.saturating_mul(synth_frames), 0.0);
        fill_standard_normal(&mut self.host_rnd_active, &mut self.random_state);
        self.rnd.upload_f32(&self.host_rnd_active)?;
        if uses_f0 {
            self.host_noise.resize(synth_frames.saturating_mul(up), 0.0);
            fill_standard_normal(&mut self.host_noise, &mut self.random_state);
            self.nsf_noise.upload_f32(&self.host_noise)?;
        }
        Ok(())
    }
}

pub(super) fn fill_standard_normal(values: &mut [f32], state: &mut u64) {
    for pair in values.chunks_mut(2) {
        let u1 = next_uniform(state);
        let u2 = next_uniform(state);
        let radius = (-2.0_f32 * u1.ln()).sqrt();
        let angle = std::f32::consts::TAU * u2;
        pair[0] = radius * angle.cos();
        if let Some(value) = pair.get_mut(1) {
            *value = radius * angle.sin();
        }
    }
}

fn next_uniform(state: &mut u64) -> f32 {
    *state = state
        .wrapping_mul(6_364_136_223_846_793_005)
        .wrapping_add(1);
    ((*state >> 32) as f32 + 1.0) / 4_294_967_297.0
}
