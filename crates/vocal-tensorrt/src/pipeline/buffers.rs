use crate::{CudaBuffer, CudaStream, NativeBuildError, PinnedHostRing};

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
    pub(super) rmvpe_magnitude: Option<CudaBuffer>,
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
    // Pinned host staging rings for Synth stochastic latent/source inputs so
    // excitation uploads run asynchronously on `streams.main` with zero
    // pageable staging copy or default-stream synchronization stall.
    pub(super) rnd_host_ring: PinnedHostRing,
    pub(super) noise_host_ring: Option<PinnedHostRing>,
    pub(super) last_rnd_slot: usize,
    pub(super) last_rnd_len: usize,
    pub(super) last_noise_slot: usize,
    pub(super) last_noise_len: usize,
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
        stream: &CudaStream,
    ) -> Result<(), NativeBuildError> {
        let rnd_count = latent.saturating_mul(synth_frames);
        let state = &mut self.random_state;
        self.last_rnd_slot =
            self.rnd_host_ring
                .upload_f32_with(&self.rnd, rnd_count, stream, |dst| {
                    fill_standard_normal(dst, state);
                })?;
        self.last_rnd_len = rnd_count;
        if uses_f0 && let Some(noise_ring) = &mut self.noise_host_ring {
            let noise_count = synth_frames.saturating_mul(up);
            self.last_noise_slot =
                noise_ring.upload_f32_with(&self.nsf_noise, noise_count, stream, |dst| {
                    fill_standard_normal(dst, state);
                })?;
            self.last_noise_len = noise_count;
        }
        Ok(())
    }

    pub(super) fn snapshot_last_rnd(&self) -> Result<Vec<f32>, NativeBuildError> {
        let mut out = vec![0.0_f32; self.last_rnd_len];
        if !out.is_empty() {
            self.rnd_host_ring.copy_f32(self.last_rnd_slot, &mut out)?;
        }
        Ok(out)
    }

    pub(super) fn snapshot_last_noise(&self) -> Result<Vec<f32>, NativeBuildError> {
        let mut out = vec![0.0_f32; self.last_noise_len];
        if !out.is_empty()
            && let Some(noise_ring) = &self.noise_host_ring
        {
            noise_ring.copy_f32(self.last_noise_slot, &mut out)?;
        }
        Ok(out)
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
