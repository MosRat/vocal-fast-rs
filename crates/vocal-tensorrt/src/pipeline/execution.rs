use super::{RvcTrtOutput, RvcTrtPipeline};
use crate::NativeBuildError;
use std::time::Instant;

impl RvcTrtPipeline {
    pub(super) fn process_inner(
        &mut self,
        waveform: &[f32],
        sid: i32,
        realtime_advance: Option<(usize, usize)>,
    ) -> Result<RvcTrtOutput, NativeBuildError> {
        let trace = self.diagnostics.trace;
        let start = Instant::now();
        let p = &self.profile;
        if waveform.len() < p.min_samples as usize || waveform.len() > p.max_samples as usize {
            return Err(NativeBuildError::Argument(format!(
                "waveform length {} outside [{}..={}]",
                waveform.len(),
                p.min_samples,
                p.max_samples
            )));
        }
        if let Some(protection) = &mut self.retrieval.protection {
            protection.set_amount(self.retrieval.protect, &self.streams.main)?;
        }
        if let Some(ratio) = self.retrieval.pending_ratio {
            self.input.control_host_ring.upload_f32(
                &self.retrieval.ratio,
                &[ratio],
                &self.streams.main,
            )?;
            self.retrieval.last_ratio = ratio;
            self.retrieval.pending_ratio = None;
        }
        self.input.waveform_host_ring.upload_f32(
            &self.input.waveform,
            waveform,
            &self.streams.main,
        )?;
        if trace {
            tracing::trace!(target: "vocal_tensorrt", "trt trace: waveform uploaded samples={}", waveform.len());
        }
        let upload_ms = start.elapsed().as_secs_f64() * 1000.0;
        let realtime_advance_frames = realtime_advance.map(|(frames, _)| frames);
        let window = self.prepare_window(waveform.len(), sid, realtime_advance_frames)?;
        if let Some((_, advance_samples)) = realtime_advance {
            self.pitch_matcher.advance_calibration_window(
                advance_samples,
                waveform.len(),
                self.active.pitch,
                &self.streams.main,
            )?;
        }
        self.enqueue_graph(window.key, window.rmvpe_waveform)?;
        self.download_output(window, start, upload_ms)
    }
}
