use super::{RVC_F0_CACHE_FRAMES, RVC_F0_LEFT_TRIM, RVC_F0_RIGHT_TRIM};
use crate::{CudaBuffer, CudaStream, NativeBuildError};

pub(super) struct RollingF0State {
    pub(super) cache: CudaBuffer,
    pub(super) scratch: CudaBuffer,
    pub(super) initialized: bool,
}

impl RollingF0State {
    pub(super) fn append(
        &self,
        pitchf_raw: &CudaBuffer,
        pitch_frames: usize,
        advance_frames: usize,
        rmvpe_stream: &CudaStream,
    ) -> Result<(), NativeBuildError> {
        let append_frames = pitch_frames
            .saturating_sub(RVC_F0_LEFT_TRIM + RVC_F0_RIGHT_TRIM)
            .min(RVC_F0_CACHE_FRAMES);
        if append_frames == 0 || advance_frames >= RVC_F0_CACHE_FRAMES {
            return Err(NativeBuildError::Argument(
                "RMVPE streaming output/cache geometry is invalid".into(),
            ));
        }
        let retained = RVC_F0_CACHE_FRAMES - advance_frames;
        self.scratch.device_copy_from(
            &self.cache,
            0,
            advance_frames * std::mem::size_of::<f32>(),
            retained * std::mem::size_of::<f32>(),
            rmvpe_stream,
        )?;
        self.scratch.device_copy_from(
            pitchf_raw,
            (RVC_F0_CACHE_FRAMES - append_frames) * std::mem::size_of::<f32>(),
            RVC_F0_LEFT_TRIM * std::mem::size_of::<f32>(),
            append_frames * std::mem::size_of::<f32>(),
            rmvpe_stream,
        )?;
        self.cache.device_copy_from(
            &self.scratch,
            0,
            0,
            RVC_F0_CACHE_FRAMES * std::mem::size_of::<f32>(),
            rmvpe_stream,
        )?;
        Ok(())
    }
}
