//! Tauri adapter over `vocal_runtime::pipeline_prep`.
//!
//! All cache-key construction, cross-process locking, plan compilation, and
//! safe directory publication live in `vocal_runtime` so both the desktop app
//! and the OBS plugin share a single implementation and reuse the same plans.

use std::path::PathBuf;

use serde::Deserialize;
use vocal_runtime::{
    PipelinePrepStage, PrepareTensorRtOptions, prepare_tensorrt_pipeline_cancellable,
};

use crate::error::GuiResult;
use crate::preparation::{PreparationOperation, PreparationPhase};

pub use vocal_runtime::PreparedTensorRt;

#[allow(dead_code)]
#[derive(Clone, Debug, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct PrepareTensorRtRequest {
    pub expected_revision: u64,
    pub model_path: Option<String>,
    pub hubert_source: Option<String>,
    pub rmvpe_source: Option<String>,
    pub cache_directory: Option<String>,
}

pub fn prepare(
    config: &vocal_runtime::RuntimeConfig,
    request: PrepareTensorRtRequest,
    progress: &PreparationOperation,
    cancelled: &dyn Fn() -> bool,
) -> GuiResult<PreparedTensorRt> {
    let options = PrepareTensorRtOptions {
        model_path: request.model_path.map(PathBuf::from),
        hubert_source: request.hubert_source.map(PathBuf::from),
        rmvpe_source: request.rmvpe_source.map(PathBuf::from),
        cache_directory: request.cache_directory.map(PathBuf::from),
    };
    prepare_tensorrt_pipeline_cancellable(config, options, cancelled, |event| {
        if event.cache_hit {
            progress.cache_hit(true);
        }
        let phase = match event.stage {
            PipelinePrepStage::Inspecting => PreparationPhase::Inspecting,
            PipelinePrepStage::Extracting => PreparationPhase::Extracting,
            PipelinePrepStage::CheckingCache => PreparationPhase::CheckingCache,
            PipelinePrepStage::LoadingWeights => PreparationPhase::LoadingWeights,
            PipelinePrepStage::Building => PreparationPhase::Building,
            PipelinePrepStage::Publishing => PreparationPhase::Publishing,
        };
        progress.report_steps(
            phase,
            event.message,
            event.completed_steps,
            event.total_steps,
        );
    })
    .map_err(Into::into)
}

#[cfg(all(test, feature = "tensorrt-rtx"))]
mod tests {
    use super::*;
    use crate::{
        events::EventSink,
        preparation::{PreparationKind, PreparationTracker},
    };
    use std::{sync::Arc, time::Instant};

    #[test]
    #[ignore = "requires complete local weights and a TensorRT-RTX GPU; uses private test paths"]
    fn profile_tensor_rt_prepare_cache() {
        let config_path =
            std::env::var_os("VOCAL_TEST_TRT_CONFIG").expect("set VOCAL_TEST_TRT_CONFIG");
        let cache =
            std::env::var("VOCAL_TEST_TRT_CACHE_DIR").expect("set VOCAL_TEST_TRT_CACHE_DIR");
        let report = std::env::var_os("VOCAL_TEST_TRT_REPORT").expect("set VOCAL_TEST_TRT_REPORT");
        let mut config: vocal_runtime::RuntimeConfig =
            serde_json::from_slice(&std::fs::read(config_path).unwrap()).unwrap();
        let tracker = Arc::new(PreparationTracker::new(Arc::new(EventSink::default())));
        let mut runs = Vec::new();
        let mut first_path = None;
        for name in ["first", "hit", "runtime-change"] {
            if name == "runtime-change" {
                config.tensorrt.graph_mode = "disabled".into();
            }
            let operation = tracker.begin(PreparationKind::PrepareTensorRt);
            let start = Instant::now();
            let ready = prepare(
                &config,
                PrepareTensorRtRequest {
                    expected_revision: 0,
                    model_path: None,
                    hubert_source: None,
                    rmvpe_source: None,
                    cache_directory: Some(cache.clone()),
                },
                &operation,
                &|| false,
            )
            .unwrap();
            let row = serde_json::json!({"run":name,"elapsed_ms":start.elapsed().as_secs_f64()*1000.,"cache_hit":ready.cache_hit,"path":ready.artifacts_path});
            println!("{row}");
            runs.push(row);
            if name != "first" {
                assert!(ready.cache_hit);
                assert_eq!(Some(&ready.artifacts_path), first_path.as_ref());
                assert_eq!(tracker.snapshot().phase, PreparationPhase::CheckingCache);
            } else {
                first_path = Some(ready.artifacts_path.clone());
            }
            assert_eq!(ready.config.graph_mode, config.tensorrt.graph_mode);
            operation.report(PreparationPhase::Ready, "Cache preparation verified");
        }
        std::fs::write(report, serde_json::to_vec_pretty(&runs).unwrap()).unwrap();
    }
}
