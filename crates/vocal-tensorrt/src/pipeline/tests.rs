use super::{
    GraphReplayMode, RvcCudaGraphStats, RvcRealtimeConfig, RvcTrtProfile, SYNTH_RANDOM_SEED,
    buffers::fill_standard_normal,
    profile::{frame_shape, realtime_crop_for_samples},
};

#[test]
fn reference_profile_matches_real_application_windows() {
    let profile = RvcTrtProfile::reference();
    assert_eq!(
        (
            profile.min_samples,
            profile.opt_samples,
            profile.max_samples
        ),
        (11_200, 35_520, 44_960)
    );
    assert_eq!(
        (
            profile.min_hubert_frames,
            profile.opt_hubert_frames,
            profile.max_hubert_frames
        ),
        (34, 110, 140)
    );
    assert_eq!(
        (
            profile.min_pitch_frames,
            profile.opt_pitch_frames,
            profile.max_pitch_frames
        ),
        (71, 223, 282)
    );
    assert_eq!(
        (
            profile.min_rvc_frames,
            profile.opt_rvc_frames,
            profile.max_rvc_frames
        ),
        (70, 222, 281)
    );
    assert_eq!(
        (
            profile.min_synth_frames,
            profile.opt_synth_frames,
            profile.max_synth_frames
        ),
        (70, 222, 281)
    );
    profile.validate().expect("reference profile is ordered");
}

#[test]
fn exact_presets_are_derived_from_context_windows() {
    let vc = RvcRealtimeConfig::voice_changer();
    assert_eq!(
        (
            vc.chunk_samples_16k,
            vc.extra_samples_16k,
            vc.crossfade_samples_16k,
            vc.sola_search_samples_16k,
            vc.inference_samples()
        ),
        (8192, 1365, 1365, 192, 11_200)
    );
    let profile = RvcTrtProfile::voice_changer();
    assert_eq!(
        (
            profile.min_samples,
            profile.opt_samples,
            profile.max_samples
        ),
        (11_200, 11_200, 11_200)
    );
    assert_eq!(
        (
            profile.min_hubert_frames,
            profile.min_pitch_frames,
            profile.min_rvc_frames
        ),
        (34, 71, 70)
    );
    assert_eq!(
        (
            profile.min_synth_frames,
            profile.opt_synth_frames,
            profile.max_synth_frames
        ),
        (70, 70, 70)
    );
    assert_eq!(RvcRealtimeConfig::rvc_webui().inference_samples(), 44_960);
    assert_eq!(
        RvcRealtimeConfig::rvc_webui_legacy().inference_samples(),
        35_520
    );
    assert_eq!(RvcRealtimeConfig::applio(), RvcRealtimeConfig::rvc_webui());
}

#[test]
fn graph_stats_keep_mode_in_json_reports() {
    let stats = RvcCudaGraphStats {
        mode: GraphReplayMode::HybridSubgraphs,
        enabled: true,
        captures: 2,
        replays: 4,
        ..Default::default()
    };
    let encoded = serde_json::to_value(stats).expect("stats serialize");
    assert_eq!(encoded["mode"], "hybrid_subgraphs");
    assert_eq!(encoded["captures"], 2);
    let decoded: RvcCudaGraphStats = serde_json::from_value(encoded).expect("stats decode");
    assert_eq!(decoded.mode, GraphReplayMode::HybridSubgraphs);
    assert_eq!(decoded.replays, 4);
}

#[test]
fn env_profile_names_are_explicit() {
    assert_eq!(
        RvcTrtProfile::from_name("applio").unwrap().min_samples,
        44_960
    );
    assert_eq!(
        RvcTrtProfile::from_name("realtime_44960")
            .unwrap()
            .max_samples,
        44_960
    );
    assert_eq!(
        RvcTrtProfile::from_name("voice_changer")
            .unwrap()
            .min_samples,
        11_200
    );
    assert_eq!(
        RvcTrtProfile::from_name("reference").unwrap().max_samples,
        44_960
    );
}

#[test]
fn old_voice_changer_points_are_not_the_default_any_more() {
    let profile = RvcTrtProfile::voice_changer();
    assert_eq!(
        (
            profile.min_samples,
            profile.opt_samples,
            profile.max_samples
        ),
        (11_200, 11_200, 11_200)
    );
    profile
        .validate()
        .expect("voice-changer profile is ordered");
    assert_eq!(RvcTrtProfile::default().min_samples, 11_200);
    assert_ne!(RvcTrtProfile::default().max_samples, 12_288);
}

#[test]
fn sample_profile_must_follow_rvc_hop() {
    let mut profile = RvcTrtProfile::voice_changer();
    profile.opt_samples += 1;
    assert!(profile.validate().is_err());
}

#[test]
fn offline_profiles_use_real_feature_extent_and_full_decoder() {
    for samples in [465_600, 465_603, 800_000] {
        let profile = RvcTrtProfile::for_offline(samples).unwrap();
        let features = ((samples - 400) / 320 + 1) as i32;
        assert!(profile.offline);
        assert_eq!(profile.max_hubert_frames, features);
        assert_eq!(
            profile.max_rvc_frames,
            (samples as i32 / 160).min(2 * features)
        );
        assert_eq!(profile.min_synth_frames, profile.max_rvc_frames);
        assert_eq!(profile.min_samples, profile.max_samples);
    }
    assert!(RvcTrtProfile::for_offline(800_001).is_err());
    assert!(RvcTrtProfile::for_offline(4959).is_err());
}

#[test]
fn full_window_drops_only_the_rmvpe_boundary_frame() {
    let full = frame_shape(44_960);
    assert_eq!((full.hubert, full.pitch, full.rvc), (140, 282, 281));
    assert_eq!(full.pitch, full.rvc + 1);

    let realtime = frame_shape(11_200);
    assert_eq!(
        (realtime.hubert, realtime.pitch, realtime.rvc),
        (34, 71, 70)
    );
    assert_eq!(realtime.pitch, realtime.rvc + 1);
}

#[test]
fn realtime_crop_matches_reference_skip_head() {
    assert_eq!(realtime_crop_for_samples(11_200, 70), (8, 62));
    assert_eq!(realtime_crop_for_samples(44_960, 281), (250, 31));
}

#[test]
fn audio_download_rejects_unwritten_static_tail_capacity() {
    // 44960 input samples produce 281 context frames, but a realtime
    // plan writes just 31 after skip_head=250. The larger allocation is
    // not an output length, even if its stale contents happen to be finite.
    assert!(super::output::validate_audio_binding(&[1, 1, 31 * 400], 281 * 400).is_err());
    assert!(super::output::validate_audio_binding(&[1, 1, 31 * 400], 31 * 400).is_ok());
    assert!(super::output::validate_audio_binding(&[1, 1, 281 * 400], 280 * 400).is_ok());
    assert!(super::output::validate_audio_binding(&[1, 1, -1], 400).is_err());
}

#[test]
fn synth_random_source_is_finite_and_not_a_repeating_tone() {
    let mut state = SYNTH_RANDOM_SEED;
    let mut values = vec![0.0_f32; 4096];
    fill_standard_normal(&mut values, &mut state);
    assert!(values.iter().all(|value| value.is_finite()));
    assert!(values.iter().any(|value| value.abs() > 2.0));
    assert_ne!(&values[..32], &values[32..64]);
}

#[test]
fn legacy_profile_remains_available_for_old_manifests() {
    let profile = RvcTrtProfile::legacy();
    assert_eq!(
        (
            profile.min_samples,
            profile.opt_samples,
            profile.max_samples
        ),
        (3200, 6400, 12800)
    );
    profile.validate().expect("legacy profile is ordered");
}
