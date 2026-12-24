#ifndef VOCAL_FAST_CORE_H
#define VOCAL_FAST_CORE_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define VF_CORE_ABI_MAJOR 1u
#define VF_CORE_ABI_MINOR 2u
#define VF_MAX_CHANNELS 8u

typedef enum VfStatus {
    VF_STATUS_OK = 0,
    VF_STATUS_INVALID_ARG = 1,
    VF_STATUS_ABI_MISMATCH = 2,
    VF_STATUS_NOT_READY = 3,
    VF_STATUS_BUSY = 4,
    VF_STATUS_BACKEND_UNAVAILABLE = 5,
    VF_STATUS_MODEL_ERROR = 6,
    VF_STATUS_SESSION_ERROR = 7,
    VF_STATUS_PANIC = 8,
    VF_STATUS_INTERNAL = 9
} VfStatus;
#define VF_STATUS_INVALID_STATE VF_STATUS_BUSY

typedef enum VfLogLevel {
    VF_LOG_ERROR = 0,
    VF_LOG_WARN = 1,
    VF_LOG_INFO = 2,
    VF_LOG_DEBUG = 3
} VfLogLevel;

typedef enum VfSessionState {
    VF_SESSION_IDLE = 0,
    VF_SESSION_LOADING = 1,
    VF_SESSION_RUNNING = 2,
    VF_SESSION_BYPASSED = 3,
    VF_SESSION_ERROR = 4
} VfSessionState;

typedef void (*VfLogCallback)(int32_t level, const char* message, void* user_data);

typedef struct VfCore VfCore;
typedef struct VfSession VfSession;

typedef struct VfCoreConfig {
    const char* data_dir_utf8;
    VfLogCallback log_callback;
    void* log_user_data;
} VfCoreConfig;

typedef struct VfConversionControls {
    float pitch_semitones;
    uint8_t auto_pitch_enabled;
    uint8_t _pad0[3];
    float auto_pitch_target_hz;
    float index_ratio;
    float protect;
    float rms_mix_rate;
    uint8_t bypass;
    uint8_t _pad1[3];
} VfConversionControls;

typedef struct VfProcessReport {
    uint32_t frames_processed;
    uint32_t underflow_samples;
    uint32_t input_overflows;
    uint8_t passthrough;
    uint8_t priming;
    uint16_t latency_100us; /* active port latency, saturated, 0 on ABI 1.0 */
} VfProcessReport;

typedef struct VfSessionStatus {
    int32_t state;
    uint32_t nominal_latency_frames;
    double nominal_latency_ms;
    double processing_ms;
    double processing_load_percent;
    double underflow_ms_per_second;
    uint8_t has_error;
    uint8_t dll_conflict_detected;
    uint8_t _pad[6];
} VfSessionStatus;

typedef struct VfCoreApi {
    uint32_t abi_major;
    uint32_t abi_minor;
    uint32_t struct_size;
    uint32_t _reserved;

    VfStatus (*core_create)(const VfCoreConfig* config, VfCore** out_core);
    void (*core_destroy)(VfCore* core);
    VfStatus (*core_list_models_json)(VfCore* core, const char* directory_utf8, char** out_json);
    VfStatus (*core_list_backends_json)(VfCore* core, char** out_json);
    VfStatus (*core_check_runtime_dlls_json)(VfCore* core, char** out_json);
    void (*string_free)(char* ptr);

    VfStatus (*session_create)(VfCore* core, VfSession** out_session);
    void (*session_destroy)(VfSession* session);
    VfStatus (*session_configure_async)(VfSession* session, const char* config_json_utf8);
    VfStatus (*session_set_controls)(VfSession* session, const VfConversionControls* controls);
    VfStatus (*session_stop)(VfSession* session);
    /* Serialize both process functions on one audio thread per session.
       Overlapping calls return VF_STATUS_INVALID_STATE. Stop callbacks before destroy. */
    VfStatus (*session_process_planar)(
        VfSession* session,
        float* const* planes,
        uint32_t channels,
        uint32_t frames,
        VfProcessReport* out_report);
    VfStatus (*session_process_interleaved)(
        VfSession* session,
        float* samples,
        uint32_t channels,
        uint32_t frames,
        VfProcessReport* out_report);
    VfStatus (*session_get_status)(VfSession* session, VfSessionStatus* out_status);
    VfStatus (*session_get_status_json)(VfSession* session, char** out_json);
} VfCoreApi;

typedef VfStatus (*VfCoreGetApiFn)(uint32_t abi_major, VfCoreApi* out_api);

VfStatus vf_core_get_api(uint32_t abi_major, VfCoreApi* out_api);

/* ABI 1.2 optional symbol: control-thread live conversion & bypass updates via
 * JSON. Publishes atomically to the worker/audio threads without restarting the
 * session. Acquires internal control locks, so callers must invoke it from a
 * control/UI thread rather than a real-time audio callback.
 * Supports partial or full camelCase fields (`pitchSemitones`, `autoPitch`,
 * `indexRatio`, `protect`, `rmsMixRate`, `responseThresholdDb`, `bypass`). */
typedef VfStatus (*VfSessionSetControlsJsonFn)(
    VfSession* session,
    const char* controls_json_utf8);

VfStatus vf_core_session_set_controls_json(
    VfSession* session,
    const char* controls_json_utf8);

/* ABI 1.2 optional symbol: unlock automatic pitch matching so the next voiced
 * speech frames recalibrate without resetting acoustic history or SOLA. */
typedef VfStatus (*VfSessionRecalibratePitchFn)(VfSession* session);

VfStatus vf_core_session_recalibrate_pitch(VfSession* session);

#ifdef __cplusplus
}
#endif

#endif /* VOCAL_FAST_CORE_H */
