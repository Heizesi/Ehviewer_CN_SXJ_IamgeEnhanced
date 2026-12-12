/*
 * Copyright 2026 EhViewer Image Enhanced Contributors
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#include <android/bitmap.h>
#include <android/log.h>
#include <dlfcn.h>
#include <jni.h>
#include <sys/resource.h>

#include <algorithm>
#include <chrono>
#include <atomic>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#define LOG_TAG "SrQnnEngine"
#include "ehviewer.h"
#include "sr_tile_internal.h"

namespace {

// ---------------------------------------------------------------------------
// Minimal QNN 2.x C ABI definitions (verified against QAIRT 2.42.0 arm64-v8a)
// ---------------------------------------------------------------------------
typedef uint64_t QnnErrorHandle;
typedef void *QnnHandle;
typedef QnnHandle QnnBackendHandle;
typedef QnnHandle QnnContextHandle;
typedef QnnHandle QnnDeviceHandle;
typedef QnnHandle QnnGraphHandle;
typedef QnnHandle QnnLogHandle;
typedef QnnHandle QnnMemHandle;
typedef QnnHandle QnnProfileHandle;
typedef QnnHandle QnnSignalHandle;
typedef void *QnnSystemContextHandle;
typedef uint64_t QnnContextBinarySize;

constexpr QnnErrorHandle kQnnSuccess = 0ULL;
constexpr uint32_t kQnnErrCodeMask = 0xFFFFU;
constexpr uint32_t kQnnErrDeviceAlreadyExists = 14006U;
constexpr uint32_t kQnnErrCommonNotSupported = 1000U;

constexpr uint32_t kQnnDtUint8 = 0x0108U;
constexpr uint32_t kQnnDtFloat16 = 0x0216U;
constexpr uint32_t kQnnDtFloat32 = 0x0232U;
constexpr uint32_t kQnnDtUfixed8 = 0x0408U;

constexpr uint32_t kQnnQuantScaleOffset = 0U;
constexpr uint32_t kQnnTensorMemRaw = 0U;
constexpr uint32_t kQnnTensorMemHandle = 1U;
constexpr uint32_t kQnnMemTypeIon = 1U;
constexpr uint32_t kQnnMemTypeDmaBuf = 3U;

constexpr uint32_t kQnnCtxCfgCustom = 0U;
constexpr uint32_t kQnnCtxCfgPriority = 1U;
constexpr uint32_t kQnnCtxCfgAsyncQueueDepth = 4U;
constexpr uint32_t kQnnCtxCfgPersistentBinary = 7U;
constexpr uint32_t kQnnPriorityHigh = 200U;

constexpr uint32_t kQnnHtpCtxCfgInitAcceleration = 8U;
constexpr uint32_t kQnnHtpCtxCfgUseExtendedUdma = 11U;

// rpcmem constants (libcdsprpc.so)
constexpr int kRpcmemHeapIdSystem = 25;
constexpr uint32_t kRpcmemFlagCached = 1U;
struct QnnVersion {
    uint32_t major;
    uint32_t minor;
    uint32_t patch;
};

struct QnnApiVersion {
    QnnVersion coreApiVersion;
    QnnVersion backendApiVersion;
};

struct QnnScaleOffset {
    float scale;
    int32_t offset;
};

struct QnnQuantizeParams {
    uint32_t encodingDefinition;
    uint32_t quantizationEncoding;
    union {
        QnnScaleOffset scaleOffsetEncoding;
        alignas(8) uint8_t raw[32];
    };
};
static_assert(alignof(QnnQuantizeParams) == 8, "QnnQuantizeParams alignment mismatch");
static_assert(sizeof(QnnQuantizeParams) == 40, "QnnQuantizeParams ABI mismatch");

struct QnnClientBuffer {
    void *data;
    uint32_t dataSize;
};

struct QnnTensorV1 {
    uint32_t id;
    const char *name;
    uint32_t type;
    uint32_t dataFormat;
    uint32_t dataType;
    QnnQuantizeParams quantizeParams;
    uint32_t rank;
    uint32_t *dimensions;
    uint32_t memType;
    union {
        QnnClientBuffer clientBuf;
        QnnMemHandle memHandle;
    };
};
static_assert(sizeof(QnnTensorV1) == 112, "QnnTensorV1 ABI mismatch");

struct QnnSparseParams {
    uint32_t type;
    uint32_t numSpecifiedElements;
    uint32_t numSparseDimensions;
};

struct QnnTensorV2 {
    uint32_t id;
    const char *name;
    uint32_t type;
    uint32_t dataFormat;
    uint32_t dataType;
    QnnQuantizeParams quantizeParams;
    uint32_t rank;
    uint32_t *dimensions;
    uint32_t memType;
    union {
        QnnClientBuffer clientBuf;
        QnnMemHandle memHandle;
        void *retrieveRaw;
    };
    uint8_t *isDynamicDimensions;
    QnnSparseParams sparseParams;
    uint8_t isProduced;
};
static_assert(sizeof(QnnTensorV2) == 136, "QnnTensorV2 ABI mismatch");

struct QnnTensor {
    uint32_t version;
    union {
        QnnTensorV1 v1;
        QnnTensorV2 v2;
    };
};
static_assert(sizeof(QnnTensor) == 144, "QnnTensor ABI mismatch");

struct QnnMemShape {
    uint32_t numDim;
    uint32_t *dimSize;
    const char *shapeConfig;
};

struct QnnMemDescriptor {
    QnnMemShape memShape;
    uint32_t dataType;
    uint32_t memType;
    union {
        struct {
            int32_t fd;
        } ionInfo;
        void *customInfo;
        struct {
            int32_t fd;
            void *data;
        } dmaBufInfo;
    };
};

struct QnnContextAsyncExecutionQueueDepth {
    uint32_t type;   // 0 = QNN_CONTEXT_ASYNC_EXECUTION_QUEUE_DEPTH_TYPE_NUMERIC
    uint32_t depth;
};

struct QnnContextConfig {
    uint32_t option;
    union {
        void *customConfig;
        uint32_t priority;
        QnnContextAsyncExecutionQueueDepth asyncExeQueueDepth;
        uint64_t u64;
        uint8_t isPersistentBinary;
        alignas(8) uint8_t raw[32];
    };
};
static_assert(alignof(QnnContextConfig) == 8, "QnnContextConfig alignment mismatch");
static_assert(offsetof(QnnContextConfig, customConfig) == 8, "QnnContextConfig union offset mismatch");

struct QnnHtpContextCustomConfig {
    uint32_t option;
    union {
        bool initAcceleration;
        bool useExtendedUdma;
        uint64_t u64;
        alignas(8) uint8_t raw[32];
    };
};
static_assert(offsetof(QnnHtpContextCustomConfig, u64) == 8, "QnnHtpContextCustomConfig union offset mismatch");

struct QnnNotifyStatus {
    QnnErrorHandle error;
};
using QnnNotifyFn = void (*)(void *notifyParam, QnnNotifyStatus notifyStatus);

struct QnnInterfaceVtable {
    void *propertyHasCapability;
    QnnErrorHandle (*backendCreate)(QnnLogHandle, const void **, QnnBackendHandle *);
    void *backendSetConfig;
    void *backendGetApiVersion;
    void *backendGetBuildId;
    void *backendRegisterOpPackage;
    void *backendGetSupportedOperations;
    void *backendValidateOpConfig;
    QnnErrorHandle (*backendFree)(QnnBackendHandle);

    void *contextCreate;
    void *contextSetConfig;
    void *contextGetBinarySize;
    void *contextGetBinary;
    QnnErrorHandle (*contextCreateFromBinary)(
            QnnBackendHandle,
            QnnDeviceHandle,
            const QnnContextConfig **,
            const void *,
            QnnContextBinarySize,
            QnnContextHandle *,
            QnnProfileHandle);
    QnnErrorHandle (*contextFree)(QnnContextHandle, QnnProfileHandle);

    void *graphCreate;
    void *graphCreateSubgraph;
    void *graphSetConfig;
    void *graphAddNode;
    void *graphFinalize;
    QnnErrorHandle (*graphRetrieve)(QnnContextHandle, const char *, QnnGraphHandle *);
    QnnErrorHandle (*graphExecute)(
            QnnGraphHandle,
            const QnnTensor *,
            uint32_t,
            QnnTensor *,
            uint32_t,
            QnnProfileHandle,
            QnnSignalHandle);
    QnnErrorHandle (*graphExecuteAsync)(
            QnnGraphHandle,
            const QnnTensor *,
            uint32_t,
            QnnTensor *,
            uint32_t,
            QnnProfileHandle,
            QnnSignalHandle,
            QnnNotifyFn,
            void *);
    void *tensorCreateContextTensor;
    void *tensorCreateGraphTensor;

    void *logCreate;
    void *logSetLogLevel;
    void *logFree;

    void *profileCreate;
    void *profileSetConfig;
    void *profileGetEvents;
    void *profileGetSubEvents;
    void *profileGetEventData;
    void *profileGetExtendedEventData;
    void *profileFree;

    QnnErrorHandle (*memRegister)(QnnContextHandle, const QnnMemDescriptor *, uint32_t, QnnMemHandle *);
    QnnErrorHandle (*memDeRegister)(const QnnMemHandle *, uint32_t);

    void *deviceGetPlatformInfo;
    void *deviceFreePlatformInfo;
    QnnErrorHandle (*deviceGetInfrastructure)(const void **);
    QnnErrorHandle (*deviceCreate)(QnnLogHandle, const void **, QnnDeviceHandle *);
    void *deviceSetConfig;
    void *deviceGetInfo;
    QnnErrorHandle (*deviceFree)(QnnDeviceHandle);
};

struct QnnInterface {
    uint32_t backendId;
    const char *providerName;
    QnnApiVersion apiVersion;
    QnnInterfaceVtable v;
};

struct QnnSysGraphInfoV1 {
    const char *graphName;
    uint32_t numGraphInputs;
    QnnTensor *graphInputs;
    uint32_t numGraphOutputs;
    QnnTensor *graphOutputs;
};

struct QnnSysGraphInfoV2 {
    const char *graphName;
    uint32_t numGraphInputs;
    QnnTensor *graphInputs;
    uint32_t numGraphOutputs;
    QnnTensor *graphOutputs;
    uint32_t numUpdateableTensors;
    QnnTensor *updateableTensors;
};

struct QnnSysGraphInfoV3 {
    const char *graphName;
    uint32_t numGraphInputs;
    QnnTensor *graphInputs;
    uint32_t numGraphOutputs;
    QnnTensor *graphOutputs;
    uint32_t numUpdateableTensors;
    QnnTensor *updateableTensors;
    uint32_t graphBlobInfoSize;
    void *graphBlobInfo;
    uint32_t startOpIndex;
    uint32_t endOpIndex;
};

struct QnnSysGraphInfo {
    uint32_t version;
    union {
        QnnSysGraphInfoV1 v1;
        QnnSysGraphInfoV2 v2;
        QnnSysGraphInfoV3 v3;
    };
};

struct QnnSysBinaryInfoV1 {
    uint32_t backendId;
    const char *buildId;
    QnnVersion coreApiVersion;
    QnnVersion backendApiVersion;
    const char *socVersion;
    QnnVersion hwInfoBlobVersion;
    QnnVersion contextBlobVersion;
    uint32_t hwInfoBlobSize;
    void *hwInfoBlob;
    uint64_t contextBlobSize;
    uint32_t numContextTensors;
    QnnTensor *contextTensors;
    uint32_t numGraphs;
    QnnSysGraphInfo *graphs;
};

struct QnnSysBinaryInfoV2 {
    uint32_t backendId;
    const char *buildId;
    QnnVersion coreApiVersion;
    QnnVersion backendApiVersion;
    const char *socVersion;
    QnnVersion hwInfoBlobVersion;
    QnnVersion contextBlobVersion;
    uint32_t hwInfoBlobSize;
    void *hwInfoBlob;
    uint64_t contextBlobSize;
    uint32_t numContextTensors;
    QnnTensor *contextTensors;
    uint32_t numGraphs;
    QnnSysGraphInfo *graphs;
    void *platformInfo;
};

struct QnnSysBinaryInfoV3 {
    uint32_t backendId;
    const char *buildId;
    QnnVersion coreApiVersion;
    QnnVersion backendApiVersion;
    const char *socVersion;
    QnnVersion contextBlobVersion;
    uint64_t contextBlobSize;
    uint32_t numContextTensors;
    QnnTensor *contextTensors;
    uint32_t numGraphs;
    QnnSysGraphInfo *graphs;
    void *platformInfo;
    uint32_t contextMetadataSize;
    void *contextMetadata;
    uint32_t socModel;
};

struct QnnSysBinaryInfo {
    uint32_t version;
    union {
        QnnSysBinaryInfoV1 v1;
        QnnSysBinaryInfoV2 v2;
        QnnSysBinaryInfoV3 v3;
    };
};

struct QnnSysInterfaceVtable {
    QnnErrorHandle (*systemContextCreate)(QnnSystemContextHandle *);
    QnnErrorHandle (*systemContextGetBinaryInfo)(
            QnnSystemContextHandle,
            void *,
            uint64_t,
            const QnnSysBinaryInfo **,
            QnnContextBinarySize *);
    QnnErrorHandle (*systemContextGetMetaData)(
            QnnSystemContextHandle,
            const void *,
            uint64_t,
            const QnnSysBinaryInfo **);
    QnnErrorHandle (*systemContextFree)(QnnSystemContextHandle);
};

struct QnnSysInterface {
    uint32_t backendId;
    const char *providerName;
    QnnVersion systemApiVersion;
    QnnSysInterfaceVtable v;
};

struct HtpDcvsV3 {
    uint32_t contextId;
    uint32_t setDcvsEnable;
    uint32_t dcvsEnable;
    uint32_t powerMode;
    uint32_t setSleepLatency;
    uint32_t sleepLatency;
    uint32_t setSleepDisable;
    uint32_t sleepDisable;
    uint32_t setBusParams;
    uint32_t busMin;
    uint32_t busTarget;
    uint32_t busMax;
    uint32_t setCoreParams;
    uint32_t coreMin;
    uint32_t coreTarget;
    uint32_t coreMax;
};
static_assert(sizeof(HtpDcvsV3) == 64, "HtpDcvsV3 ABI mismatch");

struct HtpHmxV2 {
    uint32_t hmxPickDefault;
    uint32_t hmxMin;
    uint32_t hmxTarget;
    uint32_t hmxMax;
    uint32_t hmxPerfMode;
};

struct HtpPowerConfig {
    uint32_t option;
    union {
        HtpDcvsV3 dcvsV3;
        HtpHmxV2 hmxV2;
        uint32_t u32;
    };
};
static_assert(sizeof(HtpPowerConfig) == 68, "HtpPowerConfig ABI mismatch");

struct HtpPerfInfra {
    QnnErrorHandle (*createPowerConfigId)(uint32_t deviceId, uint32_t coreId, uint32_t *powerConfigId);
    QnnErrorHandle (*destroyPowerConfigId)(uint32_t powerConfigId);
    QnnErrorHandle (*setPowerConfig)(uint32_t powerConfigId, const HtpPowerConfig **config);
    QnnErrorHandle (*setMemoryConfig)(uint32_t deviceId, uint32_t coreId, const void **config);
};

struct HtpDeviceInfra {
    uint32_t infraType;  // 0 = PERF
    HtpPerfInfra perfInfra;
};

using QnnGetProvidersFn = QnnErrorHandle (*)(const QnnInterface ***, uint32_t *);
using QnnSysGetProvidersFn = QnnErrorHandle (*)(const QnnSysInterface ***, uint32_t *);

using RpcmemInitFn = void (*)();
using RpcmemAllocFn = void *(*)(int heapid, uint32_t flags, int size);
using RpcmemToFdFn = int (*)(void *po);
using RpcmemFreeFn = void (*)(void *po);

// ---------------------------------------------------------------------------
// Persistent C++ NPU Worker Thread (zero pthread spawn / Java Future overhead)
// ---------------------------------------------------------------------------
enum class HtpPerfProfile : int {
    Idle = 0,
    Balanced = 1,
    SustainedHigh = 2,
    Burst = 3,
};

static inline HtpPerfProfile decodeJniPerfProfile(jint profileInt) {
    if (profileInt == 0) return HtpPerfProfile::Balanced;
    if (profileInt == 2) return HtpPerfProfile::SustainedHigh;
    return HtpPerfProfile::Burst;
}

class NpuPipeWorker {
public:
    static constexpr int64_t kIdleDebounceMs = 400;

    struct Job {
        enum class Kind {
            ExecuteGraph,
            ApplyPerf,
        };
        Kind kind = Kind::ExecuteGraph;
        const QnnInterface *qi = nullptr;
        QnnGraphHandle graph = nullptr;
        const QnnTensor *inTensor = nullptr;
        QnnTensor *outTensor = nullptr;
        void (*perfFn)(void *, HtpPerfProfile) = nullptr;
        void *perfCtx = nullptr;
        HtpPerfProfile perfProfile = HtpPerfProfile::Idle;
    };
    NpuPipeWorker() {
        worker_ = std::thread([this]() { runLoop(); });
    }

    ~NpuPipeWorker() {
        {
            std::lock_guard<std::mutex> lk(mu_);
            stop_ = true;
            pendingIdleRelax_ = false;
        }
        cvJob_.notify_one();
        if (worker_.joinable()) {
            worker_.join();
        }
    }

    void submit(const Job &job) {
        {
            std::lock_guard<std::mutex> lk(mu_);
            pendingIdleRelax_ = false;
            job_ = job;
            result_ = kQnnSuccess;
            done_ = false;
            hasJob_ = true;
        }
        cvJob_.notify_one();
    }

    QnnErrorHandle wait() {
        std::unique_lock<std::mutex> lk(mu_);
        cvDone_.wait(lk, [this]() { return done_; });
        return result_;
    }

    void runPerfSync(void (*perfFn)(void *, HtpPerfProfile), void *perfCtx, HtpPerfProfile profile) {
        Job j{};
        j.kind = Job::Kind::ApplyPerf;
        j.perfFn = perfFn;
        j.perfCtx = perfCtx;
        j.perfProfile = profile;
        submit(j);
        (void)wait();
    }

    void scheduleDebouncedIdle(void (*perfFn)(void *, HtpPerfProfile), void *perfCtx, int64_t delayMs = kIdleDebounceMs) {
        {
            std::lock_guard<std::mutex> lk(mu_);
            if (stop_) return;
            idlePerfFn_ = perfFn;
            idlePerfCtx_ = perfCtx;
            idleDeadline_ = std::chrono::steady_clock::now() + std::chrono::milliseconds(delayMs);
            pendingIdleRelax_ = true;
        }
        cvJob_.notify_one();
    }

private:
    void runLoop() {
        // Match EhEnhanceNpuPipe priority (THREAD_PRIORITY_DISPLAY = -4) so Linux EAS/WALT
        // schedules wakeups promptly on Prime/Big cores.
        setpriority(PRIO_PROCESS, 0, -4);
        while (true) {
            Job current{};
            bool runTimedIdle = false;
            void (*idleFn)(void *, HtpPerfProfile) = nullptr;
            void *idleCtx = nullptr;
            {
                std::unique_lock<std::mutex> lk(mu_);
                while (!hasJob_ && !stop_) {
                    if (pendingIdleRelax_) {
                        const auto deadline = idleDeadline_;
                        if (cvJob_.wait_until(lk, deadline) == std::cv_status::timeout &&
                            !hasJob_ && !stop_ && pendingIdleRelax_ &&
                            std::chrono::steady_clock::now() >= idleDeadline_) {
                            pendingIdleRelax_ = false;
                            idleFn = idlePerfFn_;
                            idleCtx = idlePerfCtx_;
                            runTimedIdle = true;
                            break;
                        }
                    } else {
                        cvJob_.wait(lk);
                    }
                }
                if (runTimedIdle) {
                    // Execute idle relaxation outside worker mutex below.
                } else if (stop_ && !hasJob_) {
                    return;
                } else {
                    current = job_;
                    hasJob_ = false;
                }
            }
            if (runTimedIdle) {
                if (idleFn) {
                    idleFn(idleCtx, HtpPerfProfile::Idle);
                }
                continue;
            }
            QnnErrorHandle err = kQnnSuccess;
            if (current.kind == Job::Kind::ApplyPerf) {
                if (current.perfFn) {
                    current.perfFn(current.perfCtx, current.perfProfile);
                }
            } else {
                err = current.qi->v.graphExecute(
                        current.graph,
                        current.inTensor,
                        1U,
                        current.outTensor,
                        1U,
                        nullptr,
                        nullptr);
            }
            {
                std::lock_guard<std::mutex> lk(mu_);
                result_ = err;
                done_ = true;
            }
            cvDone_.notify_one();
        }
    }

    std::mutex mu_;
    std::condition_variable cvJob_;
    std::condition_variable cvDone_;
    Job job_{};
    QnnErrorHandle result_ = kQnnSuccess;
    bool hasJob_ = false;
    bool done_ = true;
    bool stop_ = false;
    bool pendingIdleRelax_ = false;
    std::chrono::steady_clock::time_point idleDeadline_{};
    void (*idlePerfFn_)(void *, HtpPerfProfile) = nullptr;
    void *idlePerfCtx_ = nullptr;
    std::thread worker_;
};
// ---------------------------------------------------------------------------
// Process-wide singleton QNN HTP runtime + rpcmem allocator
// ---------------------------------------------------------------------------
class QnnHtpRuntime {
public:
    static QnnHtpRuntime &instance() {
        static QnnHtpRuntime *singleton = new QnnHtpRuntime();
        return *singleton;
    }

    bool ensureReady(const std::string &htpPath, const std::string &sysPath) {
        std::lock_guard<std::mutex> lk(initMu_);
        if (ready_) return true;
        if (failedPermanently_) return false;

        hHtp_ = dlopen(htpPath.c_str(), RTLD_NOW | RTLD_LOCAL);
        if (!hHtp_) {
            LOGE("dlopen(%s) failed: %s", htpPath.c_str(), dlerror());
            failedPermanently_ = true;
            return false;
        }
        hSys_ = dlopen(sysPath.c_str(), RTLD_NOW | RTLD_LOCAL);
        if (!hSys_) {
            LOGE("dlopen(%s) failed: %s", sysPath.c_str(), dlerror());
            failedPermanently_ = true;
            return false;
        }

        auto getProv = reinterpret_cast<QnnGetProvidersFn>(dlsym(hHtp_, "QnnInterface_getProviders"));
        auto getSysProv = reinterpret_cast<QnnSysGetProvidersFn>(dlsym(hSys_, "QnnSystemInterface_getProviders"));
        if (!getProv || !getSysProv) {
            LOGE("Missing QnnInterface_getProviders or QnnSystemInterface_getProviders");
            failedPermanently_ = true;
            return false;
        }

        const QnnInterface **provs = nullptr;
        uint32_t nProvs = 0;
        if (getProv(&provs, &nProvs) != kQnnSuccess || !provs || nProvs == 0) {
            LOGE("QnnInterface_getProviders returned 0 providers");
            failedPermanently_ = true;
            return false;
        }
        for (uint32_t i = 0; i < nProvs; ++i) {
            if (provs[i] && provs[i]->apiVersion.coreApiVersion.major == 2) {
                qi_ = provs[i];
                break;
            }
        }
        if (!qi_ || !qi_->v.backendCreate || !qi_->v.contextCreateFromBinary ||
            !qi_->v.contextFree || !qi_->v.graphRetrieve || !qi_->v.graphExecute) {
            LOGE("No compatible QNN v2.x HTP provider found");
            failedPermanently_ = true;
            return false;
        }

        const QnnSysInterface **sysProvs = nullptr;
        uint32_t nSys = 0;
        if (getSysProv(&sysProvs, &nSys) != kQnnSuccess || !sysProvs || nSys == 0 ||
            !sysProvs[0] || !sysProvs[0]->v.systemContextCreate ||
            !sysProvs[0]->v.systemContextGetBinaryInfo || !sysProvs[0]->v.systemContextFree) {
            LOGE("No compatible QNN System provider found");
            failedPermanently_ = true;
            return false;
        }
        si_ = sysProvs[0];

        QnnErrorHandle err = qi_->v.backendCreate(nullptr, nullptr, &backend_);
        if (err != kQnnSuccess || !backend_) {
            LOGE("QnnBackend_create failed: err=%llu", static_cast<unsigned long long>(err));
            failedPermanently_ = true;
            return false;
        }

        if (qi_->v.deviceCreate) {
            err = qi_->v.deviceCreate(nullptr, nullptr, &device_);
            const uint32_t code = static_cast<uint32_t>(err & kQnnErrCodeMask);
            if (err != kQnnSuccess && code != kQnnErrDeviceAlreadyExists && code != kQnnErrCommonNotSupported) {
                LOGW("QnnDevice_create returned err=%llu; continuing without explicit device handle",
                     static_cast<unsigned long long>(err));
                device_ = nullptr;
            }
        }

        if (qi_->v.deviceGetInfrastructure) {
            const void *rawInfra = nullptr;
            if (qi_->v.deviceGetInfrastructure(&rawInfra) == kQnnSuccess && rawInfra != nullptr) {
                const auto *infra = static_cast<const HtpDeviceInfra *>(rawInfra);
                if (infra->infraType == 0 && infra->perfInfra.createPowerConfigId &&
                    infra->perfInfra.setPowerConfig) {
                    if (infra->perfInfra.createPowerConfigId(0U, 0U, &powerConfigId_) == kQnnSuccess) {
                        perfInfra_ = infra->perfInfra;
                        hasPerfInfra_ = true;
                    }
                }
            }
        }

        // Load rpcmem from libcdsprpc.so (best effort; falls back to RAW if unavailable)
        hRpc_ = dlopen("libcdsprpc.so", RTLD_NOW | RTLD_LOCAL);
        if (!hRpc_) {
            hRpc_ = dlopen("/vendor/lib64/libcdsprpc.so", RTLD_NOW | RTLD_LOCAL);
        }
        if (hRpc_) {
            rpcmemInit_ = reinterpret_cast<RpcmemInitFn>(dlsym(hRpc_, "rpcmem_init"));
            rpcmemAlloc_ = reinterpret_cast<RpcmemAllocFn>(dlsym(hRpc_, "rpcmem_alloc"));
            rpcmemToFd_ = reinterpret_cast<RpcmemToFdFn>(dlsym(hRpc_, "rpcmem_to_fd"));
            rpcmemFree_ = reinterpret_cast<RpcmemFreeFn>(dlsym(hRpc_, "rpcmem_free"));
            if (rpcmemAlloc_ && rpcmemToFd_ && rpcmemFree_) {
                if (rpcmemInit_) {
                    rpcmemInit_();
                }
                hasRpcmem_ = true;
            }
        }

        npuWorker_ = std::make_unique<NpuPipeWorker>();
        ready_ = true;
        LOGI("QNN HTP direct runtime ready: core=%u.%u.%u backend=%u.%u.%u perfInfra=%d rpcmem=%d",
             qi_->apiVersion.coreApiVersion.major,
             qi_->apiVersion.coreApiVersion.minor,
             qi_->apiVersion.coreApiVersion.patch,
             qi_->apiVersion.backendApiVersion.major,
             qi_->apiVersion.backendApiVersion.minor,
             qi_->apiVersion.backendApiVersion.patch,
             hasPerfInfra_ ? 1 : 0,
             hasRpcmem_ ? 1 : 0);
        return true;
    }

    // Must be invoked while holding execMu_ so NpuPipeWorker is serialized and the vote
    // runs directly on the FastRPC host thread executing QnnGraph_execute.
    void applyPerfProfileOnWorker(HtpPerfProfile profile) {
        if (!hasPerfInfra_ || !npuWorker_) return;
        npuWorker_->runPerfSync(&QnnHtpRuntime::applyPerfProfileThunk, this, profile);
    }

    void relaxPerfToIdleLocked() {
        if (!hasPerfInfra_ || !npuWorker_) return;
        npuWorker_->runPerfSync(&QnnHtpRuntime::applyPerfProfileThunk, this, HtpPerfProfile::Idle);
    }

    void scheduleDebouncedIdleLocked() {
        if (!hasPerfInfra_ || !npuWorker_) return;
        npuWorker_->scheduleDebouncedIdle(&QnnHtpRuntime::applyPerfProfileThunk, this);
    }

    void relaxPerfToIdleNow() {
        std::lock_guard<std::mutex> lk(execMu_);
        relaxPerfToIdleLocked();
    }
    std::mutex &execMutex() { return execMu_; }
    const QnnInterface *qi() const { return qi_; }
    const QnnSysInterface *si() const { return si_; }
    QnnBackendHandle backend() const { return backend_; }
    QnnDeviceHandle device() const { return device_; }
    bool hasRpcmem() const { return hasRpcmem_; }
    RpcmemAllocFn rpcmemAlloc() const { return rpcmemAlloc_; }
    RpcmemToFdFn rpcmemToFd() const { return rpcmemToFd_; }
    RpcmemFreeFn rpcmemFree() const { return rpcmemFree_; }
    NpuPipeWorker &npuWorker() { return *npuWorker_; }

private:
    QnnHtpRuntime() = default;

    static void applyPerfProfileThunk(void *ctx, HtpPerfProfile profile) {
        static_cast<QnnHtpRuntime *>(ctx)->applyPerfProfileImpl(profile);
    }

    void applyPerfProfileImpl(HtpPerfProfile profile) {
        if (!hasPerfInfra_) return;
        const int targetState = static_cast<int>(profile);
        if (lastPerfState_ == targetState) {
            return;
        }

        HtpPowerConfig dcvs{};
        dcvs.option = 1U;  // DCVS_V3
        dcvs.dcvsV3.contextId = powerConfigId_;
        dcvs.dcvsV3.setDcvsEnable = 1U;
        dcvs.dcvsV3.setSleepLatency = 1U;
        dcvs.dcvsV3.setSleepDisable = 1U;
        dcvs.dcvsV3.setBusParams = 1U;
        dcvs.dcvsV3.setCoreParams = 1U;

        HtpPowerConfig rpcLat{};
        rpcLat.option = 2U;  // RPC_CONTROL_LATENCY
        HtpPowerConfig rpcPol{};
        rpcPol.option = 3U;  // RPC_POLLING_TIME
        HtpPowerConfig hmxTo{};
        hmxTo.option = 4U;   // HMX_TIMEOUT_INTERVAL_US

        if (profile == HtpPerfProfile::Burst) {
            dcvs.dcvsV3.dcvsEnable = 0U;
            dcvs.dcvsV3.powerMode = 0x10U;  // PERFORMANCE_MODE
            dcvs.dcvsV3.sleepLatency = 40U;
            dcvs.dcvsV3.sleepDisable = 1U;
            dcvs.dcvsV3.busMin = 0xA0U;     // MAX_VOLTAGE_CORNER
            dcvs.dcvsV3.busTarget = 0xA0U;
            dcvs.dcvsV3.busMax = 0xA0U;
            dcvs.dcvsV3.coreMin = 0xA0U;
            dcvs.dcvsV3.coreTarget = 0xA0U;
            dcvs.dcvsV3.coreMax = 0xA0U;
            rpcLat.u32 = 100U;
            rpcPol.u32 = 9999U;
            hmxTo.u32 = 100000U;
        } else if (profile == HtpPerfProfile::SustainedHigh) {
            // Offline long-batch thermal sweet-spot: TURBO corner (0x80) with zero CPU busy-spin
            // polling (rpcPol=0 saves ~30% SoC energy per POMACS'26 / MLSys'26 CORE) so 100-1000+
            // page batches sustain high throughput without tripping THERMAL_STATUS_MODERATE.
            dcvs.dcvsV3.dcvsEnable = 0U;
            dcvs.dcvsV3.powerMode = 0x10U;  // PERFORMANCE_MODE
            dcvs.dcvsV3.sleepLatency = 100U;
            dcvs.dcvsV3.sleepDisable = 1U;
            dcvs.dcvsV3.busMin = 0x80U;     // TURBO
            dcvs.dcvsV3.busTarget = 0x80U;
            dcvs.dcvsV3.busMax = 0x90U;     // TURBO_PLUS headroom
            dcvs.dcvsV3.coreMin = 0x80U;    // TURBO
            dcvs.dcvsV3.coreTarget = 0x80U;
            dcvs.dcvsV3.coreMax = 0x90U;
            rpcLat.u32 = 100U;
            rpcPol.u32 = 0U;
            hmxTo.u32 = 50000U;
        } else if (profile == HtpPerfProfile::Balanced) {
            dcvs.dcvsV3.dcvsEnable = 1U;
            dcvs.dcvsV3.powerMode = 0x1U;   // ADJUST_UP_DOWN
            dcvs.dcvsV3.sleepLatency = 1000U;
            dcvs.dcvsV3.sleepDisable = 0U;
            dcvs.dcvsV3.busMin = 0x50U;     // SVS_PLUS
            dcvs.dcvsV3.busTarget = 0x60U;  // NOM
            dcvs.dcvsV3.busMax = 0x70U;     // NOM_PLUS
            dcvs.dcvsV3.coreMin = 0x50U;
            dcvs.dcvsV3.coreTarget = 0x60U;
            dcvs.dcvsV3.coreMax = 0x70U;
            rpcLat.u32 = 100U;
            rpcPol.u32 = 0U;
            hmxTo.u32 = 10000U;
        } else {
            // Idle: re-enable DCVS & sleep, drop min corners to MIN_VOLTAGE_CORNER, disable polling
            dcvs.dcvsV3.dcvsEnable = 1U;
            dcvs.dcvsV3.powerMode = 0x1U;   // ADJUST_UP_DOWN
            dcvs.dcvsV3.sleepLatency = 1000U;
            dcvs.dcvsV3.sleepDisable = 0U;
            dcvs.dcvsV3.busMin = 0x20U;     // MIN_VOLTAGE_CORNER
            dcvs.dcvsV3.busTarget = 0x40U;  // SVS
            dcvs.dcvsV3.busMax = 0xA0U;
            dcvs.dcvsV3.coreMin = 0x20U;    // MIN_VOLTAGE_CORNER
            dcvs.dcvsV3.coreTarget = 0x40U; // SVS
            dcvs.dcvsV3.coreMax = 0xA0U;
            rpcLat.u32 = 1000U;
            rpcPol.u32 = 0U;
            hmxTo.u32 = 10000U;
        }

        const HtpPowerConfig *baseCfgs[] = {&dcvs, &rpcLat, &rpcPol, &hmxTo, nullptr};
        if (perfInfra_.setPowerConfig(powerConfigId_, baseCfgs) != kQnnSuccess) {
            const HtpPowerConfig *minCfgs[] = {&dcvs, &rpcLat, nullptr};
            perfInfra_.setPowerConfig(powerConfigId_, minCfgs);
        }

        // Vote HMX_V2 max corner on Burst, and restore hmxPickDefault=1 on SustainedHigh/Balanced/Idle.
        if (hmxV2Supported_) {
            HtpPowerConfig hmxV2{};
            hmxV2.option = 5U;  // HMX_V2
            if (profile == HtpPerfProfile::Burst) {
                hmxV2.hmxV2 = {0U, 0xFFFFU, 0xFFFFU, 0xFFFFU, 0U};
            } else {
                hmxV2.hmxV2 = {1U, 0U, 0U, 0U, 0U};
            }
            const HtpPowerConfig *hmxCfgs[] = {&hmxV2, nullptr};
            if (perfInfra_.setPowerConfig(powerConfigId_, hmxCfgs) != kQnnSuccess &&
                profile == HtpPerfProfile::Burst) {
                hmxV2Supported_ = false;
            }
        }
        lastPerfState_ = targetState;
        if (profile == HtpPerfProfile::Idle) {
            LOGI("HTP perf profile relaxed to Idle");
        }
    }
    std::mutex initMu_;
    std::mutex execMu_;
    bool ready_ = false;
    bool failedPermanently_ = false;
    void *hHtp_ = nullptr;
    void *hSys_ = nullptr;
    void *hRpc_ = nullptr;
    const QnnInterface *qi_ = nullptr;
    const QnnSysInterface *si_ = nullptr;
    QnnBackendHandle backend_ = nullptr;
    QnnDeviceHandle device_ = nullptr;
    HtpPerfInfra perfInfra_{};
    uint32_t powerConfigId_ = 0U;
    bool hasPerfInfra_ = false;
    bool hmxV2Supported_ = true;
    int lastPerfState_ = -1;

    RpcmemInitFn rpcmemInit_ = nullptr;
    RpcmemAllocFn rpcmemAlloc_ = nullptr;
    RpcmemToFdFn rpcmemToFd_ = nullptr;
    RpcmemFreeFn rpcmemFree_ = nullptr;
    bool hasRpcmem_ = false;
    std::unique_ptr<NpuPipeWorker> npuWorker_;
};

struct ScopedHtpPerfExecution {
    QnnHtpRuntime &rt;
    std::unique_lock<std::mutex> execLock;

    ScopedHtpPerfExecution(QnnHtpRuntime &runtime, HtpPerfProfile profile)
            : rt(runtime), execLock(runtime.execMutex()) {
        rt.applyPerfProfileOnWorker(profile);
    }

    ~ScopedHtpPerfExecution() {
        // Defer active->Idle drop by 400ms so consecutive pages/preloads/animated frames avoid
        // per-page FastRPC DCVS thrashing while idle reading still drops cleanly to Idle DCVS.
        rt.scheduleDebouncedIdleLocked();
    }
};

// ---------------------------------------------------------------------------
// Per-model Direct QNN HTP Session with 2-slot rpcmem ION zero-copy ring,
// persistent binary mapping, and HTP init acceleration.
// ---------------------------------------------------------------------------
struct NativeQnnSession {
    static constexpr int kSlotCount = 2;

    QnnContextHandle context = nullptr;
    QnnGraphHandle graph = nullptr;
    // Retained when QNN_CONTEXT_CONFIG_PERSISTENT_BINARY succeeds (freed AFTER contextFree).
    std::vector<uint8_t> persistentBinData;

    std::string graphName;
    std::string inName;
    std::string outName;
    uint32_t inDims[4] = {1, 0, 0, 0};
    uint32_t outDims[4] = {1, 0, 0, 0};
    uint32_t inDataType = 0U;
    uint32_t outDataType = 0U;
    int tileSize = 0;
    int nativeScale = 0;
    int rawTileOutSize = 0;
    int inputBufferFormat = 0;
    int outputBufferFormat = 0;
    int activeSlots = kSlotCount;
    bool isRifeSession = false;
    bool inIsFp16 = false;
    bool outIsFp16 = false;
    size_t inBytes = 0U;
    size_t outBytes = 0U;

    bool ionZeroCopy = false;
    bool persistentBinaryUsed = false;
    bool initAccelUsed = false;

    void *inPtr[kSlotCount] = {nullptr, nullptr};
    void *outPtr[kSlotCount] = {nullptr, nullptr};
    QnnMemHandle inMemHandle[kSlotCount] = {nullptr, nullptr};
    QnnMemHandle outMemHandle[kSlotCount] = {nullptr, nullptr};
    std::vector<uint8_t> rawInFallback[kSlotCount];
    std::vector<uint8_t> rawOutFallback[kSlotCount];

    QnnTensor inTensor[kSlotCount]{};
    QnnTensor outTensor[kSlotCount]{};

    // Reusable scratch for targetScale != nativeScale (e.g. Anime 6B 4x -> 2x/3x)
    std::vector<uint8_t> resampleBuf[kSlotCount];

    ~NativeQnnSession() {
        auto &rt = QnnHtpRuntime::instance();
        const QnnInterface *qi = rt.qi();
        if (qi) {
            for (int s = 0; s < kSlotCount; ++s) {
                if (inMemHandle[s] && qi->v.memDeRegister) {
                    qi->v.memDeRegister(&inMemHandle[s], 1U);
                    inMemHandle[s] = nullptr;
                }
                if (outMemHandle[s] && qi->v.memDeRegister) {
                    qi->v.memDeRegister(&outMemHandle[s], 1U);
                    outMemHandle[s] = nullptr;
                }
            }
            if (context && qi->v.contextFree) {
                qi->v.contextFree(context, nullptr);
                context = nullptr;
            }
        }
        if (ionZeroCopy && rt.hasRpcmem()) {
            for (int s = 0; s < kSlotCount; ++s) {
                if (inPtr[s]) {
                    rt.rpcmemFree()(inPtr[s]);
                    inPtr[s] = nullptr;
                }
                if (outPtr[s]) {
                    rt.rpcmemFree()(outPtr[s]);
                    outPtr[s] = nullptr;
                }
            }
        }
        // persistentBinData released automatically AFTER contextFree above.
    }
};

struct TensorMetaView {
    uint32_t version = 1;
    uint32_t id = 0;
    const char *name = nullptr;
    uint32_t dataType = 0;
    uint32_t rank = 0;
    uint32_t *dims = nullptr;
    QnnQuantizeParams qp{};
};

static TensorMetaView readTensorMeta(const QnnTensor &t) {
    TensorMetaView v{};
    v.version = t.version;
    if (t.version == 1U) {
        v.id = t.v1.id;
        v.name = t.v1.name;
        v.dataType = t.v1.dataType;
        v.rank = t.v1.rank;
        v.dims = t.v1.dimensions;
        v.qp = t.v1.quantizeParams;
    } else {
        v.id = t.v2.id;
        v.name = t.v2.name;
        v.dataType = t.v2.dataType;
        v.rank = t.v2.rank;
        v.dims = t.v2.dimensions;
        v.qp = t.v2.quantizeParams;
    }
    return v;
}

static bool mapQnnTensorToBufferFormat(const TensorMetaView &meta, bool &outIsNhwc, int &outSpatial, int &outFmt) {
    if (meta.rank != 4U || meta.dims == nullptr || meta.dims[0] != 1U) {
        return false;
    }
    bool isLuma = false;
    if (meta.dims[3] == 3U && meta.dims[1] == meta.dims[2] && meta.dims[1] >= 32U) {
        outIsNhwc = true;
        outSpatial = static_cast<int>(meta.dims[1]);
    } else if (meta.dims[3] == 1U && meta.dims[1] == meta.dims[2] && meta.dims[1] >= 32U) {
        outIsNhwc = true;
        outSpatial = static_cast<int>(meta.dims[1]);
        isLuma = true;
    } else if (meta.dims[1] == 3U && meta.dims[2] == meta.dims[3] && meta.dims[2] >= 32U) {
        outIsNhwc = false;
        outSpatial = static_cast<int>(meta.dims[2]);
    } else {
        return false;
    }

    if (meta.dataType == kQnnDtUfixed8) {
        // Verify exact identity mapping [0..255] -> [0.0..1.0] (scale == 1/255, offset == 0)
        if (meta.qp.quantizationEncoding != kQnnQuantScaleOffset ||
            meta.qp.scaleOffsetEncoding.offset != 0 ||
            std::fabs(meta.qp.scaleOffsetEncoding.scale - (1.0f / 255.0f)) > 1e-4f) {
            LOGW("Rejecting non-[0,1] UFIXED_POINT_8 tensor '%s' (enc=%u scale=%g off=%d)",
                 meta.name ? meta.name : "",
                 meta.qp.quantizationEncoding,
                 meta.qp.scaleOffsetEncoding.scale,
                 meta.qp.scaleOffsetEncoding.offset);
            return false;
        }
        if (isLuma) {
            outFmt = sr_tile::kBufFmtNhwcUint8Luma;
        } else {
            outFmt = outIsNhwc ? sr_tile::kBufFmtNhwcUint8 : sr_tile::kBufFmtNchwUint8;
        }
        return true;
    }
    if (meta.dataType == kQnnDtUint8) {
        if (isLuma) {
            outFmt = sr_tile::kBufFmtNhwcUint8Luma;
        } else {
            outFmt = outIsNhwc ? sr_tile::kBufFmtNhwcUint8 : sr_tile::kBufFmtNchwUint8;
        }
        return true;
    }
    if (isLuma) {
        return false;
    }
    if (meta.dataType == kQnnDtFloat16) {
        outFmt = outIsNhwc ? sr_tile::kBufFmtNhwcFp16 : sr_tile::kBufFmtNchwFp16;
        return true;
    }
    if (meta.dataType == kQnnDtFloat32) {
        outFmt = outIsNhwc ? sr_tile::kBufFmtNhwcFp32 : sr_tile::kBufFmtNchwFp32;
        return true;
    }
    return false;
}

static void initOwnedTensorCopy(
        QnnTensor &dst,
        const QnnTensor &srcTemplate,
        const std::string &ownedName,
        uint32_t *ownedDims) {
    dst = srcTemplate;
    if (dst.version == 1U) {
        dst.v1.name = ownedName.c_str();
        dst.v1.dimensions = ownedDims;
    } else {
        dst.v2.name = ownedName.c_str();
        dst.v2.dimensions = ownedDims;
        dst.v2.isDynamicDimensions = nullptr;
    }
}

static void bindTensorMemHandle(QnnTensor &t, QnnMemHandle mh) {
    if (t.version == 1U) {
        t.v1.memType = kQnnTensorMemHandle;
        t.v1.memHandle = mh;
    } else {
        t.v2.memType = kQnnTensorMemHandle;
        t.v2.memHandle = mh;
    }
}

static void bindTensorRaw(QnnTensor &t, void *ptr, size_t bytes) {
    if (t.version == 1U) {
        t.v1.memType = kQnnTensorMemRaw;
        t.v1.clientBuf = {ptr, static_cast<uint32_t>(bytes)};
    } else {
        t.v2.memType = kQnnTensorMemRaw;
        t.v2.clientBuf = {ptr, static_cast<uint32_t>(bytes)};
    }
}

static bool registerIonBuffer(
        const QnnInterface *qi,
        QnnContextHandle ctx,
        uint32_t *dims,
        uint32_t dataType,
        int fd,
        void *ptr,
        QnnMemHandle *outHandle) {
    if (!qi->v.memRegister || fd < 0) return false;
    QnnMemDescriptor desc{};
    desc.memShape = {4U, dims, nullptr};
    desc.dataType = dataType;
    desc.memType = kQnnMemTypeIon;
    desc.ionInfo.fd = fd;
    if (qi->v.memRegister(ctx, &desc, 1U, outHandle) == kQnnSuccess && *outHandle != nullptr) {
        return true;
    }
    desc.memType = kQnnMemTypeDmaBuf;
    desc.dmaBufInfo = {fd, ptr};
    return qi->v.memRegister(ctx, &desc, 1U, outHandle) == kQnnSuccess && *outHandle != nullptr;
}

static std::string jstringToStdString(JNIEnv *env, jstring s) {
    if (!s) return {};
    const char *chars = env->GetStringUTFChars(s, nullptr);
    if (!chars) return {};
    std::string out(chars);
    env->ReleaseStringUTFChars(s, chars);
    return out;
}

struct ScopedBitmapUnlock {
    JNIEnv *env = nullptr;
    jobject bitmap = nullptr;
    bool locked = false;

    ScopedBitmapUnlock() = default;
    ScopedBitmapUnlock(const ScopedBitmapUnlock &) = delete;
    ScopedBitmapUnlock &operator=(const ScopedBitmapUnlock &) = delete;

    bool lock(JNIEnv *e, jobject bmp, AndroidBitmapInfo *outInfo, void **outPixels) {
        if (!bmp) return false;
        if (AndroidBitmap_getInfo(e, bmp, outInfo) != ANDROID_BITMAP_RESULT_SUCCESS ||
            outInfo->format != ANDROID_BITMAP_FORMAT_RGBA_8888 ||
            outInfo->width == 0 || outInfo->height == 0 ||
            outInfo->stride < outInfo->width * 4U) {
            return false;
        }
        if (AndroidBitmap_lockPixels(e, bmp, outPixels) != ANDROID_BITMAP_RESULT_SUCCESS ||
            *outPixels == nullptr) {
            return false;
        }
        env = e;
        bitmap = bmp;
        locked = true;
        return true;
    }

    void unlock() {
        if (locked && env && bitmap) {
            AndroidBitmap_unlockPixels(env, bitmap);
        }
        locked = false;
    }

    ~ScopedBitmapUnlock() { unlock(); }
};

// Packed tile step layout: 11 ints per tile matching NativeQnnBridge.TILE_PACK_STRIDE
constexpr int kTilePackStride = 11;
struct PackedTileStep {
    int tx, ty;
    int srcX, srcY;
    int dstX, dstY;
    int validX0, validY0;
    int validW, validH;
    int flags;  // bit0=hasLeft, bit1=hasTop, bit2=keepRight, bit3=keepBottom

    bool hasLeft() const { return (flags & 1) != 0; }
    bool hasTop() const { return (flags & 2) != 0; }
    bool keepRight() const { return (flags & 4) != 0; }
    bool keepBottom() const { return (flags & 8) != 0; }
};

static inline PackedTileStep unpackTileStep(const int32_t *p) {
    return PackedTileStep{
            p[0], p[1], p[2], p[3], p[4], p[5], p[6], p[7], p[8], p[9], p[10]};
}

static bool checkCancelled(JNIEnv *env, jobject cancelCheck, jmethodID midIsCancelled) {
    if (!cancelCheck || !midIsCancelled) return false;
    const jboolean cancelled = env->CallBooleanMethod(cancelCheck, midIsCancelled);
    if (env->ExceptionCheck()) {
        env->ExceptionClear();
        return true;
    }
    return cancelled == JNI_TRUE;
}

}  // namespace

extern "C" {

JNIEXPORT jlong JNICALL
Java_com_hippo_ehviewer_enhance_NativeQnnBridge_nativeOpenSession(
        JNIEnv *env,
        jclass,
        jstring htpPathObj,
        jstring sysPathObj,
        jstring ctxBinPathObj,
        jint perfProfileInt,
        jintArray outMeta) {
    (void)perfProfileInt;
    if (!htpPathObj || !sysPathObj || !ctxBinPathObj || !outMeta || env->GetArrayLength(outMeta) < 6) {
        return 0;
    }
    const std::string htpPath = jstringToStdString(env, htpPathObj);
    const std::string sysPath = jstringToStdString(env, sysPathObj);
    const std::string ctxBinPath = jstringToStdString(env, ctxBinPathObj);
    if (htpPath.empty() || sysPath.empty() || ctxBinPath.empty()) {
        return 0;
    }

    auto &rt = QnnHtpRuntime::instance();
    if (!rt.ensureReady(htpPath, sysPath)) {
        return 0;
    }

    // Read QNN context binary into memory
    std::ifstream ifs(ctxBinPath, std::ios::binary | std::ios::ate);
    if (!ifs) {
        LOGW("nativeOpenSession: cannot open %s", ctxBinPath.c_str());
        return 0;
    }
    const std::streamoff fsize = ifs.tellg();
    if (fsize <= 0 || fsize > 256LL * 1024LL * 1024LL) {
        LOGW("nativeOpenSession: invalid binary size %lld", static_cast<long long>(fsize));
        return 0;
    }
    std::vector<uint8_t> binData;
    try {
        binData.resize(static_cast<size_t>(fsize));
    } catch (const std::bad_alloc &) {
        LOGE("nativeOpenSession: bad_alloc reading binary");
        return 0;
    }
    ifs.seekg(0);
    if (!ifs.read(reinterpret_cast<char *>(binData.data()), fsize)) {
        LOGW("nativeOpenSession: short read on %s", ctxBinPath.c_str());
        return 0;
    }
    ifs.close();

    // Parse binary metadata via QnnSystemContext
    const QnnSysInterface *si = rt.si();
    QnnSystemContextHandle sysCtx = nullptr;
    if (si->v.systemContextCreate(&sysCtx) != kQnnSuccess || !sysCtx) {
        LOGW("nativeOpenSession: systemContextCreate failed");
        return 0;
    }
    struct SysCtxGuard {
        const QnnSysInterface *si;
        QnnSystemContextHandle h;
        ~SysCtxGuard() {
            if (si && h) si->v.systemContextFree(h);
        }
    } sysGuard{si, sysCtx};

    const QnnSysBinaryInfo *binInfo = nullptr;
    QnnContextBinarySize binInfoSize = 0U;
    if (si->v.systemContextGetBinaryInfo(sysCtx, binData.data(), binData.size(), &binInfo, &binInfoSize) != kQnnSuccess ||
        !binInfo) {
        LOGW("nativeOpenSession: systemContextGetBinaryInfo failed");
        return 0;
    }

    uint32_t numGraphs = 0U;
    QnnSysGraphInfo *graphs = nullptr;
    if (binInfo->version == 1U) {
        numGraphs = binInfo->v1.numGraphs;
        graphs = binInfo->v1.graphs;
    } else if (binInfo->version == 2U) {
        numGraphs = binInfo->v2.numGraphs;
        graphs = binInfo->v2.graphs;
    } else if (binInfo->version == 3U) {
        numGraphs = binInfo->v3.numGraphs;
        graphs = binInfo->v3.graphs;
    } else {
        LOGW("nativeOpenSession: unsupported BinaryInfo version=%u", binInfo->version);
        return 0;
    }
    if (numGraphs != 1U || !graphs) {
        LOGW("nativeOpenSession: expected 1 graph, got %u", numGraphs);
        return 0;
    }

    const char *graphName = nullptr;
    uint32_t numIn = 0U, numOut = 0U;
    QnnTensor *gIns = nullptr, *gOuts = nullptr;
    if (graphs[0].version == 1U) {
        graphName = graphs[0].v1.graphName;
        numIn = graphs[0].v1.numGraphInputs;
        gIns = graphs[0].v1.graphInputs;
        numOut = graphs[0].v1.numGraphOutputs;
        gOuts = graphs[0].v1.graphOutputs;
    } else if (graphs[0].version == 2U) {
        graphName = graphs[0].v2.graphName;
        numIn = graphs[0].v2.numGraphInputs;
        gIns = graphs[0].v2.graphInputs;
        numOut = graphs[0].v2.numGraphOutputs;
        gOuts = graphs[0].v2.graphOutputs;
    } else if (graphs[0].version == 3U) {
        graphName = graphs[0].v3.graphName;
        numIn = graphs[0].v3.numGraphInputs;
        gIns = graphs[0].v3.graphInputs;
        numOut = graphs[0].v3.numGraphOutputs;
        gOuts = graphs[0].v3.graphOutputs;
    } else {
        LOGW("nativeOpenSession: unsupported GraphInfo version=%u", graphs[0].version);
        return 0;
    }
    if (!graphName || numIn != 1U || numOut != 1U || !gIns || !gOuts) {
        LOGW("nativeOpenSession: expected 1->1 graph, got %u->%u", numIn, numOut);
        return 0;
    }

    const TensorMetaView inMeta = readTensorMeta(gIns[0]);
    const TensorMetaView outMetaView = readTensorMeta(gOuts[0]);
    bool inNhwc = false, outNhwc = false;
    int tileSize = 0, tileOutSize = 0;
    int inFmt = 0, outFmt = 0;
    if (!mapQnnTensorToBufferFormat(inMeta, inNhwc, tileSize, inFmt) ||
        !mapQnnTensorToBufferFormat(outMetaView, outNhwc, tileOutSize, outFmt)) {
        LOGW("nativeOpenSession: unsupported tensor contract inDt=0x%x outDt=0x%x",
             inMeta.dataType, outMetaView.dataType);
        return 0;
    }
    if (tileOutSize % tileSize != 0) {
        LOGW("nativeOpenSession: non-integer scale %d->%d", tileSize, tileOutSize);
        return 0;
    }
    const int nativeScale = tileOutSize / tileSize;
    if (nativeScale < 2 || nativeScale > 4) {
        LOGW("nativeOpenSession: unsupported nativeScale=%d", nativeScale);
        return 0;
    }

    auto sess = std::make_unique<NativeQnnSession>();
    sess->graphName = graphName;
    sess->inName = inMeta.name ? inMeta.name : "input";
    sess->outName = outMetaView.name ? outMetaView.name : "output";
    for (int d = 0; d < 4; ++d) {
        sess->inDims[d] = inMeta.dims[d];
        sess->outDims[d] = outMetaView.dims[d];
    }
    sess->inDataType = inMeta.dataType;
    sess->outDataType = outMetaView.dataType;
    sess->tileSize = tileSize;
    sess->nativeScale = nativeScale;
    sess->rawTileOutSize = tileOutSize;
    sess->inputBufferFormat = inFmt;
    sess->outputBufferFormat = outFmt;
    sess->inBytes = static_cast<size_t>(tileSize) * static_cast<size_t>(tileSize) *
                    sr_tile::bufferFormatChannels(inFmt) *
                    sr_tile::bufferFormatElemBytes(inFmt);
    sess->outBytes = static_cast<size_t>(tileOutSize) * static_cast<size_t>(tileOutSize) *
                     sr_tile::bufferFormatChannels(outFmt) *
                     sr_tile::bufferFormatElemBytes(outFmt);

    for (int s = 0; s < NativeQnnSession::kSlotCount; ++s) {
        initOwnedTensorCopy(sess->inTensor[s], gIns[0], sess->inName, sess->inDims);
        initOwnedTensorCopy(sess->outTensor[s], gOuts[0], sess->outName, sess->outDims);
    }

    // Create QNN context from binary with graceful fallback ladder:
    //   Priority=HIGH + PersistentBinary + InitAcceleration (cuts warm open to ~10-21ms on SM8750).
    const QnnInterface *qi = rt.qi();
    QnnContextConfig cfgPrio{};
    cfgPrio.option = kQnnCtxCfgPriority;
    cfgPrio.priority = kQnnPriorityHigh;

    QnnContextConfig cfgPersist{};
    cfgPersist.option = kQnnCtxCfgPersistentBinary;
    cfgPersist.isPersistentBinary = 1U;

    QnnHtpContextCustomConfig htpInitAccel{};
    htpInitAccel.option = kQnnHtpCtxCfgInitAcceleration;
    htpInitAccel.initAcceleration = true;
    QnnContextConfig cfgInitAccel{};
    cfgInitAccel.option = kQnnCtxCfgCustom;
    cfgInitAccel.customConfig = &htpInitAccel;

    // Pin binData in session BEFORE passing persistentBinary pointer so pointer stays valid.
    sess->persistentBinData = std::move(binData);
    const void *binPtr = sess->persistentBinData.data();
    const size_t binSize = sess->persistentBinData.size();

    QnnErrorHandle err = kQnnErrCommonNotSupported;
    const QnnContextConfig *cfgsFull[] = {&cfgPrio, &cfgPersist, &cfgInitAccel, nullptr};
    err = qi->v.contextCreateFromBinary(
            rt.backend(), rt.device(), cfgsFull, binPtr, binSize, &sess->context, nullptr);
    if (err == kQnnSuccess && sess->context) {
        sess->persistentBinaryUsed = true;
        sess->initAccelUsed = true;
    } else {
        const QnnContextConfig *cfgsPersist[] = {&cfgPrio, &cfgPersist, nullptr};
        err = qi->v.contextCreateFromBinary(
                rt.backend(), rt.device(), cfgsPersist, binPtr, binSize, &sess->context, nullptr);
        if (err == kQnnSuccess && sess->context) {
            sess->persistentBinaryUsed = true;
        }
    }
    if (err != kQnnSuccess || !sess->context) {
        const QnnContextConfig *cfgsPrioOnly[] = {&cfgPrio, nullptr};
        err = qi->v.contextCreateFromBinary(
                rt.backend(), rt.device(), cfgsPrioOnly, binPtr, binSize, &sess->context, nullptr);
    }
    if (err != kQnnSuccess || !sess->context) {
        err = qi->v.contextCreateFromBinary(
                rt.backend(), rt.device(), nullptr, binPtr, binSize, &sess->context, nullptr);
    }
    if (err != kQnnSuccess || !sess->context) {
        LOGW("nativeOpenSession: contextCreateFromBinary failed err=%llu",
             static_cast<unsigned long long>(err));
        return 0;
    }
    if (!sess->persistentBinaryUsed) {
        std::vector<uint8_t>().swap(sess->persistentBinData);
    }
    err = qi->v.graphRetrieve(sess->context, sess->graphName.c_str(), &sess->graph);
    if (err != kQnnSuccess || !sess->graph) {
        LOGW("nativeOpenSession: graphRetrieve('%s') failed err=%llu",
             sess->graphName.c_str(), static_cast<unsigned long long>(err));
        return 0;
    }

    // Allocate & register double-buffered ION shared memory (fallback to RAW heap buffers)
    bool ionOk = rt.hasRpcmem() && qi->v.memRegister != nullptr;
    if (ionOk) {
        for (int s = 0; s < NativeQnnSession::kSlotCount; ++s) {
            sess->inPtr[s] = rt.rpcmemAlloc()(kRpcmemHeapIdSystem, kRpcmemFlagCached, static_cast<int>(sess->inBytes));
            sess->outPtr[s] = rt.rpcmemAlloc()(kRpcmemHeapIdSystem, kRpcmemFlagCached, static_cast<int>(sess->outBytes));
            if (!sess->inPtr[s] || !sess->outPtr[s]) {
                ionOk = false;
                break;
            }
            const int fdIn = rt.rpcmemToFd()(sess->inPtr[s]);
            const int fdOut = rt.rpcmemToFd()(sess->outPtr[s]);
            if (!registerIonBuffer(qi, sess->context, sess->inDims, sess->inDataType, fdIn, sess->inPtr[s], &sess->inMemHandle[s]) ||
                !registerIonBuffer(qi, sess->context, sess->outDims, sess->outDataType, fdOut, sess->outPtr[s], &sess->outMemHandle[s])) {
                ionOk = false;
                break;
            }
        }
        if (ionOk) {
            sess->ionZeroCopy = true;
            for (int s = 0; s < NativeQnnSession::kSlotCount; ++s) {
                bindTensorMemHandle(sess->inTensor[s], sess->inMemHandle[s]);
                bindTensorMemHandle(sess->outTensor[s], sess->outMemHandle[s]);
            }
        } else {
            for (int s = 0; s < NativeQnnSession::kSlotCount; ++s) {
                if (sess->inMemHandle[s] && qi->v.memDeRegister) {
                    qi->v.memDeRegister(&sess->inMemHandle[s], 1U);
                    sess->inMemHandle[s] = nullptr;
                }
                if (sess->outMemHandle[s] && qi->v.memDeRegister) {
                    qi->v.memDeRegister(&sess->outMemHandle[s], 1U);
                    sess->outMemHandle[s] = nullptr;
                }
                if (sess->inPtr[s]) {
                    rt.rpcmemFree()(sess->inPtr[s]);
                    sess->inPtr[s] = nullptr;
                }
                if (sess->outPtr[s]) {
                    rt.rpcmemFree()(sess->outPtr[s]);
                    sess->outPtr[s] = nullptr;
                }
            }
        }
    }

    if (!sess->ionZeroCopy) {
        try {
            for (int s = 0; s < NativeQnnSession::kSlotCount; ++s) {
                sess->rawInFallback[s].resize(sess->inBytes);
                sess->rawOutFallback[s].resize(sess->outBytes);
                sess->inPtr[s] = sess->rawInFallback[s].data();
                sess->outPtr[s] = sess->rawOutFallback[s].data();
                bindTensorRaw(sess->inTensor[s], sess->inPtr[s], sess->inBytes);
                bindTensorRaw(sess->outTensor[s], sess->outPtr[s], sess->outBytes);
            }
        } catch (const std::bad_alloc &) {
            LOGE("nativeOpenSession: bad_alloc allocating RAW slot buffers");
            return 0;
        }
    }
    const jint metaOut[6] = {
            sess->tileSize,
            sess->nativeScale,
            sess->inputBufferFormat,
            sess->outputBufferFormat,
            sess->ionZeroCopy ? 1 : 0,
            0};
    env->SetIntArrayRegion(outMeta, 0, 6, metaOut);
    if (env->ExceptionCheck()) {
        env->ExceptionClear();
        return 0;
    }

    LOGI("Opened direct QNN HTP session: tile=%d scale=%dx inFmt=%d outFmt=%d ionZeroCopy=%d persistBin=%d initAccel=%d",
         sess->tileSize, sess->nativeScale, sess->inputBufferFormat, sess->outputBufferFormat,
         sess->ionZeroCopy ? 1 : 0, sess->persistentBinaryUsed ? 1 : 0, sess->initAccelUsed ? 1 : 0);
    return reinterpret_cast<jlong>(sess.release());
}

JNIEXPORT void JNICALL
Java_com_hippo_ehviewer_enhance_NativeQnnBridge_nativeCloseSession(
        JNIEnv *,
        jclass,
        jlong handle) {
    if (handle != 0) {
        auto &rt = QnnHtpRuntime::instance();
        std::lock_guard<std::mutex> execLock(rt.execMutex());
        rt.relaxPerfToIdleLocked();
        auto *sess = reinterpret_cast<NativeQnnSession *>(handle);
        delete sess;
    }
}

JNIEXPORT void JNICALL
Java_com_hippo_ehviewer_enhance_NativeQnnBridge_nativeRelaxPerfToIdle(
        JNIEnv *,
        jclass) {
    QnnHtpRuntime::instance().relaxPerfToIdleNow();
}

JNIEXPORT jboolean JNICALL
Java_com_hippo_ehviewer_enhance_NativeQnnBridge_nativeExecuteSingleSlotBuffers(
        JNIEnv *env,
        jclass,
        jlong handle,
        jobject inByteBuffer,
        jobject outByteBuffer,
        jint slotIndex,
        jint perfProfileInt) {
    if (handle == 0 || !inByteBuffer || !outByteBuffer) {
        return JNI_FALSE;
    }
    auto *sess = reinterpret_cast<NativeQnnSession *>(handle);
    if (sess->isRifeSession) {
        return JNI_FALSE;
    }
    const int s = static_cast<int>(static_cast<unsigned>(slotIndex) % static_cast<unsigned>(sess->activeSlots));
    const void *srcIn = env->GetDirectBufferAddress(inByteBuffer);
    void *dstOut = env->GetDirectBufferAddress(outByteBuffer);
    const jlong inCap = env->GetDirectBufferCapacity(inByteBuffer);
    const jlong outCap = env->GetDirectBufferCapacity(outByteBuffer);
    if (!srcIn || !dstOut ||
        inCap < static_cast<jlong>(sess->inBytes) ||
        outCap < static_cast<jlong>(sess->outBytes)) {
        return JNI_FALSE;
    }

    auto &rt = QnnHtpRuntime::instance();
    ScopedHtpPerfExecution perfGuard(rt, decodeJniPerfProfile(perfProfileInt));
    if (srcIn != sess->inPtr[s]) {
        std::memcpy(sess->inPtr[s], srcIn, sess->inBytes);
    }
    NpuPipeWorker &worker = rt.npuWorker();
    NpuPipeWorker::Job job{};
    job.kind = NpuPipeWorker::Job::Kind::ExecuteGraph;
    job.qi = rt.qi();
    job.graph = sess->graph;
    job.inTensor = &sess->inTensor[s];
    job.outTensor = &sess->outTensor[s];
    worker.submit(job);
    const QnnErrorHandle err = worker.wait();
    if (err != kQnnSuccess) {
        LOGE("nativeExecuteSingleSlotBuffers: QnnGraph_execute failed err=%llu",
             static_cast<unsigned long long>(err));
        return JNI_FALSE;
    }
    if (dstOut != sess->outPtr[s]) {
        std::memcpy(dstOut, sess->outPtr[s], sess->outBytes);
    }
    return JNI_TRUE;
}
JNIEXPORT jboolean JNICALL
Java_com_hippo_ehviewer_enhance_NativeQnnBridge_nativeExecuteTileGrid(
        JNIEnv *env,
        jclass,
        jlong handle,
        jobject extractSrcBitmap,
        jobject blendAlphaSrcBitmap,
        jobject dstBitmap,
        jintArray packedTilesArr,
        jint tileCount,
        jint gridCols,
        jbooleanArray dirtyMaskArr,
        jbyteArray maskBlocksArr,
        jint maskBw,
        jint maskBh,
        jint blockOutSize,
        jlong stripHandle,
        jint srcCoordinateScale,
        jboolean unpremultiplyExtractAlpha,
        jboolean applyAlphaFromSrc,
        jint effectiveTileOutSize,
        jint overlapOut,
        jint perfProfileInt,
        jlong fastHandle,
        jint enafEdgePermille,
        jboolean enableTier15,
        jobject cancelCheckObj,
        jintArray outStatsArr) {
    if (handle == 0 || !extractSrcBitmap || !dstBitmap || !packedTilesArr ||
        tileCount <= 0 || gridCols <= 0 || effectiveTileOutSize <= 0 ||
        !outStatsArr || env->GetArrayLength(outStatsArr) < 4) {
        return JNI_FALSE;
    }
    if (env->GetArrayLength(packedTilesArr) < tileCount * kTilePackStride) {
        return JNI_FALSE;
    }

    auto *sess = reinterpret_cast<NativeQnnSession *>(handle);
    if (sess->isRifeSession || sess->nativeScale < 2) {
        return JNI_FALSE;
    }
    NativeQnnSession *fastSess = nullptr;
    if (fastHandle != 0 && fastHandle != handle && enafEdgePermille > 0) {
        auto *cand = reinterpret_cast<NativeQnnSession *>(fastHandle);
        if (cand->tileSize == sess->tileSize &&
            cand->nativeScale == sess->nativeScale) {
            fastSess = cand;
        }
    }
    const bool tier15Enabled = (enableTier15 == JNI_TRUE);
    const int statsLen = env->GetArrayLength(outStatsArr);
    auto &rt = QnnHtpRuntime::instance();
    // Determine effective post-resample output format (matches NativeTileBridge.Workspace)
    const bool needResample = (sess->rawTileOutSize != effectiveTileOutSize);
    const int effOutFmt = !needResample
            ? sess->outputBufferFormat
            : ((sess->outputBufferFormat == sr_tile::kBufFmtNhwcUint8 ||
                sess->outputBufferFormat == sr_tile::kBufFmtNhwcUint8Luma)
                    ? sess->outputBufferFormat
                    : sr_tile::kBufFmtNchwFp32);
    const size_t effOutBytes =
            static_cast<size_t>(effectiveTileOutSize) *
            static_cast<size_t>(effectiveTileOutSize) *
            sr_tile::bufferFormatChannels(effOutFmt) *
            sr_tile::bufferFormatElemBytes(effOutFmt);

    try {
        if (needResample) {
            for (int s = 0; s < NativeQnnSession::kSlotCount; ++s) {
                if (sess->resampleBuf[s].size() < effOutBytes) {
                    sess->resampleBuf[s].resize(effOutBytes);
                }
            }
        }

        // Copy packed tile geometry once
        std::vector<int32_t> packed(static_cast<size_t>(tileCount) * kTilePackStride);
        env->GetIntArrayRegion(packedTilesArr, 0, tileCount * kTilePackStride, packed.data());
        if (env->ExceptionCheck()) {
            env->ExceptionClear();
            return JNI_FALSE;
        }

        // Copy optional dirtyMask once
        const bool hasDirtyMask = (dirtyMaskArr != nullptr);
        std::vector<uint8_t> dirtyFlags;
        std::vector<int> dirtyIndices;
        if (hasDirtyMask) {
            if (env->GetArrayLength(dirtyMaskArr) < tileCount) {
                return JNI_FALSE;
            }
            dirtyFlags.resize(static_cast<size_t>(tileCount));
            env->GetBooleanArrayRegion(
                    dirtyMaskArr, 0, tileCount, reinterpret_cast<jboolean *>(dirtyFlags.data()));
            if (env->ExceptionCheck()) {
                env->ExceptionClear();
                return JNI_FALSE;
            }
            dirtyIndices.reserve(static_cast<size_t>(tileCount));
            for (int i = 0; i < tileCount; ++i) {
                if (dirtyFlags[static_cast<size_t>(i)] != 0U) {
                    dirtyIndices.push_back(i);
                }
            }
        } else {
            dirtyIndices.resize(static_cast<size_t>(tileCount));
            for (int i = 0; i < tileCount; ++i) {
                dirtyIndices[static_cast<size_t>(i)] = i;
            }
        }

        // Copy optional writeMask once
        std::vector<uint8_t> maskBytes;
        sr_tile::BlockMaskView maskView{};
        if (maskBlocksArr != nullptr && maskBw > 0 && maskBh > 0 && blockOutSize > 0) {
            const int64_t needed = static_cast<int64_t>(maskBw) * static_cast<int64_t>(maskBh);
            if (needed <= 0 || needed > static_cast<int64_t>(env->GetArrayLength(maskBlocksArr))) {
                return JNI_FALSE;
            }
            maskBytes.resize(static_cast<size_t>(needed));
            env->GetByteArrayRegion(
                    maskBlocksArr, 0, static_cast<jsize>(needed),
                    reinterpret_cast<jbyte *>(maskBytes.data()));
            if (env->ExceptionCheck()) {
                env->ExceptionClear();
                return JNI_FALSE;
            }
            maskView = {maskBytes.data(), maskBw, maskBh, blockOutSize};
        }

        // Resolve optional cancel callback method once
        jmethodID midIsCancelled = nullptr;
        if (cancelCheckObj != nullptr) {
            jclass cancelCls = env->GetObjectClass(cancelCheckObj);
            if (cancelCls != nullptr) {
                midIsCancelled = env->GetMethodID(cancelCls, "isCancelled", "()Z");
                env->DeleteLocalRef(cancelCls);
                if (env->ExceptionCheck()) {
                    env->ExceptionClear();
                    midIsCancelled = nullptr;
                }
            }
        }

        // Lock bitmaps ONCE for the entire grid!
        AndroidBitmapInfo srcInfo{}, dstInfo{}, alphaInfo{};
        void *srcPixels = nullptr, *dstPixels = nullptr, *alphaPixels = nullptr;
        ScopedBitmapUnlock srcGuard, dstGuard, alphaGuard;
        if (!srcGuard.lock(env, extractSrcBitmap, &srcInfo, &srcPixels)) {
            return JNI_FALSE;
        }
        if (!dstGuard.lock(env, dstBitmap, &dstInfo, &dstPixels)) {
            return JNI_FALSE;
        }
        sr_tile::LockedBitmap alphaLocked{};
        const sr_tile::LockedBitmap *alphaPtr = nullptr;
        const bool applyAlpha = (applyAlphaFromSrc == JNI_TRUE);
        if (applyAlpha) {
            if (blendAlphaSrcBitmap == nullptr) {
                return JNI_FALSE;
            }
            if (env->IsSameObject(blendAlphaSrcBitmap, extractSrcBitmap) == JNI_TRUE) {
                alphaLocked = {static_cast<const uint8_t *>(srcPixels),
                               static_cast<int>(srcInfo.width),
                               static_cast<int>(srcInfo.height),
                               srcInfo.stride};
                alphaPtr = &alphaLocked;
            } else {
                if (!alphaGuard.lock(env, blendAlphaSrcBitmap, &alphaInfo, &alphaPixels)) {
                    return JNI_FALSE;
                }
                alphaLocked = {static_cast<const uint8_t *>(alphaPixels),
                               static_cast<int>(alphaInfo.width),
                               static_cast<int>(alphaInfo.height),
                               alphaInfo.stride};
                alphaPtr = &alphaLocked;
            }
        }

        const sr_tile::LockedBitmap srcLocked{
                static_cast<const uint8_t *>(srcPixels),
                static_cast<int>(srcInfo.width),
                static_cast<int>(srcInfo.height),
                srcInfo.stride};
        const sr_tile::LockedMutableBitmap dstLocked{
                static_cast<uint8_t *>(dstPixels),
                static_cast<int>(dstInfo.width),
                static_cast<int>(dstInfo.height),
                dstInfo.stride};

        if (hasDirtyMask) {
            if (!sr_tile::resetPartialStripPass(
                        stripHandle, dstLocked.width, effectiveTileOutSize, overlapOut)) {
                return JNI_FALSE;
            }
        }

        int fastRoutedCount = 0;
        int mildEdgeCount = 0;
        auto writeStats = [&](int status, int inferred, int solid, int smooth) {
            const jint stats6[6] = {status, inferred, solid, smooth, fastRoutedCount, mildEdgeCount};
            env->SetIntArrayRegion(outStatsArr, 0, (statsLen >= 6) ? 6 : 4, stats6);
        };
        auto flushNonDirtyRange = [&](int fromIncl, int toExcl) -> bool {
            if (!hasDirtyMask) return true;
            for (int idx = fromIncl; idx < toExcl; ++idx) {
                const PackedTileStep step = unpackTileStep(packed.data() + idx * kTilePackStride);
                const bool isLastInRow = (step.tx == gridCols - 1);
                if (!sr_tile::blendPartialGridTileLocked(
                            nullptr, alphaPtr, dstLocked,
                            effectiveTileOutSize, overlapOut,
                            step.dstX, step.dstY,
                            step.validX0, step.validY0, step.validW, step.validH,
                            step.hasLeft(), step.hasTop(), step.keepRight(), step.keepBottom(),
                            /*isDirty=*/false, isLastInRow, applyAlpha,
                            stripHandle, maskView, effOutFmt)) {
                    return false;
                }
            }
            return true;
        };

        auto slotEffectiveOutPtr = [&](int slotIdx) -> void * {
            const int s = static_cast<int>(static_cast<unsigned>(slotIdx) % static_cast<unsigned>(NativeQnnSession::kSlotCount));
            return needResample ? static_cast<void *>(sess->resampleBuf[s].data()) : sess->outPtr[s];
        };

        auto blendDirtyTilePtr = [&](int tileIdx, const void *rawOutPtr, int rawOutFmt, int scratchSlot, bool doResample) -> bool {
            const int s = static_cast<int>(static_cast<unsigned>(scratchSlot) % static_cast<unsigned>(NativeQnnSession::kSlotCount));
            const void *tileOutPtr = rawOutPtr;
            int blendFmt = rawOutFmt;
            if (doResample && needResample) {
                const int resampFmt = (rawOutFmt == sr_tile::kBufFmtNhwcUint8 ||
                                       rawOutFmt == sr_tile::kBufFmtNhwcUint8Luma)
                        ? rawOutFmt
                        : sr_tile::kBufFmtNchwFp32;
                const size_t needBytes = static_cast<size_t>(effectiveTileOutSize) *
                        static_cast<size_t>(effectiveTileOutSize) *
                        sr_tile::bufferFormatChannels(resampFmt) *
                        sr_tile::bufferFormatElemBytes(resampFmt);
                if (sess->resampleBuf[s].size() < needBytes) {
                    sess->resampleBuf[s].resize(needBytes);
                }
                if (!sr_tile::resampleTileLocked(
                            rawOutPtr, sess->rawTileOutSize, rawOutFmt,
                            sess->resampleBuf[s].data(), effectiveTileOutSize, resampFmt)) {
                    return false;
                }
                tileOutPtr = sess->resampleBuf[s].data();
                blendFmt = resampFmt;
            }
            const PackedTileStep step = unpackTileStep(packed.data() + tileIdx * kTilePackStride);
            if (!hasDirtyMask) {
                return sr_tile::blendTileRowStripLocked(
                        tileOutPtr, alphaPtr, dstLocked,
                        effectiveTileOutSize, overlapOut,
                        step.dstX, step.dstY,
                        step.validX0, step.validY0, step.validW, step.validH,
                        step.hasLeft(), step.hasTop(), step.keepRight(), step.keepBottom(),
                        applyAlpha, stripHandle, maskView, blendFmt);
            } else {
                const bool isLastInRow = (step.tx == gridCols - 1);
                return sr_tile::blendPartialGridTileLocked(
                        tileOutPtr, alphaPtr, dstLocked,
                        effectiveTileOutSize, overlapOut,
                        step.dstX, step.dstY,
                        step.validX0, step.validY0, step.validW, step.validH,
                        step.hasLeft(), step.hasTop(), step.keepRight(), step.keepBottom(),
                        /*isDirty=*/true, isLastInRow, applyAlpha,
                        stripHandle, maskView, blendFmt);
            }
        };

        auto blendDirtyTile = [&](int tileIdx, int slotIdx, bool doResample) -> bool {
            const int s = static_cast<int>(static_cast<unsigned>(slotIdx) % static_cast<unsigned>(NativeQnnSession::kSlotCount));
            return blendDirtyTilePtr(tileIdx, slotEffectiveOutPtr(s), effOutFmt, s, doResample);
        };

        const int dirtyCount = static_cast<int>(dirtyIndices.size());
        if (dirtyCount == 0) {
            if (!flushNonDirtyRange(0, tileCount)) {
                writeStats(-1, 0, 0, 0);
                return JNI_FALSE;
            }
            writeStats(0, 0, 0, 0);
            return JNI_TRUE;
        }

        std::vector<int> dirtyModes(static_cast<size_t>(dirtyCount), sr_tile::kTileNeural);
        std::vector<float> solidColors(static_cast<size_t>(dirtyCount) * 3U, 0.0f);
        int solidCount = 0;
        int smoothCount = 0;
        const bool unpremul = (unpremultiplyExtractAlpha == JNI_TRUE);
        bool slotIsFast[NativeQnnSession::kSlotCount] = {false, false};

        auto scanToNextNeural = [&](int startDirtyPos, int extractSlot) -> int {
            const int s = static_cast<int>(static_cast<unsigned>(extractSlot) % static_cast<unsigned>(NativeQnnSession::kSlotCount));
            float rgbScratch[3] = {0.0f, 0.0f, 0.0f};
            for (int p = startDirtyPos; p < dirtyCount; ++p) {
                const int tileIdx = dirtyIndices[static_cast<size_t>(p)];
                const PackedTileStep step = unpackTileStep(packed.data() + tileIdx * kTilePackStride);
                const int mode = sr_tile::probeAndExtractRoutedLocked(
                        srcLocked,
                        sess->inPtr[s],
                        fastSess ? fastSess->inPtr[s] : nullptr,
                        srcCoordinateScale * step.srcX,
                        srcCoordinateScale * step.srcY,
                        sess->tileSize,
                        unpremul,
                        sess->inputBufferFormat,
                        fastSess ? fastSess->inputBufferFormat : sess->inputBufferFormat,
                        tier15Enabled,
                        fastSess ? static_cast<int>(enafEdgePermille) : 0,
                        rgbScratch);
                if (mode == sr_tile::kTileError) {
                    return -2;
                }
                dirtyModes[static_cast<size_t>(p)] = mode;
                if (mode == sr_tile::kTileSolid) {
                    solidColors[static_cast<size_t>(p) * 3U + 0U] = rgbScratch[0];
                    solidColors[static_cast<size_t>(p) * 3U + 1U] = rgbScratch[1];
                    solidColors[static_cast<size_t>(p) * 3U + 2U] = rgbScratch[2];
                    solidCount++;
                } else if (mode == sr_tile::kTileSmooth) {
                    smoothCount++;
                } else if (mode == sr_tile::kTileMildEdge) {
                    smoothCount++;
                    mildEdgeCount++;
                } else if (mode == sr_tile::kTileFastNeural) {
                    slotIsFast[s] = true;
                    fastRoutedCount++;
                    return p;
                } else {
                    slotIsFast[s] = false;
                    return p;
                }
            }
            return dirtyCount;
        };
        auto blendBypassAndGapRange = [&](int fromPos, int toPosExcl, int prevBlendedTileIdx, int scratchSlot) -> bool {
            int cursorTileIdx = prevBlendedTileIdx + 1;
            void *scratchOut = slotEffectiveOutPtr(scratchSlot);
            for (int p = fromPos; p < toPosExcl; ++p) {
                const int tileIdx = dirtyIndices[static_cast<size_t>(p)];
                if (!flushNonDirtyRange(cursorTileIdx, tileIdx)) return false;
                const PackedTileStep step = unpackTileStep(packed.data() + tileIdx * kTilePackStride);
                const int mode = dirtyModes[static_cast<size_t>(p)];
                const size_t cBase = static_cast<size_t>(p) * 3U;
                if (!sr_tile::synthesizeBypassLocked(
                            &srcLocked,
                            scratchOut,
                            srcCoordinateScale * step.srcX,
                            srcCoordinateScale * step.srcY,
                            sess->tileSize,
                            effectiveTileOutSize,
                            unpremul,
                            effOutFmt,
                            mode,
                            solidColors[cBase + 0U],
                            solidColors[cBase + 1U],
                            solidColors[cBase + 2U])) {
                    return false;
                }
                if (!blendDirtyTile(tileIdx, scratchSlot, /*doResample=*/false)) return false;
                cursorTileIdx = tileIdx + 1;
            }
            const int endTileExcl = (toPosExcl < dirtyCount)
                    ? dirtyIndices[static_cast<size_t>(toPosExcl)]
                    : tileCount;
            return flushNonDirtyRange(cursorTileIdx, endTileExcl);
        };

        if (checkCancelled(env, cancelCheckObj, midIsCancelled)) {
            writeStats(1, 0, solidCount, smoothCount);
            return JNI_TRUE;
        }

        const int firstNeuralPos = scanToNextNeural(0, /*extractSlot=*/0);
        if (firstNeuralPos == -2) {
            writeStats(-1, 0, solidCount, smoothCount);
            return JNI_FALSE;
        }
        if (firstNeuralPos >= dirtyCount) {
            if (!blendBypassAndGapRange(0, dirtyCount, /*prevBlendedTileIdx=*/-1, /*scratchSlot=*/0)) {
                writeStats(-1, 0, solidCount, smoothCount);
                return JNI_FALSE;
            }
            writeStats(0, 0, solidCount, smoothCount);
            return JNI_TRUE;
        }

        // Flush leading bypass / non-dirty tiles into free slot 1 while slot 0 holds firstNeuralPos
        if (!blendBypassAndGapRange(0, firstNeuralPos, /*prevBlendedTileIdx=*/-1, /*scratchSlot=*/1)) {
            writeStats(-1, 0, solidCount, smoothCount);
            return JNI_FALSE;
        }

        // Serialize runtime worker access, vote HTP PerfProfile (Burst / SustainedHigh / Balanced)
        // on NpuPipeWorker's FastRPC thread, and RAII-schedule debounced Idle relaxation.
        ScopedHtpPerfExecution perfGuard(rt, decodeJniPerfProfile(perfProfileInt));
        NpuPipeWorker &worker = rt.npuWorker();

        int neuralCount = 0;
        int prevNeuralPos = -1;
        int curNeuralPos = firstNeuralPos;

        // Synchronous double-buffered 2-slot ION pipeline with per-tile ENAF dual-session
        // routing (heavySess vs fastSess) overlapping NPU tile k with NEON blend of k-1 & probe of k+1.
        while (curNeuralPos < dirtyCount) {
            const int curSlot = neuralCount & 1;
            const int altSlot = (neuralCount + 1) & 1;
            neuralCount++;

            NativeQnnSession *curSess = (fastSess && slotIsFast[curSlot]) ? fastSess : sess;
            NpuPipeWorker::Job job{};
            job.kind = NpuPipeWorker::Job::Kind::ExecuteGraph;
            job.qi = rt.qi();
            job.graph = curSess->graph;
            job.inTensor = &curSess->inTensor[curSlot];
            job.outTensor = &curSess->outTensor[curSlot];
            worker.submit(job);
            bool cpuOk = true;
            bool cpuCancelled = false;
            int nextNeuralPos = dirtyCount;

            if (prevNeuralPos >= 0) {
                const int prevTileIdx = dirtyIndices[static_cast<size_t>(prevNeuralPos)];
                NativeQnnSession *prevSess = (fastSess && slotIsFast[altSlot]) ? fastSess : sess;
                cpuOk = blendDirtyTilePtr(prevTileIdx, prevSess->outPtr[altSlot], prevSess->outputBufferFormat, altSlot, /*doResample=*/true);
                if (cpuOk) {
                    cpuOk = blendBypassAndGapRange(
                            prevNeuralPos + 1, curNeuralPos, prevTileIdx, altSlot);
                }
            }
            if (cpuOk) {
                cpuCancelled = checkCancelled(env, cancelCheckObj, midIsCancelled);
            }
            if (cpuOk && !cpuCancelled) {
                nextNeuralPos = scanToNextNeural(curNeuralPos + 1, altSlot);
                if (nextNeuralPos == -2) {
                    cpuOk = false;
                }
            }

            const QnnErrorHandle npuErr = worker.wait();
            if (npuErr != kQnnSuccess) {
                LOGE("nativeExecuteTileGrid: QnnGraph_execute failed err=%llu at tile %d",
                     static_cast<unsigned long long>(npuErr), neuralCount - 1);
                writeStats(-1, neuralCount - 1, solidCount, smoothCount);
                return JNI_FALSE;
            }
            if (!cpuOk) {
                writeStats(-1, neuralCount, solidCount, smoothCount);
                return JNI_FALSE;
            }
            if (cpuCancelled || checkCancelled(env, cancelCheckObj, midIsCancelled)) {
                writeStats(1, neuralCount, solidCount, smoothCount);
                return JNI_TRUE;
            }

            prevNeuralPos = curNeuralPos;
            curNeuralPos = nextNeuralPos;
        }

        const int lastSlot = (neuralCount - 1) & 1;
        const int lastNeuralTileIdx = dirtyIndices[static_cast<size_t>(prevNeuralPos)];
        NativeQnnSession *lastSess = (fastSess && slotIsFast[lastSlot]) ? fastSess : sess;
        if (!blendDirtyTilePtr(lastNeuralTileIdx, lastSess->outPtr[lastSlot], lastSess->outputBufferFormat, lastSlot, /*doResample=*/true) ||
            !blendBypassAndGapRange(prevNeuralPos + 1, dirtyCount, lastNeuralTileIdx, lastSlot)) {
            writeStats(-1, neuralCount, solidCount, smoothCount);
            return JNI_FALSE;
        }
        writeStats(0, neuralCount, solidCount, smoothCount);
        return JNI_TRUE;
    } catch (const std::bad_alloc &) {
        LOGE("nativeExecuteTileGrid: bad_alloc");
        return JNI_FALSE;
    }
}

JNIEXPORT jboolean JNICALL
Java_com_hippo_ehviewer_enhance_NativeQnnBridge_nativeExecuteRoiAtlas(
        JNIEnv *env,
        jclass,
        jlong handle,
        jobject extractSrcBitmap,
        jobject blendAlphaSrcBitmap,
        jobject dstBitmap,
        jint mode,
        jintArray packedRoisArr,
        jint roiCount,
        jintArray atlasPatchRectsArr,
        jint atlasPatchCount,
        jbyteArray maskBlocksArr,
        jint maskBw,
        jint maskBh,
        jint blockOutSize,
        jboolean unpremultiplyExtractAlpha,
        jboolean applyAlphaFromSrc,
        jint effectiveTileOutSize,
        jint overlapOut,
        jint perfProfileInt,
        jlong fastHandle,
        jint enafEdgePermille,
        jboolean enableTier15,
        jobject cancelCheckObj,
        jintArray outStatsArr) {
    constexpr int kRoiPackStride = 9;
    if (handle == 0 || !extractSrcBitmap || !dstBitmap || !packedRoisArr ||
        roiCount <= 0 || effectiveTileOutSize <= 0 ||
        !outStatsArr || env->GetArrayLength(outStatsArr) < 4) {
        return JNI_FALSE;
    }
    if (env->GetArrayLength(packedRoisArr) < roiCount * kRoiPackStride) {
        return JNI_FALSE;
    }
    if (mode == 0 && roiCount > 2) {
        return JNI_FALSE;
    }
    if (mode == 1 && (!atlasPatchRectsArr || atlasPatchCount <= 0 ||
                      env->GetArrayLength(atlasPatchRectsArr) < atlasPatchCount * 6)) {
        return JNI_FALSE;
    }

    auto *sess = reinterpret_cast<NativeQnnSession *>(handle);
    if (sess->isRifeSession || sess->nativeScale < 2) {
        return JNI_FALSE;
    }
    NativeQnnSession *fastSess = nullptr;
    if (mode == 0 && fastHandle != 0 && fastHandle != handle && enafEdgePermille > 0) {
        auto *cand = reinterpret_cast<NativeQnnSession *>(fastHandle);
        if (!cand->isRifeSession &&
            cand->tileSize == sess->tileSize &&
            cand->nativeScale == sess->nativeScale) {
            fastSess = cand;
        }
    }
    const bool tier15Enabled = (enableTier15 == JNI_TRUE);
    const int statsLen = env->GetArrayLength(outStatsArr);
    auto &rt = QnnHtpRuntime::instance();
    const bool needResample = (sess->rawTileOutSize != effectiveTileOutSize);
    const int effOutFmt = !needResample
            ? sess->outputBufferFormat
            : ((sess->outputBufferFormat == sr_tile::kBufFmtNhwcUint8 ||
                sess->outputBufferFormat == sr_tile::kBufFmtNhwcUint8Luma)
                    ? sess->outputBufferFormat
                    : sr_tile::kBufFmtNchwFp32);
    const size_t effOutBytes =
            static_cast<size_t>(effectiveTileOutSize) *
            static_cast<size_t>(effectiveTileOutSize) *
            sr_tile::bufferFormatChannels(effOutFmt) *
            sr_tile::bufferFormatElemBytes(effOutFmt);

    try {
        for (int s = 0; s < NativeQnnSession::kSlotCount; ++s) {
            if (needResample && sess->resampleBuf[s].size() < effOutBytes) {
                sess->resampleBuf[s].resize(effOutBytes);
            }
        }

        std::vector<int32_t> rois(static_cast<size_t>(roiCount) * kRoiPackStride);
        env->GetIntArrayRegion(packedRoisArr, 0, roiCount * kRoiPackStride, rois.data());
        std::vector<int32_t> atlasRects;
        if (mode == 1) {
            atlasRects.resize(static_cast<size_t>(atlasPatchCount) * 6U);
            env->GetIntArrayRegion(atlasPatchRectsArr, 0, atlasPatchCount * 6, atlasRects.data());
        }
        if (env->ExceptionCheck()) {
            env->ExceptionClear();
            return JNI_FALSE;
        }

        std::vector<uint8_t> maskBytes;
        sr_tile::BlockMaskView maskView{};
        if (maskBlocksArr != nullptr && maskBw > 0 && maskBh > 0 && blockOutSize > 0) {
            const int64_t needed = static_cast<int64_t>(maskBw) * static_cast<int64_t>(maskBh);
            if (needed <= 0 || needed > static_cast<int64_t>(env->GetArrayLength(maskBlocksArr))) {
                return JNI_FALSE;
            }
            maskBytes.resize(static_cast<size_t>(needed));
            env->GetByteArrayRegion(
                    maskBlocksArr, 0, static_cast<jsize>(needed),
                    reinterpret_cast<jbyte *>(maskBytes.data()));
            if (env->ExceptionCheck()) {
                env->ExceptionClear();
                return JNI_FALSE;
            }
            maskView = {maskBytes.data(), maskBw, maskBh, blockOutSize};
        }

        jmethodID midIsCancelled = nullptr;
        if (cancelCheckObj != nullptr) {
            jclass cancelCls = env->GetObjectClass(cancelCheckObj);
            if (cancelCls != nullptr) {
                midIsCancelled = env->GetMethodID(cancelCls, "isCancelled", "()Z");
                env->DeleteLocalRef(cancelCls);
                if (env->ExceptionCheck()) {
                    env->ExceptionClear();
                    midIsCancelled = nullptr;
                }
            }
        }

        int fastRoutedCount = 0;
        int mildEdgeCount = 0;
        auto writeStats = [&](int status, int inferred, int solid, int smooth) {
            const jint stats6[6] = {status, inferred, solid, smooth, fastRoutedCount, mildEdgeCount};
            env->SetIntArrayRegion(outStatsArr, 0, (statsLen >= 6) ? 6 : 4, stats6);
        };

        if (checkCancelled(env, cancelCheckObj, midIsCancelled)) {
            writeStats(1, 0, 0, 0);
            return JNI_TRUE;
        }

        AndroidBitmapInfo srcInfo{}, dstInfo{}, alphaInfo{};
        void *srcPixels = nullptr, *dstPixels = nullptr, *alphaPixels = nullptr;
        ScopedBitmapUnlock srcGuard, dstGuard, alphaGuard;
        if (!srcGuard.lock(env, extractSrcBitmap, &srcInfo, &srcPixels) ||
            !dstGuard.lock(env, dstBitmap, &dstInfo, &dstPixels)) {
            return JNI_FALSE;
        }
        sr_tile::LockedBitmap alphaLocked{};
        const sr_tile::LockedBitmap *alphaPtr = nullptr;
        const bool applyAlpha = (applyAlphaFromSrc == JNI_TRUE);
        if (applyAlpha) {
            if (blendAlphaSrcBitmap == nullptr) return JNI_FALSE;
            if (env->IsSameObject(blendAlphaSrcBitmap, extractSrcBitmap) == JNI_TRUE) {
                alphaLocked = {static_cast<const uint8_t *>(srcPixels),
                               static_cast<int>(srcInfo.width),
                               static_cast<int>(srcInfo.height),
                               srcInfo.stride};
                alphaPtr = &alphaLocked;
            } else {
                if (!alphaGuard.lock(env, blendAlphaSrcBitmap, &alphaInfo, &alphaPixels)) {
                    return JNI_FALSE;
                }
                alphaLocked = {static_cast<const uint8_t *>(alphaPixels),
                               static_cast<int>(alphaInfo.width),
                               static_cast<int>(alphaInfo.height),
                               alphaInfo.stride};
                alphaPtr = &alphaLocked;
            }
        }

        const sr_tile::LockedBitmap srcLocked{
                static_cast<const uint8_t *>(srcPixels),
                static_cast<int>(srcInfo.width),
                static_cast<int>(srcInfo.height),
                srcInfo.stride};
        const sr_tile::LockedMutableBitmap dstLocked{
                static_cast<uint8_t *>(dstPixels),
                static_cast<int>(dstInfo.width),
                static_cast<int>(dstInfo.height),
                dstInfo.stride};
        const bool unpremul = (unpremultiplyExtractAlpha == JNI_TRUE);

        auto blendOneRoiFromRaw = [&](int roiIdx, const void *rawOutPtr, int rawOutFmt, int scratchSlot, bool doResample) -> bool {
            const int s = scratchSlot & 1;
            const void *tileOutPtr = rawOutPtr;
            int blendFmt = rawOutFmt;
            if (doResample && needResample) {
                const int resampFmt = (rawOutFmt == sr_tile::kBufFmtNhwcUint8 ||
                                       rawOutFmt == sr_tile::kBufFmtNhwcUint8Luma)
                        ? rawOutFmt
                        : sr_tile::kBufFmtNchwFp32;
                const size_t needBytes = static_cast<size_t>(effectiveTileOutSize) *
                        static_cast<size_t>(effectiveTileOutSize) *
                        sr_tile::bufferFormatChannels(resampFmt) *
                        sr_tile::bufferFormatElemBytes(resampFmt);
                if (sess->resampleBuf[s].size() < needBytes) {
                    sess->resampleBuf[s].resize(needBytes);
                }
                if (!sr_tile::resampleTileLocked(
                            rawOutPtr, sess->rawTileOutSize, rawOutFmt,
                            sess->resampleBuf[s].data(), effectiveTileOutSize, resampFmt)) {
                    return false;
                }
                tileOutPtr = sess->resampleBuf[s].data();
                blendFmt = resampFmt;
            }
            const int32_t *r = rois.data() + roiIdx * kRoiPackStride;
            const int flags = r[8];
            return sr_tile::blendRoiLocked(
                    tileOutPtr, alphaPtr, dstLocked,
                    effectiveTileOutSize, overlapOut,
                    r[2], r[3], r[4], r[5], r[6], r[7],
                    (flags & 1) != 0, (flags & 2) != 0, (flags & 4) != 0, (flags & 8) != 0,
                    applyAlpha, maskView, blendFmt);
        };

        if (mode == 1) {
            if (!sr_tile::extractAtlasPatchesLocked(
                        srcLocked, sess->inPtr[0], sess->tileSize,
                        atlasRects.data(), atlasPatchCount, unpremul, sess->inputBufferFormat)) {
                writeStats(-1, 0, 0, 0);
                return JNI_FALSE;
            }
            ScopedHtpPerfExecution perfGuard(rt, decodeJniPerfProfile(perfProfileInt));
            NpuPipeWorker &worker = rt.npuWorker();
            NpuPipeWorker::Job job{};
            job.kind = NpuPipeWorker::Job::Kind::ExecuteGraph;
            job.qi = rt.qi();
            job.graph = sess->graph;
            job.inTensor = &sess->inTensor[0];
            job.outTensor = &sess->outTensor[0];
            worker.submit(job);
            const QnnErrorHandle err = worker.wait();
            if (err != kQnnSuccess) {
                LOGE("nativeExecuteRoiAtlas(Atlas): QnnGraph_execute failed err=%llu",
                     static_cast<unsigned long long>(err));
                writeStats(-1, 0, 0, 0);
                return JNI_FALSE;
            }
            if (checkCancelled(env, cancelCheckObj, midIsCancelled)) {
                writeStats(1, 1, 0, 0);
                return JNI_TRUE;
            }
            const void *tileOutPtr = sess->outPtr[0];
            int blendFmt = sess->outputBufferFormat;
            if (needResample) {
                if (!sr_tile::resampleTileLocked(
                            sess->outPtr[0], sess->rawTileOutSize, sess->outputBufferFormat,
                            sess->resampleBuf[0].data(), effectiveTileOutSize, effOutFmt)) {
                    writeStats(-1, 1, 0, 0);
                    return JNI_FALSE;
                }
                tileOutPtr = sess->resampleBuf[0].data();
                blendFmt = effOutFmt;
            }
            for (int i = 0; i < roiCount; ++i) {
                if (!blendOneRoiFromRaw(i, tileOutPtr, blendFmt, 0, /*doResample=*/false)) {
                    writeStats(-1, 1, 0, 0);
                    return JNI_FALSE;
                }
            }
            writeStats(0, 1, 0, 0);
            return JNI_TRUE;
        }

        int roiMode[2] = {sr_tile::kTileNeural, sr_tile::kTileNeural};
        bool roiIsFast[2] = {false, false};
        float solidRgb[2][3] = {{0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f}};
        int solidCount = 0;
        int smoothCount = 0;
        int neuralIndices[2] = {-1, -1};
        int neuralTotal = 0;

        auto probeRoiIntoSlot = [&](int roiIdx) -> bool {
            const int32_t *r = rois.data() + roiIdx * kRoiPackStride;
            const int m = sr_tile::probeAndExtractRoutedLocked(
                    srcLocked,
                    sess->inPtr[roiIdx],
                    fastSess ? fastSess->inPtr[roiIdx] : nullptr,
                    r[0],
                    r[1],
                    sess->tileSize,
                    unpremul,
                    sess->inputBufferFormat,
                    fastSess ? fastSess->inputBufferFormat : sess->inputBufferFormat,
                    tier15Enabled,
                    fastSess ? static_cast<int>(enafEdgePermille) : 0,
                    solidRgb[roiIdx]);
            if (m == sr_tile::kTileError) return false;
            roiMode[roiIdx] = m;
            if (m == sr_tile::kTileSolid) {
                solidCount++;
            } else if (m == sr_tile::kTileSmooth) {
                smoothCount++;
            } else if (m == sr_tile::kTileMildEdge) {
                smoothCount++;
                mildEdgeCount++;
            } else if (m == sr_tile::kTileFastNeural) {
                roiIsFast[roiIdx] = true;
                fastRoutedCount++;
                neuralIndices[neuralTotal++] = roiIdx;
            } else {
                roiIsFast[roiIdx] = false;
                neuralIndices[neuralTotal++] = roiIdx;
            }
            return true;
        };

        auto blendBypassRoi = [&](int roiIdx) -> bool {
            const int32_t *r = rois.data() + roiIdx * kRoiPackStride;
            if (sess->resampleBuf[roiIdx].size() < effOutBytes) {
                sess->resampleBuf[roiIdx].resize(effOutBytes);
            }
            void *scratchOut = needResample
                    ? static_cast<void *>(sess->resampleBuf[roiIdx].data())
                    : sess->outPtr[roiIdx];
            if (!sr_tile::synthesizeBypassLocked(
                        &srcLocked,
                        scratchOut,
                        r[0],
                        r[1],
                        sess->tileSize,
                        effectiveTileOutSize,
                        unpremul,
                        effOutFmt,
                        roiMode[roiIdx],
                        solidRgb[roiIdx][0],
                        solidRgb[roiIdx][1],
                        solidRgb[roiIdx][2])) {
                return false;
            }
            return blendOneRoiFromRaw(roiIdx, scratchOut, effOutFmt, roiIdx, /*doResample=*/false);
        };

        if (!probeRoiIntoSlot(0)) {
            writeStats(-1, 0, solidCount, smoothCount);
            return JNI_FALSE;
        }
        if (roiMode[0] == sr_tile::kTileSolid ||
            roiMode[0] == sr_tile::kTileSmooth ||
            roiMode[0] == sr_tile::kTileMildEdge) {
            if (!blendBypassRoi(0)) {
                writeStats(-1, 0, solidCount, smoothCount);
                return JNI_FALSE;
            }
            if (roiCount == 2 && !probeRoiIntoSlot(1)) {
                writeStats(-1, 0, solidCount, smoothCount);
                return JNI_FALSE;
            }
            if (roiCount == 2 && (roiMode[1] == sr_tile::kTileSolid ||
                                  roiMode[1] == sr_tile::kTileSmooth ||
                                  roiMode[1] == sr_tile::kTileMildEdge)) {
                if (!blendBypassRoi(1)) {
                    writeStats(-1, 0, solidCount, smoothCount);
                    return JNI_FALSE;
                }
            }
        }

        if (neuralTotal == 0) {
            writeStats(0, 0, solidCount, smoothCount);
            return JNI_TRUE;
        }

        ScopedHtpPerfExecution perfGuard(rt, decodeJniPerfProfile(perfProfileInt));
        NpuPipeWorker &worker = rt.npuWorker();

        const int firstIdx = neuralIndices[0];
        NativeQnnSession *firstSess = (fastSess && roiIsFast[firstIdx]) ? fastSess : sess;
        NpuPipeWorker::Job job0{};
        job0.kind = NpuPipeWorker::Job::Kind::ExecuteGraph;
        job0.qi = rt.qi();
        job0.graph = firstSess->graph;
        job0.inTensor = &firstSess->inTensor[firstIdx];
        job0.outTensor = &firstSess->outTensor[firstIdx];
        worker.submit(job0);

        bool probe1Ok = true;
        if (roiCount == 2 && firstIdx == 0) {
            probe1Ok = probeRoiIntoSlot(1);
            if (probe1Ok && (roiMode[1] == sr_tile::kTileSolid ||
                             roiMode[1] == sr_tile::kTileSmooth ||
                             roiMode[1] == sr_tile::kTileMildEdge)) {
                probe1Ok = blendBypassRoi(1);
            }
        }

        const QnnErrorHandle err0 = worker.wait();
        if (err0 != kQnnSuccess || !probe1Ok) {
            writeStats(-1, err0 == kQnnSuccess ? 1 : 0, solidCount, smoothCount);
            return JNI_FALSE;
        }
        if (checkCancelled(env, cancelCheckObj, midIsCancelled)) {
            writeStats(1, 1, solidCount, smoothCount);
            return JNI_TRUE;
        }

        if (neuralTotal == 2) {
            const int secIdx = neuralIndices[1];
            NativeQnnSession *secSess = (fastSess && roiIsFast[secIdx]) ? fastSess : sess;
            NpuPipeWorker::Job job1{};
            job1.kind = NpuPipeWorker::Job::Kind::ExecuteGraph;
            job1.qi = rt.qi();
            job1.graph = secSess->graph;
            job1.inTensor = &secSess->inTensor[secIdx];
            job1.outTensor = &secSess->outTensor[secIdx];
            worker.submit(job1);

            const bool blend0Ok = blendOneRoiFromRaw(
                    firstIdx, firstSess->outPtr[firstIdx], firstSess->outputBufferFormat, firstIdx, /*doResample=*/true);
            const QnnErrorHandle err1 = worker.wait();
            if (!blend0Ok || err1 != kQnnSuccess) {
                writeStats(-1, err1 == kQnnSuccess ? 2 : 1, solidCount, smoothCount);
                return JNI_FALSE;
            }
            if (checkCancelled(env, cancelCheckObj, midIsCancelled)) {
                writeStats(1, 2, solidCount, smoothCount);
                return JNI_TRUE;
            }
            if (!blendOneRoiFromRaw(
                        secIdx, secSess->outPtr[secIdx], secSess->outputBufferFormat, secIdx, /*doResample=*/true)) {
                writeStats(-1, 2, solidCount, smoothCount);
                return JNI_FALSE;
            }
            writeStats(0, 2, solidCount, smoothCount);
            return JNI_TRUE;
        }

        if (!blendOneRoiFromRaw(
                    firstIdx, firstSess->outPtr[firstIdx], firstSess->outputBufferFormat, firstIdx, /*doResample=*/true)) {
            writeStats(-1, 1, solidCount, smoothCount);
            return JNI_FALSE;
        }
        writeStats(0, 1, solidCount, smoothCount);
        return JNI_TRUE;
    } catch (const std::bad_alloc &) {
        LOGE("nativeExecuteRoiAtlas: bad_alloc");
        return JNI_FALSE;
    }
}

JNIEXPORT jlong JNICALL
Java_com_hippo_ehviewer_enhance_NativeQnnBridge_nativeOpenRifeSession(
        JNIEnv *env,
        jclass,
        jstring htpPathObj,
        jstring sysPathObj,
        jstring ctxBinPathObj,
        jint perfProfileInt,
        jintArray outMeta) {
    (void)perfProfileInt;
    if (!htpPathObj || !sysPathObj || !ctxBinPathObj || !outMeta || env->GetArrayLength(outMeta) < 4) {
        return 0;
    }
    const std::string htpPath = jstringToStdString(env, htpPathObj);
    const std::string sysPath = jstringToStdString(env, sysPathObj);
    const std::string ctxBinPath = jstringToStdString(env, ctxBinPathObj);
    if (htpPath.empty() || sysPath.empty() || ctxBinPath.empty()) {
        return 0;
    }

    auto &rt = QnnHtpRuntime::instance();
    if (!rt.ensureReady(htpPath, sysPath)) {
        return 0;
    }

    std::ifstream ifs(ctxBinPath, std::ios::binary | std::ios::ate);
    if (!ifs) {
        return 0;
    }
    const std::streamoff fsize = ifs.tellg();
    if (fsize <= 0 || fsize > 256LL * 1024LL * 1024LL) {
        return 0;
    }
    std::vector<uint8_t> binData;
    try {
        binData.resize(static_cast<size_t>(fsize));
    } catch (const std::bad_alloc &) {
        return 0;
    }
    ifs.seekg(0);
    if (!ifs.read(reinterpret_cast<char *>(binData.data()), fsize)) {
        return 0;
    }
    ifs.close();

    const QnnSysInterface *si = rt.si();
    QnnSystemContextHandle sysCtx = nullptr;
    if (si->v.systemContextCreate(&sysCtx) != kQnnSuccess || !sysCtx) {
        return 0;
    }
    struct SysCtxGuard {
        const QnnSysInterface *si;
        QnnSystemContextHandle h;
        ~SysCtxGuard() {
            if (si && h) si->v.systemContextFree(h);
        }
    } sysGuard{si, sysCtx};

    const QnnSysBinaryInfo *binInfo = nullptr;
    QnnContextBinarySize binInfoSize = 0U;
    if (si->v.systemContextGetBinaryInfo(sysCtx, binData.data(), binData.size(), &binInfo, &binInfoSize) != kQnnSuccess ||
        !binInfo) {
        return 0;
    }

    uint32_t numGraphs = 0U;
    QnnSysGraphInfo *graphs = nullptr;
    if (binInfo->version == 1U) {
        numGraphs = binInfo->v1.numGraphs;
        graphs = binInfo->v1.graphs;
    } else if (binInfo->version == 2U) {
        numGraphs = binInfo->v2.numGraphs;
        graphs = binInfo->v2.graphs;
    } else if (binInfo->version == 3U) {
        numGraphs = binInfo->v3.numGraphs;
        graphs = binInfo->v3.graphs;
    } else {
        return 0;
    }
    if (numGraphs != 1U || !graphs) {
        return 0;
    }

    const char *graphName = nullptr;
    uint32_t numIn = 0U, numOut = 0U;
    QnnTensor *gIns = nullptr, *gOuts = nullptr;
    if (graphs[0].version == 1U) {
        graphName = graphs[0].v1.graphName;
        numIn = graphs[0].v1.numGraphInputs;
        gIns = graphs[0].v1.graphInputs;
        numOut = graphs[0].v1.numGraphOutputs;
        gOuts = graphs[0].v1.graphOutputs;
    } else if (graphs[0].version == 2U) {
        graphName = graphs[0].v2.graphName;
        numIn = graphs[0].v2.numGraphInputs;
        gIns = graphs[0].v2.graphInputs;
        numOut = graphs[0].v2.numGraphOutputs;
        gOuts = graphs[0].v2.graphOutputs;
    } else if (graphs[0].version == 3U) {
        graphName = graphs[0].v3.graphName;
        numIn = graphs[0].v3.numGraphInputs;
        gIns = graphs[0].v3.graphInputs;
        numOut = graphs[0].v3.numGraphOutputs;
        gOuts = graphs[0].v3.graphOutputs;
    } else {
        return 0;
    }
    if (!graphName || numIn != 1U || numOut != 1U || !gIns || !gOuts) {
        return 0;
    }

    const TensorMetaView inMeta = readTensorMeta(gIns[0]);
    const TensorMetaView outMetaView = readTensorMeta(gOuts[0]);
    if (inMeta.rank != 4U || outMetaView.rank != 4U ||
        !inMeta.dims || !outMetaView.dims ||
        inMeta.dims[0] != 1U || inMeta.dims[1] != 7U ||
        inMeta.dims[2] != inMeta.dims[3] || inMeta.dims[2] < 32U ||
        outMetaView.dims[0] != 1U || outMetaView.dims[1] != 5U ||
        outMetaView.dims[2] != inMeta.dims[2] || outMetaView.dims[3] != inMeta.dims[2]) {
        LOGW("nativeOpenRifeSession: unexpected tensor dims");
        return 0;
    }
    if ((inMeta.dataType != kQnnDtFloat16 && inMeta.dataType != kQnnDtFloat32) ||
        (outMetaView.dataType != kQnnDtFloat16 && outMetaView.dataType != kQnnDtFloat32)) {
        LOGW("nativeOpenRifeSession: unsupported RIFE dataType in=0x%x out=0x%x",
             inMeta.dataType, outMetaView.dataType);
        return 0;
    }

    const int netSize = static_cast<int>(inMeta.dims[2]);
    const bool inFp16 = (inMeta.dataType == kQnnDtFloat16);
    const bool outFp16 = (outMetaView.dataType == kQnnDtFloat16);
    const size_t plane = static_cast<size_t>(netSize) * static_cast<size_t>(netSize);

    auto sess = std::make_unique<NativeQnnSession>();
    sess->isRifeSession = true;
    sess->activeSlots = 1;
    sess->inIsFp16 = inFp16;
    sess->outIsFp16 = outFp16;
    sess->graphName = graphName;
    sess->inName = inMeta.name ? inMeta.name : "input";
    sess->outName = outMetaView.name ? outMetaView.name : "output";
    for (int d = 0; d < 4; ++d) {
        sess->inDims[d] = inMeta.dims[d];
        sess->outDims[d] = outMetaView.dims[d];
    }
    sess->inDataType = inMeta.dataType;
    sess->outDataType = outMetaView.dataType;
    sess->tileSize = netSize;
    sess->nativeScale = 1;
    sess->rawTileOutSize = netSize;
    sess->inBytes = 7U * plane * (inFp16 ? sizeof(uint16_t) : sizeof(float));
    sess->outBytes = 5U * plane * (outFp16 ? sizeof(uint16_t) : sizeof(float));
    initOwnedTensorCopy(sess->inTensor[0], gIns[0], sess->inName, sess->inDims);
    initOwnedTensorCopy(sess->outTensor[0], gOuts[0], sess->outName, sess->outDims);

    const QnnInterface *qi = rt.qi();
    QnnContextConfig cfgPrio{};
    cfgPrio.option = kQnnCtxCfgPriority;
    cfgPrio.priority = kQnnPriorityHigh;

    QnnContextConfig cfgPersist{};
    cfgPersist.option = kQnnCtxCfgPersistentBinary;
    cfgPersist.isPersistentBinary = 1U;

    QnnHtpContextCustomConfig htpInitAccel{};
    htpInitAccel.option = kQnnHtpCtxCfgInitAcceleration;
    htpInitAccel.initAcceleration = true;
    QnnContextConfig cfgInitAccel{};
    cfgInitAccel.option = kQnnCtxCfgCustom;
    cfgInitAccel.customConfig = &htpInitAccel;

    sess->persistentBinData = std::move(binData);
    const void *binPtr = sess->persistentBinData.data();
    const size_t binSize = sess->persistentBinData.size();

    QnnErrorHandle err = kQnnErrCommonNotSupported;
    const QnnContextConfig *cfgsFull[] = {&cfgPrio, &cfgPersist, &cfgInitAccel, nullptr};
    err = qi->v.contextCreateFromBinary(
            rt.backend(), rt.device(), cfgsFull, binPtr, binSize, &sess->context, nullptr);
    if (err == kQnnSuccess && sess->context) {
        sess->persistentBinaryUsed = true;
        sess->initAccelUsed = true;
    } else {
        const QnnContextConfig *cfgsPersist[] = {&cfgPrio, &cfgPersist, nullptr};
        err = qi->v.contextCreateFromBinary(
                rt.backend(), rt.device(), cfgsPersist, binPtr, binSize, &sess->context, nullptr);
        if (err == kQnnSuccess && sess->context) {
            sess->persistentBinaryUsed = true;
        }
    }
    if (err != kQnnSuccess || !sess->context) {
        const QnnContextConfig *cfgsPrioOnly[] = {&cfgPrio, nullptr};
        err = qi->v.contextCreateFromBinary(
                rt.backend(), rt.device(), cfgsPrioOnly, binPtr, binSize, &sess->context, nullptr);
    }
    if (err != kQnnSuccess || !sess->context) {
        err = qi->v.contextCreateFromBinary(
                rt.backend(), rt.device(), nullptr, binPtr, binSize, &sess->context, nullptr);
    }
    if (err != kQnnSuccess || !sess->context) {
        LOGW("nativeOpenRifeSession: contextCreateFromBinary failed err=%llu",
             static_cast<unsigned long long>(err));
        return 0;
    }
    if (!sess->persistentBinaryUsed) {
        std::vector<uint8_t>().swap(sess->persistentBinData);
    }
    err = qi->v.graphRetrieve(sess->context, sess->graphName.c_str(), &sess->graph);
    if (err != kQnnSuccess || !sess->graph) {
        return 0;
    }

    if (rt.hasRpcmem() && qi->v.memRegister != nullptr) {
        sess->inPtr[0] = rt.rpcmemAlloc()(kRpcmemHeapIdSystem, kRpcmemFlagCached, static_cast<int>(sess->inBytes));
        sess->outPtr[0] = rt.rpcmemAlloc()(kRpcmemHeapIdSystem, kRpcmemFlagCached, static_cast<int>(sess->outBytes));
        if (sess->inPtr[0] && sess->outPtr[0]) {
            const int fdIn = rt.rpcmemToFd()(sess->inPtr[0]);
            const int fdOut = rt.rpcmemToFd()(sess->outPtr[0]);
            if (registerIonBuffer(qi, sess->context, sess->inDims, sess->inDataType, fdIn, sess->inPtr[0], &sess->inMemHandle[0]) &&
                registerIonBuffer(qi, sess->context, sess->outDims, sess->outDataType, fdOut, sess->outPtr[0], &sess->outMemHandle[0])) {
                sess->ionZeroCopy = true;
                bindTensorMemHandle(sess->inTensor[0], sess->inMemHandle[0]);
                bindTensorMemHandle(sess->outTensor[0], sess->outMemHandle[0]);
            }
        }
        if (!sess->ionZeroCopy) {
            if (sess->inMemHandle[0] && qi->v.memDeRegister) {
                qi->v.memDeRegister(&sess->inMemHandle[0], 1U);
                sess->inMemHandle[0] = nullptr;
            }
            if (sess->outMemHandle[0] && qi->v.memDeRegister) {
                qi->v.memDeRegister(&sess->outMemHandle[0], 1U);
                sess->outMemHandle[0] = nullptr;
            }
            if (sess->inPtr[0]) {
                rt.rpcmemFree()(sess->inPtr[0]);
                sess->inPtr[0] = nullptr;
            }
            if (sess->outPtr[0]) {
                rt.rpcmemFree()(sess->outPtr[0]);
                sess->outPtr[0] = nullptr;
            }
        }
    }

    if (!sess->ionZeroCopy) {
        try {
            sess->rawInFallback[0].resize(sess->inBytes);
            sess->rawOutFallback[0].resize(sess->outBytes);
            sess->inPtr[0] = sess->rawInFallback[0].data();
            sess->outPtr[0] = sess->rawOutFallback[0].data();
            bindTensorRaw(sess->inTensor[0], sess->inPtr[0], sess->inBytes);
            bindTensorRaw(sess->outTensor[0], sess->outPtr[0], sess->outBytes);
        } catch (const std::bad_alloc &) {
            return 0;
        }
    }

    const jint meta4[4] = {
            netSize,
            inFp16 ? 1 : 0,
            outFp16 ? 1 : 0,
            sess->ionZeroCopy ? 1 : 0};
    env->SetIntArrayRegion(outMeta, 0, 4, meta4);
    if (env->ExceptionCheck()) {
        env->ExceptionClear();
        return 0;
    }
    LOGI("Opened direct QNN HTP RIFE session: net=%d inFp16=%d outFp16=%d ionZeroCopy=%d persistBin=%d initAccel=%d",
         netSize, inFp16 ? 1 : 0, outFp16 ? 1 : 0, sess->ionZeroCopy ? 1 : 0,
         sess->persistentBinaryUsed ? 1 : 0, sess->initAccelUsed ? 1 : 0);
    return reinterpret_cast<jlong>(sess.release());
}

JNIEXPORT jboolean JNICALL
Java_com_hippo_ehviewer_enhance_NativeQnnBridge_nativeExecuteRifePair(
        JNIEnv *env,
        jclass,
        jlong handle,
        jobject img0Bitmap,
        jobject img1Bitmap,
        jfloat timestep,
        jboolean reuseRgbChannels,
        jobject dstFlowRgba16fBuf,
        jobject dstMaskR8Buf,
        jint perfProfileInt,
        jfloatArray outFlowStats) {
    if (handle == 0 || !dstFlowRgba16fBuf || !dstMaskR8Buf || !outFlowStats ||
        env->GetArrayLength(outFlowStats) < 2) {
        return JNI_FALSE;
    }
    auto *sess = reinterpret_cast<NativeQnnSession *>(handle);
    if (!sess->isRifeSession || sess->tileSize < 32) {
        return JNI_FALSE;
    }
    const int netSize = sess->tileSize;
    const size_t planePixels = static_cast<size_t>(netSize) * static_cast<size_t>(netSize);
    auto *dstFlow = static_cast<uint16_t *>(env->GetDirectBufferAddress(dstFlowRgba16fBuf));
    auto *dstMask = static_cast<uint8_t *>(env->GetDirectBufferAddress(dstMaskR8Buf));
    if (!dstFlow || !dstMask ||
        env->GetDirectBufferCapacity(dstFlowRgba16fBuf) < static_cast<jlong>(planePixels * 4U * sizeof(uint16_t)) ||
        env->GetDirectBufferCapacity(dstMaskR8Buf) < static_cast<jlong>(planePixels)) {
        return JNI_FALSE;
    }

    auto &rt = QnnHtpRuntime::instance();
    ScopedHtpPerfExecution perfGuard(rt, decodeJniPerfProfile(perfProfileInt));

    if (reuseRgbChannels == JNI_TRUE) {
        if (!sr_tile::prepareRifeInputLocked(
                    nullptr, nullptr, netSize, static_cast<float>(timestep),
                    sess->inPtr[0], sess->inIsFp16, true)) {
            return JNI_FALSE;
        }
    } else {
        if (!img0Bitmap || !img1Bitmap) return JNI_FALSE;
        AndroidBitmapInfo info0{}, info1{};
        void *px0 = nullptr, *px1 = nullptr;
        ScopedBitmapUnlock g0, g1;
        if (!g0.lock(env, img0Bitmap, &info0, &px0)) {
            return JNI_FALSE;
        }
        const bool sameObj = (env->IsSameObject(img0Bitmap, img1Bitmap) == JNI_TRUE);
        if (sameObj) {
            info1 = info0;
            px1 = px0;
        } else if (!g1.lock(env, img1Bitmap, &info1, &px1)) {
            return JNI_FALSE;
        }
        const sr_tile::LockedBitmap l0{
                static_cast<const uint8_t *>(px0), static_cast<int>(info0.width),
                static_cast<int>(info0.height), info0.stride};
        const sr_tile::LockedBitmap l1{
                static_cast<const uint8_t *>(px1), static_cast<int>(info1.width),
                static_cast<int>(info1.height), info1.stride};
        const bool prepOk = sr_tile::prepareRifeInputLocked(
                &l0, &l1, netSize, static_cast<float>(timestep),
                sess->inPtr[0], sess->inIsFp16, false);
        g1.unlock();
        g0.unlock();
        if (!prepOk) return JNI_FALSE;
    }

    NpuPipeWorker &worker = rt.npuWorker();
    NpuPipeWorker::Job job{};
    job.kind = NpuPipeWorker::Job::Kind::ExecuteGraph;
    job.qi = rt.qi();
    job.graph = sess->graph;
    job.inTensor = &sess->inTensor[0];
    job.outTensor = &sess->outTensor[0];
    worker.submit(job);
    const QnnErrorHandle err = worker.wait();
    if (err != kQnnSuccess) {
        LOGE("nativeExecuteRifePair: QnnGraph_execute failed err=%llu",
             static_cast<unsigned long long>(err));
        return JNI_FALSE;
    }

    float stats[2] = {0.0f, 0.0f};
    if (!sr_tile::unpackRifeOutputLocked(sess->outPtr[0], sess->outIsFp16, netSize, dstFlow, dstMask, stats)) {
        return JNI_FALSE;
    }
    const jfloat jstats[2] = {stats[0], stats[1]};
    env->SetFloatArrayRegion(outFlowStats, 0, 2, jstats);
    return JNI_TRUE;
}

}  // extern "C"
