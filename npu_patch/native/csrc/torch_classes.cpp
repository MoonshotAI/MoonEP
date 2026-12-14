#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>
#include <tuple>
#include <utility>

#include <acl/acl.h>
#include <torch/custom_class.h>
#include <torch/extension.h>
#include <torch/script.h>

#include "shmem.h"
#include "ascend_moonep/kernels/launch.h"

#include "csrc/common/check.h"
#include "csrc/launcher.h"
#include "csrc/ops/grad_reduce.h"
#include "csrc/ops/moonep_combine.h"
#include "csrc/ops/moonep_combine_udma.h"
#include "csrc/ops/moonep_dispatch.h"
#include "csrc/ops/planning.h"
#include "csrc/ops/prefetch.h"
#include "csrc/shmem_instance.h"

namespace ascend_moonep::torch_classes {
namespace {

constexpr std::size_t kDeviceLargePageBytes = 2 * 1024 * 1024;

std::size_t CheckedLocalMemSize(int64_t local_mem_size) {
    TORCH_CHECK(
        local_mem_size > 0,
        "local_mem_size must be greater than zero");
    TORCH_CHECK(
        local_mem_size % static_cast<int64_t>(kDeviceLargePageBytes) == 0,
        "local_mem_size must be aligned to DEVICE_LARGE_PAGE_SIZE (",
        kDeviceLargePageBytes,
        " bytes)");
    return static_cast<std::size_t>(local_mem_size);
}

void CheckShmem(const c10::intrusive_ptr<ShmemInstance>& shmem) {
    TORCH_CHECK(shmem != nullptr, "shmem must not be None");
    TORCH_CHECK(shmem->Initialized(), "ShmemInstance is not initialized");
}


std::size_t MoonEPUdmaCombineWorkspaceBytes(
    int64_t S,
    int64_t H,
    int64_t K,
    int64_t R) {
    TORCH_CHECK(S > 0 && H > 0 && K > 0 && R > 0,
                "MoonEP UDMA combine workspace requires S/H/K/R > 0");
    const auto s = static_cast<uint64_t>(S);
    const auto h = static_cast<uint64_t>(H);
    const auto k = static_cast<uint64_t>(K);
    TORCH_CHECK(s <= std::numeric_limits<uint64_t>::max() / k,
                "MoonEP UDMA combine S*K overflows uint64_t");
    const uint64_t slots = s * k;
    TORCH_CHECK(slots <= std::numeric_limits<uint64_t>::max() / h / sizeof(c10::BFloat16),
                "MoonEP UDMA combine hidden workspace size overflows uint64_t");
    const uint64_t hidden_bytes = slots * h * sizeof(c10::BFloat16);
    const uint64_t weight_regions = static_cast<uint64_t>(R);
    TORCH_CHECK(
        slots <= std::numeric_limits<uint64_t>::max() /
            weight_regions / sizeof(float),
        "MoonEP UDMA combine weight workspace size overflows uint64_t");
    const uint64_t weight_bytes = weight_regions * slots * sizeof(float);
    TORCH_CHECK(
        hidden_bytes <=
            std::numeric_limits<uint64_t>::max() - weight_bytes,
        "MoonEP UDMA combine gathered hidden workspace size overflows uint64_t");
    const uint64_t alignment =
        ascend_moonep::kMoonEPUdmaCombineBandwidthScratchAlign;
    TORCH_CHECK(
        hidden_bytes + weight_bytes <=
            std::numeric_limits<uint64_t>::max() - (alignment - 1),
        "MoonEP UDMA combine workspace alignment overflows uint64_t");
    uint64_t bytes =
        (hidden_bytes + weight_bytes + alignment - 1) & ~(alignment - 1);
    TORCH_CHECK(
        bytes <= std::numeric_limits<uint64_t>::max() -
            ascend_moonep::kMoonEPUdmaCombineBandwidthScratchBytes,
        "MoonEP UDMA combine bandwidth scratch size overflows uint64_t");
    bytes += ascend_moonep::kMoonEPUdmaCombineBandwidthScratchBytes;
    TORCH_CHECK(bytes <= static_cast<uint64_t>(std::numeric_limits<int64_t>::max()),
                "MoonEP UDMA combine workspace size overflows int64_t");
    return static_cast<std::size_t>(bytes);
}

}  // namespace

class ShmemWorkspaceOp : public torch::jit::CustomClassHolder {
public:
    explicit ShmemWorkspaceOp(int64_t local_mem_size)
        : shmem_ptr_(nullptr),
          local_mem_size_(CheckedLocalMemSize(local_mem_size)) {
        shmem_ptr_ = aclshmem_malloc(local_mem_size_);
        if (shmem_ptr_ == nullptr) {
            throw std::runtime_error("aclshmem_malloc returned nullptr for op local memory");
        }
        ASCEND_MOONEP_CHECK_ACL(aclrtMemset(shmem_ptr_, local_mem_size_, 0, local_mem_size_));
    }

    ~ShmemWorkspaceOp() override {
        destroy();
    }

    void destroy() {
        if (shmem_ptr_ != nullptr) {
            aclshmem_free(shmem_ptr_);
            shmem_ptr_ = nullptr;
        }
    }

    int64_t local_mem_size() const {
        return static_cast<int64_t>(local_mem_size_);
    }

    void clear_symmetric() {
        ASCEND_MOONEP_CHECK_ACL(aclrtMemset(RawPtr(), local_mem_size_, 0, local_mem_size_));
    }

protected:
    bool HasSymmetricBuffer() const {
        return shmem_ptr_ != nullptr;
    }

    void* SymmetricBuffer() const {
        return RawPtr();
    }

    std::size_t SymmetricBufferBytes() const {
        return local_mem_size_;
    }

private:
    void* RawPtr() const {
        TORCH_CHECK(shmem_ptr_ != nullptr, "op local SHMEM memory has been destroyed");
        return shmem_ptr_;
    }

    void* shmem_ptr_;
    std::size_t local_mem_size_;
};

class PrefetchWeight : public torch::jit::CustomClassHolder {
public:

    explicit PrefetchWeight(int64_t /*local_mem_size*/) {}
    torch::Tensor compute_from_ptrs(torch::Tensor pointers, torch::Tensor slots,
        torch::Tensor plan, int64_t local_experts, bool use_udma, int64_t num_sms) {
        return ascend_moonep::ops::LaunchPrefetchPushPointers(
            pointers, slots, plan, local_experts, use_udma, num_sms);
    }

    void destroy() {}

    torch::Tensor compute(
        torch::Tensor remote_expert,
        torch::Tensor prefetch_buffers,
        torch::Tensor experts_to_copy,
        int64_t num_experts,
        int64_t num_sms,
        int64_t instance_id,
        bool use_udma) {
        TORCH_CHECK(num_experts == remote_expert.size(0),
                    "num_experts must equal remote_expert.shape[0]");
        return ascend_moonep::ops::LaunchPrefetch(
            remote_expert,
            prefetch_buffers,
            experts_to_copy,
            num_sms,
            instance_id,
            use_udma);
    }
};

class GradReduce : public torch::jit::CustomClassHolder {
public:
    GradReduce() = default;

    void compute(
        torch::Tensor expert_grads,
        torch::Tensor reduce_buffers,
        torch::Tensor experts_to_copy,
        int64_t epn,
        int64_t hidden,
        int64_t projection,
        int64_t ranks,
        int64_t slots,
        int64_t rank,
        int64_t blocks,
        bool use_udma) {
        TORCH_CHECK(rank == aclshmem_my_pe(),
                    "rank does not match the active CANN-SHMEM PE");
        ascend_moonep::ops::GradReduce(
            expert_grads,
            reduce_buffers,
            experts_to_copy,
            epn,
            hidden,
            projection,
            ranks,
            slots,
            rank,
            blocks,
            use_udma);
    }

    void compute_targets(
        torch::Tensor target_ptrs, torch::Tensor reduce_buffers,
        torch::Tensor experts_to_copy, int64_t epn, int64_t hidden,
        int64_t projection, int64_t ranks, int64_t slots, int64_t rank,
        int64_t blocks, bool use_udma = false,
        c10::optional<torch::Tensor> workspace = c10::nullopt) {
        TORCH_CHECK(rank == aclshmem_my_pe(),
                    "rank does not match the active CANN-SHMEM PE");
        ascend_moonep::ops::GradReduceTargets(target_ptrs, reduce_buffers, experts_to_copy,
            epn, hidden, projection, ranks, slots, rank, blocks, use_udma,
            workspace.value_or(torch::Tensor()));
    }
};

class Planning : public torch::jit::CustomClassHolder {
public:
    Planning() = default;

    torch::Tensor compute_fused(
        torch::Tensor topk_idx, torch::Tensor dst, torch::Tensor cu_seqlens,
        torch::Tensor experts_to_copy, torch::Tensor dup_groups, torch::Tensor dup_loffs,
        torch::Tensor dup_counts, torch::Tensor local_workspace,
        int64_t symmetric_workspace_addr, int64_t symmetric_workspace_bytes,
        int64_t num_tokens, int64_t num_topk, int64_t num_experts,
        int64_t num_max_tokens_per_rank, int64_t num_prefetch_slots,
        int64_t core_num, int64_t rank, int64_t world_size, bool use_udma,
        bool server_dedup, torch::Tensor combine_workspace, int64_t hidden_size) {
        TORCH_CHECK(rank == aclshmem_my_pe() && world_size == aclshmem_n_pes(),
                    "planning topology must match the active SHMEM runtime");
        return ascend_moonep::ops::Planning(topk_idx, dst, cu_seqlens, experts_to_copy,
            dup_groups, dup_loffs, dup_counts, local_workspace,
            symmetric_workspace_addr, symmetric_workspace_bytes,
            num_tokens, num_topk, num_experts, num_max_tokens_per_rank,
            num_prefetch_slots, core_num, rank, world_size, server_dedup, use_udma,
            combine_workspace, hidden_size);
    }

    torch::Tensor prepare_combine_plan(
        torch::Tensor workspace, torch::Tensor dst, torch::Tensor groups,
        torch::Tensor dups, torch::Tensor counts,
        int64_t S, int64_t H, int64_t K, int64_t R, int64_t rank) {
        TORCH_CHECK(rank == aclshmem_my_pe() && R == aclshmem_n_pes(),
                    "planning topology must match the active SHMEM runtime");
        return ascend_moonep::ops::PlanningPrepareCombinePlan(
            workspace, dst, groups, dups, counts, S, H, K, R, rank);
    }

    int64_t symmetric_workspace_bytes(
        int64_t num_experts,
        int64_t num_max_tokens_per_rank,
        int64_t world_size,
        bool server_dedup) const {
        return ascend_moonep::ops::PlanningSymmetricWorkspaceBytes(
            num_experts,
            num_max_tokens_per_rank,
            world_size,
            server_dedup);
    }

    int64_t local_workspace_elements(
        int64_t num_tokens,
        int64_t num_topk,
        int64_t num_experts,
        int64_t world_size,
        int64_t core_num,
        bool server_dedup) const {
        return ascend_moonep::ops::PlanningLocalWorkspaceElements(
            num_tokens,
            num_topk,
            num_experts,
            world_size,
            core_num,
            server_dedup);
    }

    void compute(
        torch::Tensor topk_idx,
        torch::Tensor dst,
        torch::Tensor cu_seqlens,
        torch::Tensor experts_to_copy,
        torch::Tensor dup_groups,
        torch::Tensor dup_loffs,
        torch::Tensor dup_counts,
        torch::Tensor local_workspace,
        int64_t symmetric_workspace_addr,
        int64_t symmetric_workspace_bytes,
        int64_t num_tokens,
        int64_t num_topk,
        int64_t num_experts,
        int64_t num_max_tokens_per_rank,
        int64_t num_prefetch_slots,
        int64_t core_num,
        int64_t rank,
        int64_t world_size,
        bool use_udma,
        bool server_dedup) {
        TORCH_CHECK(
            rank == aclshmem_my_pe(),
            "rank does not match the active CANN-SHMEM PE");
        ascend_moonep::ops::Planning(
            topk_idx,
            dst,
            cu_seqlens,
            experts_to_copy,
            dup_groups,
            dup_loffs,
            dup_counts,
            local_workspace,
            symmetric_workspace_addr,
            symmetric_workspace_bytes,
            num_tokens,
            num_topk,
            num_experts,
            num_max_tokens_per_rank,
            num_prefetch_slots,
            core_num,
            rank,
            world_size,
            server_dedup,
            use_udma);
    }
};

class Dispatch : public torch::jit::CustomClassHolder {
public:
    Dispatch() = default;

    void compute(
        torch::Tensor hidden_sh,
        c10::optional<torch::Tensor> route_weights,
        torch::Tensor dst,
        torch::Tensor dup_groups,
        torch::Tensor dup_loffs,
        torch::Tensor dup_counts,
        torch::Tensor hidden_buf,
        c10::optional<torch::Tensor> route_weights_buf,
        torch::Tensor sync_buffer,
        int64_t num_tokens,
        int64_t hidden_size,
        int64_t num_topk,
        int64_t world_size,
        int64_t rank,
        bool use_udma,
        int64_t num_sms,
        bool server_dedup) {
        TORCH_CHECK(
            rank == aclshmem_my_pe(),
            "rank does not match the active CANN-SHMEM PE");
        ascend_moonep::ops::MoonEPDispatch(
            hidden_sh,
            route_weights,
            dst,
            dup_groups,
            dup_loffs,
            dup_counts,
            hidden_buf,
            route_weights_buf,
            sync_buffer,
            num_tokens,
            hidden_size,
            num_topk,
            world_size,
            rank,
            use_udma,
            num_sms,
            server_dedup);
    }

    void compute_profile(
        torch::Tensor hidden_sh,
        c10::optional<torch::Tensor> route_weights,
        torch::Tensor dst,
        torch::Tensor dup_groups,
        torch::Tensor dup_loffs,
        torch::Tensor dup_counts,
        torch::Tensor hidden_buf,
        c10::optional<torch::Tensor> route_weights_buf,
        torch::Tensor sync_buffer,
        torch::Tensor profile_cycles,
        int64_t num_tokens,
        int64_t hidden_size,
        int64_t num_topk,
        int64_t world_size,
        int64_t rank,
        bool use_udma,
        bool server_dedup) {
        TORCH_CHECK(
            rank == aclshmem_my_pe(),
            "rank does not match the active CANN-SHMEM PE");
        ascend_moonep::ops::MoonEPDispatchProfile(
            hidden_sh,
            route_weights,
            dst,
            dup_groups,
            dup_loffs,
            dup_counts,
            hidden_buf,
            route_weights_buf,
            sync_buffer,
            profile_cycles,
            num_tokens,
            hidden_size,
            num_topk,
            world_size,
            rank,
            use_udma,
            server_dedup);
    }
};

class Combine : public torch::jit::CustomClassHolder {
public:
    Combine() = default;

    void compute(
        torch::Tensor hidden_buf,
        c10::optional<torch::Tensor> weight_buf,
        torch::Tensor dst,
        torch::Tensor dup_groups,
        torch::Tensor dup_loffs,
        torch::Tensor dup_counts,
        torch::Tensor hidden_sk_out,
        c10::optional<torch::Tensor> route_weights_sk_out,
        int64_t num_tokens,
        int64_t hidden_size,
        int64_t num_topk,
        int64_t world_size,
        int64_t rank,
        bool use_udma,
        int64_t num_sms = 32) {
        TORCH_CHECK(
            rank == aclshmem_my_pe(),
            "rank does not match the active CANN-SHMEM PE");
        ascend_moonep::ops::MoonEPCombine(
            hidden_buf,
            weight_buf,
            dst,
            dup_groups,
            dup_loffs,
            dup_counts,
            hidden_sk_out,
            route_weights_sk_out,
            num_tokens,
            hidden_size,
            num_topk,
            world_size,
            rank,
            use_udma,
            num_sms);
    }
};

class CombineUrma : public torch::jit::CustomClassHolder {
public:
    CombineUrma() = default;

    ~CombineUrma() override {
        try {
            destroy();
        } catch (...) {
        }
    }

    void destroy() {
        if (local_workspace_.defined()) {
            SynchronizeCurrentNpuStream();
            local_workspace_ = torch::Tensor();
        }
    }

    void compute(
        torch::Tensor hidden_nvsh,
        c10::optional<torch::Tensor> route_weights_nvs,
        torch::Tensor sync_buffer,
        torch::Tensor dst,
        torch::Tensor dup_groups,
        torch::Tensor dup_loffs,
        torch::Tensor dup_counts,
        torch::Tensor output_sh,
        c10::optional<torch::Tensor> output_sk,
        int64_t S,
        int64_t H,
        int64_t K,
        int64_t R,
        int64_t rank) {
        TORCH_CHECK(
            rank == aclshmem_my_pe(),
            "rank does not match the active CANN-SHMEM PE");
        TORCH_CHECK(
            R == aclshmem_n_pes(),
            "world size does not match the active CANN-SHMEM runtime");
        const std::size_t workspace_bytes =
            MoonEPUdmaCombineWorkspaceBytes(S, H, K, R);
        const bool replace_workspace =
            !local_workspace_.defined() ||
            local_workspace_.device() != hidden_nvsh.device() ||
            static_cast<std::size_t>(local_workspace_.numel()) < workspace_bytes;
        if (replace_workspace) {
            if (local_workspace_.defined()) {
                SynchronizeCurrentNpuStream();
            }
            local_workspace_ = torch::empty(
                {static_cast<int64_t>(workspace_bytes)},
                torch::TensorOptions()
                    .device(hidden_nvsh.device())
                    .dtype(torch::kUInt8));
        }

        ascend_moonep::ops::MoonEPUdmaCombineLegacy(
            hidden_nvsh,
            route_weights_nvs,
            sync_buffer,
            dst,
            dup_groups,
            dup_loffs,
            dup_counts,
            output_sh,
            output_sk,
            S,
            H,
            K,
            R,
            rank,
            local_workspace_);
    }

    void compute_prepared(
        torch::Tensor hidden, c10::optional<torch::Tensor> weights,
        torch::Tensor sync, torch::Tensor workspace,
        torch::Tensor dst, torch::Tensor groups, torch::Tensor dups, torch::Tensor counts,
        torch::Tensor out, c10::optional<torch::Tensor> outw, torch::Tensor plan,
        int64_t S, int64_t H, int64_t K, int64_t R, int64_t rank) {
        TORCH_CHECK(rank == aclshmem_my_pe() && R == aclshmem_n_pes(),
                    "plan topology must match the active SHMEM runtime");
        ascend_moonep::ops::MoonEPUdmaCombine(hidden, weights, sync, dst, groups,
            dups, counts, out, outw, S, H, K, R, rank, workspace, plan);
    }

private:
    torch::Tensor local_workspace_;
};

}  // namespace ascend_moonep::torch_classes

static auto shmem_instance_registry =
    torch::jit::class_<ShmemInstance>("AscendMoonEP", "ShmemInstance")
        .def(torch::jit::init<int64_t, int64_t, std::string>())
        .def("init", static_cast<void (ShmemInstance::*)(int64_t)>(&ShmemInstance::Init))
        .def("barrier", &ShmemInstance::Barrier)
        .def("destroy", &ShmemInstance::Destroy)
        .def("is_available", &ShmemInstance::IsAvailable)
        .def("rank", &ShmemInstance::Rank)
        .def("world_size", &ShmemInstance::WorldSize);

static auto prefetch_weight_registry =
    torch::jit::class_<ascend_moonep::torch_classes::PrefetchWeight>("AscendMoonEP", "PrefetchWeight")
        .def(torch::jit::init<int64_t>())
        .def("compute", &ascend_moonep::torch_classes::PrefetchWeight::compute)
        .def("compute_from_ptrs", &ascend_moonep::torch_classes::PrefetchWeight::compute_from_ptrs,
             "", {torch::arg("pointers"), torch::arg("slots"), torch::arg("plan"),
                  torch::arg("local_experts"), torch::arg("use_udma"),
                  torch::arg("num_sms") = int64_t{32}})
        .def("destroy", &ascend_moonep::torch_classes::PrefetchWeight::destroy);

static auto grad_reduce_registry =
    torch::jit::class_<ascend_moonep::torch_classes::GradReduce>("AscendMoonEP", "GradReduce")
        .def(torch::jit::init<>())
        .def("compute", &ascend_moonep::torch_classes::GradReduce::compute)
        .def("compute_targets", &ascend_moonep::torch_classes::GradReduce::compute_targets,
             "", {torch::arg("target_ptrs"), torch::arg("reduce_buffers"),
                  torch::arg("experts_to_copy"), torch::arg("epn"),
                  torch::arg("hidden"), torch::arg("projection"),
                  torch::arg("ranks"), torch::arg("slots"), torch::arg("rank"),
                  torch::arg("blocks"), torch::arg("use_udma") = false,
                  torch::arg("workspace") = c10::IValue()});

static auto planning_registry =
    torch::jit::class_<ascend_moonep::torch_classes::Planning>("AscendMoonEP", "Planning")
        .def(torch::jit::init<>())
        .def(
            "symmetric_workspace_bytes",
            &ascend_moonep::torch_classes::Planning::symmetric_workspace_bytes,
            "", {torch::arg("num_experts"), torch::arg("num_max_tokens_per_rank"),
                 torch::arg("world_size"), torch::arg("server_dedup") = false})
        .def(
            "local_workspace_elements",
            &ascend_moonep::torch_classes::Planning::local_workspace_elements,
            "", {torch::arg("num_tokens"), torch::arg("num_topk"), torch::arg("num_experts"),
                 torch::arg("world_size"), torch::arg("core_num"),
                 torch::arg("server_dedup") = false})
        .def("prepare_combine_plan", &ascend_moonep::torch_classes::Planning::prepare_combine_plan)
        .def("compute_fused", &ascend_moonep::torch_classes::Planning::compute_fused)
        .def("compute", &ascend_moonep::torch_classes::Planning::compute,
             "", {torch::arg("topk_idx"), torch::arg("dst"), torch::arg("cu_seqlens"),
                  torch::arg("experts_to_copy"), torch::arg("dup_groups"), torch::arg("dup_loffs"),
                  torch::arg("dup_counts"), torch::arg("local_workspace"),
                  torch::arg("symmetric_workspace_addr"), torch::arg("symmetric_workspace_bytes"),
                  torch::arg("num_tokens"), torch::arg("num_topk"), torch::arg("num_experts"),
                  torch::arg("num_max_tokens_per_rank"), torch::arg("num_prefetch_slots"),
                  torch::arg("core_num"), torch::arg("rank"), torch::arg("world_size"),
                  torch::arg("use_udma"), torch::arg("server_dedup") = false});

static auto dispatch_registry =
    torch::jit::class_<ascend_moonep::torch_classes::Dispatch>("AscendMoonEP", "Dispatch")
        .def(torch::jit::init<>())
        .def("compute", &ascend_moonep::torch_classes::Dispatch::compute,
             "", {torch::arg("hidden_sh"), torch::arg("route_weights"),
                  torch::arg("dst"), torch::arg("dup_groups"), torch::arg("dup_loffs"),
                  torch::arg("dup_counts"), torch::arg("hidden_buf"),
                  torch::arg("route_weights_buf"), torch::arg("sync_buffer"),
                  torch::arg("num_tokens"), torch::arg("hidden_size"), torch::arg("num_topk"),
                  torch::arg("world_size"), torch::arg("rank"), torch::arg("use_udma"),
                  torch::arg("num_sms") = 32, torch::arg("server_dedup") = false})
        .def("compute_profile", &ascend_moonep::torch_classes::Dispatch::compute_profile,
             "", {torch::arg("hidden_sh"), torch::arg("route_weights"), torch::arg("dst"),
                  torch::arg("dup_groups"), torch::arg("dup_loffs"), torch::arg("dup_counts"),
                  torch::arg("hidden_buf"), torch::arg("route_weights_buf"), torch::arg("sync_buffer"),
                  torch::arg("profile_cycles"), torch::arg("num_tokens"), torch::arg("hidden_size"),
                  torch::arg("num_topk"), torch::arg("world_size"), torch::arg("rank"),
                  torch::arg("use_udma"), torch::arg("server_dedup") = false});

static auto combine_registry =
    torch::jit::class_<ascend_moonep::torch_classes::Combine>("AscendMoonEP", "Combine")
        .def(torch::jit::init<>())
        .def("compute", &ascend_moonep::torch_classes::Combine::compute,
             "", {torch::arg("hidden_buf"), torch::arg("weight_buf"),
                  torch::arg("dst"), torch::arg("dup_groups"), torch::arg("dup_loffs"),
                  torch::arg("dup_counts"), torch::arg("hidden_sk_out"),
                  torch::arg("route_weights_sk_out"), torch::arg("num_tokens"),
                  torch::arg("hidden_size"), torch::arg("num_topk"), torch::arg("world_size"),
                  torch::arg("rank"), torch::arg("use_udma"), torch::arg("num_sms") = 32});

static auto combine_urma_registry =
    torch::jit::class_<ascend_moonep::torch_classes::CombineUrma>("AscendMoonEP", "CombineUrma")
        .def(torch::jit::init<>())
        .def("compute_prepared", &ascend_moonep::torch_classes::CombineUrma::compute_prepared)
        .def("compute", &ascend_moonep::torch_classes::CombineUrma::compute)
        .def("destroy", &ascend_moonep::torch_classes::CombineUrma::destroy);
