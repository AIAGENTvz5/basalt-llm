// src/models/deepseek41/vhead_policy.hpp - Q6_K two-stage verify-head dispatch guards and lazy exact-recompute state.
// Free of CUDA so a CPU unit test drives the exact predicates and fallback transitions directly.
#pragma once

#include <cstdint>
#include <string>

namespace basalt::models::deepseek41 {

struct VheadEligibility {
    bool want_logits = false;
    bool has_proxy = false;
    bool has_ws = false;
    bool has_q8 = false;
    bool shape_supported = false;
    bool draw_kernel = false;
    bool bias_on = false;
    bool has_penalties = false;
    bool greedy = false;
    bool narrow_top_k = false;
};

/// True when a session's head pass may run through the two-stage Q6_K verify head (2-bit proxy screening + exact
/// Q6_K rescoring of top candidates) rather than full-vocab exact native_mmvq.
inline bool vhead_eligible(const VheadEligibility& e) {
    if (e.want_logits || !e.has_proxy || !e.has_ws || !e.has_q8 || !e.shape_supported) return false;
    if (!e.draw_kernel) return true;
    if (e.bias_on || e.has_penalties) return false;
    return e.greedy || e.narrow_top_k;
}

struct VheadBatchSlot {
    int head_rows = 0;
    bool eligible = false;
};

/// True when a batched head launch over `R` total rows may use `q6k_vhead`: requires shared proxy, workspace, batch
/// Q8 buffer, supported batch geometry, and every slot with `head_rows > 0` individually eligible.
inline bool vhead_batch_eligible(bool has_proxy, bool has_ws, bool has_q8, bool shape_supported,
                                 const VheadBatchSlot* slots, int n_slots) {
    if (!has_proxy || !has_ws || !has_q8 || !shape_supported) return false;
    for (int i = 0; i < n_slots; ++i)
        if (slots[i].head_rows > 0 && !slots[i].eligible) return false;
    return true;
}

/// Tracks whether a session's current logits buffer holds approximate non-candidate entries from `q6k_vhead` and
/// lazily promotes it to full-vocab exact `native_mmvq` logits once before `resample_row`, `row_logprobs`, or
/// `copy_logits`.
struct VheadLazyState {
    bool approx = false;
    int rows = 0;

    void record(bool used_vhead, int n_rows) {
        approx = used_vhead;
        rows = n_rows;
    }

    template <class RecomputeFn>
    bool ensure_exact(RecomputeFn&& recompute, std::string& err) {
        if (!approx) return true;
        if (rows <= 0) {
            err = "deepseek41: cannot recompute exact head logits";
            return false;
        }
        if (!recompute(rows, err)) return false;
        approx = false;
        return true;
    }
};

}  // namespace basalt::models::deepseek41
