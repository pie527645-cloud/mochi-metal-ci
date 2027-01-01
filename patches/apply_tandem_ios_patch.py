#!/usr/bin/env python3
"""Patch ewhacc/tandem.cpp (8a4d3518) for Apple iOS native Qwen4-35B-A3B & DS-1214 execution:
1. Expose llama_file::file_path() and Apple mmap registry in llama-mmap.h/.cpp (replaces /proc/self/maps).
2. Add Apple MTLIO single/batch/prefetch reader hooks and per-chunk Metal purgeable Tier-2 hooks in llama.h + llama-moe-cache.cpp.
3. Enable moe_arena on __APPLE__ using F_NOCACHE + F_RDAHEAD=0 + MTLIOCommandBuffer + MADV_FREE_REUSABLE + os_proc_available_memory(),
   skipping empty 0-slot arena allocation when Tier-1 consumes the foreground budget.
4. Support binary MWL1 q4_warmlist.bin (global rank order 0..cnt-1, zero sequential L0..39 starvation) in fill_hot() and arena::preload(),
   accelerating Tier-1 fills with batched MTLIO reads + MADV_DONTNEED.
5. Add safe per-chunk Tier-2 purgeable pool (Metal setPurgeableState) defaulting to 0 MiB until measured against iOS Jetsam FG cap,
   with non-destructive per-chunk purge recovery that never disables dynamic admission.
6. Add cross-layer async MTLIO lookahead prefetch in moe_arena::ensure() and honour LLAMA_MOE_ARENA_LFU_DECAY via continuous decay.
7. Expose ggml_metal_encoder_get_obj() and ggml_metal_set_q4_ws_gemm_hook() in ggml-metal so native ws_q4_gemm.metal runs cleanly
   when op->src[2] ids are CPU-finalized (never stale GPU-written), falling back seamlessly to stock Metal kernels otherwise.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path


def replace_once(src: str, target: str, replacement: str, label: str) -> str:
    cnt = src.count(target)
    if cnt != 1:
        raise RuntimeError(f"Expected 1 occurrence for {label}, found {cnt}")
    return src.replace(target, replacement, 1)


def patch_llama_h(path: Path) -> None:
    src = path.read_text(encoding="utf-8")
    anchor = "#ifdef __cplusplus\n}\n#endif\n\n#endif // LLAMA_H"
    addition = """    // Apple/iOS MTLIOCommandBuffer direct flash-to-Metal reader, batch, prefetch, and Tier-2 purgeable hooks.
    typedef int (*llama_moe_apple_io_read_fn)(const char * path, uint64_t off, void * dst, size_t n);
    typedef int (*llama_moe_apple_io_batch_read_fn)(
        const char * const * paths,
        const uint64_t * offsets,
        void * const * dsts,
        const size_t * lengths,
        int32_t count
    );
    typedef int (*llama_moe_apple_io_prefetch_fn)(
        const char * const * paths,
        const uint64_t * offsets,
        const size_t * lengths,
        int32_t count
    );
    typedef struct llama_moe_apple_purgeable_ops {
        void * (*alloc_buf)(size_t bytes);
        void   (*free_buf)(void * handle);
        void * (*get_ptr)(void * handle);
        int    (*set_volatile)(void * handle);
        int    (*acquire_nonvolatile)(void * handle); // 0=intact, 1=empty(purged), <0=err
    } llama_moe_apple_purgeable_ops;

    LLAMA_API void llama_moe_set_apple_io_reader(llama_moe_apple_io_read_fn fn);
    LLAMA_API void llama_moe_set_apple_io_batch_reader(llama_moe_apple_io_batch_read_fn fn);
    LLAMA_API void llama_moe_set_apple_io_prefetch(llama_moe_apple_io_prefetch_fn fn);
    LLAMA_API void llama_moe_set_apple_purgeable_ops(const llama_moe_apple_purgeable_ops * ops);

""" + anchor
    src = replace_once(src, anchor, addition, "include/llama.h apple_io hooks")
    path.write_text(src, encoding="utf-8")


def patch_llama_mmap_h(path: Path) -> None:
    src = path.read_text(encoding="utf-8")
    src = replace_once(
        src,
        "    int file_id() const; // fileno overload\n",
        "    int file_id() const; // fileno overload\n    const char * file_path() const;\n",
        "llama-mmap.h file_path",
    )
    src = replace_once(
        src,
        "void llama_prefetch(llama_memory_ranges mr);",
        "void llama_prefetch(llama_memory_ranges mr);\n\n#ifdef __APPLE__\nbool llama_mmap_lookup_apple(const void * ptr, size_t nbytes, std::string & path_out, uint64_t & off_out);\n#endif",
        "llama-mmap.h lookup_apple",
    )
    if "#include <string>" not in src:
        src = replace_once(src, "#include <vector>\n", "#include <string>\n#include <vector>\n", "llama-mmap.h string include")
    path.write_text(src, encoding="utf-8")


def patch_llama_mmap_cpp(path: Path) -> None:
    src = path.read_text(encoding="utf-8")
    if "#include <mutex>" not in src:
        src = replace_once(src, "#include <algorithm>\n", "#include <algorithm>\n#include <mutex>\n", "llama-mmap.cpp mutex")

    src = replace_once(
        src,
        "void llama_file::seek(size_t offset, int whence) const { pimpl->seek(offset, whence); }\n",
        "const char * llama_file::file_path() const { return pimpl->fname.c_str(); }\n\nvoid llama_file::seek(size_t offset, int whence) const { pimpl->seek(offset, whence); }\n",
        "llama-mmap.cpp file_path impl",
    )

    apple_reg = """#ifdef __APPLE__
namespace {
struct apple_mmap_entry {
    uintptr_t beg;
    uintptr_t end;
    std::string path;
};
std::mutex g_apple_mmap_mu;
std::vector<apple_mmap_entry> g_apple_mmaps;
} // namespace

bool llama_mmap_lookup_apple(const void * ptr, size_t nbytes, std::string & path_out, uint64_t & off_out) {
    const uintptr_t p = (uintptr_t) ptr;
    std::lock_guard<std::mutex> lk(g_apple_mmap_mu);
    for (const auto & e : g_apple_mmaps) {
        if (p >= e.beg && p + nbytes <= e.end) {
            path_out = e.path;
            off_out = (uint64_t) (p - e.beg);
            return true;
        }
    }
    return false;
}
#endif

struct llama_mmap::impl {"""
    src = replace_once(src, "struct llama_mmap::impl {", apple_reg, "llama-mmap.cpp apple registry")

    src = replace_once(
        src,
        "        mapped_fragments.emplace_back(0, file->size());\n    }",
        """        mapped_fragments.emplace_back(0, file->size());
#ifdef __APPLE__
        if (file && file->file_path() && file->file_path()[0] == '/') {
            std::lock_guard<std::mutex> lk(g_apple_mmap_mu);
            g_apple_mmaps.push_back({ (uintptr_t) addr, (uintptr_t) addr + size, std::string(file->file_path()) });
        }
#endif
    }""",
        "llama-mmap.cpp register mapping",
    )

    src = replace_once(
        src,
        """    ~impl() {
        for (const auto & frag : mapped_fragments) {""",
        """    ~impl() {
#ifdef __APPLE__
        {
            std::lock_guard<std::mutex> lk(g_apple_mmap_mu);
            g_apple_mmaps.erase(
                std::remove_if(g_apple_mmaps.begin(), g_apple_mmaps.end(),
                    [this](const apple_mmap_entry & e) { return e.beg == (uintptr_t) addr; }),
                g_apple_mmaps.end());
        }
#endif
        for (const auto & frag : mapped_fragments) {""",
        "llama-mmap.cpp unregister mapping",
    )
    path.write_text(src, encoding="utf-8")


def patch_ggml_metal(repo: Path) -> None:
    metal_h = repo / "ggml" / "include" / "ggml-metal.h"
    dev_h = repo / "ggml" / "src" / "ggml-metal" / "ggml-metal-device.h"
    dev_m = repo / "ggml" / "src" / "ggml-metal" / "ggml-metal-device.m"
    ops_cpp = repo / "ggml" / "src" / "ggml-metal" / "ggml-metal-ops.cpp"

    # 1. Public C hook setter in ggml/include/ggml-metal.h
    mh = metal_h.read_text(encoding="utf-8")
    mh_anchor = "GGML_BACKEND_API ggml_backend_reg_t ggml_backend_metal_reg(void);\n"
    mh_add = mh_anchor + """
// Optional native Qwen4 weight-stationary MUL_MAT_ID hook (returns 1 if dispatched, 0 to fall back to stock kernel).
typedef int32_t (*ggml_metal_q4_ws_gemm_fn)(
    void * mtl_encoder_ptr,
    const struct ggml_tensor * op,
    void * src0_fb_buf, size_t src0_fb_off,
    void * src1_buf,    size_t src1_off,
    const void * ids_host_ptr,
    void * dst_buf,     size_t dst_off,
    int32_t has_src3
);
GGML_BACKEND_API void ggml_metal_set_q4_ws_gemm_hook(ggml_metal_q4_ws_gemm_fn fn);
"""
    mh = replace_once(mh, mh_anchor, mh_add, "ggml-metal.h q4_ws_gemm_hook")
    metal_h.write_text(mh, encoding="utf-8")

    # 2. Internal encoder object accessor in ggml-metal-device.h/.m (MRC file)
    dh = dev_h.read_text(encoding="utf-8")
    dh_anchor = "void ggml_metal_encoder_end_encoding(ggml_metal_encoder_t encoder);\n"
    dh = replace_once(
        dh,
        dh_anchor,
        dh_anchor + "void * ggml_metal_encoder_get_obj(ggml_metal_encoder_t encoder);\n",
        "ggml-metal-device.h encoder_get_obj",
    )
    dev_h.write_text(dh, encoding="utf-8")

    dm = dev_m.read_text(encoding="utf-8")
    dm_anchor = "void ggml_metal_encoder_free(ggml_metal_encoder_t encoder) {\n    [encoder->obj release];\n    free(encoder);\n}\n"
    dm = replace_once(
        dm,
        dm_anchor,
        dm_anchor + "\nvoid * ggml_metal_encoder_get_obj(ggml_metal_encoder_t encoder) {\n    return encoder ? (void *) encoder->obj : NULL;\n}\n",
        "ggml-metal-device.m encoder_get_obj impl",
    )
    dev_m.write_text(dm, encoding="utf-8")

    # 3. Dispatch hook in ggml-metal-ops.cpp (CPU-finalized ids only; zero stale GPU-written ids hazard).
    oc = ops_cpp.read_text(encoding="utf-8")
    oc = replace_once(
        oc,
        '#include "ggml-metal-ops.h"\n',
        '#include "ggml-metal-ops.h"\n#include "ggml-metal.h"\n',
        "ggml-metal-ops.cpp include ggml-metal.h",
    )
    oc = replace_once(
        oc,
        "#include <cassert>\n",
        "#include <atomic>\n#include <cassert>\n",
        "ggml-metal-ops.cpp include atomic",
    )
    oc_hook_def = """static std::atomic<ggml_metal_q4_ws_gemm_fn> g_ggml_metal_q4_ws_gemm_hook{nullptr};

extern "C" void ggml_metal_set_q4_ws_gemm_hook(ggml_metal_q4_ws_gemm_fn fn) {
    g_ggml_metal_q4_ws_gemm_hook.store(fn, std::memory_order_release);
}

static int ggml_metal_op_mul_mat_id_impl(ggml_metal_op_t ctx, int idx) {"""
    oc = replace_once(
        oc,
        "static int ggml_metal_op_mul_mat_id_impl(ggml_metal_op_t ctx, int idx) {",
        oc_hook_def,
        "ggml-metal-ops.cpp q4_ws hook def",
    )
    oc_call_anchor = """    ggml_metal_buffer_id bid_src0 = ggml_metal_get_buffer_id(op->src[0]);
    ggml_metal_buffer_id bid_src1 = ggml_metal_get_buffer_id(op->src[1]);
    ggml_metal_buffer_id bid_src2 = ggml_metal_get_buffer_id(op->src[2]);
    ggml_metal_buffer_id bid_dst  = ggml_metal_get_buffer_id(op);

    const uint32_t r2 = 1;"""
    oc_call_new = """    ggml_metal_buffer_id bid_src0 = ggml_metal_get_buffer_id(op->src[0]);
    ggml_metal_buffer_id bid_src1 = ggml_metal_get_buffer_id(op->src[1]);
    ggml_metal_buffer_id bid_src2 = ggml_metal_get_buffer_id(op->src[2]);
    ggml_metal_buffer_id bid_dst  = ggml_metal_get_buffer_id(op);

    // Invoke optional weight-stationary Q4 hook strictly when src2 (ids) is CPU-finalized (GGML_OP_NONE).
    if (auto ws_fn = g_ggml_metal_q4_ws_gemm_hook.load(std::memory_order_acquire)) {
        if ((op->src[0]->type == GGML_TYPE_IQ4_XS || op->src[0]->type == GGML_TYPE_Q4_K) &&
            op->src[2]->op == GGML_OP_NONE && op->src[2]->data != nullptr &&
            ne20 <= 16 && ne21 <= 16 &&
            bid_src0.metal != nullptr && bid_src1.metal != nullptr && bid_dst.metal != nullptr) {
            void * mtl_enc = ggml_metal_encoder_get_obj(enc);
            const int32_t has_src3 = (op->src[3] != nullptr) ? 1 : 0;
            if (mtl_enc != nullptr &&
                ws_fn(mtl_enc, op,
                      bid_src0.metal, bid_src0.offs,
                      bid_src1.metal, bid_src1.offs,
                      op->src[2]->data,
                      bid_dst.metal, bid_dst.offs,
                      has_src3) == 1) {
                return 1;
            }
        }
    }

    const uint32_t r2 = 1;"""
    oc = replace_once(oc, oc_call_anchor, oc_call_new, "ggml-metal-ops.cpp q4_ws hook call")
    ops_cpp.write_text(oc, encoding="utf-8")


def patch_moe_cache_cpp(path: Path) -> None:
    src = path.read_text(encoding="utf-8")

    # 1. Include Darwin/iOS headers + llama-mmap.h + global Apple MTLIO/Tier-2 hooks + MWL1 loader
    hdr_old = """#ifdef __linux__
#include <pthread.h>
#include <fcntl.h>
#include <sched.h>
#include <sys/mman.h>
#include <sys/resource.h>
#include <sys/stat.h>
#include <sys/sysmacros.h>
#include <unistd.h>
#endif"""
    hdr_new = hdr_old + """
#ifdef __APPLE__
#include "llama-mmap.h"
#include <TargetConditionals.h>
#include <fcntl.h>
#include <pthread.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#if TARGET_OS_IPHONE
#include <os/proc.h>
#endif
#endif

static std::atomic<llama_moe_apple_io_read_fn>       g_llama_apple_io_reader{nullptr};
static std::atomic<llama_moe_apple_io_batch_read_fn> g_llama_apple_io_batch_reader{nullptr};
static std::atomic<llama_moe_apple_io_prefetch_fn>   g_llama_apple_io_prefetch{nullptr};
static std::mutex                                    g_llama_apple_t2_mu;
static llama_moe_apple_purgeable_ops                 g_llama_apple_t2_ops{};
static bool                                          g_llama_apple_t2_ops_set = false;

void llama_moe_set_apple_io_reader(llama_moe_apple_io_read_fn fn) {
    g_llama_apple_io_reader.store(fn, std::memory_order_release);
}

void llama_moe_set_apple_io_batch_reader(llama_moe_apple_io_batch_read_fn fn) {
    g_llama_apple_io_batch_reader.store(fn, std::memory_order_release);
}

void llama_moe_set_apple_io_prefetch(llama_moe_apple_io_prefetch_fn fn) {
    g_llama_apple_io_prefetch.store(fn, std::memory_order_release);
}

void llama_moe_set_apple_purgeable_ops(const llama_moe_apple_purgeable_ops * ops) {
    std::lock_guard<std::mutex> lk(g_llama_apple_t2_mu);
    if (ops && ops->alloc_buf && ops->free_buf && ops->get_ptr && ops->set_volatile && ops->acquire_nonvolatile) {
        g_llama_apple_t2_ops = *ops;
        g_llama_apple_t2_ops_set = true;
    } else {
        g_llama_apple_t2_ops = {};
        g_llama_apple_t2_ops_set = false;
    }
}

// Parse either binary MWL1 warmlist ("MWL1", uint32 LE cnt, cnt * <u8 layer, u16 LE exp, u8 pad>)
// or text hot list ("layer expert count"), preserving strict global rank order 0..cnt-1 and deduplicating.
static std::vector<std::pair<int32_t, int32_t>> mochi_load_global_rank_list(const char * path, size_t max_layers) {
    std::vector<std::pair<int32_t, int32_t>> out;
    if (!path || !path[0]) {
        return out;
    }
    std::ifstream f(path, std::ios::binary);
    if (!f) {
        return out;
    }
    uint8_t hdr[8]{};
    f.read(reinterpret_cast<char *>(hdr), 8);
    const std::streamsize got = f.gcount();
    std::set<uint64_t> seen;
    if (got == 8 && memcmp(hdr, "MWL1", 4) == 0) {
        const uint32_t cnt = (uint32_t) hdr[4] | ((uint32_t) hdr[5] << 8) | ((uint32_t) hdr[6] << 16) | ((uint32_t) hdr[7] << 24);
        if (cnt == 0 || cnt > 65536u) {
            return out;
        }
        std::vector<uint8_t> raw((size_t) cnt * 4u);
        f.read(reinterpret_cast<char *>(raw.data()), (std::streamsize) raw.size());
        const size_t n_ent = (size_t) f.gcount() / 4u;
        out.reserve(n_ent);
        for (size_t i = 0; i < n_ent; ++i) {
            const uint8_t * p = raw.data() + i * 4u;
            const int32_t il = (int32_t) p[0];
            const int32_t e  = (int32_t) ((uint32_t) p[1] | ((uint32_t) p[2] << 8));
            if (il < 0 || (size_t) il >= max_layers) {
                continue;
            }
            const uint64_t key = ((uint64_t) (uint32_t) il << 32) | (uint32_t) e;
            if (seen.insert(key).second) {
                out.push_back({ il, e });
            }
        }
        return out;
    }
    f.clear();
    f.seekg(0);
    for (long long il, e, n; f >> il >> e >> n; ) {
        if (il < 0 || (size_t) il >= max_layers || e < 0 || e > 65535) {
            continue;
        }
        const uint64_t key = ((uint64_t) (uint32_t) il << 32) | (uint32_t) e;
        if (seen.insert(key).second) {
            out.push_back({ (int32_t) il, (int32_t) e });
        }
    }
    return out;
}

// Per-chunk Metal-native purgeable Tier-2 cache (setPurgeableState).
// Default budget is 0 MiB: Cloud Mac XNU probe confirmed neither VM_FLAGS_PURGABLE nor setPurgeableState
// dropped phys_footprint under zero pressure, so Tier-2 must be explicitly opted in (LLAMA_MOE_TIER2_MIB)
// after on-device iPhone Jetsam measurement. Purging one chunk clears only that chunk's entries and keeps
// dynamic admission permanently enabled.
struct moe_apple_tier2_cache {
    struct chunk {
        void * handle = nullptr;
        uint8_t * base = nullptr;
        size_t cap_slots = 0;
        bool is_volatile = false;
        std::vector<int64_t> key_of; // il*n_expert + e, -1 empty
    };
    llama_moe_apple_purgeable_ops ops{};
    std::vector<chunk> chunks;
    size_t slot_bytes = 0;
    int32_t n_expert = 0;
    std::vector<int32_t> slot_chunk;
    std::vector<int32_t> slot_off;
    size_t next_rr = 0;
    size_t n_purged_chunks = 0;
    size_t n_admits = 0;
    size_t n_hits = 0;
    bool active = false;

    ~moe_apple_tier2_cache() {
        release_all();
    }

    void release_all() {
        for (auto & c : chunks) {
            if (c.handle && ops.free_buf) {
                ops.free_buf(c.handle);
            }
            c.handle = nullptr;
            c.base = nullptr;
        }
        chunks.clear();
        active = false;
    }

    bool init(size_t budget_bytes, size_t per_slot_bytes, size_t n_layers, int32_t n_exp) {
        release_all();
        if (budget_bytes < (16ULL << 20) || per_slot_bytes == 0 || n_layers == 0 || n_exp <= 0) {
            return false;
        }
#if defined(__APPLE__) && TARGET_OS_IPHONE
        // Runtime Jetsam safety guard: never allocate Tier-2 if FG headroom is below floor.
        const size_t avail_now = os_proc_available_memory();
        const size_t floor_bytes = 240ULL << 20;
        if (avail_now <= floor_bytes) {
            return false;
        }
        budget_bytes = std::min(budget_bytes, avail_now - floor_bytes);
        if (budget_bytes < (16ULL << 20)) {
            return false;
        }
#endif
        {
            std::lock_guard<std::mutex> lk(g_llama_apple_t2_mu);
            if (!g_llama_apple_t2_ops_set) {
                return false;
            }
            ops = g_llama_apple_t2_ops;
        }
        const size_t max_chunk_bytes = 16ULL << 20;
        const size_t chunk_slots = std::max<size_t>(1, max_chunk_bytes / per_slot_bytes);
        const size_t chunk_bytes = chunk_slots * per_slot_bytes;
        const size_t n_chunks = budget_bytes / chunk_bytes;
        if (n_chunks == 0) {
            return false;
        }
        slot_bytes = per_slot_bytes;
        n_expert = n_exp;
        slot_chunk.assign(n_layers * (size_t) n_exp, -1);
        slot_off.assign(n_layers * (size_t) n_exp, -1);
        for (size_t i = 0; i < n_chunks; ++i) {
            void * h = ops.alloc_buf(chunk_bytes);
            if (!h) {
                break;
            }
            uint8_t * ptr = (uint8_t *) ops.get_ptr(h);
            if (!ptr) {
                ops.free_buf(h);
                break;
            }
            chunk c;
            c.handle = h;
            c.base = ptr;
            c.cap_slots = chunk_slots;
            c.key_of.assign(chunk_slots, -1);
            chunks.push_back(std::move(c));
        }
        active = !chunks.empty();
        return active;
    }

    void clear_chunk_entries(size_t ci) {
        chunk & c = chunks[ci];
        for (size_t si = 0; si < c.key_of.size(); ++si) {
            const int64_t k = c.key_of[si];
            if (k >= 0 && (size_t) k < slot_chunk.size()) {
                slot_chunk[(size_t) k] = -1;
                slot_off[(size_t) k] = -1;
            }
            c.key_of[si] = -1;
        }
        c.is_volatile = false;
        n_purged_chunks++;
    }

    bool ensure_chunk_nonvolatile(size_t ci) {
        chunk & c = chunks[ci];
        if (!c.is_volatile) {
            return true;
        }
        const int rc = ops.acquire_nonvolatile(c.handle);
        if (rc == 0) {
            c.is_volatile = false;
            return true;
        }
        // Per-chunk purge recovery: drop only this chunk's entries and keep dynamic admission alive.
        clear_chunk_entries(ci);
        return false;
    }

    void mark_chunk_volatile(size_t ci) {
        chunk & c = chunks[ci];
        if (!c.is_volatile) {
            const int rc = ops.set_volatile(c.handle);
            if (rc != 0) {
                clear_chunk_entries(ci);
                c.is_volatile = (rc == 1); // rc==1 transitioned to Volatile from Empty
                return;
            }
            c.is_volatile = true;
        }
    }

    // Write one expert blob into Tier-2; returns false if inactive or pressure guard triggered.
    bool put(int32_t il, int32_t e, const uint8_t * src, size_t nbytes) {
        if (!active || !src || nbytes > slot_bytes || il < 0 || e < 0 || e >= n_expert) {
            return false;
        }
#if defined(__APPLE__) && TARGET_OS_IPHONE
        // Live Jetsam pressure guard: if headroom drops below 240 MiB, mark idle chunks volatile and skip admission.
        if (os_proc_available_memory() < (240ULL << 20)) {
            for (size_t ci = 0; ci < chunks.size(); ++ci) {
                mark_chunk_volatile(ci);
            }
            return false;
        }
#endif
        const size_t key = (size_t) il * (size_t) n_expert + (size_t) e;
        if (key >= slot_chunk.size() || slot_chunk[key] >= 0) {
            return false;
        }
        const size_t total_slots = chunks.size() * chunks[0].cap_slots;
        const size_t pick = next_rr++ % total_slots;
        const size_t ci = pick / chunks[0].cap_slots;
        const size_t si = pick % chunks[0].cap_slots;
        (void) ensure_chunk_nonvolatile(ci);
        chunk & c = chunks[ci];
        const int64_t old_k = c.key_of[si];
        if (old_k >= 0 && (size_t) old_k < slot_chunk.size()) {
            slot_chunk[(size_t) old_k] = -1;
            slot_off[(size_t) old_k] = -1;
        }
        memcpy(c.base + si * slot_bytes, src, nbytes);
        c.key_of[si] = (int64_t) key;
        slot_chunk[key] = (int32_t) ci;
        slot_off[key] = (int32_t) si;
        mark_chunk_volatile(ci);
        n_admits++;
        return true;
    }

    // Copy an intact Tier-2 entry out to dst (re-acquires NonVolatile briefly and returns to Volatile).
    bool copy_out(int32_t il, int32_t e, uint8_t * dst, size_t nbytes) {
        if (!active || !dst || nbytes > slot_bytes || il < 0 || e < 0 || e >= n_expert) {
            return false;
        }
        const size_t key = (size_t) il * (size_t) n_expert + (size_t) e;
        if (key >= slot_chunk.size() || slot_chunk[key] < 0) {
            return false;
        }
        const size_t ci = (size_t) slot_chunk[key];
        const size_t si = (size_t) slot_off[key];
        if (!ensure_chunk_nonvolatile(ci)) {
            return false;
        }
        memcpy(dst, chunks[ci].base + si * slot_bytes, nbytes);
        mark_chunk_volatile(ci);
        n_hits++;
        return true;
    }
};"""
    src = replace_once(src, hdr_old, hdr_new, "llama-moe-cache.cpp apple headers & MWL1/Tier-2")

    # 2. Honour LLAMA_MOE_ARENA_LFU_DECAY by mapping to continuous VRAM_FREQ decay when unset/auto
    vram_old = """        const char * fq_env = getenv("LLAMA_MOE_VRAM_FREQ");
        if (hybrid && !no_alloc && fq_env && strcmp(fq_env, "auto") == 0) {"""
    vram_new = """        if (const char * lfu_env = getenv("LLAMA_MOE_ARENA_LFU_DECAY"); lfu_env && *lfu_env) {
            const double ld = atof(lfu_env);
            if (ld > 0.0 && ld < 1.0) {
                const char * cur_fq = getenv("LLAMA_MOE_VRAM_FREQ");
                if (!cur_fq || strcmp(cur_fq, "auto") == 0) {
#ifdef _WIN32
                    _putenv_s("LLAMA_MOE_VRAM_FREQ", lfu_env);
#else
                    setenv("LLAMA_MOE_VRAM_FREQ", lfu_env, 1);
#endif
                }
            }
        }
        const char * fq_env = getenv("LLAMA_MOE_VRAM_FREQ");
        if (hybrid && !no_alloc && fq_env && strcmp(fq_env, "auto") == 0) {"""
    src = replace_once(src, vram_old, vram_new, "llama-moe-cache.cpp LFU decay env mapping")

    # 3. Track fd -> path on __APPLE__ inside moe_arena
    src = replace_once(
        src,
        "    std::unordered_map<int, uint64_t> fsize;      // O_DIRECT fd -> file size (a read may end at the end of the file)\n",
        "    std::unordered_map<int, uint64_t> fsize;      // O_DIRECT fd -> file size (a read may end at the end of the file)\n#ifdef __APPLE__\n    std::unordered_map<int, std::string> fd_path;\n#endif\n",
        "llama-moe-cache.cpp fd_path",
    )

    # 4. Close fds on both Linux and Apple
    src = replace_once(
        src,
        """#ifdef __linux__
        for (int fd : fds) {
            close(fd);
        }
#endif""",
        """#if defined(__linux__) || defined(__APPLE__)
        for (int fd : fds) {
            close(fd);
        }
#endif""",
        "llama-moe-cache.cpp close fds",
    )

    # 5. Enable moe_arena::init() on __APPLE__ using llama_mmap_lookup_apple + F_NOCACHE + F_RDAHEAD=0
    src = replace_once(
        src,
        """    // the file and offset of each mapped expert tensor, from /proc/self/maps; false: some tensor is not file-mapped
    bool init(const std::vector<std::vector<ggml_tensor *>> & experts, int32_t n_exp) {
#ifdef __linux__""",
        """    // the file and offset of each mapped expert tensor, from /proc/self/maps (Linux) or llama_mmap registry (Apple)
    bool init(const std::vector<std::vector<ggml_tensor *>> & experts, int32_t n_exp) {
#if defined(__linux__) || defined(__APPLE__)""",
        "llama-moe-cache.cpp init ifdef",
    )

    maps_old = """        struct mapping { uintptr_t a, b; uint64_t off; std::string path; };
        std::vector<mapping> maps;
        std::ifstream f("/proc/self/maps");
        for (std::string line; std::getline(f, line); ) {
            unsigned long a, b, off;
            char perms[8], dev[16];
            unsigned long inode;
            int n = 0;
            if (sscanf(line.c_str(), "%lx-%lx %7s %lx %15s %lu %n", &a, &b, perms, &off, dev, &inode, &n) < 6 || inode == 0 || n <= 0) {
                continue;
            }
            const std::string path = line.substr(n);
            if (!path.empty() && path[0] == '/') {
                maps.push_back({ a, b, off, path });
            }
        }
        std::map<std::string, int> fd_of;
        n_expert = n_exp;
        parts.assign(experts.size(), {});
        slot_of.assign(experts.size(), {});
        std::vector<size_t> max_nb2;
        for (size_t il = 0; il < experts.size(); ++il) {
            if (experts[il].empty()) {
                continue;
            }
            std::vector<part> ps;
            for (const ggml_tensor * w : experts[il]) {
                const uintptr_t p = (uintptr_t) w->data;
                const mapping * m = nullptr;
                for (const mapping & mm : maps) {
                    if (p >= mm.a && p + ggml_nbytes(w) <= mm.b) {
                        m = &mm;
                        break;
                    }
                }
                if (m == nullptr) {
                    LLAMA_LOG_WARN("llama_moe_cache: arena: %s is not mapped from a file, no arena\\n", w->name);
                    return false;
                }
                auto it = fd_of.find(m->path);
                if (it == fd_of.end()) {
                    const int fd = open(m->path.c_str(), O_RDONLY | O_DIRECT);
                    if (fd < 0) {
                        LLAMA_LOG_WARN("llama_moe_cache: arena: cannot open %s with O_DIRECT, no arena\\n", m->path.c_str());
                        return false;
                    }
                    fds.push_back(fd);
                    it = fd_of.emplace(m->path, fd).first;
                    struct stat st_f;
                    fsize[fd] = fstat(fd, &st_f) == 0 ? (uint64_t) st_f.st_size : UINT64_MAX;
                    if (how == 3) {
                        const int fb = open(m->path.c_str(), O_RDONLY);
                        if (fb >= 0) {
                            fds.push_back(fb);
                            fd_buf[fd] = fb;
                        }
                    }
                }
                ps.push_back({ it->second, m->off + (p - m->a), w->nb[2], (const uint8_t *) w->data });
            }"""

    maps_new = """#ifdef __linux__
        struct mapping { uintptr_t a, b; uint64_t off; std::string path; };
        std::vector<mapping> maps;
        std::ifstream f("/proc/self/maps");
        for (std::string line; std::getline(f, line); ) {
            unsigned long a, b, off;
            char perms[8], dev[16];
            unsigned long inode;
            int n = 0;
            if (sscanf(line.c_str(), "%lx-%lx %7s %lx %15s %lu %n", &a, &b, perms, &off, dev, &inode, &n) < 6 || inode == 0 || n <= 0) {
                continue;
            }
            const std::string path = line.substr(n);
            if (!path.empty() && path[0] == '/') {
                maps.push_back({ a, b, off, path });
            }
        }
#endif
        std::map<std::string, int> fd_of;
        n_expert = n_exp;
        parts.assign(experts.size(), {});
        slot_of.assign(experts.size(), {});
        std::vector<size_t> max_nb2;
        for (size_t il = 0; il < experts.size(); ++il) {
            if (experts[il].empty()) {
                continue;
            }
            std::vector<part> ps;
            for (const ggml_tensor * w : experts[il]) {
                std::string m_path;
                uint64_t m_off = 0;
#ifdef __linux__
                const uintptr_t p = (uintptr_t) w->data;
                const mapping * m = nullptr;
                for (const mapping & mm : maps) {
                    if (p >= mm.a && p + ggml_nbytes(w) <= mm.b) {
                        m = &mm;
                        break;
                    }
                }
                if (m == nullptr) {
                    LLAMA_LOG_WARN("llama_moe_cache: arena: %s is not mapped from a file, no arena\\n", w->name);
                    return false;
                }
                m_path = m->path;
                m_off = m->off + (p - m->a);
#else
                if (!llama_mmap_lookup_apple(w->data, ggml_nbytes(w), m_path, m_off)) {
                    LLAMA_LOG_WARN("llama_moe_cache: arena: %s is not mapped from a file (Apple), no arena\\n", w->name);
                    return false;
                }
#endif
                auto it = fd_of.find(m_path);
                if (it == fd_of.end()) {
#ifdef __APPLE__
                    const int fd = open(m_path.c_str(), O_RDONLY);
                    if (fd < 0) {
                        LLAMA_LOG_WARN("llama_moe_cache: arena: cannot open %s with F_NOCACHE, no arena\\n", m_path.c_str());
                        return false;
                    }
                    fcntl(fd, F_NOCACHE, 1);
                    fcntl(fd, F_RDAHEAD, 0);
                    fd_path[fd] = m_path;
#else
                    const int fd = open(m_path.c_str(), O_RDONLY | O_DIRECT);
                    if (fd < 0) {
                        LLAMA_LOG_WARN("llama_moe_cache: arena: cannot open %s with O_DIRECT, no arena\\n", m_path.c_str());
                        return false;
                    }
#endif
                    fds.push_back(fd);
                    it = fd_of.emplace(m_path, fd).first;
                    struct stat st_f;
                    fsize[fd] = fstat(fd, &st_f) == 0 ? (uint64_t) st_f.st_size : UINT64_MAX;
                    if (how == 3) {
                        const int fb = open(m_path.c_str(), O_RDONLY);
                        if (fb >= 0) {
                            fds.push_back(fb);
                            fd_buf[fd] = fb;
                        }
                    }
                }
                ps.push_back({ it->second, m_off, w->nb[2], (const uint8_t *) w->data });
            }"""
    src = replace_once(src, maps_old, maps_new, "llama-moe-cache.cpp apple init")

    # 6. Enable work() on __APPLE__ with MTLIOCommandBuffer fast-path + F_NOCACHE pread fallback
    src = replace_once(
        src,
        "    void work() {\n#ifdef __linux__\n",
        "    void work() {\n#if defined(__linux__) || defined(__APPLE__)\n",
        "llama-moe-cache.cpp work ifdef",
    )
    src = replace_once(
        src,
        "                    madvise((void *) a, (uintptr_t) c.src + c.n - a, 23 /* MADV_POPULATE_READ */);\n",
        "#ifdef __linux__\n                    madvise((void *) a, (uintptr_t) c.src + c.n - a, 23 /* MADV_POPULATE_READ */);\n#else\n                    madvise((void *) a, (uintptr_t) c.src + c.n - a, MADV_WILLNEED);\n#endif\n",
        "llama-moe-cache.cpp MADV_POPULATE_READ guard",
    )
    pread_old = """            size_t got = 0;
            while (got < c.n) {
                const ssize_t r = pread(c.fd, c.dst + got, c.n - got, (off_t) (c.off + got));
                if (r <= 0) {
                    break;
                }
                got += (size_t) r;
            }"""
    pread_new = """            size_t got = 0;
#ifdef __APPLE__
            if (auto mtlio_fn = g_llama_apple_io_reader.load(std::memory_order_acquire)) {
                auto pit = fd_path.find(c.fd);
                if (pit != fd_path.end() && mtlio_fn(pit->second.c_str(), c.off, c.dst, c.n) == 0) {
                    got = c.n;
                }
            }
#endif
            while (got < c.n) {
                const ssize_t r = pread(c.fd, c.dst + got, c.n - got, (off_t) (c.off + got));
                if (r <= 0) {
                    break;
                }
                got += (size_t) r;
            }"""
    src = replace_once(src, pread_old, pread_new, "llama-moe-cache.cpp apple mtlio work hook")

    # 7. Cross-layer async MTLIO lookahead prefetch + batch read inside moe_arena::ensure()
    ensure_anchor = """        if (!jobs.empty()) {
            if (touch_only) {
                batch_begin();
            }
            next.store(0, std::memory_order_relaxed);
            done.store(0, std::memory_order_relaxed);"""
    ensure_new = """#ifdef __APPLE__
        if (!touch_only && !jobs.empty()) {
            if (auto pf_fn = g_llama_apple_io_prefetch.load(std::memory_order_acquire)) {
                if (pred_store && n2 > 0 && il2 >= 0 && (size_t) il2 < parts.size() && !parts[il2].empty()) {
                    std::vector<std::string> pf_paths;
                    std::vector<const char *> pf_cpaths;
                    std::vector<uint64_t> pf_offs;
                    std::vector<size_t> pf_lens;
                    pf_paths.reserve(n2 * (size_t) n_parts);
                    pf_offs.reserve(n2 * (size_t) n_parts);
                    pf_lens.reserve(n2 * (size_t) n_parts);
                    for (size_t i = 0; i < n2; ++i) {
                        const int32_t e2 = es2[i];
                        if (e2 < 0 || e2 >= n_expert || slot_of[il2][e2] >= 0) {
                            continue;
                        }
                        for (int32_t ip = 0; ip < n_parts; ++ip) {
                            const part & p = parts[il2][ip];
                            auto pit = fd_path.find(p.fd);
                            if (pit != fd_path.end()) {
                                pf_paths.push_back(pit->second);
                                pf_offs.push_back(p.off + (uint64_t) e2 * p.nb2);
                                pf_lens.push_back(p.nb2);
                            }
                        }
                    }
                    if (!pf_paths.empty()) {
                        pf_cpaths.reserve(pf_paths.size());
                        for (const auto & s_p : pf_paths) {
                            pf_cpaths.push_back(s_p.c_str());
                        }
                        (void) pf_fn(pf_cpaths.data(), pf_offs.data(), pf_lens.data(), (int32_t) pf_cpaths.size());
                    }
                }
            }
            if (auto batch_fn = g_llama_apple_io_batch_reader.load(std::memory_order_acquire)) {
                if (!async_reads || cold_now) {
                    std::vector<const char *> b_paths;
                    std::vector<uint64_t> b_offs;
                    std::vector<void *> b_dsts;
                    std::vector<size_t> b_lens;
                    std::vector<size_t> b_idx;
                    b_paths.reserve(jobs.size());
                    b_offs.reserve(jobs.size());
                    b_dsts.reserve(jobs.size());
                    b_lens.reserve(jobs.size());
                    b_idx.reserve(jobs.size());
                    for (size_t ji = 0; ji < jobs.size(); ++ji) {
                        const chunk & c = jobs[ji];
                        if (!c.dst) {
                            continue;
                        }
                        auto pit = fd_path.find(c.fd);
                        if (pit != fd_path.end()) {
                            b_paths.push_back(pit->second.c_str());
                            b_offs.push_back(c.off);
                            b_dsts.push_back(c.dst);
                            b_lens.push_back(c.n);
                            b_idx.push_back(ji);
                        }
                    }
                    if (b_idx.size() == jobs.size() && batch_fn(b_paths.data(), b_offs.data(), b_dsts.data(), b_lens.data(), (int32_t) b_idx.size()) == 0) {
                        for (size_t ji : b_idx) {
                            if (jobs[ji].pi >= 0) {
                                pend[jobs[ji].pi].fetch_sub(1, std::memory_order_acq_rel);
                            }
                        }
                        jobs.clear();
                        t_us += ggml_time_us() - t0;
                        return;
                    }
                }
            }
        }
#endif
        if (!jobs.empty()) {
            if (touch_only) {
                batch_begin();
            }
            next.store(0, std::memory_order_relaxed);
            done.store(0, std::memory_order_relaxed);"""
    src = replace_once(src, ensure_anchor, ensure_new, "llama-moe-cache.cpp ensure apple batch+prefetch")

    # 8. Enable drop_page_cache() on __APPLE__ (madvise MADV_DONTNEED without posix_fadvise)
    drop_old = """    size_t drop_page_cache() const {
        size_t n = 0;
#ifdef __linux__
        const uintptr_t page = (uintptr_t) sysconf(_SC_PAGE_SIZE);
        for (size_t il = 0; il < parts.size(); ++il) {
            for (const part & p : parts[il]) {
                const size_t len = (size_t) n_expert*p.nb2;
                const uintptr_t a = (uintptr_t) p.map & ~(page - 1);
                const uintptr_t z = ((uintptr_t) p.map + len + page - 1) & ~(page - 1);
                madvise((void *) a, z - a, MADV_DONTNEED);
                if (p.fd >= 0) {
                    posix_fadvise(p.fd, (off_t) p.off, (off_t) len, POSIX_FADV_DONTNEED);
                }
                n += len;
            }
        }
#endif
        return n;
    }"""
    drop_new = """    size_t drop_page_cache() const {
        size_t n = 0;
#if defined(__linux__) || defined(__APPLE__)
        const uintptr_t page = (uintptr_t) sysconf(_SC_PAGE_SIZE);
        for (size_t il = 0; il < parts.size(); ++il) {
            for (const part & p : parts[il]) {
                const size_t len = (size_t) n_expert*p.nb2;
                const uintptr_t a = (uintptr_t) p.map & ~(page - 1);
                const uintptr_t z = ((uintptr_t) p.map + len + page - 1) & ~(page - 1);
                madvise((void *) a, z - a, MADV_DONTNEED);
#ifdef __linux__
                if (p.fd >= 0) {
                    posix_fadvise(p.fd, (off_t) p.off, (off_t) len, POSIX_FADV_DONTNEED);
                }
#endif
                n += len;
            }
        }
#endif
        return n;
    }"""
    src = replace_once(src, drop_old, drop_new, "llama-moe-cache.cpp drop_page_cache apple")

    # 9. Enable arena_auto_room() on iOS via os_proc_available_memory(), returning 0 if <64 MiB headroom
    room_old = """static size_t arena_auto_room(size_t & cma, size_t & rsv) {
    cma = rsv = 0;
#ifndef __linux__
    return 0;
#else"""
    room_new = """static size_t arena_auto_room(size_t & cma, size_t & rsv) {
    cma = rsv = 0;
#if defined(__APPLE__) && TARGET_OS_IPHONE
    const size_t avail = os_proc_available_memory();
    rsv = getenv("LLAMA_MOE_ARENA_RESERVE_MIB")
        ? ((size_t) atoll(getenv("LLAMA_MOE_ARENA_RESERVE_MIB")) << 20)
        : ((size_t) 1024 << 20);
    if (avail <= rsv) {
        return 0;
    }
    const size_t room = avail - rsv;
    return room >= (64ULL << 20) ? room : 0;
#elif !defined(__linux__)
    return 0;
#else"""
    src = replace_once(src, room_old, room_new, "llama-moe-cache.cpp arena_auto_room ios")

    # 10. Skip allocating useless 0-slot dummy arena_buf when am_auto finds room == 0
    alloc_old = """                    const int64_t t0 = ggml_time_us();
                    arena_buf.reset(ggml_backend_buft_alloc_buffer(buft_host, size + moe_arena::align));"""
    alloc_new = """                    const int64_t t0 = ggml_time_us();
                    if (size == 0) {
                        LLAMA_LOG_INFO("%s: arena auto: 0 MiB headroom above reserve; skipping arena allocation\\n", __func__);
                        arena.reset();
                    } else
                    arena_buf.reset(ggml_backend_buft_alloc_buffer(buft_host, size + moe_arena::align));
                    if (!arena) {
                        // skipped cleanly above
                    } else"""
    src = replace_once(src, alloc_old, alloc_new, "llama-moe-cache.cpp skip empty arena_buf")

    # 11. Global-rank MWL1 loader in fill_hot() with batched MTLIO acceleration + MADV_DONTNEED + optional Tier-2 spillover
    fill_hot_old = """    void fill_hot(const char * path) {
        std::ifstream f(path);
        std::vector<std::vector<std::pair<int32_t, int32_t>>> sel(groups.size());
        for (long long il, e, n; f >> il >> e >> n; ) {
            if (il < 0 || il >= (long long) layers.size() || layers[il].ig < 0 || e < 0 || e >= layers[il].slot_map->ne[1]) {
                continue;
            }
            auto & s = sel[layers[il].ig];
            if ((int32_t) s.size() < groups[layers[il].ig].n_slots) {
                s.push_back({ (int32_t) il, (int32_t) e });
            }
        }
        const int64_t t0 = ggml_time_us();
        size_t n = 0, bytes = 0;
        for (size_t ig = 0; ig < groups.size(); ++ig) {
            group & g = groups[ig];
            for (auto it = sel[ig].rbegin(); it != sel[ig].rend(); ++it) {
                const auto [il, e] = *it;
                int32_t * map = g.lru.slot_map[il];
                const int32_t s = g.lru.head;
                if (map == nullptr || map[e] >= 0 || s < 0 || g.lru.key_of[s] >= 0) {
                    continue;
                }
                const layer & l = layers[il];
                for (size_t ip = 0; ip < l.experts.size(); ++ip) {
                    const size_t nb2 = l.experts[ip]->nb[2];
                    ggml_backend_tensor_set(g.banks[ip], (const uint8_t *) l.experts[ip]->data + (size_t) e*nb2, (size_t) s*nb2, nb2);
                    bytes += nb2;
                }
                g.lru.key_of[s] = il*g.lru.n_expert + e;
                map[e] = s;
                g.lru.touch(s);
                n++;
            }
        }
        LLAMA_LOG_INFO("llama_moe_cache: hot list: %zu experts (%.2f GiB) placed in the VRAM cache in %.1f s from %s\\n",
            n, bytes/1073741824.0, (ggml_time_us() - t0)/1e6, path);
    }"""
    fill_hot_new = """    std::unique_ptr<moe_apple_tier2_cache> apple_t2;

    void fill_hot(const char * path) {
        const auto ranked = mochi_load_global_rank_list(path, layers.size());
        std::vector<std::vector<std::pair<int32_t, int32_t>>> sel(groups.size());
        std::vector<std::pair<int32_t, int32_t>> tier2_overflow;
        for (const auto & le : ranked) {
            const int32_t il = le.first;
            const int32_t e  = le.second;
            if (il < 0 || il >= (int32_t) layers.size() || layers[il].ig < 0 || e < 0 || e >= layers[il].slot_map->ne[1]) {
                continue;
            }
            auto & s = sel[layers[il].ig];
            if ((int32_t) s.size() < groups[layers[il].ig].n_slots) {
                s.push_back({ il, e });
            } else {
                tier2_overflow.push_back({ il, e });
            }
        }
        const int64_t t0 = ggml_time_us();
        size_t n = 0, bytes = 0;
#ifdef __APPLE__
        auto batch_fn = g_llama_apple_io_batch_reader.load(std::memory_order_acquire);
        const uintptr_t pg = (uintptr_t) sysconf(_SC_PAGE_SIZE);
#endif
        for (size_t ig = 0; ig < groups.size(); ++ig) {
            group & g = groups[ig];
            const size_t total_sel = sel[ig].size();
            // Fill Tier-1 in strict global rank order: walk coldest-first so rank 0 lands at MRU.
            const size_t batch_cap = 32;
            std::vector<uint8_t> stage;
            for (size_t end_i = total_sel; end_i > 0; ) {
                const size_t beg_i = end_i > batch_cap ? end_i - batch_cap : 0;
                const size_t cnt = end_i - beg_i;
#ifdef __APPLE__
                bool batched_ok = false;
                std::vector<size_t> part_off(cnt, 0);
                std::vector<size_t> rec_sz(cnt, 0);
                if (batch_fn && cnt > 0) {
                    std::vector<std::string> bpaths;
                    std::vector<const char *> bcpaths;
                    std::vector<uint64_t> boffs;
                    std::vector<void *> bdsts;
                    std::vector<size_t> blens;
                    size_t tot_b = 0;
                    bool all_mapped = true;
                    for (size_t k = 0; k < cnt && all_mapped; ++k) {
                        const auto [il, e] = sel[ig][end_i - 1 - k];
                        const layer & l = layers[il];
                        part_off[k] = tot_b;
                        size_t rsz = 0;
                        for (size_t ip = 0; ip < l.experts.size(); ++ip) {
                            std::string mp;
                            uint64_t mo = 0;
                            const size_t nb2 = l.experts[ip]->nb[2];
                            const uint8_t * ptr = (const uint8_t *) l.experts[ip]->data + (size_t) e * nb2;
                            if (!llama_mmap_lookup_apple(ptr, nb2, mp, mo)) {
                                all_mapped = false;
                                break;
                            }
                            bpaths.push_back(std::move(mp));
                            boffs.push_back(mo);
                            blens.push_back(nb2);
                            rsz += nb2;
                        }
                        rec_sz[k] = rsz;
                        tot_b += rsz;
                    }
                    if (all_mapped && tot_b > 0) {
                        stage.resize(tot_b);
                        size_t cur_off = 0;
                        for (size_t bi = 0; bi < blens.size(); ++bi) {
                            bcpaths.push_back(bpaths[bi].c_str());
                            bdsts.push_back(stage.data() + cur_off);
                            cur_off += blens[bi];
                        }
                        batched_ok = (batch_fn(bcpaths.data(), boffs.data(), bdsts.data(), blens.data(), (int32_t) blens.size()) == 0);
                    }
                }
#endif
                for (size_t k = 0; k < cnt; ++k) {
                    const auto [il, e] = sel[ig][end_i - 1 - k];
                    int32_t * map = g.lru.slot_map[il];
                    const int32_t s = g.lru.head;
                    if (map == nullptr || map[e] >= 0 || s < 0 || g.lru.key_of[s] >= 0) {
                        continue;
                    }
                    const layer & l = layers[il];
                    size_t inner = 0;
                    for (size_t ip = 0; ip < l.experts.size(); ++ip) {
                        const size_t nb2 = l.experts[ip]->nb[2];
                        const uint8_t * src_p = (const uint8_t *) l.experts[ip]->data + (size_t) e*nb2;
#ifdef __APPLE__
                        if (batched_ok) {
                            src_p = stage.data() + part_off[k] + inner;
                        }
#endif
                        ggml_backend_tensor_set(g.banks[ip], src_p, (size_t) s*nb2, nb2);
#ifdef __APPLE__
                        if (!batched_ok) {
                            const uintptr_t raw = (uintptr_t) ((const uint8_t *) l.experts[ip]->data + (size_t) e*nb2);
                            const uintptr_t b = (raw + pg - 1) & ~(pg - 1);
                            const uintptr_t z = (raw + nb2) & ~(pg - 1);
                            if (z > b) {
                                madvise((void *) b, z - b, MADV_DONTNEED);
                            }
                        }
#endif
                        inner += nb2;
                        bytes += nb2;
                    }
                    g.lru.key_of[s] = il*g.lru.n_expert + e;
                    map[e] = s;
                    g.lru.touch(s);
                    n++;
                }
                end_i = beg_i;
            }
        }
        LLAMA_LOG_INFO("llama_moe_cache: hot list (global rank): %zu experts (%.2f GiB) placed in Tier-1 in %.1f s from %s\\n",
            n, bytes/1073741824.0, (ggml_time_us() - t0)/1e6, path);

        // Optional Metal-native purgeable Tier-2 spillover in global rank order (default 0 MiB for FG Jetsam safety).
        const char * t2_env = getenv("LLAMA_MOE_TIER2_MIB");
        const size_t t2_mib = t2_env ? (size_t) std::max(0LL, atoll(t2_env)) : 0;
        if (t2_mib > 0 && !tier2_overflow.empty()) {
            size_t max_exp_bytes = 0;
            for (const layer & l : layers) {
                if (l.ig < 0) continue;
                size_t sum = 0;
                for (const ggml_tensor * w : l.experts) sum += w->nb[2];
                max_exp_bytes = std::max(max_exp_bytes, sum);
            }
            if (max_exp_bytes > 0) {
                auto t2 = std::make_unique<moe_apple_tier2_cache>();
                if (t2->init(t2_mib << 20, max_exp_bytes, layers.size(), hot_n_expert)) {
                    std::vector<uint8_t> tmp(max_exp_bytes);
                    size_t n_t2 = 0;
                    for (const auto & le : tier2_overflow) {
                        const int32_t il = le.first, e = le.second;
                        const layer & l = layers[il];
                        size_t off = 0;
                        for (const ggml_tensor * w : l.experts) {
                            memcpy(tmp.data() + off, (const uint8_t *) w->data + (size_t) e * w->nb[2], w->nb[2]);
                            off += w->nb[2];
                        }
                        if (!t2->put(il, e, tmp.data(), off)) {
                            break;
                        }
                        n_t2++;
                    }
                    LLAMA_LOG_INFO("llama_moe_cache: Tier-2 purgeable (opt-in %zu MiB, %zu chunks): %zu experts warmed in global rank order\\n",
                        t2_mib, t2->chunks.size(), n_t2);
                    apple_t2 = std::move(t2);
                }
            }
        }
    }"""
    src = replace_once(src, fill_hot_old, fill_hot_new, "llama-moe-cache.cpp global-rank MWL1 fill_hot + Tier-2")

    # 12. Support MOCHI_Q4_WARMLIST_PATH fallback and MWL1 in LLAMA_MOE_HOT_LIST caller
    hl_old = """            if (const char * hl = getenv("LLAMA_MOE_HOT_LIST"); hl && *hl && hot_n_expert > 0) {
                if (!getenv("LLAMA_MOE_HOT_VRAM") || atoi(getenv("LLAMA_MOE_HOT_VRAM")) != 0) {
                    fill_hot(hl);
                }
                if (arena_store) {
                    // store mode: the list's hottest experts read into the arena, not the page cache
                    std::ifstream f(hl);
                    std::vector<std::pair<int32_t, int32_t>> list;
                    for (long long il, e, n; f >> il >> e >> n; ) {
                        if (il >= 0 && il < (long long) layers.size() && layers[il].ig >= 0 && e >= 0 && e < layers[il].slot_map->ne[1]) {
                            list.push_back({ (int32_t) il, (int32_t) e });
                        }
                    }
                    const int64_t t0 = ggml_time_us();
                    const size_t n_rd = arena->preload(list);"""
    hl_new = """            const char * hl_primary = getenv("LLAMA_MOE_HOT_LIST");
            if (!hl_primary || !*hl_primary) {
                hl_primary = getenv("MOCHI_Q4_WARMLIST_PATH");
            }
            if (const char * hl = hl_primary; hl && *hl && hot_n_expert > 0) {
                if (!getenv("LLAMA_MOE_HOT_VRAM") || atoi(getenv("LLAMA_MOE_HOT_VRAM")) != 0) {
                    fill_hot(hl);
                }
                if (arena_store && arena) {
                    // store mode: the list's hottest experts read into the arena in global rank order
                    const auto ranked = mochi_load_global_rank_list(hl, layers.size());
                    std::vector<std::pair<int32_t, int32_t>> list;
                    list.reserve(ranked.size());
                    for (const auto & le : ranked) {
                        if (le.first >= 0 && le.first < (int32_t) layers.size() && layers[le.first].ig >= 0 && le.second >= 0 && le.second < layers[le.first].slot_map->ne[1]) {
                            list.push_back(le);
                        }
                    }
                    const int64_t t0 = ggml_time_us();
                    const size_t n_rd = arena->preload(list);"""
    src = replace_once(src, hl_old, hl_new, "llama-moe-cache.cpp MOCHI_Q4_WARMLIST_PATH MWL1 hook")

    # 13. Guard warm_hot against MWL1 path if called directly
    wh_old = """    void warm_hot(const char * path, bool sync) {
        std::ifstream f(path);
        std::vector<std::pair<int32_t, int32_t>> list;
        for (long long il, e, n; f >> il >> e >> n; ) {
            if (il >= 0 && il < (long long) layers.size() && layers[il].ig >= 0 && e >= 0 && e < layers[il].slot_map->ne[1]) {
                list.push_back({ (int32_t) il, (int32_t) e });
            }
        }"""
    wh_new = """    void warm_hot(const char * path, bool sync) {
        const auto ranked = mochi_load_global_rank_list(path, layers.size());
        std::vector<std::pair<int32_t, int32_t>> list;
        list.reserve(ranked.size());
        for (const auto & le : ranked) {
            if (le.first >= 0 && le.first < (int32_t) layers.size() && layers[le.first].ig >= 0 && le.second >= 0 && le.second < layers[le.first].slot_map->ne[1]) {
                list.push_back(le);
            }
        }"""
    src = replace_once(src, wh_old, wh_new, "llama-moe-cache.cpp warm_hot MWL1")

    # 14. Enable MADV_FREE_REUSABLE (Darwin equivalent of MADV_COLD) after upload on __APPLE__
    cold_old = """#ifdef __linux__
                if (cold_on && p == nullptr && ids.size() <= (size_t) 8*n_expert_used) {
                    // the whole pages inside the experts: a page shared with a neighbour stays as it is
                    static const uintptr_t page = (uintptr_t) sysconf(_SC_PAGE_SIZE);
                    const uintptr_t b = ((uintptr_t) w->data + fills[i].expert*expert_size + page - 1) & ~(page - 1);
                    const uintptr_t e = ((uintptr_t) w->data + (fills[i].expert + n)*expert_size) & ~(page - 1);
                    if (e > b) {
                        madvise((void *) b, e - b, MADV_COLD);
                        n_cold += n;
                    }
                }
#endif"""
    cold_new = """#if defined(__linux__) || defined(__APPLE__)
                if (cold_on && p == nullptr && ids.size() <= (size_t) 8*n_expert_used) {
                    // the whole pages inside the experts: a page shared with a neighbour stays as it is
                    static const uintptr_t page = (uintptr_t) sysconf(_SC_PAGE_SIZE);
                    const uintptr_t b = ((uintptr_t) w->data + fills[i].expert*expert_size + page - 1) & ~(page - 1);
                    const uintptr_t e = ((uintptr_t) w->data + (fills[i].expert + n)*expert_size) & ~(page - 1);
                    if (e > b) {
#ifdef __APPLE__
                        madvise((void *) b, e - b, MADV_FREE_REUSABLE);
#else
                        madvise((void *) b, e - b, MADV_COLD);
#endif
                        n_cold += n;
                    }
                }
#endif"""
    src = replace_once(src, cold_old, cold_new, "llama-moe-cache.cpp MADV_FREE_REUSABLE")

    # 15. Fix guard if arena_store is true when arena was cleanly skipped (room == 0)
    src = replace_once(
        src,
        """            if (arena_store) {
                fill_complement();
                arena->drop_page_cache();
            }""",
        """            if (arena_store && arena) {
                fill_complement();
                arena->drop_page_cache();
            }""",
        "llama-moe-cache.cpp arena_store null guard",
    )

    path.write_text(src, encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description="Patch ewhacc/tandem.cpp (8a4d3518) for Apple iOS native Qwen4/DS4.")
    parser.add_argument("repo", type=Path, help="Path to tandem.cpp checkout")
    parser.add_argument("--ws-metal", type=Path, default=None, help="Optional path to ws_q4_gemm.metal shader")
    args = parser.parse_args()

    repo = args.repo.resolve()
    if args.ws_metal is not None:
        ws = args.ws_metal.resolve()
        if not ws.is_file() or ws.stat().st_size == 0:
            raise RuntimeError(f"Invalid --ws-metal path: {ws}")
        print(f"Verified WS-GEMM shader at {ws} ({ws.stat().st_size} B)")

    patch_llama_h(repo / "include" / "llama.h")
    patch_llama_mmap_h(repo / "src" / "llama-mmap.h")
    patch_llama_mmap_cpp(repo / "src" / "llama-mmap.cpp")
    patch_ggml_metal(repo)
    patch_moe_cache_cpp(repo / "src" / "llama-moe-cache.cpp")
    print(f"Patched tandem.cpp (8a4d3518) for iOS MTLIO/MWL1/Tier2/WS-GEMM cleanly at {repo}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
