// OpenMP-parallel C bridge wrapping Siphon's 24-codec GGUF row dequantizer
// and S_K container codecs (S1.25..S8_K + FWHT-64) with fused
// INT4-g64 and INT8 rowwise quantization.
#include "glimmer_host_dequant.hpp"
#include "sk_codecs.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

extern "C" {

int siphon_dequant_rows_f32(
    int qtype,
    const uint8_t* src,
    size_t row_bytes,
    float* dst,
    int n_rows,
    int cols
) {
    int ok = 1;
    #pragma omp parallel for schedule(static) if (n_rows >= 32)
    for (int r = 0; r < n_rows; ++r) {
        if (!siphon::glimmer::dequant_row(
                qtype,
                src + static_cast<size_t>(r) * row_bytes,
                dst + static_cast<size_t>(r) * cols,
                cols)) {
            #pragma omp atomic write
            ok = 0;
        }
    }
    return ok;
}

int siphon_dequant_rows_to_int8(
    int qtype,
    const uint8_t* src,
    size_t row_bytes,
    int8_t* out_q,
    float* out_scales,
    int n_rows,
    int cols
) {
    int ok = 1;
    #pragma omp parallel if (n_rows >= 32)
    {
        std::vector<float> tmp(static_cast<size_t>(cols));
        #pragma omp for schedule(static)
        for (int r = 0; r < n_rows; ++r) {
            if (!siphon::glimmer::dequant_row(
                    qtype, src + static_cast<size_t>(r) * row_bytes, tmp.data(), cols)) {
                #pragma omp atomic write
                ok = 0;
                continue;
            }
            float amax = 0.0f;
            for (int c = 0; c < cols; ++c) {
                float a = std::fabs(tmp[c]);
                if (a > amax) amax = a;
            }
            float sc = amax > 0.0f ? (amax / 127.0f) : 1.0f;
            float inv = 1.0f / sc;
            out_scales[r] = sc;
            int8_t* dst = out_q + static_cast<size_t>(r) * cols;
            for (int c = 0; c < cols; ++c) {
                float v = std::rint(tmp[c] * inv);
                if (v < -127.0f) v = -127.0f;
                if (v > 127.0f) v = 127.0f;
                dst[c] = static_cast<int8_t>(v);
            }
        }
    }
    return ok;
}

int siphon_dequant_rows_to_int4_g64(
    int qtype,
    const uint8_t* src,
    size_t row_bytes,
    uint8_t* out_packed,
    uint16_t* out_scales,
    int n_rows,
    int cols
) {
    if ((cols % 64) != 0) return 0;
    const int n_groups = cols / 64;
    int ok = 1;
    #pragma omp parallel if (n_rows >= 32)
    {
        std::vector<float> tmp(static_cast<size_t>(cols));
        #pragma omp for schedule(static)
        for (int r = 0; r < n_rows; ++r) {
            if (!siphon::glimmer::dequant_row(
                    qtype, src + static_cast<size_t>(r) * row_bytes, tmp.data(), cols)) {
                #pragma omp atomic write
                ok = 0;
                continue;
            }
            uint8_t* dst_p = out_packed + static_cast<size_t>(r) * (cols / 2);
            uint16_t* dst_s = out_scales + static_cast<size_t>(r) * n_groups;
            for (int g = 0; g < n_groups; ++g) {
                const float* wg = tmp.data() + g * 64;
                float amax = 0.0f;
                for (int i = 0; i < 64; ++i) {
                    float a = std::fabs(wg[i]);
                    if (a > amax) amax = a;
                }
                float sc = amax > 0.0f ? (amax / 7.0f) : 1.0f;
                float inv = 1.0f / sc;
                dst_s[g] = siphon::glimmer::f32_to_bf16_rne(sc);
                uint8_t* gp = dst_p + g * 32;
                for (int i = 0; i < 32; ++i) {
                    float v0 = std::rint(wg[2 * i] * inv);
                    float v1 = std::rint(wg[2 * i + 1] * inv);
                    int q0 = std::max(-8, std::min(7, static_cast<int>(v0))) + 8;
                    int q1 = std::max(-8, std::min(7, static_cast<int>(v1))) + 8;
                    gp[i] = static_cast<uint8_t>((q0 & 0x0F) | ((q1 & 0x0F) << 4));
                }
            }
        }
    }
    return ok;
}

int siphon_dequant_sk_rows_f32(
    int sk_code,
    const uint8_t* src,
    float* dst,
    int n_rows,
    int cols,
    int apply_fwht64
) {
    auto code = static_cast<siphon::quant::sk::SkCode>(sk_code);
    const size_t sb_b = siphon::quant::sk::superblock_bytes(code);
    if (sb_b == 0 || (cols % 256) != 0) return 0;
    const size_t row_bytes = static_cast<size_t>(cols / 256) * sb_b;
    #pragma omp parallel for schedule(static) if (n_rows >= 32)
    for (int r = 0; r < n_rows; ++r) {
        float* row = dst + static_cast<size_t>(r) * cols;
        siphon::quant::sk::dequant_sk_row(src + static_cast<size_t>(r) * row_bytes, code, row, static_cast<size_t>(cols));
        if (apply_fwht64) {
            siphon::quant::sk::fwht64_f32(row, row, static_cast<size_t>(cols));
        }
    }
    return 1;
}

int siphon_dequant_sk_rows_to_int8(
    int sk_code,
    const uint8_t* src,
    int8_t* out_q,
    float* out_scales,
    int n_rows,
    int cols,
    int apply_fwht64
) {
    auto code = static_cast<siphon::quant::sk::SkCode>(sk_code);
    const size_t sb_b = siphon::quant::sk::superblock_bytes(code);
    if (sb_b == 0 || (cols % 256) != 0) return 0;
    const size_t row_bytes = static_cast<size_t>(cols / 256) * sb_b;
    #pragma omp parallel if (n_rows >= 32)
    {
        std::vector<float> tmp(static_cast<size_t>(cols));
        #pragma omp for schedule(static)
        for (int r = 0; r < n_rows; ++r) {
            siphon::quant::sk::dequant_sk_row(src + static_cast<size_t>(r) * row_bytes, code, tmp.data(), static_cast<size_t>(cols));
            if (apply_fwht64) {
                siphon::quant::sk::fwht64_f32(tmp.data(), tmp.data(), static_cast<size_t>(cols));
            }
            float amax = 0.0f;
            for (int c = 0; c < cols; ++c) {
                float a = std::fabs(tmp[c]);
                if (a > amax) amax = a;
            }
            float sc = amax > 0.0f ? (amax / 127.0f) : 1.0f;
            float inv = 1.0f / sc;
            out_scales[r] = sc;
            int8_t* dst = out_q + static_cast<size_t>(r) * cols;
            for (int c = 0; c < cols; ++c) {
                float v = std::rint(tmp[c] * inv);
                if (v < -127.0f) v = -127.0f;
                if (v > 127.0f) v = 127.0f;
                dst[c] = static_cast<int8_t>(v);
            }
        }
    }
    return 1;
}

int siphon_dequant_sk_rows_to_int4_g64(
    int sk_code,
    const uint8_t* src,
    uint8_t* out_packed,
    uint16_t* out_scales,
    int n_rows,
    int cols,
    int apply_fwht64
) {
    auto code = static_cast<siphon::quant::sk::SkCode>(sk_code);
    const size_t sb_b = siphon::quant::sk::superblock_bytes(code);
    if (sb_b == 0 || (cols % 256) != 0) return 0;
    const size_t row_bytes = static_cast<size_t>(cols / 256) * sb_b;
    const int n_groups = cols / 64;
    #pragma omp parallel if (n_rows >= 32)
    {
        std::vector<float> tmp(static_cast<size_t>(cols));
        #pragma omp for schedule(static)
        for (int r = 0; r < n_rows; ++r) {
            siphon::quant::sk::dequant_sk_row(src + static_cast<size_t>(r) * row_bytes, code, tmp.data(), static_cast<size_t>(cols));
            if (apply_fwht64) {
                siphon::quant::sk::fwht64_f32(tmp.data(), tmp.data(), static_cast<size_t>(cols));
            }
            uint8_t* dst_p = out_packed + static_cast<size_t>(r) * (cols / 2);
            uint16_t* dst_s = out_scales + static_cast<size_t>(r) * n_groups;
            for (int g = 0; g < n_groups; ++g) {
                const float* wg = tmp.data() + g * 64;
                float amax = 0.0f;
                for (int i = 0; i < 64; ++i) {
                    float a = std::fabs(wg[i]);
                    if (a > amax) amax = a;
                }
                float sc = amax > 0.0f ? (amax / 7.0f) : 1.0f;
                float inv = 1.0f / sc;
                dst_s[g] = siphon::glimmer::f32_to_bf16_rne(sc);
                uint8_t* gp = dst_p + g * 32;
                for (int i = 0; i < 32; ++i) {
                    float v0 = std::rint(wg[2 * i] * inv);
                    float v1 = std::rint(wg[2 * i + 1] * inv);
                    int q0 = std::max(-8, std::min(7, static_cast<int>(v0))) + 8;
                    int q1 = std::max(-8, std::min(7, static_cast<int>(v1))) + 8;
                    gp[i] = static_cast<uint8_t>((q0 & 0x0F) | ((q1 & 0x0F) << 4));
                }
            }
        }
    }
    return 1;
}

static inline void fwht128_inplace(float* x, int cols) {
    constexpr float kScale = 0.08838834764831845f; // 1.0f / sqrtf(128.0f)
    for (int off = 0; off < cols; off += 128) {
        float* v = x + off;
        for (int step = 1; step < 128; step <<= 1) {
            const int stride = step << 1;
            for (int i = 0; i < 128; i += stride) {
                for (int j = 0; j < step; ++j) {
                    const float a = v[i + j];
                    const float b = v[i + j + step];
                    v[i + j] = a + b;
                    v[i + j + step] = a - b;
                }
            }
        }
        for (int i = 0; i < 128; ++i) v[i] *= kScale;
    }
}

int siphon_dequant_sk_rows_sxd_int4_g64(
    int sk_code,
    const uint8_t* src,
    const float* inv_sxd,
    uint8_t* out_packed,
    uint16_t* out_scales,
    int n_rows,
    int cols,
    int fwht_size
) {
    auto code = static_cast<siphon::quant::sk::SkCode>(sk_code);
    const size_t sb_b = siphon::quant::sk::superblock_bytes(code);
    if (sb_b == 0 || (cols % 256) != 0) return 0;
    const size_t row_bytes = static_cast<size_t>(cols / 256) * sb_b;
    const int n_groups = cols / 64;
    #pragma omp parallel if (n_rows >= 32)
    {
        std::vector<float> tmp(static_cast<size_t>(cols));
        #pragma omp for schedule(static)
        for (int r = 0; r < n_rows; ++r) {
            siphon::quant::sk::dequant_sk_row(
                src + static_cast<size_t>(r) * row_bytes, code, tmp.data(), static_cast<size_t>(cols));
            if (fwht_size == 128) {
                fwht128_inplace(tmp.data(), cols);
            } else if (fwht_size == 64) {
                siphon::quant::sk::fwht64_f32(tmp.data(), tmp.data(), static_cast<size_t>(cols));
            }
            if (inv_sxd != nullptr) {
                for (int c = 0; c < cols; ++c) tmp[c] *= inv_sxd[c];
            }
            uint8_t* dst_p = out_packed + static_cast<size_t>(r) * (cols / 2);
            uint16_t* dst_s = out_scales + static_cast<size_t>(r) * n_groups;
            for (int g = 0; g < n_groups; ++g) {
                const float* wg = tmp.data() + g * 64;
                float amax = 0.0f;
                for (int i = 0; i < 64; ++i) {
                    float a = std::fabs(wg[i]);
                    if (a > amax) amax = a;
                }
                float sc = amax > 0.0f ? (amax / 7.0f) : 1.0f;
                float inv = 1.0f / sc;
                dst_s[g] = siphon::glimmer::f32_to_bf16_rne(sc);
                uint8_t* gp = dst_p + g * 32;
                for (int i = 0; i < 32; ++i) {
                    float v0 = std::rint(wg[2 * i] * inv);
                    float v1 = std::rint(wg[2 * i + 1] * inv);
                    int q0 = std::max(-8, std::min(7, static_cast<int>(v0))) + 8;
                    int q1 = std::max(-8, std::min(7, static_cast<int>(v1))) + 8;
                    gp[i] = static_cast<uint8_t>((q0 & 0x0F) | ((q1 & 0x0F) << 4));
                }
            }
        }
    }
    return 1;
}

}  // extern "C"
