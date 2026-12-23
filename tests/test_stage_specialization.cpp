// SPDX-License-Identifier: GPL-2.0-or-later
// Checks that Shader::StageSpecialization::Matches agrees with constructing a
// StageSpecialization and comparing with operator== across stage, resource, binding,
// fetch-shader, tessellation, and unbound/null sharp permutations.
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <optional>
#include <vector>

#include "shader_recompiler/specialization.h"

void assert_fail_impl() {
    std::abort();
}
namespace Common::Log {
bool ShouldLog(spdlog::level) {
    return false;
}
void Write(std::string_view, spdlog::level, const char*, int, const char*, std::string&&) {}
} // namespace Common::Log

namespace {

using AmdGpu::Buffer;
using AmdGpu::CompSwizzle;
using AmdGpu::DataFormat;
using AmdGpu::Image;
using AmdGpu::ImageType;
using AmdGpu::NumberFormat;
using AmdGpu::Sampler;
using Shader::BufferResource;
using Shader::FMaskResource;
using Shader::ImageResource;
using Shader::Info;
using Shader::Profile;
using Shader::RuntimeInfo;
using Shader::SamplerResource;
using Shader::StageSpecialization;
using Shader::SwStage;
using Shader::Backend::Bindings;
using Shader::Gcn::FetchShaderData;
using Shader::Gcn::VertexAttribute;

template <typename T>
Shader::SharpFetch<T> MakeSharpFetch(u32 base_dw) {
    Shader::SharpFetch<T> f{};
    for (size_t i = 0; i < Shader::SharpFetch<T>::N; ++i) {
        f.offsets[i] = static_cast<Shader::SharpLocation>(base_dw + i);
    }
    f.load_mask = static_cast<u8>((1u << Shader::SharpFetch<T>::N) - 1u);
    return f;
}

template <typename T>
void WriteSharp(std::vector<u32>& flat, u32 base_dw, const T& sharp) {
    static_assert(sizeof(T) % sizeof(u32) == 0);
    std::memcpy(flat.data() + base_dw, &sharp, sizeof(T));
}

Buffer MakeBuffer(u32 num_records, u32 stride, DataFormat dfmt, NumberFormat nfmt,
                  bool swizzle = false, u32 index_stride = 0, u32 elem_size = 0) {
    Buffer b{};
    b.base_address = 0x1000;
    b.num_records = num_records;
    b.stride = stride;
    b.swizzle_enable = swizzle ? 1 : 0;
    b.data_format = static_cast<u32>(dfmt);
    b.num_format = static_cast<u32>(nfmt);
    b.dst_sel_x = static_cast<u32>(CompSwizzle::Red);
    b.dst_sel_y = static_cast<u32>(CompSwizzle::Green);
    b.dst_sel_z = static_cast<u32>(CompSwizzle::Blue);
    b.dst_sel_w = static_cast<u32>(CompSwizzle::Alpha);
    b.index_stride = index_stride;
    b.element_size = elem_size;
    b.type = 0;
    return b;
}

Image MakeImage(ImageType type, DataFormat dfmt, NumberFormat nfmt, u32 w = 64, u32 h = 64,
                CompSwizzle swz_w = CompSwizzle::Alpha, u32 last_level = 0) {
    Image img{};
    img.base_address = 0x200;
    img.data_format = static_cast<u64>(dfmt);
    img.num_format = static_cast<u64>(nfmt);
    img.width = w - 1;
    img.height = h - 1;
    img.dst_sel_x = static_cast<u64>(CompSwizzle::Red);
    img.dst_sel_y = static_cast<u64>(CompSwizzle::Green);
    img.dst_sel_z = static_cast<u64>(CompSwizzle::Blue);
    img.dst_sel_w = static_cast<u64>(swz_w);
    img.base_level = 0;
    img.last_level = last_level;
    img.type = static_cast<u64>(type);
    return img;
}

Sampler MakeSampler(bool unnorm, bool degamma) {
    Sampler s{};
    s.force_unnormalized.Assign(unnorm ? 1 : 0);
    s.force_degamma.Assign(degamma ? 1 : 0);
    // Keep operator bool() true when neither specialization bit is set.
    s.min_lod.Assign(1);
    return s;
}

struct CaseState {
    const char* name;
    Info info;
    RuntimeInfo rt;
    Profile profile;
    Bindings start;
    std::optional<FetchShaderData> fetch;
    std::vector<Buffer> attrib_bufs;
    Shader::TessellationDataConstantBuffer tess{};
};

// Flat user-data layout (in dwords):
//   [0..3]   buffer 0 (4 dw)
//   [4..7]   buffer 1 (4 dw)
//   [8..15]  image 0  (8 dw)
//   [16..23] image 1  (8 dw)
//   [24..31] fmask 0  (8 dw)
//   [32..35] sampler 0 (4 dw)
//   [36..39] sampler 1 (4 dw)
constexpr u32 kBuf0 = 0;
constexpr u32 kBuf1 = 4;
constexpr u32 kImg0 = 8;
constexpr u32 kImg1 = 16;
constexpr u32 kFMask0 = 24;
constexpr u32 kSamp0 = 32;
constexpr u32 kSamp1 = 36;
constexpr u32 kFlatDwords = 40;

CaseState MakeBaseCase(const char* name, SwStage stage) {
    CaseState c{};
    c.name = name;
    c.info.sw_stage = stage;
    c.info.flattened_ud_buf.assign(kFlatDwords, 0);

    BufferResource b0{};
    b0.sharp_fetch = MakeSharpFetch<Buffer>(kBuf0);
    b0.is_formatted = false;
    BufferResource b1{};
    b1.sharp_fetch = MakeSharpFetch<Buffer>(kBuf1);
    b1.is_formatted = true;
    c.info.buffers.push_back(b0);
    c.info.buffers.push_back(b1);

    ImageResource i0{};
    i0.sharp_fetch = MakeSharpFetch<Image>(kImg0);
    i0.is_written = false;
    ImageResource i1{};
    i1.sharp_fetch = MakeSharpFetch<Image>(kImg1);
    i1.is_written = true;
    c.info.images.push_back(i0);
    c.info.images.push_back(i1);

    FMaskResource fm{};
    fm.sharp_idx = kFMask0;
    c.info.fmasks.push_back(fm);

    SamplerResource s0{};
    s0.sharp_fetch = MakeSharpFetch<Sampler>(kSamp0);
    SamplerResource s1{};
    s1.sharp_fetch = MakeSharpFetch<Sampler>(kSamp1);
    c.info.samplers.push_back(s0);
    c.info.samplers.push_back(s1);

    c.info.tess_override = &c.tess;
    return c;
}

void BindDefaults(CaseState& c) {
    WriteSharp(c.info.flattened_ud_buf, kBuf0,
               MakeBuffer(64, 16, DataFormat::Format32_32_32_32, NumberFormat::Float));
    WriteSharp(c.info.flattened_ud_buf, kBuf1,
               MakeBuffer(64, 4, DataFormat::Format32, NumberFormat::Uint));
    WriteSharp(c.info.flattened_ud_buf, kImg0,
               MakeImage(ImageType::Color2D, DataFormat::Format8_8_8_8, NumberFormat::Unorm));
    WriteSharp(c.info.flattened_ud_buf, kImg1,
               MakeImage(ImageType::Color2D, DataFormat::Format8_8_8_8, NumberFormat::Unorm));
    WriteSharp(c.info.flattened_ud_buf, kFMask0,
               MakeImage(ImageType::Color2D, DataFormat::Format8, NumberFormat::Uint, 128, 128));
    WriteSharp(c.info.flattened_ud_buf, kSamp0, MakeSampler(false, false));
    WriteSharp(c.info.flattened_ud_buf, kSamp1, MakeSampler(false, true));
}

void AddVertexFetch(CaseState& c, const Buffer& a0, const Buffer& a1,
                    u8 inst0 = VertexAttribute::None, u8 inst1 = VertexAttribute::OverStepRate0) {
    c.attrib_bufs = {a0, a1};
    c.info.attrib_override = c.attrib_bufs.data();
    FetchShaderData f{};
    f.attributes.push_back(VertexAttribute{.semantic = 0, .dword_offset = 0, .instance_data = inst0});
    f.attributes.push_back(VertexAttribute{.semantic = 1, .dword_offset = 1, .instance_data = inst1});
    c.fetch = f;
}

int CheckPair(const StageSpecialization& a, const char* aname, const CaseState& b) {
    const StageSpecialization sb(b.info, b.rt, b.profile, b.start, b.fetch);
    const bool m = a.Matches(b.info, b.rt, b.profile, b.start, b.fetch);
    const bool eq = (a == sb);
    if (m != eq) {
        std::fprintf(stderr, "FAIL: (%s vs %s) Matches=%d operator==%d\n", aname, b.name, int(m),
                     int(eq));
        return 1;
    }
    return 0;
}

} // namespace

int main() {
    int failures = 0;

    // 1. Default-constructed (invalid) specialization.
    {
        StageSpecialization invalid;
        CaseState c = MakeBaseCase("valid-fs", SwStage::Fragment);
        c.info.tess_override = &c.tess;
        BindDefaults(c);
        failures += CheckPair(invalid, "invalid", c);
        if (invalid.Matches(c.info, c.rt, c.profile, c.start, c.fetch)) {
            std::fprintf(stderr, "FAIL: invalid Matches returned true\n");
            ++failures;
        }
    }

    // 2. Diverse matrix of cases covering stages, bindings, sharps, fetch data, and unbound states.
    std::vector<CaseState> cases;
    cases.reserve(24);

    auto push = [&](CaseState c) {
        if (!c.attrib_bufs.empty()) {
            c.info.attrib_override = c.attrib_bufs.data();
        }
        c.info.tess_override = &c.tess;
        cases.push_back(std::move(c));
    };

    // Baseline bound FS + different start binding.
    {
        auto c = MakeBaseCase("fs-base", SwStage::Fragment);
        BindDefaults(c);
        c.start = {0, 0, 0};
        push(std::move(c));
    }
    {
        auto c = MakeBaseCase("fs-diff-start", SwStage::Fragment);
        BindDefaults(c);
        c.start = {256, 2, 1};
        push(std::move(c));
    }
    // Buffer variations: stride, formatted data_format, swizzle_enable, paged.
    {
        auto c = MakeBaseCase("fs-buf0-stride", SwStage::Fragment);
        BindDefaults(c);
        WriteSharp(c.info.flattened_ud_buf, kBuf0,
                   MakeBuffer(64, 32, DataFormat::Format32_32_32_32, NumberFormat::Float));
        push(std::move(c));
    }
    {
        auto c = MakeBaseCase("fs-buf1-fmt", SwStage::Fragment);
        BindDefaults(c);
        WriteSharp(c.info.flattened_ud_buf, kBuf1,
                   MakeBuffer(64, 4, DataFormat::Format16_16, NumberFormat::Float));
        push(std::move(c));
    }
    {
        auto c = MakeBaseCase("fs-buf0-swizzle", SwStage::Fragment);
        BindDefaults(c);
        WriteSharp(c.info.flattened_ud_buf, kBuf0,
                   MakeBuffer(64, 16, DataFormat::Format32_32_32_32, NumberFormat::Float, true, 1, 2));
        push(std::move(c));
    }
    {
        auto c = MakeBaseCase("fs-buf0-paged", SwStage::Fragment);
        BindDefaults(c);
        c.profile.paged_buffers = true;
        WriteSharp(c.info.flattened_ud_buf, kBuf0,
                   MakeBuffer(4 * 1024 * 1024, 32, DataFormat::Format32_32_32_32, NumberFormat::Float));
        push(std::move(c));
    }
    // Buffer 0 unbound (num_records == 0), Buffer 1 unbound.
    {
        auto c = MakeBaseCase("fs-buf0-null", SwStage::Fragment);
        BindDefaults(c);
        WriteSharp(c.info.flattened_ud_buf, kBuf0, Buffer::Null());
        push(std::move(c));
    }
    {
        auto c = MakeBaseCase("fs-buf1-null", SwStage::Fragment);
        BindDefaults(c);
        WriteSharp(c.info.flattened_ud_buf, kBuf1, Buffer::Null());
        push(std::move(c));
    }
    // Image variations: sRGB, Cube, storage dst_select, unbound.
    {
        auto c = MakeBaseCase("fs-img0-srgb", SwStage::Fragment);
        BindDefaults(c);
        WriteSharp(c.info.flattened_ud_buf, kImg0,
                   MakeImage(ImageType::Color2D, DataFormat::Format8_8_8_8, NumberFormat::Srgb));
        push(std::move(c));
    }
    {
        auto c = MakeBaseCase("fs-img0-cube", SwStage::Fragment);
        BindDefaults(c);
        WriteSharp(c.info.flattened_ud_buf, kImg0,
                   MakeImage(ImageType::Cube, DataFormat::Format8_8_8_8, NumberFormat::Unorm));
        push(std::move(c));
    }
    {
        auto c = MakeBaseCase("fs-img1-storage-swz", SwStage::Fragment);
        BindDefaults(c);
        WriteSharp(c.info.flattened_ud_buf, kImg1,
                   MakeImage(ImageType::Color2D, DataFormat::Format8_8_8_8, NumberFormat::Unorm, 64,
                             64, CompSwizzle::One));
        push(std::move(c));
    }
    {
        auto c = MakeBaseCase("fs-img0-null", SwStage::Fragment);
        BindDefaults(c);
        Image null_img{};
        WriteSharp(c.info.flattened_ud_buf, kImg0, null_img);
        push(std::move(c));
    }
    // FMask size difference and unbound.
    {
        auto c = MakeBaseCase("fs-fmask-size", SwStage::Fragment);
        BindDefaults(c);
        WriteSharp(c.info.flattened_ud_buf, kFMask0,
                   MakeImage(ImageType::Color2D, DataFormat::Format8, NumberFormat::Uint, 256, 128));
        push(std::move(c));
    }
    {
        auto c = MakeBaseCase("fs-fmask-null", SwStage::Fragment);
        BindDefaults(c);
        Image null_img{};
        WriteSharp(c.info.flattened_ud_buf, kFMask0, null_img);
        push(std::move(c));
    }
    // Sampler variations.
    {
        auto c = MakeBaseCase("fs-samp0-unnorm", SwStage::Fragment);
        BindDefaults(c);
        WriteSharp(c.info.flattened_ud_buf, kSamp0, MakeSampler(true, false));
        push(std::move(c));
    }
    {
        auto c = MakeBaseCase("fs-samp1-nodegamma", SwStage::Fragment);
        BindDefaults(c);
        WriteSharp(c.info.flattened_ud_buf, kSamp1, MakeSampler(false, false));
        push(std::move(c));
    }
    // All unbound (bitset.none()) with two different start bindings and samplers.
    {
        auto c = MakeBaseCase("fs-all-unbound-a", SwStage::Fragment);
        c.start = {0, 0, 0};
        WriteSharp(c.info.flattened_ud_buf, kSamp0, MakeSampler(false, false));
        push(std::move(c));
    }
    {
        auto c = MakeBaseCase("fs-all-unbound-b", SwStage::Fragment);
        c.start = {512, 9, 4};
        WriteSharp(c.info.flattened_ud_buf, kSamp0, MakeSampler(true, true));
        push(std::move(c));
    }
    // Vertex stage with FetchShaderData variations.
    {
        auto c = MakeBaseCase("vs-fetch-a", SwStage::Vertex);
        BindDefaults(c);
        c.rt.sw.vs.step_rate_0 = 1;
        AddVertexFetch(c,
                       MakeBuffer(16, 12, DataFormat::Format32_32_32, NumberFormat::Float),
                       MakeBuffer(16, 8, DataFormat::Format32_32, NumberFormat::Float));
        push(std::move(c));
    }
    {
        auto c = MakeBaseCase("vs-fetch-step-rate", SwStage::Vertex);
        BindDefaults(c);
        c.rt.sw.vs.step_rate_0 = 2;
        AddVertexFetch(c,
                       MakeBuffer(16, 12, DataFormat::Format32_32_32, NumberFormat::Float),
                       MakeBuffer(16, 8, DataFormat::Format32_32, NumberFormat::Float));
        push(std::move(c));
    }
    {
        auto c = MakeBaseCase("vs-fetch-free-attr", SwStage::Vertex);
        BindDefaults(c);
        c.profile.free_attributes = true;
        c.rt.sw.vs.step_rate_0 = 1;
        AddVertexFetch(c,
                       MakeBuffer(16, 12, DataFormat::Format32_32_32, NumberFormat::Float),
                       MakeBuffer(16, 8, DataFormat::Format32_32, NumberFormat::Float));
        push(std::move(c));
    }
    {
        auto c = MakeBaseCase("vs-fetch-null-attr", SwStage::Vertex);
        BindDefaults(c);
        c.rt.sw.vs.step_rate_0 = 1;
        AddVertexFetch(c, Buffer::Null(),
                       MakeBuffer(16, 8, DataFormat::Format32_32, NumberFormat::Float));
        push(std::move(c));
    }
    // Compute and Tessellation stages.
    {
        auto c = MakeBaseCase("cs-base", SwStage::Compute);
        BindDefaults(c);
        push(std::move(c));
    }
    {
        auto c = MakeBaseCase("tcs-base", SwStage::TessellationControl);
        BindDefaults(c);
        c.tess.ls_stride = 16;
        c.tess.hs_cp_stride = 16;
        c.tess.num_patches = 4;
        push(std::move(c));
    }
    {
        auto c = MakeBaseCase("tes-base", SwStage::TessellationEval);
        BindDefaults(c);
        c.tess.ls_stride = 12;
        c.tess.hs_cp_stride = 12;
        c.tess.num_patches = 3;
        push(std::move(c));
    }

    // Re-point raw pointers after all vector reallocations are done.
    for (auto& c : cases) {
        if (!c.attrib_bufs.empty()) {
            c.info.attrib_override = c.attrib_bufs.data();
        }
        c.info.tess_override = &c.tess;
    }

    size_t pairs = 0;
    for (size_t i = 0; i < cases.size(); ++i) {
        const StageSpecialization spec_a(cases[i].info, cases[i].rt, cases[i].profile,
                                         cases[i].start, cases[i].fetch);
        for (size_t j = 0; j < cases.size(); ++j) {
            failures += CheckPair(spec_a, cases[i].name, cases[j]);
            ++pairs;
        }
    }

    if (failures != 0) {
        std::fprintf(stderr, "FAIL: %d mismatches across %zu pairs\n", failures, pairs);
        return 1;
    }
    std::printf("PASS: StageSpecialization::Matches agrees with operator== across %zu pairs\n",
                pairs);
    return 0;
}
