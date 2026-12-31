// SPDX-FileCopyrightText: Copyright 2024 shadPS4 Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

#pragma once

#include <bitset>

#include "common/types.h"
#include "shader_recompiler/backend/bindings.h"
#include "shader_recompiler/frontend/fetch_shader.h"
#include "shader_recompiler/info.h"
#include "shader_recompiler/profile.h"

namespace Shader {

struct VsAttribSpecialization {
    u32 divisor{};
    AmdGpu::NumberClass num_class{};
    AmdGpu::CompMapping dst_select{};

    bool operator==(const VsAttribSpecialization&) const = default;
};

struct BufferSpecialization {
    u32 stride : 14;
    u32 is_formatted : 1;
    u32 swizzle_enable : 1;
    u32 data_format : 6;
    u32 num_format : 4;
    u32 index_stride : 2;
    u32 element_size : 2;
    u32 paged : 1; ///< bbport BB_LAYER_MEMORY: through the page table (IsPagedBuffer)
    AmdGpu::CompMapping dst_select{};
    AmdGpu::NumberConversion num_conversion{};

    bool operator==(const BufferSpecialization& other) const {
        return stride == other.stride && is_formatted == other.is_formatted &&
               paged == other.paged &&
               swizzle_enable == other.swizzle_enable &&
               (!is_formatted ||
                (data_format == other.data_format && num_format == other.num_format &&
                 dst_select == other.dst_select && num_conversion == other.num_conversion)) &&
               (!swizzle_enable ||
                (index_stride == other.index_stride && element_size == other.element_size));
    }
};

struct ImageSpecialization {
    AmdGpu::ImageType type = AmdGpu::ImageType::Color2D;
    bool is_integer = false;
    bool is_storage = false;
    bool is_cube = false;
    bool is_srgb = false;
    AmdGpu::CompMapping dst_select{};
    AmdGpu::NumberConversion num_conversion{};
    // FIXME any pipeline cache changes needed?
    u32 num_bindings = 0;

    bool operator==(const ImageSpecialization&) const = default;
};

struct FMaskSpecialization {
    u32 width;
    u32 height;

    bool operator==(const FMaskSpecialization&) const = default;
};

struct SamplerSpecialization {
    u8 force_unnormalized : 1;
    u8 force_degamma : 1;

    bool operator==(const SamplerSpecialization&) const = default;
};

/// Single-threaded scratch cache populated during StageSpecialization::Matches on the winning
/// permutation so BindResources can reuse already-fetched descriptors without calling GetSharp
/// a second time. Never touched by draw-preparation workers or stage B recording threads.
struct StageSharpCache {
    const Info* stage = nullptr;
    u32 num_buffers = 0;
    u32 num_images = 0;
    u32 num_samplers = 0;
    std::array<AmdGpu::Buffer, NUM_BUFFERS> buffer_sharps{};
    std::array<AmdGpu::Image, NUM_IMAGES> image_sharps{};
    std::array<AmdGpu::Sampler, NUM_SAMPLERS> sampler_sharps{};
    mutable std::array<u64, NUM_IMAGES> image_hashes{};
    mutable bool image_hashes_valid = false;
};

/**
 * Alongside runtime information, this structure also checks bound resources
 * for compatibility. Can be used as a key for storing shader permutations.
 * Is separate from runtime information, because resource layout can only be deduced
 * after the first compilation of a module.
 */
struct StageSpecialization {
    static constexpr size_t MaxStageResources = 128;

    const Info* info{};
    RuntimeInfo runtime_info{};
    std::bitset<MaxStageResources> bitset{};
    std::optional<Gcn::FetchShaderData> fetch_shader_data{};
    boost::container::small_vector<VsAttribSpecialization, 32> vs_attribs;
    boost::container::small_vector<BufferSpecialization, 16> buffers;
    boost::container::small_vector<ImageSpecialization, 16> images;
    boost::container::small_vector<FMaskSpecialization, 8> fmasks;
    boost::container::small_vector<SamplerSpecialization, 16> samplers;
    Backend::Bindings start{};

    StageSpecialization() = default;
    StageSpecialization(const Info& info_, RuntimeInfo runtime_info_, const Profile& profile_,
                        Backend::Bindings start_)
        : StageSpecialization(info_, runtime_info_, profile_, start_, Gcn::ParseFetchShader(info_)) {}
    StageSpecialization(const Info& info_, RuntimeInfo runtime_info_, const Profile& profile_,
                        Backend::Bindings start_, std::optional<Gcn::FetchShaderData> fetch_)
        : info{&info_}, runtime_info{runtime_info_}, fetch_shader_data{std::move(fetch_)},
          start{start_} {
        if (info_.sw_stage == SwStage::Vertex && fetch_shader_data) {
            // Specialize shader on VS input number types to follow spec.
            ForEachSharp(vs_attribs, fetch_shader_data->attributes,
                         [this, &profile_](auto& spec, const auto& desc, AmdGpu::Buffer sharp) {
                             spec = MakeVsAttribSpec(desc, sharp, runtime_info, profile_);
                         });
        }
        u32 binding{};
        ForEachSharp(binding, buffers, info->buffers,
                     [&profile_](auto& spec, const auto& desc, AmdGpu::Buffer sharp) {
                         spec = MakeBufferSpec(desc, sharp, profile_);
                     });
        ForEachSharp(binding, images, info->images,
                     [this](auto& spec, const auto& desc, AmdGpu::Image sharp) {
                         spec = MakeImageSpec(desc, sharp, *info);
                     });
        ForEachSharp(binding, fmasks, info->fmasks,
                     [](auto& spec, const auto& desc, AmdGpu::Image sharp) {
                         spec = MakeFMaskSpec(sharp);
                     });
        ForEachSharp(samplers, info->samplers,
                     [](auto& spec, const auto& desc, AmdGpu::Sampler sharp) {
                         spec = MakeSamplerSpec(sharp);
                     });

        // Initialize runtime_info fields that rely on analysis in tessellation passes
        if (info->sw_stage == SwStage::TessellationControl ||
            info->sw_stage == SwStage::TessellationEval) {
            TessellationDataConstantBuffer tess_constants{};
            info->ReadTessConstantBuffer(tess_constants);
            runtime_info.InitFromTessConstants(tess_constants);
        }
    }

    static VsAttribSpecialization MakeVsAttribSpec(const Gcn::VertexAttribute& desc,
                                                   AmdGpu::Buffer sharp,
                                                   const RuntimeInfo& runtime_info_,
                                                   const Profile& profile_) {
        VsAttribSpecialization spec{};
        using InstanceIdType = Shader::Gcn::VertexAttribute::InstanceIdType;
        if (const auto step_rate = desc.GetStepRate(); step_rate != InstanceIdType::None) {
            spec.divisor = step_rate == InstanceIdType::OverStepRate0
                               ? runtime_info_.sw.vs.step_rate_0
                               : (step_rate == InstanceIdType::OverStepRate1
                                      ? runtime_info_.sw.vs.step_rate_1
                                      : 1);
        }
        spec.num_class = AmdGpu::GetNumberClass(sharp.GetNumberFmt());
        spec.dst_select = profile_.free_attributes && Gcn::HostFillsAttribute(sharp)
                              ? AmdGpu::IdentityMapping
                              : sharp.DstSelect();
        return spec;
    }

    static BufferSpecialization MakeBufferSpec(const BufferResource& desc, AmdGpu::Buffer sharp,
                                                 const Profile& profile_) {
        BufferSpecialization spec{};
        spec.stride = desc.runtime_stride ? 0 : sharp.GetStride();
        spec.paged = IsPagedBuffer(profile_.paged_buffers, sharp);
        spec.is_formatted = desc.is_formatted;
        spec.swizzle_enable = sharp.swizzle_enable;
        if (spec.is_formatted) {
            spec.data_format = static_cast<u32>(sharp.GetDataFmt());
            spec.num_format = static_cast<u32>(sharp.GetNumberFmt());
            spec.dst_select = sharp.DstSelect();
            spec.num_conversion = sharp.GetNumberConversion();
        }
        if (spec.swizzle_enable) {
            spec.index_stride = sharp.index_stride;
            spec.element_size = sharp.element_size;
        }
        return spec;
    }

    static ImageSpecialization MakeImageSpec(const ImageResource& desc, AmdGpu::Image sharp,
                                               const Info& info_) {
        (void)info_;
        ImageSpecialization spec{};
        spec.type = sharp.GetViewType(desc.is_array);
        spec.is_integer = AmdGpu::IsInteger(sharp.GetNumberFmt());
        spec.is_storage = desc.is_written;
        spec.is_cube = sharp.IsCube();
        if (spec.is_storage) {
            spec.dst_select = sharp.DstSelect();
        } else {
            spec.is_srgb = sharp.GetNumberFmt() == AmdGpu::NumberFormat::Srgb;
        }
        spec.num_conversion = sharp.GetNumberConversion();
        spec.num_bindings = desc.NumBindings(sharp);
        return spec;
    }

    static FMaskSpecialization MakeFMaskSpec(AmdGpu::Image sharp) {
        return FMaskSpecialization{.width = sharp.width, .height = sharp.height};
    }

    static SamplerSpecialization MakeSamplerSpec(AmdGpu::Sampler sharp) {
        return SamplerSpecialization{
            .force_unnormalized = static_cast<u8>(sharp.force_unnormalized),
            .force_degamma = static_cast<u8>(sharp.force_degamma),
        };
    }

    [[nodiscard]] bool Matches(const Info& info_, RuntimeInfo runtime_info_,
                               const Profile& profile_, const Backend::Bindings& start_,
                               const std::optional<Gcn::FetchShaderData>& fetch_,
                               StageSharpCache* out_sharps = nullptr) const {
        if (out_sharps) {
            out_sharps->stage = nullptr;
            out_sharps->image_hashes_valid = false;
        }
        if (!Valid()) {
            return false;
        }
        if (buffers.size() != info_.buffers.size() || images.size() != info_.images.size() ||
            samplers.size() != info_.samplers.size() || fmasks.size() != info_.fmasks.size()) {
            return false;
        }
        if (bitset.any() && start != start_) {
            return false;
        }
        if (info_.sw_stage == SwStage::TessellationControl ||
            info_.sw_stage == SwStage::TessellationEval) {
            TessellationDataConstantBuffer tess_constants{};
            info_.ReadTessConstantBuffer(tess_constants);
            runtime_info_.InitFromTessConstants(tess_constants);
        }
        if (runtime_info.hw_stage == HwStage::Fragment &&
            runtime_info_.hw_stage == HwStage::Fragment) {
            const auto& a = runtime_info.hw.fs;
            const auto& b = runtime_info_.hw.fs;
            static_assert(sizeof(HwFragmentRuntimeInfo::PsInput) == 4);
            if (runtime_info.sw_stage != runtime_info_.sw_stage ||
                runtime_info.fixed_quad_vertex != runtime_info_.fixed_quad_vertex ||
                runtime_info.fixed_quad_vertex_count != runtime_info_.fixed_quad_vertex_count ||
                !(runtime_info.props == runtime_info_.props) ||
                a.num_inputs != b.num_inputs ||
                a.en_flags != b.en_flags ||
                a.addr_flags != b.addr_flags ||
                a.z_export_format != b.z_export_format ||
                a.num_samples != b.num_samples ||
                a.mrtz_mask != b.mrtz_mask ||
                a.front_face_all_bits != b.front_face_all_bits ||
                a.dual_source_blending != b.dual_source_blending ||
                a.clip_distance_emulation != b.clip_distance_emulation ||
                a.motion_vectors != b.motion_vectors ||
                !std::ranges::equal(a.color_buffers, b.color_buffers) ||
                (a.num_inputs &&
                 std::memcmp(a.inputs.data(), b.inputs.data(),
                             a.num_inputs * sizeof(HwFragmentRuntimeInfo::PsInput)) != 0)) {
                return false;
            }
        } else if (runtime_info != runtime_info_) {
            return false;
        }
        if (fetch_shader_data != fetch_) {
            return false;
        }
        if (info_.sw_stage == SwStage::Vertex && fetch_) {
            const auto& attrs = fetch_->attributes;
            if (vs_attribs.size() != attrs.size()) {
                return false;
            }
            for (size_t i = 0; i < attrs.size(); ++i) {
                const auto sharp = attrs[i].GetSharp(info_);
                const VsAttribSpecialization spec =
                    sharp ? MakeVsAttribSpec(attrs[i], sharp, runtime_info_, profile_)
                          : VsAttribSpecialization{};
                if (vs_attribs[i] != spec) {
                    return false;
                }
            }
        } else if (!vs_attribs.empty()) {
            return false;
        }
        bool any_bound = false;
        for (size_t i = 0; i < info_.fmasks.size(); ++i) {
            const auto sharp = info_.fmasks[i].GetSharp(info_);
            FMaskSpecialization spec{};
            if (sharp) {
                any_bound = true;
                spec = MakeFMaskSpec(sharp);
            }
            if (fmasks[i] != spec) {
                return false;
            }
        }
        const bool cache_sharps = out_sharps && info_.buffers.size() <= NUM_BUFFERS &&
                                  info_.images.size() <= NUM_IMAGES &&
                                  info_.samplers.size() <= NUM_SAMPLERS;
        for (size_t i = 0; i < info_.buffers.size(); ++i) {
            const auto& desc = info_.buffers[i];
            const auto sharp = desc.GetSharp(info_);
            if (cache_sharps) {
                out_sharps->buffer_sharps[i] = sharp;
            }
            if (sharp) {
                any_bound = true;
                if (buffers[i] != MakeBufferSpec(desc, sharp, profile_)) {
                    return false;
                }
            }
        }
        for (size_t i = 0; i < info_.images.size(); ++i) {
            const auto& desc = info_.images[i];
            const auto sharp = desc.GetSharp(info_);
            if (cache_sharps) {
                out_sharps->image_sharps[i] = sharp;
            }
            if (sharp) {
                any_bound = true;
                if (images[i] != MakeImageSpec(desc, sharp, info_)) {
                    return false;
                }
            }
        }
        if (!any_bound && bitset.none()) {
            if (cache_sharps && info_.samplers.empty()) {
                out_sharps->num_buffers = static_cast<u32>(info_.buffers.size());
                out_sharps->num_images = static_cast<u32>(info_.images.size());
                out_sharps->num_samplers = 0u;
                out_sharps->image_hashes_valid = false;
                out_sharps->stage = &info_;
            }
            return true;
        }
        if (start != start_) {
            return false;
        }
        for (size_t i = 0; i < samplers.size(); ++i) {
            const auto sharp = info_.samplers[i].GetSharp(info_);
            if (cache_sharps) {
                out_sharps->sampler_sharps[i] = sharp;
            }
            const SamplerSpecialization spec = sharp ? MakeSamplerSpec(sharp)
                                                     : SamplerSpecialization{};
            if (samplers[i] != spec) {
                return false;
            }
        }
        if (cache_sharps) {
            out_sharps->num_buffers = static_cast<u32>(info_.buffers.size());
            out_sharps->num_images = static_cast<u32>(info_.images.size());
            out_sharps->num_samplers = static_cast<u32>(info_.samplers.size());
            out_sharps->image_hashes_valid = false;
            out_sharps->stage = &info_;
        }
        return true;
    }

    void ForEachSharp(auto& spec_list, auto& desc_list, auto&& func) {
        for (const auto& desc : desc_list) {
            auto& spec = spec_list.emplace_back();
            const auto sharp = desc.GetSharp(*info);
            if (!sharp) {
                continue;
            }
            func(spec, desc, sharp);
        }
    }

    void ForEachSharp(u32& binding, auto& spec_list, auto& desc_list, auto&& func) {
        for (const auto& desc : desc_list) {
            auto& spec = spec_list.emplace_back();
            const auto sharp = desc.GetSharp(*info);
            if (!sharp) {
                binding++;
                continue;
            }
            bitset.set(binding++);
            func(spec, desc, sharp);
        }
    }

    [[nodiscard]] bool Valid() const {
        return info != nullptr;
    }

    bool operator==(const StageSpecialization& other) const {
        if (!Valid()) {
            return false;
        }

        if (vs_attribs != other.vs_attribs) {
            return false;
        }

        if (runtime_info != other.runtime_info) {
            return false;
        }

        if (fetch_shader_data != other.fetch_shader_data) {
            return false;
        }

        if (fmasks != other.fmasks) {
            return false;
        }

        // For VS which only generates geometry and doesn't have any inputs, its start
        // bindings still may change as they depend on previously processed FS. The check below
        // handles this case and prevents generation of redundant permutations. This is also safe
        // for other types of shaders with no bindings.
        if (bitset.none() && other.bitset.none()) {
            return true;
        }

        if (start != other.start) {
            return false;
        }

        u32 binding{};
        for (u32 i = 0; i < buffers.size(); i++) {
            if (other.bitset[binding++] && buffers[i] != other.buffers[i]) {
                return false;
            }
        }
        for (u32 i = 0; i < images.size(); i++) {
            if (other.bitset[binding++] && images[i] != other.images[i]) {
                return false;
            }
        }

        for (u32 i = 0; i < samplers.size(); i++) {
            if (samplers[i] != other.samplers[i]) {
                return false;
            }
        }
        return true;
    }

    void Serialize(Serialization::Archive& ar) const;
    bool Deserialize(Serialization::Archive& ar);
};

} // namespace Shader
