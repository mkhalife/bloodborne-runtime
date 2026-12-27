// Unit tests for NotePipeline, ReadNotedPipelines, and MergeNotedPipelines (vk_pipeline_ahead.cpp).
// Verifies deduplication, missing parent directory creation, union merge without clobbering, and
// version mismatch rejection.
#include <cassert>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <unistd.h>

#include "video_core/renderer_vulkan/vk_pipeline_ahead.h"
#include "video_core/renderer_vulkan/vk_pipeline_serialization.h"

namespace fs = std::filesystem;

static Vulkan::AheadPipeline MakeEntry(u64 vs, u64 ps, u32 prim_word = 0x2c4, u64 hull = 0,
                                       u64 domain = 0) {
    Vulkan::AheadPipeline p{};
    p.vertex = vs;
    p.pixel = ps;
    p.key.prim_type = static_cast<AmdGpu::PrimitiveType>(prim_word & 0x3f);
    p.key.stage_hashes[u32(Shader::SwStage::TessellationControl)] = hull;
    p.key.stage_hashes[u32(Shader::SwStage::TessellationEval)] = domain;
    return p;
}

int main() {
    const fs::path root =
        fs::temp_directory_path() / ("bb-pipeline-ahead-seen-test-" + std::to_string(getpid()));
    std::error_code ec;
    fs::remove_all(root, ec);

    const fs::path dst = root / "nested" / "dir" / "pipelines-seen.bin";
    const fs::path src = root / "seed" / "pipelines-seen.bin";
    const fs::path bad = root / "bad.bin";

    // 1. Missing parent directory created automatically + deduplication.
    const auto a = MakeEntry(0x1111, 0x2222, 4);
    const auto b = MakeEntry(0x3333, 0x4444, 5);
    const auto c = MakeEntry(0x5555, 0x6666, 4, 0x7777, 0x8888);
    Vulkan::NotePipeline(dst, a);
    Vulkan::NotePipeline(dst, a); // duplicate
    Vulkan::NotePipeline(dst, b);
    auto read_dst = Vulkan::ReadNotedPipelines(dst);
    assert(read_dst.size() == 2);
    assert(read_dst[0].vertex == a.vertex && read_dst[0].pixel == a.pixel);
    assert(read_dst[1].vertex == b.vertex && read_dst[1].pixel == b.pixel);

    // 2. MergeNotedPipelines unions without clobbering existing entries and skips duplicates.
    Vulkan::NotePipeline(src, b); // already in dst
    Vulkan::NotePipeline(src, c); // new tessellated entry
    Vulkan::AheadPipeline g1 = MakeEntry(0x1111, 0x2222, 4);
    g1.key.stage_hashes[u32(Shader::SwStage::Geometry)] = 0xDEAD;
    Vulkan::AheadPipeline g2 = MakeEntry(0x1111, 0x2222, 4);
    g2.key.stage_hashes[u32(Shader::SwStage::Geometry)] = 0xBEEF;
    Vulkan::NotePipeline(src, g1);
    Vulkan::NotePipeline(src, g1); // duplicate
    Vulkan::NotePipeline(src, g2); // differs only in geometry hash
    const size_t merged = Vulkan::MergeNotedPipelines(dst, src);
    assert(merged == 3);
    read_dst = Vulkan::ReadNotedPipelines(dst);
    assert(read_dst.size() == 5);
    assert(read_dst[2].vertex == c.vertex && read_dst[2].pixel == c.pixel);
    assert(read_dst[2].key.stage_hashes[u32(Shader::SwStage::TessellationControl)] == 0x7777);
    assert(read_dst[2].key.stage_hashes[u32(Shader::SwStage::TessellationEval)] == 0x8888);
    assert(read_dst[3].key.stage_hashes[u32(Shader::SwStage::Geometry)] == 0xDEAD);
    assert(read_dst[4].key.stage_hashes[u32(Shader::SwStage::Geometry)] == 0xBEEF);

    // Re-merging the same seed is a no-op.
    assert(Vulkan::MergeNotedPipelines(dst, src) == 0);
    assert(Vulkan::ReadNotedPipelines(dst).size() == 5);

    // 3. Merging a missing or wrong-version file adds nothing and keeps dst intact.
    assert(Vulkan::MergeNotedPipelines(dst, root / "missing.bin") == 0);
    {
        struct BadHeader {
            u32 version;
            u32 key_size;
        } hdr{Serialization::ShaderBinaryVersion + 1u,
              u32(sizeof(Vulkan::GraphicsPipelineKey))};
        std::ofstream(bad, std::ios::binary | std::ios::trunc)
            .write(reinterpret_cast<const char*>(&hdr), sizeof(hdr));
    }
    assert(Vulkan::ReadNotedPipelines(bad).empty());
    assert(Vulkan::MergeNotedPipelines(dst, bad) == 0);
    assert(Vulkan::ReadNotedPipelines(dst).size() == 5);

    // 4. Compute sentinel entries (vertex == 0, pixel == program hash): round-trip exact
    // ComputeSeenSpec bindings, deduplicate identical specs, keep distinct binding specs for the
    // same program hash separate, and stay excluded from CountStates.
    Vulkan::ComputeSeenSpec spec1{};
    spec1.magic = 1;
    spec1.num_buffers = 1;
    spec1.num_images = 1;
    spec1.buffers[0] = {16, 14, 7, 0x4567, 0, 0};
    spec1.images[0] = {1, 10, 0, 0x4567, 9, 0};
    Vulkan::ComputeSeenSpec spec2 = spec1;
    spec2.images[0].data_format = 14;
    spec2.cubes_mask = 1ull;
    Vulkan::AheadPipeline cs1{}, cs2{}, cs3{};
    Vulkan::WriteComputeSpec(cs1, 0x9999, spec1);
    Vulkan::WriteComputeSpec(cs2, 0x9999, spec2);
    Vulkan::WriteComputeSpec(cs3, 0xAAAA, spec1);
    assert(!Vulkan::IsCompute(a));
    assert(Vulkan::IsCompute(cs1) && Vulkan::IsCompute(cs2) && Vulkan::IsCompute(cs3));
    const u32 states_before_cs = Vulkan::CountStates(read_dst);
    Vulkan::NotePipeline(dst, cs1);
    Vulkan::NotePipeline(dst, cs1); // identical spec deduplicated
    Vulkan::NotePipeline(dst, cs2); // same program hash, different binding spec -> kept
    Vulkan::NotePipeline(src, cs3);
    assert(Vulkan::MergeNotedPipelines(dst, src) == 1);
    read_dst = Vulkan::ReadNotedPipelines(dst);
    assert(read_dst.size() == 8);
    assert(Vulkan::IsCompute(read_dst[5]) && read_dst[5].pixel == 0x9999);
    const auto r1 = Vulkan::ReadComputeSpec(read_dst[5]);
    assert(r1.magic == 1 && r1.buffers[0].stride == 16 && r1.buffers[0].data_format == 14 &&
           r1.images[0].data_format == 10 && r1.cubes_mask == 0);
    const auto r2 = Vulkan::ReadComputeSpec(read_dst[6]);
    assert(r2.magic == 1 && r2.images[0].data_format == 14 && r2.cubes_mask == 1ull);
    assert(Vulkan::IsCompute(read_dst[7]) && read_dst[7].pixel == 0xAAAA);
    assert(Vulkan::CountStates(read_dst) == states_before_cs);

    fs::remove_all(root, ec);
    std::printf("pipeline-ahead-seen-test: OK\n");
    return 0;
}
