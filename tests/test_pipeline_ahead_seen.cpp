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
    const size_t merged = Vulkan::MergeNotedPipelines(dst, src);
    assert(merged == 1);
    read_dst = Vulkan::ReadNotedPipelines(dst);
    assert(read_dst.size() == 3);
    assert(read_dst[2].vertex == c.vertex && read_dst[2].pixel == c.pixel);
    assert(read_dst[2].key.stage_hashes[u32(Shader::SwStage::TessellationControl)] == 0x7777);
    assert(read_dst[2].key.stage_hashes[u32(Shader::SwStage::TessellationEval)] == 0x8888);

    // Re-merging the same seed is a no-op.
    assert(Vulkan::MergeNotedPipelines(dst, src) == 0);
    assert(Vulkan::ReadNotedPipelines(dst).size() == 3);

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
    assert(Vulkan::ReadNotedPipelines(dst).size() == 3);

    fs::remove_all(root, ec);
    std::printf("pipeline-ahead-seen-test: OK\n");
    return 0;
}
