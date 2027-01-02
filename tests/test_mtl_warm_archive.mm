// Unit test for PsoCache archive-backed warm-up (BeginWarmArchive / FinishWarmArchive).
// Verifies that warming with warming_to_archive=true records descriptors without populating the
// live cache, writes pipelines.binaryarchive and its .count sidecar, reloads the archive, and
// serves the next live GetRenderPipeline call from the archive without recompiling.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <cassert>
#include <cstdio>
#include <filesystem>
#include <string>
#include <unistd.h>

#include "video_core/renderer_metal/mtl_device.h"
#include "video_core/renderer_metal/mtl_pso_cache.h"
#include "video_core/renderer_metal/mtl_shader.h"
#include "video_core/renderer_metal/mtl_tessellation.h"
#include "video_core/renderer_vulkan/vk_pipeline_key.h"

// Minimal link stubs for unit paths not exercised by this render-PSO test.
void assert_fail_impl() { std::abort(); }
void unreachable_impl() { std::abort(); }
std::filesystem::path Metal::ShaderCompiler::DefaultCacheDir() { return {}; }
u32 Metal::Tessellation::OutputWinding(bool) { return 0; }
u32 Metal::Tessellation::PartitionMode(Metal::TessSpacing) { return 0; }
Vulkan::AttachmentBlend Vulkan::AttachmentBlendState(const Vulkan::GraphicsPipelineKey&, u32) {
    return {};
}

namespace fs = std::filesystem;

static const char* kSimpleMsl = R"(
#include <metal_stdlib>
using namespace metal;
vertex float4 v_main(uint vid [[vertex_id]]) {
    float2 p[3] = { float2(-1,-1), float2(3,-1), float2(-1,3) };
    return float4(p[vid], 0.0, 1.0);
}
fragment float4 f_main() {
    return float4(0.25, 0.5, 0.75, 1.0);
}
kernel void c_main() {}
)";

int main() {
    @autoreleasepool {
        id<MTLDevice> raw_device = MTLCreateSystemDefaultDevice();
        if (!raw_device) {
            std::printf("mtl-warm-archive-test: SKIP (no Metal device)\n");
            return 0;
        }
        const fs::path cache_dir =
            fs::temp_directory_path() / ("bb-mtl-warm-archive-test-" + std::to_string(getpid()));
        std::error_code ec;
        fs::remove_all(cache_dir, ec);
        fs::create_directories(cache_dir, ec);

        NSError* err = nil;
        id<MTLLibrary> lib = [raw_device newLibraryWithSource:[NSString stringWithUTF8String:kSimpleMsl]
                                                      options:nil
                                                        error:&err];
        assert(lib != nil);
        id<MTLFunction> vfn = [lib newFunctionWithName:@"v_main"];
        id<MTLFunction> ffn = [lib newFunctionWithName:@"f_main"];
        id<MTLFunction> cfn = [lib newFunctionWithName:@"c_main"];
        assert(vfn != nil && ffn != nil && cfn != nil);

        Metal::CompiledShader vs;
        vs.stage = Metal::ShaderStage::Vertex;
        vs.entry = "v_main";
        vs.library = (__bridge_retained void*)lib;
        vs.function = (__bridge_retained void*)vfn;

        Metal::CompiledShader fs_shader;
        fs_shader.stage = Metal::ShaderStage::Fragment;
        fs_shader.entry = "f_main";
        fs_shader.library = (__bridge_retained void*)lib;
        fs_shader.function = (__bridge_retained void*)ffn;

        Metal::CompiledShader cs_shader;
        cs_shader.stage = Metal::ShaderStage::Compute;
        cs_shader.entry = "c_main";
        cs_shader.local_size = {1, 1, 1};
        cs_shader.library = (__bridge_retained void*)lib;
        cs_shader.function = (__bridge_retained void*)cfn;

        Vulkan::GraphicsPipelineKey key{};
        key.num_color_attachments = 1;
        key.mrt_mask = 1;
        key.color_buffers[0].data_format = AmdGpu::DataFormat::Format8_8_8_8;
        key.color_buffers[0].num_format = AmdGpu::NumberFormat::Unorm;
        key.write_masks[0] = VideoCore::Backend::ColorWriteMask::All;
        key.prim_type = AmdGpu::PrimitiveType::TriangleList;

        {
            Metal::Device device;
            Metal::PsoCache cache{device, cache_dir};
            assert(!cache.ArchiveLoaded());

            cache.BeginWarmArchive();
            Metal::PsoCache::warming = true;
            Metal::PsoCache::warming_to_archive = true;
            const auto* warm_pso = cache.GetRenderPipeline(key, &vs, &fs_shader, {});
            Metal::PsoCache::warming = false;
            Metal::PsoCache::warming_to_archive = false;
            assert(warm_pso != nullptr);
            // Warming must not count into live counters or populate the live map.
            assert(cache.GetCounters().render_pipelines.load() == 0);
            assert(cache.GetCounters().archive_writes.load() == 0);
            // Flush while warm_in_progress must not write prematurely.
            assert(cache.Flush());
            assert(cache.GetCounters().archive_writes.load() == 0);

            assert(cache.FinishWarmArchive());
            assert(cache.ArchiveLoaded());
            assert(cache.GetCounters().archive_writes.load() == 1);
            assert(cache.ArchiveDescriptorCount() == 1);
            assert(fs::exists(cache.ArchivePath(), ec));
            assert(fs::exists(fs::path{cache.ArchivePath()}.concat(".count"), ec));

            // Subsequent live lookup must hit the reloaded binary archive without compiling.
            const auto* live_pso = cache.GetRenderPipeline(key, &vs, &fs_shader, {});
            assert(live_pso != nullptr && live_pso != warm_pso);
            assert(cache.GetCounters().archive_hits.load() == 1);
            assert(cache.GetCounters().compiled.load() == 0);
            const auto refs = cache.ReferencedShaders();
            assert(refs.contains(&vs) && refs.contains(&fs_shader));
        }
        {
            // Warm the same render state twice under different labels (stage_hashes) to verify
            // descriptor deduplication, plus a second distinct format (RGBA16F) and a compute kernel.
            Metal::Device device;
            Metal::PsoCache cache{device, cache_dir};
            assert(cache.ArchiveLoaded());
            Vulkan::GraphicsPipelineKey key_dup = key;
            key_dup.stage_hashes[u32(Shader::SwStage::Vertex)] = 0x1234;
            Vulkan::GraphicsPipelineKey key2 = key;
            key2.color_buffers[0].data_format = AmdGpu::DataFormat::Format16_16_16_16;
            key2.color_buffers[0].num_format = AmdGpu::NumberFormat::Float;
            cache.BeginWarmArchive();
            Metal::PsoCache::warming = true;
            Metal::PsoCache::warming_to_archive = true;
            assert(cache.GetRenderPipeline(key, &vs, &fs_shader, {}) != nullptr);
            assert(cache.GetRenderPipeline(key_dup, &vs, &fs_shader, {}) != nullptr);
            assert(cache.GetRenderPipeline(key2, &vs, &fs_shader, {}) != nullptr);
            assert(cache.GetComputePipeline(Vulkan::ComputePipelineKey{0x42}, &cs_shader) != nullptr);
            Metal::PsoCache::warming = false;
            Metal::PsoCache::warming_to_archive = false;
            assert(cache.FinishWarmArchive());
            assert(cache.GetCounters().archive_writes.load() == 1);
            // Expect 3 unique descriptors (key deduped, key2, compute), not 4.
            assert(cache.ArchiveDescriptorCount() == 3);
            // Compile 1 brand-new pipeline: because FinishWarmArchive retained the 3 warmed
            // descriptors, Flush() writes all 4 (preserving key, key2, and compute).
            Vulkan::GraphicsPipelineKey key3 = key;
            key3.color_buffers[0].data_format = AmdGpu::DataFormat::Format32_32_32_32;
            key3.color_buffers[0].num_format = AmdGpu::NumberFormat::Float;
            assert(cache.GetRenderPipeline(key3, &vs, &fs_shader, {}) != nullptr);
            assert(cache.Flush());
            assert(cache.GetCounters().archive_writes.load() == 2);
            assert(cache.ArchiveDescriptorCount() == 4);
        }
        {
            // Third cache instance loads the `4 warm` archive from disk: full floor persists and
            // SetWarmArchiveProtected(true) defers play writes even after recording 4 descriptors.
            Metal::Device device;
            Metal::PsoCache cache{device, cache_dir};
            assert(cache.ArchiveLoaded());
            assert(cache.ArchiveDescriptorCount() == 4);
            cache.SetWarmArchiveProtected(true);
            Vulkan::GraphicsPipelineKey key2 = key;
            key2.color_buffers[0].data_format = AmdGpu::DataFormat::Format16_16_16_16;
            key2.color_buffers[0].num_format = AmdGpu::NumberFormat::Float;
            Vulkan::GraphicsPipelineKey key3 = key;
            key3.color_buffers[0].data_format = AmdGpu::DataFormat::Format32_32_32_32;
            key3.color_buffers[0].num_format = AmdGpu::NumberFormat::Float;
            Vulkan::GraphicsPipelineKey key4 = key;
            key4.color_buffers[0].data_format = AmdGpu::DataFormat::Format32_32;
            key4.color_buffers[0].num_format = AmdGpu::NumberFormat::Float;
            assert(cache.GetRenderPipeline(key, &vs, &fs_shader, {}) != nullptr);
            assert(cache.GetRenderPipeline(key2, &vs, &fs_shader, {}) != nullptr);
            assert(cache.GetRenderPipeline(key3, &vs, &fs_shader, {}) != nullptr);
            assert(cache.GetRenderPipeline(key4, &vs, &fs_shader, {}) != nullptr);
            assert(cache.Flush());
            assert(cache.GetCounters().archive_writes.load() == 0);
            assert(cache.ArchiveDescriptorCount() == 4);
        }
        {
            // Fourth cache instance loads the `4 warm` archive: warming an unarchived format
            // (`Format32_32`, forcing a miss) with complete=false must return false and leave the
            // existing 4-entry archive intact.
            Metal::Device device;
            Metal::PsoCache cache{device, cache_dir};
            assert(cache.ArchiveLoaded());
            assert(cache.ArchiveDescriptorCount() == 4);
            cache.BeginWarmArchive();
            Vulkan::GraphicsPipelineKey key4 = key;
            key4.color_buffers[0].data_format = AmdGpu::DataFormat::Format32_32;
            key4.color_buffers[0].num_format = AmdGpu::NumberFormat::Float;
            Metal::PsoCache::warming = true;
            Metal::PsoCache::warming_to_archive = true;
            assert(cache.GetRenderPipeline(key4, &vs, &fs_shader, {}) != nullptr);
            Metal::PsoCache::warming_to_archive = false;
            Metal::PsoCache::warming = false;
            assert(!cache.FinishWarmArchive(/*complete=*/false));
            assert(cache.GetCounters().archive_writes.load() == 0);
            assert(cache.ArchiveDescriptorCount() == 4);
        }

        // Non-warm shrink-guard suite on a fresh directory.
        const fs::path nw_dir =
            fs::temp_directory_path() / ("bb-mtl-nonwarm-archive-test-" + std::to_string(getpid()));
        fs::remove_all(nw_dir, ec);
        fs::create_directories(nw_dir, ec);

        Vulkan::GraphicsPipelineKey key2 = key;
        key2.color_buffers[0].data_format = AmdGpu::DataFormat::Format16_16_16_16;
        key2.color_buffers[0].num_format = AmdGpu::NumberFormat::Float;
        Vulkan::GraphicsPipelineKey key3 = key;
        key3.color_buffers[0].data_format = AmdGpu::DataFormat::Format32_32_32_32;
        key3.color_buffers[0].num_format = AmdGpu::NumberFormat::Float;
        Vulkan::GraphicsPipelineKey key4 = key;
        key4.color_buffers[0].data_format = AmdGpu::DataFormat::Format32_32;
        key4.color_buffers[0].num_format = AmdGpu::NumberFormat::Float;
        Vulkan::GraphicsPipelineKey key5 = key;
        key5.color_buffers[0].data_format = AmdGpu::DataFormat::Format16_16;
        key5.color_buffers[0].num_format = AmdGpu::NumberFormat::Float;
        Vulkan::GraphicsPipelineKey key6 = key;
        key6.color_buffers[0].data_format = AmdGpu::DataFormat::Format32;
        key6.color_buffers[0].num_format = AmdGpu::NumberFormat::Float;

        {
            // Seed a 4-pipeline NON-warm archive via normal Flush().
            Metal::Device device;
            Metal::PsoCache cache{device, nw_dir};
            assert(cache.GetRenderPipeline(key, &vs, &fs_shader, {}) != nullptr);
            assert(cache.GetRenderPipeline(key2, &vs, &fs_shader, {}) != nullptr);
            assert(cache.GetRenderPipeline(key3, &vs, &fs_shader, {}) != nullptr);
            assert(cache.GetRenderPipeline(key4, &vs, &fs_shader, {}) != nullptr);
            assert(cache.Flush());
            assert(cache.GetCounters().archive_writes.load() == 1);
            assert(cache.ArchiveDescriptorCount() == 4);
        }
        {
            // Test A: Non-warm title-screen shrink guard. Compile 2 brand-new pipelines (100% miss)
            // -> Flush() must NOT overwrite the 4-pipeline non-warm archive.
            Metal::Device device;
            Metal::PsoCache cache{device, nw_dir};
            assert(cache.ArchiveLoaded());
            assert(cache.ArchiveDescriptorCount() == 4);
            assert(cache.GetRenderPipeline(key5, &vs, &fs_shader, {}) != nullptr);
            assert(cache.GetRenderPipeline(key6, &vs, &fs_shader, {}) != nullptr);
            assert(cache.Flush());
            assert(cache.GetCounters().archive_writes.load() == 0);
            assert(cache.ArchiveDescriptorCount() == 4);

            // All 4 original pipelines must still hit the archive with 0 compiles.
            const u64 prev_hits = cache.GetCounters().archive_hits.load();
            const u64 prev_compiled = cache.GetCounters().compiled.load();
            assert(cache.GetRenderPipeline(key, &vs, &fs_shader, {}) != nullptr);
            assert(cache.GetRenderPipeline(key2, &vs, &fs_shader, {}) != nullptr);
            assert(cache.GetRenderPipeline(key3, &vs, &fs_shader, {}) != nullptr);
            assert(cache.GetRenderPipeline(key4, &vs, &fs_shader, {}) != nullptr);
            assert(cache.GetCounters().archive_hits.load() == prev_hits + 4);
            assert(cache.GetCounters().compiled.load() == prev_compiled);

            // Test B: Non-warm archive growth IS allowed once recorded >= disk_count (now 6 >= 4).
            assert(cache.Flush());
            assert(cache.GetCounters().archive_writes.load() == 1);
            assert(cache.ArchiveDescriptorCount() == 6);
        }
        {
            // Test C: Warm-flush shrink guard: FinishWarmArchive(true) with only 2 pipelines
            // (including 1 uncached miss so WriteArchive(true) runs) must NOT overwrite the
            // existing 6-pipeline archive.
            Vulkan::GraphicsPipelineKey key7 = key;
            key7.color_buffers[0].data_format = AmdGpu::DataFormat::Format16;
            key7.color_buffers[0].num_format = AmdGpu::NumberFormat::Float;
            Metal::Device device;
            Metal::PsoCache cache{device, nw_dir};
            assert(cache.ArchiveLoaded());
            assert(cache.ArchiveDescriptorCount() == 6);
            cache.BeginWarmArchive();
            Metal::PsoCache::warming = true;
            Metal::PsoCache::warming_to_archive = true;
            assert(cache.GetRenderPipeline(key, &vs, &fs_shader, {}) != nullptr);
            assert(cache.GetRenderPipeline(key7, &vs, &fs_shader, {}) != nullptr);
            Metal::PsoCache::warming_to_archive = false;
            Metal::PsoCache::warming = false;
            assert(!cache.FinishWarmArchive(/*complete=*/true));
            assert(cache.GetCounters().archive_writes.load() == 0);
            assert(cache.ArchiveDescriptorCount() == 6);
        }
        {
            // Test D: Missing .count sidecar protection: deleting .count next to a valid archive
            // must preserve the file on disk when compiling fewer pipelines than the fallback floor.
            const fs::path count_file = fs::path{nw_dir / "pipelines.binaryarchive"}.concat(".count");
            const fs::path arch_file = nw_dir / "pipelines.binaryarchive";
            const auto orig_size = fs::file_size(arch_file, ec);
            assert(!ec && orig_size > 0);
            fs::remove(count_file, ec);
            assert(!fs::exists(count_file, ec));

            Metal::Device device;
            Metal::PsoCache cache{device, nw_dir};
            assert(cache.ArchiveLoaded());
            assert(cache.GetRenderPipeline(key5, &vs, &fs_shader, {}) != nullptr);
            assert(cache.Flush());
            assert(cache.GetCounters().archive_writes.load() == 0);
            assert(fs::file_size(arch_file, ec) == orig_size);
        }

        fs::remove_all(nw_dir, ec);
        fs::remove_all(cache_dir, ec);
    }
    std::printf("mtl-warm-archive-test: OK\n");
    return 0;
}
