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
        assert(vfn != nil && ffn != nil);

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
            // Warm with a second distinct color format (RGBA16F vs RGBA8) so written_count=2.
            Metal::Device device;
            Metal::PsoCache cache{device, cache_dir};
            assert(cache.ArchiveLoaded());
            Vulkan::GraphicsPipelineKey key2 = key;
            key2.color_buffers[0].data_format = AmdGpu::DataFormat::Format16_16_16_16;
            key2.color_buffers[0].num_format = AmdGpu::NumberFormat::Float;
            cache.BeginWarmArchive();
            Metal::PsoCache::warming = true;
            Metal::PsoCache::warming_to_archive = true;
            assert(cache.GetRenderPipeline(key, &vs, &fs_shader, {}) != nullptr);
            assert(cache.GetRenderPipeline(key2, &vs, &fs_shader, {}) != nullptr);
            Metal::PsoCache::warming = false;
            Metal::PsoCache::warming_to_archive = false;
            assert(cache.FinishWarmArchive());
            assert(cache.GetCounters().archive_writes.load() == 1);
            assert(cache.ArchiveDescriptorCount() == 2);
            // Compile 1 brand-new pipeline (recorded.count == 1 < min_replace == 2): must defer!
            Vulkan::GraphicsPipelineKey key3 = key;
            key3.color_buffers[0].data_format = AmdGpu::DataFormat::Format32_32_32_32;
            key3.color_buffers[0].num_format = AmdGpu::NumberFormat::Float;
            assert(cache.GetRenderPipeline(key3, &vs, &fs_shader, {}) != nullptr);
            assert(cache.Flush());
            assert(cache.GetCounters().archive_writes.load() == 1);
        }
        {
            // Third cache instance loads the `2 warm` archive from disk: full floor must persist!
            Metal::Device device;
            Metal::PsoCache cache{device, cache_dir};
            assert(cache.ArchiveLoaded());
            assert(cache.ArchiveDescriptorCount() == 2);
            Vulkan::GraphicsPipelineKey key3 = key;
            key3.color_buffers[0].data_format = AmdGpu::DataFormat::Format32_32_32_32;
            key3.color_buffers[0].num_format = AmdGpu::NumberFormat::Float;
            assert(cache.GetRenderPipeline(key3, &vs, &fs_shader, {}) != nullptr);
            assert(cache.Flush());
            assert(cache.GetCounters().archive_writes.load() == 0);
            assert(cache.ArchiveDescriptorCount() == 2);
        }
        {
            // Fourth cache instance loads the `2 warm` archive: warming an unarchived format
            // (`Format32_32_32_32`, forcing a miss) with complete=false must return false and
            // leave the existing 2-entry archive intact.
            Metal::Device device;
            Metal::PsoCache cache{device, cache_dir};
            assert(cache.ArchiveLoaded());
            assert(cache.ArchiveDescriptorCount() == 2);
            cache.BeginWarmArchive();
            Vulkan::GraphicsPipelineKey key3 = key;
            key3.color_buffers[0].data_format = AmdGpu::DataFormat::Format32_32_32_32;
            key3.color_buffers[0].num_format = AmdGpu::NumberFormat::Float;
            Metal::PsoCache::warming = true;
            Metal::PsoCache::warming_to_archive = true;
            assert(cache.GetRenderPipeline(key3, &vs, &fs_shader, {}) != nullptr);
            Metal::PsoCache::warming_to_archive = false;
            Metal::PsoCache::warming = false;
            assert(!cache.FinishWarmArchive(/*complete=*/false));
            assert(cache.GetCounters().archive_writes.load() == 0);
            assert(cache.ArchiveDescriptorCount() == 2);
        }

        fs::remove_all(cache_dir, ec);
    }
    std::printf("mtl-warm-archive-test: OK\n");
    return 0;
}
