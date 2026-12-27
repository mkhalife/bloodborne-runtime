// bbport: finds the game's shaders in its own files on the player's device, for the ahead-of-time
// compile. Nothing it reads is kept outside the player's cache.
#pragma once

#include <array>
#include <filesystem>
#include <string>
#include <unordered_map>
#include <vector>

#include "common/types.h"

namespace Vulkan {

/// One program: what its header gives, in the registers' own form.
struct ScannedShader {
    u64 hash{};
    u32 kind{}; ///< 1 vertex (a domain program too), 2 pixel, 3 geometry, 4 compute, 5 export, 6 local, 7 hull
    u32 rsrc1{};
    u32 rsrc2{};
    u32 z_format{}; ///< pixel: export format, bit 8 front_face_all_bits; compute: thread count x
    u32 colour{};   ///< pixel: export formats, one nibble per target; compute: thread count y
    u32 enable{};   ///< pixel: SPI_PS_INPUT_ENA; compute: thread count z
    u32 address{};  ///< pixel: SPI_PS_INPUT_ADDR
    u32 inputs{};   ///< pixel: interpolated inputs
    bool executable{};
    size_t position{};               ///< where it starts in the executable
    size_t offset{}; ///< into ShaderScan::code, in bytes
    size_t length{};
    std::vector<u8> input_order; ///< pixel: each input's parameter
    /// Vertex: the number class of each attribute (0 float, 1 signed, 2 unsigned), the likely sets.
    std::vector<std::vector<u8>> attribute_classes;
    std::string bundle;              ///< the file's stem; empty in the executable
    std::string name;                ///< its file name in the bundle, in lower case
    u32 depth_control{};             ///< pixel: DB_SHADER_CONTROL (header word 14)
    u32 word13{};                    ///< pixel: header words that tell passes apart
    u32 word15{};
    std::vector<u8> exports;         ///< vertex / geometry copy shader: each export's parameter
    std::vector<u8> pixel_inputs;    ///< pixel: each input's semantic
    std::vector<u32> attribute_sizes; ///< vertex / local / export: each attribute's components
    std::vector<std::string> semantics; ///< vertex / local / export: each attribute's semantic, when known
    bool domain{};                   ///< a vertex program that evaluates tessellation (.dpo)
    u32 ls_stride{};                 ///< local: the bytes each control point's outputs take
    u32 es_vertex_data_size{};       ///< export (kind 5): VGT_ESGS_RING_ITEMSIZE, dwords per vertex
    /// Geometry (kind 3): GS stage registers, embedded copy shader, and inferred input primitive.
    u32 gs_out_prim{};               ///< VGT_GS_OUT_PRIM_TYPE (header word 9)
    u32 gs_instance_cnt{};           ///< VGT_GS_INSTANCE_CNT (header word 10)
    u32 gs_vert_itemsize{};          ///< VGT_GS_VERT_ITEMSIZE[0] (header word 11)
    u32 gs_max_vert_out{};           ///< VGT_GS_MAX_VERT_OUT (header word 15)
    u32 gs_vs_output_control{};      ///< embedded copy shader PA_CL_VS_OUT_CNTL
    u32 gs_in_primitive{};           ///< AmdGpu::PrimitiveType (1 PointList, 2 LineList, 4 TriangleList)
    bool gs_streamout{};             ///< header word 8 != 0 (stream-out; unsupported on Metal)
    size_t copy_offset{};            ///< embedded copy shader offset into ShaderScan::code, in bytes
    size_t copy_length{};            ///< embedded copy shader length in bytes
    u64 copy_hash{};                 ///< embedded copy shader OrbShdr hash
    /// Hull: the tessellation registers (type, partitioning, topology), then the hull constants:
    /// input and output control points, patch constants, output stride, threads, the first edge
    /// factor's index.
    u32 tess_param{}, input_points{}, output_points{}, patch_constants{}, output_stride{},
        threads{}, first_edge{};
    /// Bitmasks of declared image types from the OrbShdr resource table (bit `u32(ImageType) - 8`:
    /// 0=1D, 1=2D, 2=3D, 3=Cube, 4=1DArray, 5=2DArray, 6=2DMsaa, 7=2DMsaaArray).
    /// Zero means no declaration was found or parsing failed closed.
    u8 ro_image_types{}; ///< read-only SRV textures
    u8 rw_image_types{}; ///< read-write UAV textures

    /// True when this GS copy shader exports RenderTargetIndex (Layer) or ViewportIndex, which
    /// Metal's geometry shader emulator does not support yet.
    [[nodiscard]] bool IsLayeredGeometry() const noexcept {
        return kind == 3 && ((gs_vs_output_control >> 21) & 1u) != 0 &&
               (((gs_vs_output_control >> 18) & 1u) != 0 ||
                ((gs_vs_output_control >> 19) & 1u) != 0);
    }
};

struct ShaderScan {
    std::vector<ScannedShader> shaders;
    std::vector<u32> code;
    std::unordered_map<std::string, u64> model_files; ///< gxflvershader: every file name's program
    /// The tessellation and geometry stages' file names, each with its bundle and program: a
    /// program can stand under several names.
    struct File {
        std::string bundle, name;
        u64 hash;
    };
    std::vector<File> tess_files;
    std::vector<File> geom_files; ///< export (.vpo, kind 5) and geometry (.gpo, kind 3) programs
};

/// A geometry-shader draw's export and geometry programs, as paired by file name / bundle rules.
struct GeomStages {
    u64 export_vs{};
    u64 geometry{};
    auto operator<=>(const GeomStages&) const = default;
};

/// Export + geometry program pairs in the game's files (excluding stream-out, instance count > 1,
/// point-list output, zero max vertices, and LsHsEsGs; on-chip GS is filtered in the live draw
/// path in vk_pipeline_cache.cpp). Implemented in vk_pipeline_ahead.cpp.
std::vector<GeomStages> GeometrySets(const ShaderScan& scan);

/// Derives the distinct vertex attribute number-class sets (0 float, 1 signed, 2 unsigned) from
/// EngineLayout (when applicable) or default FormatTable::For (including mixed-TEXCOORD Sint8x4
/// and non-semantic integer attributes). Implemented in vk_pipeline_ahead.cpp.
std::vector<std::vector<u8>> PlannedAttributeClasses(const ScannedShader& vertex);

/// game_dir holds eboot.bin and dvdroot_ps4. Bundled shaders come first, as the engine prefers them.
ShaderScan ScanGameShaders(const std::filesystem::path& game_dir);

} // namespace Vulkan
