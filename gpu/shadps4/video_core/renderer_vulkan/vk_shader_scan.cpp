// bbport: see vk_shader_scan.h. The layouts are the PS4 toolchain's: a "Shdr" header, then the code;
// an "OrbShdr" footer with the length and hash, then a record per input and resource.
#include "video_core/renderer_vulkan/vk_shader_scan.h"

#include <algorithm>
#include <cstring>
#include <fstream>
#include <string_view>
#include <unordered_set>

#include <zlib.h>

namespace Vulkan {
namespace {

using Bytes = std::vector<u8>;

Bytes ReadFile(const std::filesystem::path& path) {
    std::ifstream file(path, std::ios::binary | std::ios::ate);
    Bytes data(file ? size_t(file.tellg()) : 0);
    file.seekg(0);
    file.read(reinterpret_cast<char*>(data.data()), data.size());
    return data;
}

template <typename T>
T Read(std::string_view data, size_t offset) {
    T value{};
    std::memcpy(&value, data.data() + offset, sizeof(T));
    return value;
}

u32 ReadBig32(std::string_view data, size_t offset) {
    return __builtin_bswap32(Read<u32>(data, offset));
}

/// A DCX container: a zlib stream after the "DCA" header.
Bytes Decompress(const Bytes& file) {
    const std::string_view view{reinterpret_cast<const char*>(file.data()), file.size()};
    const size_t mark = view.find(std::string_view{"DCA\0", 4});
    if (mark == view.npos) {
        return {};
    }
    const size_t start = mark + ReadBig32(view, mark + 4);
    Bytes out(file.size() * 4);
    z_stream stream{};
    if (inflateInit(&stream) != Z_OK) {
        return {};
    }
    stream.next_in = const_cast<u8*>(file.data() + start);
    stream.avail_in = uInt(file.size() - start);
    int result = Z_OK;
    while (result == Z_OK) {
        stream.next_out = out.data() + stream.total_out;
        stream.avail_out = uInt(out.size() - stream.total_out);
        result = inflate(&stream, Z_NO_FLUSH);
        if (result == Z_OK && stream.avail_out == 0) {
            out.resize(out.size() * 2);
        }
    }
    out.resize(stream.total_out);
    inflateEnd(&stream);
    return out;
}

std::string_view CString(std::string_view data, size_t offset) {
    const size_t end = data.find('\0', offset);
    return data.substr(offset, end == data.npos ? data.npos : end - offset);
}

bool IsSemantic(std::string_view text) {
    size_t i = 0;
    while (i < text.size() && ((text[i] >= 'A' && text[i] <= 'Z') || text[i] == '_')) {
        ++i;
    }
    if (i == 0) {
        return false;
    }
    return std::all_of(text.begin() + i, text.end(), [](char c) { return c >= '0' && c <= '9'; });
}

/// The root of Scaleform's vertex input names.
constexpr std::string_view ScaleformInputs = "shaderInput";

bool IsInputName(std::string_view text) {
    if (text.size() < 3 || !std::all_of(text.begin(), text.end(), [](char c) {
            return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') ||
                   c == '_' || c == '.';
        })) {
        return false;
    }
    const auto root = text.substr(0, text.find('.'));
    static constexpr std::array<std::string_view, 9> roots{
        "vtxInput", "vsIn", "In", "IN", "input", "VertexMain", "vPosition", "vTexCoords",
        ScaleformInputs};
    return std::find(roots.begin(), roots.end(), root) != roots.end();
}

/// The semantic of each vertex input, in attribute order, from the records after the footer:
/// {type, usage, slot, index, 0, name, semantic}, the offsets relative to their own fields. Scaleform's programs (in the executable) give
/// three inputs the same semantic, so theirs is the input's name (`pos`, `acolor`, `afactor`,
/// `atc`, `vbatch`). `limit` bounds the search in a file that holds more than the program.
std::vector<std::string_view> InputSemantics(std::string_view data, size_t footer, size_t limit) {
    std::vector<std::pair<u32, std::string_view>> found;
    const size_t size = std::min(data.size(), footer + limit);
    for (size_t at = footer + 28; at + 16 <= size; at += 4) {
        const u32 zero = Read<u32>(data, at);
        const u32 name = Read<u32>(data, at + 4);
        const u32 semantic = Read<u32>(data, at + 8);
        if (zero == 0 && name > 8 && name < size && semantic > 8 && semantic < size &&
            at + 4 + name < size && at + 8 + semantic < size) {
            const auto name_text = CString(data, at + 4 + name);
            const auto semantic_text = CString(data, at + 8 + semantic);
            if (IsInputName(name_text) && IsSemantic(semantic_text)) {
                const bool scaleform = name_text.starts_with(ScaleformInputs);
                found.emplace_back(u8(data[at - 1]),
                                   scaleform ? name_text.substr(ScaleformInputs.size() + 1) : semantic_text);
            }
        }
    }
    // In index order when the indices are exactly 0..n-1; else as listed.
    std::vector<bool> taken(found.size());
    bool indexed = true;
    for (const auto& [index, semantic] : found) {
        indexed = indexed && index < found.size() && !taken[index];
        if (indexed) {
            taken[index] = true;
        }
    }
    if (indexed) {
        std::stable_sort(found.begin(), found.end(),
                         [](const auto& a, const auto& b) { return a.first < b.first; });
    }
    std::vector<std::string_view> out;
    for (const auto& [index, semantic] : found) {
        out.push_back(semantic);
    }
    return out;
}

/// Declared SRV/UAV texture image types from the OrbShdr v7 resource table at footer+0x38
/// (24-byte records: +0x00 slot, +0x08 res_kind, +0x09 res_class, +0x14 relative name offset).
/// Returns {ro_mask, rw_mask} where bit `u32(AmdGpu::ImageType) - 8` is set for each declared
/// image type. Fails closed to {0, 0} on any malformed header or record; unknown types are ignored.
std::pair<u8, u8> ParseImageTypes(std::string_view data, size_t footer, size_t limit) {
    const size_t size = std::min(data.size(), footer + limit);
    if (footer + 0x38 > size || data.substr(footer, 7) != "OrbShdr" || u8(data[footer + 7]) != 7) {
        return {0, 0};
    }
    const u32 n_res = Read<u32>(data, footer + 0x1c);
    const u32 n_samp = Read<u32>(data, footer + 0x28);
    if (n_res == 0 || n_res > 256 || n_samp > 256 || footer + 0x38 + size_t(n_res) * 24 > size) {
        return {0, 0};
    }
    u8 ro_mask = 0;
    u8 rw_mask = 0;
    for (u32 r = 0; r < n_res; ++r) {
        const size_t rpos = footer + 0x38 + size_t(r) * 24;
        const u32 name_off = Read<u32>(data, rpos + 0x14);
        if (name_off == 0 || name_off >= size || rpos + 0x14 + name_off >= size) {
            return {0, 0};
        }
        const size_t name_pos = rpos + 0x14 + name_off;
        const size_t name_end = data.find('\0', name_pos);
        if (name_end == data.npos || name_end >= size || name_end == name_pos) {
            return {0, 0};
        }
        for (size_t k = name_pos; k < name_end; ++k) {
            const u8 c = u8(data[k]);
            if (c < 0x20 || c >= 0x7f) {
                return {0, 0};
            }
        }
        const u8 res_kind = u8(data[rpos + 8]);
        const u8 res_class = u8(data[rpos + 9]);
        // Verified across all Bloodborne shaderbnd.dcx bundles (72,724 records) and eboot.bin:
        // res_class 5 = SRV read-only resource; res_class 0 = UAV read-write resource.
        if (res_class == 5) {
            switch (res_kind) {
            case 1: ro_mask |= u8(1u << 0); break; // Color1D (8)
            case 2: ro_mask |= u8(1u << 1); break; // Color2D (9)
            case 3: ro_mask |= u8(1u << 2); break; // Color3D (10)
            case 4: ro_mask |= u8(1u << 3); break; // Cube (11)
            case 5: ro_mask |= u8(1u << 4); break; // Color1DArray (12)
            case 6: ro_mask |= u8(1u << 5); break; // Color2DArray (13)
            case 8: ro_mask |= u8(1u << 6); break; // Color2DMsaa (14)
            default: break;
            }
        } else if (res_class == 0) {
            switch (res_kind) {
            case 13: rw_mask |= u8(1u << 0); break; // Color1D (8)
            case 14: rw_mask |= u8(1u << 1); break; // Color2D (9)
            case 15: rw_mask |= u8(1u << 2); break; // Color3D (10)
            case 16: rw_mask |= u8(1u << 4); break; // Color1DArray (12)
            case 17: rw_mask |= u8(1u << 5); break; // Color2DArray (13)
            default: break;
            }
        }
    }
    return {ro_mask, rw_mask};
}

u8 SemanticClass(std::string_view semantic) {
    if (semantic == "BLENDINDICES" || semantic == "NORMAL" || semantic == "TANGENT" ||
        semantic == "BINORMAL") {
        return 2;
    }
    if (semantic == "vbatch") {
        return 1; // Scaleform's batch index
    }
    return semantic == "TEXCOORD" ? 1 : 0;
}

/// A bundle's file name: UTF-16, cut to the part after the last folder, in lower case.
std::string FileName(std::string_view bundle, size_t offset) {
    std::string name;
    for (size_t at = offset; at + 2 <= bundle.size(); at += 2) {
        const u16 unit = Read<u16>(bundle, at);
        if (unit == 0) {
            break;
        }
        const char c = char(unit);
        name.push_back(c >= 'A' && c <= 'Z' ? char(c + 32) : c);
    }
    const size_t slash = name.rfind('\\');
    return slash == name.npos ? name : name.substr(slash + 1);
}

class Scanner {
public:
    void Add(std::string_view data, size_t header, size_t footer, bool executable,
             std::string_view bundle = {}, std::string name = {}) {
        const u64 hash = Read<u64>(data, footer + 16) & 0xffffffffULL;
        if (const u32 kind = u8(data[header + 8]); !bundle.empty()) {
            if (kind == 6 || kind == 7 || (kind == 1 && name.ends_with(".dpo"))) {
                out.tess_files.push_back({std::string{bundle}, name, hash});
            } else if (kind == 3 || kind == 5) {
                out.geom_files.push_back({std::string{bundle}, name, hash});
            }
        }
        if (seen.contains(hash)) {
            return;
        }
        std::array<u32, 60> w{};
        std::memcpy(w.data(), data.data() + header + 8,
                    std::min(sizeof(w), data.size() - header - 8));
        const u32 kind = w[0] & 0xff;
        if (kind != 1 && kind != 2 && kind != 3 && kind != 4 && kind != 5 && kind != 6 &&
            kind != 7) {
            return;
        }
        const size_t code = header + w[4] + 0x10;
        const size_t length = Read<u32>(data, footer + 8) >> 8;
        if (code + length > data.size()) {
            return;
        }

        // Geometry shaders (kind 3) carry an embedded copy shader (vs_copy) after the GS usage
        // slots, with a second OrbShdr footer that also holds the resource table.
        size_t copy_code = 0, copy_footer = 0, copy_length = 0;
        u64 copy_hash = 0;
        u32 copy_word_base = 0;
        if (kind == 3) {
            const u32 gs_slots = w[2] >> 24;
            copy_word_base = 16 + gs_slots;
            if (copy_word_base + 10 > w.size() || w[copy_word_base + 3] != 0xffffffffu) {
                return;
            }
            copy_code = header + w[copy_word_base + 2] + 0x10;
            if (copy_code >= data.size()) {
                return;
            }
            copy_footer = data.find("OrbShdr", copy_code);
            if (copy_footer == data.npos || copy_footer + 24 > data.size()) {
                return;
            }
            copy_length = Read<u32>(data, copy_footer + 8) >> 8;
            if (copy_code + copy_length > data.size()) {
                return;
            }
            copy_hash = Read<u64>(data, copy_footer + 16) & 0xffffffffULL;
        }

        seen.insert(hash);

        ScannedShader shader{.hash = hash, .kind = kind, .rsrc1 = w[6], .rsrc2 = w[7],
                             .colour = w[9], .enable = w[10], .executable = executable,
                             .offset = out.code.size() * 4, .length = length};
        shader.position = header;
        shader.bundle = bundle;
        shader.name = std::move(name);
        shader.word13 = w[13];
        shader.depth_control = w[14];
        shader.word15 = w[15];
        {
            const size_t res_footer = kind == 3 ? copy_footer : footer;
            const size_t next = shader.executable ? data.find("OrbShdr", res_footer + 8) : data.npos;
            const auto [ro_types, rw_types] =
                ParseImageTypes(data, res_footer, next == data.npos ? data.size() : next - res_footer);
            shader.ro_image_types = ro_types;
            shader.rw_image_types = rw_types;
        }
        out.code.resize(out.code.size() + (length + 3) / 4);
        std::memcpy(reinterpret_cast<char*>(out.code.data()) + shader.offset, data.data() + code,
                    length);
        if (kind == 4) {
            shader.z_format = w[8];
        } else {
            shader.z_format = w[8] | (((w[13] >> 24) & 1) << 8);
            shader.address = w[11];
            shader.inputs = w[12];
        }
        if (kind == 2) {
            const u32 count = w[12];
            const size_t table = code - ((2 * count + 3) & ~3u);
            for (u32 i = 0; i < count; ++i) {
                shader.input_order.push_back(u8(Read<u16>(data, table + i * 2) - 0x0f));
                shader.pixel_inputs.push_back(u8(Read<u16>(data, table + i * 2)));
            }
        }
        if (kind == 1) {
            const u32 exports = (w[11] >> 8) & 0xff;
            const size_t table = code - ((2 * exports + 3) & ~3u);
            for (u32 i = 0; i < exports; ++i) {
                shader.exports.push_back(u8(Read<u16>(data, table + i * 2)));
            }
            shader.domain = shader.name.ends_with(".dpo");
            AddAttributes(shader, data, footer, w, w[11] & 0xff);
        }
        if (kind == 3) {
            shader.gs_streamout = w[8] != 0;
            shader.gs_out_prim = w[9];
            shader.gs_instance_cnt = w[10];
            shader.gs_vert_itemsize = w[11];
            shader.gs_max_vert_out = w[15];
            shader.gs_vs_output_control = w[copy_word_base + 8];
            shader.copy_offset = out.code.size() * 4;
            shader.copy_length = copy_length;
            shader.copy_hash = copy_hash;
            out.code.resize(out.code.size() + (copy_length + 3) / 4);
            std::memcpy(reinterpret_cast<char*>(out.code.data()) + shader.copy_offset,
                        data.data() + copy_code, copy_length);
            const u32 exports = (w[copy_word_base + 9] >> 8) & 0xff;
            const size_t table_bytes = (2u * exports + 3u) & ~size_t(3u);
            if (table_bytes <= code) {
                const size_t table = code - table_bytes;
                for (u32 i = 0; i < exports; ++i) {
                    shader.exports.push_back(u8(Read<u16>(data, table + i * 2)));
                }
            }
            // Infer input primitive from the GS wave's ES-ring MUBUF loads (glc+slc): V0 only =
            // PointList (1), V0+V1 = LineList (2), V0+V1+V3 = TriangleList (4).
            u32 in_prim = 1;
            const u32* gs_words = out.code.data() + shader.offset / 4;
            const size_t gs_dwords = length / 4;
            for (size_t i = 0; i + 1 < gs_dwords; ++i) {
                const u32 dw0 = gs_words[i], dw1 = gs_words[i + 1];
                if ((dw0 >> 26) == 0x38) {
                    const u32 op = (dw0 >> 18) & 0x7f;
                    const bool glc = ((dw0 >> 14) & 1) != 0;
                    const bool slc = ((dw1 >> 22) & 1) != 0;
                    if (glc && slc && op >= 0x0c && op <= 0x0f) {
                        const u32 vaddr = dw1 & 0xff;
                        if (vaddr == 3) {
                            in_prim = 4; // TriangleList
                        } else if (vaddr == 1 && in_prim < 2) {
                            in_prim = 2; // LineList
                        }
                        ++i; // 64-bit MUBUF instruction
                    }
                }
            }
            shader.gs_in_primitive = in_prim;
        }
        if (kind == 5) {
            // An export program feeds a geometry shader: attribute count in w[8], ES->GS ring
            // item size (in dwords) in w[9].
            shader.es_vertex_data_size = w[9];
            AddAttributes(shader, data, footer, w, w[8] & 0xff);
        }
        if (kind == 6) {
            // A local program has no export registers: its attribute count comes first, then
            // the output stride the hull program reads its control points with.
            shader.ls_stride = w[9];
            AddAttributes(shader, data, footer, w, w[8] & 0xff);
        }
        if (kind == 7) {
            shader.tess_param = w[8];
            shader.input_points = w[11];
            shader.output_points = w[12];
            shader.patch_constants = w[13];
            shader.output_stride = w[14];
            shader.threads = w[15];
            shader.first_edge = w[17];
        }
        out.shaders.push_back(std::move(shader));
    }

    ShaderScan out;

private:
    void AddAttributes(ScannedShader& shader, std::string_view data, size_t footer,
                       const std::array<u32, 60>& w, u32 count) {
        bool found = false;
        u32 found_at = 0;
        for (u32 k = 12; count != 0 && k < 50 && !found; ++k) {
            found = true;
            for (u32 i = 0; i < count && found; ++i) {
                const u32 entry = k + i < w.size() ? w[k + i] : 0;
                const u32 size = (entry >> 16) & 0xff;
                found = ((entry >> 8) & 0xff) == 4 + 4 * i && size > 0 && size <= 4 &&
                        (entry >> 24) == 0;
            }
            found_at = k;
        }
        if (!found) {
            return;
        }
        for (u32 i = 0; i < count; ++i) {
            shader.attribute_sizes.push_back((w[found_at + i] >> 16) & 0xff);
        }
        std::vector<u8> plain(count), named(count), texcoord_float(count);
        {
            // A program's records follow its footer; in the executable the next program follows.
            const size_t next = shader.executable ? data.find("OrbShdr", footer + 8) : data.npos;
            const auto semantics =
                InputSemantics(data, footer, next == data.npos ? data.size() : next - footer);
            if (semantics.size() == count) {
                for (u32 i = 0; i < count; ++i) {
                    shader.semantics.emplace_back(semantics[i]);
                    named[i] = SemanticClass(semantics[i]);
                    texcoord_float[i] = semantics[i] == "TEXCOORD" ? 0 : named[i];
                }
            }
        }
        shader.attribute_classes.push_back(named);
        if (texcoord_float != named) {
            shader.attribute_classes.push_back(texcoord_float);
        }
        if (plain != named && plain != texcoord_float) {
            shader.attribute_classes.push_back(plain);
        }
    }

    std::unordered_set<u64> seen;
};

} // namespace

ShaderScan ScanGameShaders(const std::filesystem::path& game_dir) {
    Scanner scanner;
    std::vector<std::filesystem::path> bundles;
    std::error_code error;
    for (const auto& entry :
         std::filesystem::directory_iterator(game_dir / "dvdroot_ps4" / "shader", error)) {
        if (entry.path().string().ends_with(".shaderbnd.dcx")) {
            bundles.push_back(entry.path());
        }
    }
    std::sort(bundles.begin(), bundles.end());
    for (const auto& path : bundles) {
        const Bytes bundle = Decompress(ReadFile(path));
        const std::string_view view{reinterpret_cast<const char*>(bundle.data()), bundle.size()};
        if (view.size() < 0x40) {
            continue;
        }
        const std::string name_of_bundle = path.filename().string();
        const std::string stem = name_of_bundle.substr(0, name_of_bundle.find('.'));
        const u32 files = Read<u32>(view, 0xc);
        for (u32 i = 0; i < files; ++i) {
            const size_t record = 0x40 + size_t(i) * 0x24;
            const auto size = Read<u64>(view, record + 8);
            const auto offset = Read<u32>(view, record + 24);
            if (offset + size > view.size()) {
                continue;
            }
            const auto file = view.substr(offset, size);
            const size_t footer = file.find("OrbShdr");
            const size_t header = file.find("Shdr");
            if (footer != file.npos && header < footer) {
                const auto name = FileName(view, Read<u32>(view, record + 32));
                if (stem == "gxflvershader") {
                    scanner.out.model_files.emplace(name, Read<u64>(file, footer + 16) & 0xffffffffULL);
                }
                scanner.Add(file, header, footer, false, stem, name);
            }
        }
    }
    const Bytes executable = ReadFile(game_dir / "eboot.bin");
    const std::string_view view{reinterpret_cast<const char*>(executable.data()), executable.size()};
    std::vector<size_t> headers, footers;
    for (size_t at = view.find("Shdr"); at != view.npos; at = view.find("Shdr", at + 1)) {
        (at >= 3 && view.substr(at - 3, 3) == "Orb" ? footers : headers)
            .push_back(at >= 3 && view.substr(at - 3, 3) == "Orb" ? at - 3 : at);
    }
    for (const size_t header : headers) {
        const auto footer = std::upper_bound(footers.begin(), footers.end(), header);
        if (footer != footers.end()) {
            scanner.Add(view, header, *footer, true);
        }
    }
    return std::move(scanner.out);
}

} // namespace Vulkan
