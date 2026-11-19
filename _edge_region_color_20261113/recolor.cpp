#include "segment_color.h"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <map>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace fs = std::filesystem;
struct Layout {
    std::uint64_t count{};
    std::size_t stride{}, data{}, x{}, y{}, z{}, r{}, g{}, b{};
    std::string header;
};
Layout readLayout(std::ifstream& input) {
    Layout result;
    bool vertex = false, binary = false;
    std::map<std::string,std::pair<std::string,std::size_t>> fields;
    std::string line;
    while (std::getline(input,line)) {
        result.header += line + '\n';
        std::istringstream words(line);
        std::string kind, type, name; words >> kind;
        if (kind == "format") { words >> type; binary = type == "binary_little_endian"; }
        if (kind == "element") {
            words >> name;
            vertex = name == "vertex";
            if (vertex) words >> result.count;
        }
        if (kind == "property" && vertex) {
            words >> type >> name;
            const std::map<std::string,std::size_t> sizes{{"float",4},{"float32",4},
                {"double",8},{"float64",8},{"uchar",1},{"uint8",1},
                {"char",1},{"int8",1},{"short",2},{"ushort",2},
                {"int",4},{"uint",4}};
            const auto found = sizes.find(type);
            if (found == sizes.end()) throw std::runtime_error("unsupported vertex field: " + type);
            fields[name] = {type,result.stride}; result.stride += found->second;
        }
        if (kind == "end_header") break;
    }
    if (!input || !binary || !result.stride) throw std::runtime_error("expected binary little endian vertex PLY");
    result.data = static_cast<std::size_t>(input.tellg());
    for (const auto& name : {"x","y","z"}) {
        if (!fields.count(name) || (fields[name].first != "float" && fields[name].first != "float32"))
            throw std::runtime_error("XYZ must be float32");
    }
    for (const auto& name : {"red","green","blue"}) {
        if (!fields.count(name) || (fields[name].first != "uchar" && fields[name].first != "uint8"))
            throw std::runtime_error("RGB must be uint8");
    }
    result.x=fields["x"].second;result.y=fields["y"].second;result.z=fields["z"].second;
    result.r=fields["red"].second;result.g=fields["green"].second;result.b=fields["blue"].second;
    return result;
}
float coordinate(const char* record,std::size_t offset) {
    float value;std::memcpy(&value,record+offset,sizeof(value));return value;
}
int main(int argc,char** argv) {
    try {
        if (argc != 3) throw std::runtime_error("usage: lidar_recolor INPUT.ply OUTPUT.ply");
        const fs::path source=fs::absolute(argv[1]),target=fs::absolute(argv[2]);
        if (source==target || fs::exists(target)) throw std::runtime_error("choose a new output PLY; source is preserved");
        std::ifstream input(source,std::ios::binary);
        if (!input) throw std::runtime_error("cannot open input");
        const Layout layout=readLayout(input);
        if(fs::file_size(source)!=layout.data+layout.stride*layout.count)
            throw std::runtime_error("expected complete vertex-only PLY");
        offline_segment::Model model;
        constexpr std::size_t block=131072;
        std::vector<char> records(block*layout.stride);
        for (std::uint64_t start=0;start<layout.count;start+=block) {
            const auto n=static_cast<std::size_t>(std::min<std::uint64_t>(block,layout.count-start));
            input.read(records.data(),static_cast<std::streamsize>(n*layout.stride));
            if(!input) throw std::runtime_error("incomplete input PLY");
            for(std::size_t i=0;i<n;++i) {
                const char* p=records.data()+i*layout.stride;
                model.add(coordinate(p,layout.x),coordinate(p,layout.y),coordinate(p,layout.z));
            }
        }
        std::cout << "building edge-delimited regions from " << layout.count << " points" << std::endl;
        model.finish();
        const auto& s=model.stats();
        std::cout << "regions=" << s.regions << " model_cells=" << s.modelCells
                  << " reliable_normals=" << s.reliableNormals << " assigned_cells=" << s.assignedCells
                  << " model_voxel_m=" << s.effectiveVoxel << std::endl;
        fs::create_directories(target.parent_path());
        const fs::path temporary=target.string()+".tmp";
        if(fs::exists(temporary)) throw std::runtime_error("output temporary file already exists");
        std::ofstream output(temporary,std::ios::binary);
        if(!output) throw std::runtime_error("cannot create output");
        output.write(layout.header.data(),static_cast<std::streamsize>(layout.header.size()));
        input.clear();input.seekg(static_cast<std::streamoff>(layout.data));
        for (std::uint64_t start=0;start<layout.count;start+=block) {
            const auto n=static_cast<std::size_t>(std::min<std::uint64_t>(block,layout.count-start));
            input.read(records.data(),static_cast<std::streamsize>(n*layout.stride));
            if(!input) throw std::runtime_error("incomplete second PLY pass");
            for(std::size_t i=0;i<n;++i) {
                char* p=records.data()+i*layout.stride;
                const auto color=model.color(coordinate(p,layout.x),coordinate(p,layout.y),coordinate(p,layout.z));
                const std::array<std::size_t,3> offsets{layout.r,layout.g,layout.b};
                for(std::size_t c=0;c<3;++c) p[offsets[c]]=static_cast<char>(std::clamp(std::lround(color[c]),0L,255L));
            }
            output.write(records.data(),static_cast<std::streamsize>(n*layout.stride));
            if(!output) throw std::runtime_error("cannot write output PLY");
        }
        output.close();
        if(!output || fs::file_size(temporary)!=layout.header.size()+layout.count*layout.stride)
            throw std::runtime_error("incomplete recoloured PLY");
        fs::rename(temporary,target);
        std::cout << "wrote " << target << "; only RGB bytes changed" << std::endl;
        return 0;
    } catch(const std::exception& error) {
        std::cerr << error.what() << std::endl;return 1;
    }
}
