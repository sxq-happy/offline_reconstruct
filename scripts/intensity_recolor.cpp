// Display-only PLY rewrite: preserve every non-RGB byte, including measured
// intensity, normals and the original geometry/order. No PCL dependency.
#include "../src/intensity_color.h"
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <map>
#include <sstream>
#include <string>
#include <vector>

namespace fs=std::filesystem;
struct Layout {
    std::uint64_t count{};
    std::size_t data{},stride{};
    std::map<std::string,std::pair<std::string,std::size_t>> fields;
    std::string header;
};
Layout layout(std::ifstream& input) {
    Layout a;bool vertex=false,binary=false,ended=false;std::string line;
    const std::map<std::string,std::size_t> sizes{{"float",4},{"float32",4},{"double",8},{"float64",8},
        {"uchar",1},{"uint8",1},{"char",1},{"int8",1},{"short",2},{"ushort",2},{"int",4},{"uint",4}};
    while(std::getline(input,line)) {
        a.header+=line+'\n';if(!line.empty()&&line.back()=='\r')line.pop_back();
        std::istringstream row(line);std::string key,type,name;row>>key;
        if(key=="format"){row>>type;binary=type=="binary_little_endian";}
        if(key=="element"){row>>name;vertex=name=="vertex";if(vertex)row>>a.count;}
        if(key=="property"&&vertex) {
            row>>type>>name;const auto found=sizes.find(type);
            if(found==sizes.end())throw std::runtime_error("unsupported vertex property");
            a.fields[name]={type,a.stride};a.stride+=found->second;
        }
        if(line=="end_header"){ended=true;break;}
    }
    if(!ended||!binary||!a.count||a.stride>512)throw std::runtime_error("invalid PLY header");
    a.data=static_cast<std::size_t>(input.tellg());
    for(const auto& key:{"red","green","blue"})
        if(!a.fields.count(key)||(a.fields[key].first!="uchar"&&a.fields[key].first!="uint8"))
            throw std::runtime_error("expected uint8 RGB fields");
    if(!a.fields.count("scalar_Intensity")||
       (a.fields["scalar_Intensity"].first!="float"&&a.fields["scalar_Intensity"].first!="float32"))
        throw std::runtime_error("expected float scalar_Intensity; no fabricated intensity values");
    return a;
}
int main(int argc,char** argv) {
 try {
    if(argc<3||argc>6||argc==5)throw std::runtime_error("intensity_recolor INPUT.ply NEW_OUTPUT.ply [bgyr|gray] [LOW HIGH]");
    const fs::path source=fs::absolute(argv[1]),output=fs::absolute(argv[2]);
    const fs::path pending=output.string()+".tmp",reportPath=output.string()+".intensity.json";
    if(source==output||fs::exists(output)||fs::exists(pending)||fs::exists(reportPath))
        throw std::runtime_error("choose a new output path");
    const std::string palette=argc>3?argv[3]:"bgyr";
    if(palette!="bgyr"&&palette!="gray")throw std::runtime_error("palette must be bgyr or gray");
    std::ifstream input(source,std::ios::binary);if(!input)throw std::runtime_error("cannot read input");
    const auto a=layout(input);
    if(fs::file_size(source)!=a.data+a.stride*a.count)throw std::runtime_error("invalid vertex-only PLY size");
    constexpr std::size_t block=131072;std::vector<char> raw(block*a.stride);
    const auto intensityOffset=a.fields.at("scalar_Intensity").second;
    const auto intensity=[&](const char* p){float value;std::memcpy(&value,p+intensityOffset,4);return value;};
    offline_intensity::Histogram histogram;
    for(std::uint64_t start=0;start<a.count;start+=block) {
        const auto n=std::min<std::uint64_t>(block,a.count-start);
        input.read(raw.data(),static_cast<std::streamsize>(n*a.stride));if(!input)throw std::runtime_error("truncated input");
        for(std::size_t i=0;i<n;++i)histogram.add(intensity(raw.data()+i*a.stride));
    }
    auto range=histogram.range();
    if(argc==6) {
        range.low=std::stod(argv[4]);range.high=std::stod(argv[5]);
        if(!std::isfinite(range.low)||!std::isfinite(range.high)||range.low<0||range.high>255||range.low>=range.high)
            throw std::runtime_error("invalid fixed display range");
    }
    fs::create_directories(output.parent_path());std::ofstream out(pending,std::ios::binary);
    if(!out)throw std::runtime_error("cannot create output");
    out.write(a.header.data(),static_cast<std::streamsize>(a.header.size()));
    input.clear();input.seekg(static_cast<std::streamoff>(a.data));
    const std::array<std::size_t,3> offsets{a.fields.at("red").second,a.fields.at("green").second,a.fields.at("blue").second};
    for(std::uint64_t start=0;start<a.count;start+=block) {
        const auto n=std::min<std::uint64_t>(block,a.count-start);
        input.read(raw.data(),static_cast<std::streamsize>(n*a.stride));if(!input)throw std::runtime_error("truncated second pass");
        for(std::size_t i=0;i<n;++i) {
            char* p=raw.data()+i*a.stride;
            const auto rgb=offline_intensity::color(intensity(p),range.low,range.high,palette=="gray");
            for(int c=0;c<3;++c)p[offsets[c]]=static_cast<char>(std::clamp(std::lround(rgb[c]),0L,255L));
        }
        out.write(raw.data(),static_cast<std::streamsize>(n*a.stride));
    }
    out.close();if(!out||fs::file_size(pending)!=fs::file_size(source))throw std::runtime_error("incomplete output");
    fs::rename(pending,output);
    std::ofstream report(reportPath);
    report<<"{\n  \"points\": "<<a.count<<",\n  \"auto_range\": "<<(argc==6?"false":"true")
          <<",\n  \"palette\": \""<<palette<<"\",\n  \"display_min\": "<<range.low
          <<",\n  \"display_max\": "<<range.high<<",\n  \"valid_intensity\": "<<range.valid
          <<",\n  \"invalid_intensity\": "<<range.invalid<<"\n}\n";
    std::cout<<"points="<<a.count<<" display="<<range.low<<".."<<range.high
             <<" palette="<<palette<<"; only RGB bytes changed\n";
    return 0;
 }catch(const std::exception& e){std::cerr<<e.what()<<std::endl;return 1;}
}
