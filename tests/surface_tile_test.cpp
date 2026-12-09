#include "../src/surface_fusion.h"
#include <fstream>
#include <iostream>
#include <numeric>
#include <stdexcept>
#include <array>
int main(int argc,char**argv) {
    if(argc<3) return 2;
    std::ifstream input(argv[1],std::ios::binary);
    std::array<char,16> header{};input.read(header.data(),header.size());
    std::vector<offline_surface::Point> points;
    offline_surface::Point p;
    while(input.read(reinterpret_cast<char*>(&p),sizeof(p))) {
        // Fixed interior patch avoids tile boundaries and limits tuning time.
        if(p.x> -2.5 && p.x< -1.5 && p.y> -3.6 && p.y< -2.6 && p.z>.3 && p.z<3.4) points.push_back(p);
    }
    std::vector<int> ids(points.size());std::iota(ids.begin(),ids.end(),0);
    offline_surface::Config c;c.cleanup=false;offline_surface::Stats stats;
    const auto output=offline_surface::fuse(points,ids,c,stats);
    std::ofstream out(argv[2],std::ios::binary);out.write(header.data(),header.size());
    out.write(reinterpret_cast<const char*>(output.data()),output.size()*sizeof(p));
    std::cout<<"input="<<points.size()<<" output="<<output.size()<<" corrected="<<stats.corrected
             <<" unchanged="<<stats.unchanged<<" max_move="<<stats.maxDisplacement<<'\n';
}
