#include "../src/segment_color.h"
#include <algorithm>
#include <array>
#include <cmath>
#include <iostream>
#include <limits>
#include <random>
#include <stdexcept>
#include <vector>

using P = std::array<float,3>;
void check(bool ok,const char* name) {
    if(!ok) throw std::runtime_error(name);
    std::cout << "PASS: " << name << '\n';
}
void add(offline_segment::Model& m,const std::vector<P>& points) {
    for(const auto& p:points) m.add(p[0],p[1],p[2]);
    m.finish();
}
int main() {
    offline_segment::Config c;
    c.voxel=.025;c.normalRadius=.09;c.connectionRadius=.065;
    c.planeDistance=.014;c.minRegionCells=10;
    std::vector<P> points;
    for(int i=0;i<=35;++i) for(int j=0;j<=35;++j) {
        const float u=.02f*i,v=.02f*j;
        points.push_back({u,v,0});
        if(i) points.push_back({0,v,u});
        points.push_back({u+1.4f,v,0}); // detached coplanar object
        points.push_back({u+2.8f,v,0});
        points.push_back({u+2.8f,v,.04f}); // close parallel sheets
    }
    const auto original=points;
    offline_segment::Model m(c);add(m,points);
    const auto floor=m.label(.4f,.4f,0),wall=m.label(0,.4f,.4f);
    check(floor && wall && floor!=wall,"touching orthogonal faces receive distinct region labels");
    const auto detached=m.label(1.8f,.4f,0);
    check(detached && detached!=floor,"spatially disconnected coplanar objects stay separate");
    const auto low=m.label(3.2f,.4f,0),high=m.label(3.2f,.4f,.04f);
    check(low && high && low!=high,"parallel sheets 40 mm apart are not joined");
    check(points==original,"segmentation leaves every original point unchanged");
    auto shuffled=points;
    std::shuffle(shuffled.begin(),shuffled.end(),std::mt19937(123));
    offline_segment::Model other(c);add(other,shuffled);
    check(other.color(.4f,.4f,0)==m.color(.4f,.4f,0) &&
          other.color(0,.4f,.4f)==m.color(0,.4f,.4f) &&
          other.color(1.8f,.4f,0)==m.color(1.8f,.4f,0),
          "input/chunk ordering does not change established test regions");
    offline_segment::Model empty(c);empty.add(std::numeric_limits<float>::quiet_NaN(),0,0);empty.finish();
    check(empty.stats().inputPoints==0 && empty.label(0,0,0)==0,"empty and invalid measurements have no geometric label");
    offline_segment::Model sparse(c);add(sparse,{{0,0,0},{1,0,0},{0,1,0}});
    const auto a=sparse.color(0,0,0),b=sparse.color(1,0,0);
    check(sparse.label(0,0,0)==0 && a==b,"unassigned points use one blue fallback without coordinate stripes");
    bool colourful=true;
    for(const auto& p:points) {
        const auto rgb=m.color(p[0],p[1],p[2]);
        const auto mm=std::minmax_element(rgb.begin(),rgb.end());
        colourful=colourful && *mm.second-*mm.first>25 && *mm.second-*mm.first<130;
    }
    for(const auto& p:std::vector<P>{{0,0,0},{1,0,0},{0,1,0},{-20,3,-2},{100,0,0}}) {
        const auto rgb=empty.color(p[0],p[1],p[2]);
        const auto mm=std::minmax_element(rgb.begin(),rgb.end());
        colourful=colourful && *mm.second-*mm.first>25 && *mm.second-*mm.first<130;
    }
    check(colourful,"region palette and fallback are restrained colours without gray or neon");
    const auto left=offline_segment::spatialColor(.9999f,0,0);
    const auto right=offline_segment::spatialColor(1.0001f,0,0);
    float seam=0;
    for(int k=0;k<3;++k) seam+=std::abs(left[k]-right[k]);
    check(seam<1,"spatial fallback changes smoothly across cell boundaries");
    c.maxModelCells=120;
    offline_segment::Model bounded(c);add(bounded,points);
    check(bounded.stats().modelCells<=c.maxModelCells && bounded.stats().effectiveVoxel>c.voxel,
          "colour-model memory is bounded by adaptive sampling");
    // Broad noisy planes should form coherent regions, not one label per voxel.
    c.maxModelCells=250000;
    std::mt19937 rng(45);std::normal_distribution<float> noise(0,.003f);
    std::vector<P> noisy;
    for(int i=-25;i<=25;++i) for(int j=-25;j<=25;++j)
        noisy.push_back({.02f*i,.02f*j,noise(rng)});
    offline_segment::Model nm(c);add(nm,noisy);
    const auto center=nm.label(.1f,.1f,0);
    std::size_t same=0;
    for(const auto& p:noisy) same+=nm.label(p[0],p[1],p[2])==center;
    check(center && same>noisy.size()*.85,"millimetre noise preserves a coherent plane region");
    check(nm.color(-.2f,-.2f,0)==nm.color(.2f,.2f,0),
          "continuous noisy surface has constant colour rather than a spatial gradient");
    check(m.color(.4f,.4f,0)!=m.color(0,.4f,.4f),
          "colour changes across a geometric crease");
    std::cout << "regions=" << m.stats().regions << ", model_cells=" << m.stats().modelCells << '\n';
}
