#pragma once
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <map>
#include <vector>

namespace offline_preview {
struct Point {float x{},y{},z{},intensity{std::numeric_limits<float>::quiet_NaN()};};
// Display-only reservoir of actual measured returns. Never average palette
// colours or mix a surface's intensity with its neighbour's height.
class Cloud {
    using Key=std::array<std::int64_t,3>;
    float voxel_;
    std::size_t limit_;
    std::map<Key,Point> cells_;
    static std::uint64_t priority(const Key& k) {
        std::uint64_t h=0x9e3779b97f4a7c15ULL;
        for(auto x:k) {
            std::uint64_t z=std::uint64_t(x)+h;
            z=(z^(z>>30))*0xbf58476d1ce4e5b9ULL;
            z=(z^(z>>27))*0x94d049bb133111ebULL;
            h^=z^(z>>31);
        }
        return h;
    }
public:
    Cloud(float voxel,std::size_t limit):voxel_(voxel),limit_(limit) {}
    void clear() {cells_.clear();}
    std::size_t size()const {return cells_.size();}
    template<class Range> void addFrame(const Range& points) {
        for(const auto& p:points) {
            if(!std::isfinite(p.x)||!std::isfinite(p.y)||!std::isfinite(p.z))continue;
            const Key k{std::int64_t(std::floor(p.x/voxel_)),std::int64_t(std::floor(p.y/voxel_)),
                        std::int64_t(std::floor(p.z/voxel_))};
            const Point q{p.x,p.y,p.z,p.intensity};
            auto found=cells_.find(k);
            const auto distance=[&](const Point& a) {
                const double x=a.x-(k[0]+.5)*voxel_,y=a.y-(k[1]+.5)*voxel_,z=a.z-(k[2]+.5)*voxel_;
                return x*x+y*y+z*z;
            };
            if(found==cells_.end())cells_.emplace(k,q);
            else if(distance(q)<distance(found->second))found->second=q;
        }
        if(cells_.size()>limit_) {
            std::vector<Key> keys;keys.reserve(cells_.size());
            for(const auto& x:cells_)keys.push_back(x.first);
            const auto less=[](const Key&a,const Key&b) {
                const auto pa=priority(a),pb=priority(b);return pa!=pb?pa<pb:a<b;
            };
            std::nth_element(keys.begin(),keys.begin()+limit_,keys.end(),less);
            for(std::size_t i=limit_;i<keys.size();++i)cells_.erase(keys[i]);
        }
    }
    std::vector<Point> points()const {
        std::vector<Point> result;result.reserve(cells_.size());
        for(const auto& x:cells_)result.push_back(x.second);
        return result;
    }
};
}
