#include "segment_color.h"
#include <Eigen/Dense>
#include <pcl/kdtree/kdtree_flann.h>
#include <pcl/point_cloud.h>
#include <pcl/point_types.h>
#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <unordered_map>
#include <vector>

namespace offline_segment {
namespace {
using V = Eigen::Vector3d;
using Cloud = pcl::PointCloud<pcl::PointXYZ>;
struct Key {
    std::int64_t x{}, y{}, z{};
    bool operator==(const Key& k) const { return x == k.x && y == k.y && z == k.z; }
    bool operator<(const Key& k) const {
        if(x != k.x) return x < k.x;
        if(y != k.y) return y < k.y;
        return z < k.z;
    }
};
struct Hash {
    std::size_t operator()(const Key& k) const {
        std::uint64_t h = static_cast<std::uint64_t>(k.x) * 0x9e3779b185ebca87ULL;
        h ^= static_cast<std::uint64_t>(k.y) + (h<<6) + (h>>2);
        h ^= static_cast<std::uint64_t>(k.z) + (h<<6) + (h>>2);
        return static_cast<std::size_t>(h);
    }
};
Key key(const V& p, double voxel) {
    return {static_cast<std::int64_t>(std::floor(p.x()/voxel)),
            static_cast<std::int64_t>(std::floor(p.y()/voxel)),
            static_cast<std::int64_t>(std::floor(p.z()/voxel))};
}
struct Cell { V sum{V::Zero()}; std::uint64_t count{}; };
struct Seed { Key key; V p{V::Zero()}, normal{V::Zero()}; bool reliable{}; std::uint32_t label{}; };
std::array<float,3> palette(std::uint32_t label) {
    // One restrained, constant colour per geometric region. Do not encode
    // position within a surface: doing so paints diagonal rainbow stripes.
    constexpr std::array<std::array<float,3>,12> colors{{
        {134,185,215}, {228,186,131}, {146,198,180}, {198,165,204},
        {225,162,155}, {172,189,140}, {154,172,209}, {217,193,157},
        {138,193,198}, {201,171,181}, {190,196,140}, {176,173,205}
    }};
    return colors[(label-1) % colors.size()];
}
}

std::array<float,3> spatialColor(float,float,float) {
    return {142,177,197};
}

class Model::Impl {
public:
    explicit Impl(Config c):config(c), voxel(c.voxel) {
        if(!std::isfinite(voxel) || voxel<=0 || config.maxModelCells<32 ||
           config.normalRadius<=0 || config.connectionRadius<=0 || config.planeDistance<=0 ||
           config.normalAngleDeg<=0 || config.normalAngleDeg>=90 || config.minRegionCells<3)
            throw std::invalid_argument("invalid geometric colour configuration");
    }
    Config config;
    double voxel;
    Stats statistics;
    bool finished{};
    std::unordered_map<Key,Cell,Hash> cells;
    std::unordered_map<Key,std::size_t,Hash> lookup;
    std::vector<Seed> seeds;
    Cloud::Ptr cloud{new Cloud};
    pcl::KdTreeFLANN<pcl::PointXYZ> tree;

    void compact() {
        // Only the colour model is coarsened. Final coordinates and point
        // count retain the reconstruction's selected output resolution.
        voxel *= 2;
        std::unordered_map<Key,Cell,Hash> reduced;
        reduced.reserve(cells.size());
        for(const auto& item:cells) {
            const auto& c=item.second;
            auto& out=reduced[key(c.sum/static_cast<double>(c.count),voxel)];
            out.sum+=c.sum; out.count+=c.count;
        }
        cells.swap(reduced);
    }
    void add(float x,float y,float z) {
        if(finished) throw std::logic_error("cannot extend a finalized colour model");
        const V p(x,y,z); if(!p.allFinite()) return;
        ++statistics.inputPoints;
        auto& c=cells[key(p,voxel)]; c.sum+=p; ++c.count;
        while(cells.size()>config.maxModelCells) compact();
    }
    void finish() {
        if(finished) return;
        finished=true;
        seeds.reserve(cells.size());
        for(const auto& item:cells) {
            Seed s; s.key=item.first; s.p=item.second.sum/static_cast<double>(item.second.count);
            seeds.push_back(s);
        }
        cells.clear(); cells.rehash(0);
        std::sort(seeds.begin(),seeds.end(),[](const Seed&a,const Seed&b){return a.key<b.key;});
        statistics.modelCells=seeds.size(); statistics.effectiveVoxel=voxel;
        if(seeds.empty()) return;
        cloud->reserve(seeds.size()); lookup.reserve(seeds.size());
        for(std::size_t i=0;i<seeds.size();++i) {
            const V& p=seeds[i].p;
            cloud->push_back(pcl::PointXYZ(float(p.x()),float(p.y()),float(p.z())));
            lookup.emplace(seeds[i].key,i);
        }
        tree.setInputCloud(cloud);
        const double radius=std::max(config.normalRadius,voxel*3.0);
        // A short local neighbourhood reduces mixing across corners. The
        // robust anchored fit below handles two close parallel surfaces.
        const double gate=config.planeDistance*.65;
        std::vector<int> ids; std::vector<float> distances;
        for(std::size_t i=0;i<seeds.size();++i) {
            ids.clear(); distances.clear();
            tree.radiusSearch((*cloud)[i],radius,ids,distances,40);
            if(ids.size()<7) continue;
            const V anchor=seeds[i].p;
            V best=V::Zero(); std::size_t bestCount=0;
            double bestError=std::numeric_limits<double>::infinity();
            auto score=[&](V normal) {
                if(normal.norm()<1e-8) return;
                normal.normalize(); std::size_t count=0; double error=0;
                for(int j:ids) {
                    const double r=std::abs(normal.dot(seeds[j].p-anchor));
                    if(r<gate) {++count;error+=r;}
                }
                if(count>bestCount || (count==bestCount && error<bestError)) {
                    bestCount=count;bestError=error;best=normal;
                }
            };
            // Deterministic candidate planes through the query. No random
            // state or input-file ordering can alter a completed model.
            for(std::size_t trial=0;trial<24;++trial) {
                const auto a=(trial*7+1)%ids.size(), b=(trial*13+5)%ids.size();
                score((seeds[ids[a]].p-anchor).cross(seeds[ids[b]].p-anchor));
            }
            if(bestCount<7 || bestCount*100<ids.size()*40) continue;
            V mean=V::Zero();std::size_t count=0;
            for(int j:ids) if(std::abs(best.dot(seeds[j].p-anchor))<gate) {mean+=seeds[j].p;++count;}
            mean/=static_cast<double>(count);
            Eigen::Matrix3d cov=Eigen::Matrix3d::Zero();
            for(int j:ids) if(std::abs(best.dot(seeds[j].p-anchor))<gate) {
                const V d=seeds[j].p-mean;cov.noalias()+=d*d.transpose();
            }
            Eigen::SelfAdjointEigenSolver<Eigen::Matrix3d> es(cov/static_cast<double>(count));
            if(es.info()!=Eigen::Success || es.eigenvalues()[1]<voxel*voxel*.08 ||
               es.eigenvalues()[0]>.12*es.eigenvalues()[1]) continue;
            best=es.eigenvectors().col(0);
            if(std::abs(best.dot(anchor-mean))>gate) continue;
            seeds[i].normal=best;seeds[i].reliable=true;++statistics.reliableNormals;
        }
        const double connection=std::max(config.connectionRadius,voxel*2.1);
        const double cosine=std::cos(config.normalAngleDeg*3.14159265358979323846/180.);
        std::vector<bool> visited(seeds.size(),false);
        std::vector<std::size_t> queue;
        for(std::size_t root=0;root<seeds.size();++root) {
            if(visited[root] || !seeds[root].reliable) continue;
            queue.clear();queue.push_back(root);visited[root]=true;
            for(std::size_t at=0;at<queue.size();++at) {
                const auto from=queue[at];const auto& a=seeds[from];
                ids.clear();distances.clear();tree.radiusSearch((*cloud)[from],connection,ids,distances,40);
                for(int raw:ids) {
                    const auto j=static_cast<std::size_t>(raw);const auto& b=seeds[j];
                    if(visited[j] || !b.reliable || std::abs(a.normal.dot(b.normal))<cosine) continue;
                    const V delta=b.p-a.p;
                    if(std::abs(a.normal.dot(delta))>config.planeDistance ||
                       std::abs(b.normal.dot(delta))>config.planeDistance) continue;
                    visited[j]=true;queue.push_back(j);
                }
            }
            if(queue.size()<config.minRegionCells) continue;
            const auto id=static_cast<std::uint32_t>(++statistics.regions);
            for(auto j:queue) seeds[j].label=id;
            statistics.assignedCells+=queue.size();
        }
    }
    std::uint32_t label(float x,float y,float z) const {
        if(!finished) throw std::logic_error("colour model has not been finalized");
        const V p(x,y,z); if(!p.allFinite() || seeds.empty()) return 0;
        const auto found=lookup.find(key(p,voxel));
        if(found!=lookup.end()) {
            const auto& s=seeds[found->second];
            if(s.label && std::abs(s.normal.dot(p-s.p))<=config.planeDistance) return s.label;
        }
        std::vector<int> ids(8);std::vector<float> distances(8);
        const int count=tree.nearestKSearch(pcl::PointXYZ(x,y,z),8,ids,distances);
        const double reach=std::max(config.connectionRadius,voxel*2.1);
        double best=std::numeric_limits<double>::infinity();std::uint32_t id=0;
        for(int k=0;k<count;++k) {
            const auto& s=seeds[ids[k]];
            if(!s.label || distances[k]>reach*reach) continue;
            const double residual=std::abs(s.normal.dot(p-s.p));
            if(residual>config.planeDistance) continue;
            const double score=distances[k]+4*residual*residual;
            if(score<best){best=score;id=s.label;}
        }
        return id;
    }
};
Model::Model(Config c):impl_(new Impl(c)){}
Model::~Model()=default;
void Model::add(float x,float y,float z){impl_->add(x,y,z);}
void Model::finish(){impl_->finish();}
std::array<float,3> Model::color(float x,float y,float z)const{
    const auto id=label(x,y,z);
    return id ? palette(id) : spatialColor(x,y,z);
}
std::uint32_t Model::label(float x,float y,float z)const{return impl_->label(x,y,z);}
const Stats& Model::stats()const{return impl_->statistics;}
} // namespace offline_segment
