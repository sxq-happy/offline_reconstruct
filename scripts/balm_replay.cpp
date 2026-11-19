// Experimental replay of HKU-MARS BALM 2.0's unmodified right-update
// eigenvalue gradient/Hessian and adaptive voxel association. See
// _deps/BALM-official/LICENSE. This target is separate from the production app.
#include <Eigen/Dense>
#include <Eigen/Geometry>
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>
using uint = unsigned int;
// Only an unused upstream timing function needs this ROS clock surface.
namespace ros {
struct Time {
    static Time now() { return {}; }
    double toSec() const {
        return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
    }
};
}
#include "../_deps/BALM-official/src/benchmark/bavoxel.hpp"

namespace fs = std::filesystem;
using V3 = Eigen::Vector3d;
using M3 = Eigen::Matrix3d;
struct Scan {
    int id{};
    bool locked{};
    int node{};
    IMUST pose;
    std::string csv;
};
struct Record {
    std::uint32_t id;
    float xyz[3];
    std::uint32_t offset;
    float range;
    std::uint32_t flags;
};
static_assert(sizeof(Record) == 28);

struct Stage {
    std::unordered_map<VOXEL_LOC,OCTO_TREE_ROOT*> map;
    VOX_HESS training, validation, test;
    ~Stage() { for(auto& item:map) delete item.second; }
    Stage() = default;
    Stage(const Stage&) = delete;
    Stage& operator=(const Stage&) = delete;
};
std::vector<std::string> split(const std::string& line) {
    std::stringstream stream(line); std::string part; std::vector<std::string> row;
    while(std::getline(stream,part,',')) row.push_back(part);
    return row;
}
double residual(VOX_HESS& terms,const std::vector<IMUST>& poses) {
    double result = 0; terms.evaluate_only_residual(poses,result); return result;
}
std::uint64_t hashCell(const VOXEL_LOC& k) {
    return std::uint64_t(k.x)*73856093ULL ^ std::uint64_t(k.y)*19349663ULL ^ std::uint64_t(k.z)*83492791ULL;
}
void makeStage(Stage& stage, std::vector<pcl::PointCloud<PointType>>& clouds,
               const std::vector<IMUST>& poses, double cell) {
    voxel_size = cell;
    for(int i=0;i<win_size;++i) cut_voxel(stage.map,clouds[i],poses[i],i);
    // Split by 0.8 m physical regions at every level. Finer recuts can never
    // move a validation region into the training set at the next stage.
    for(auto& item:stage.map) {
        const auto& key=item.first;
        const auto parent=[&](std::int64_t v) { return std::int64_t(std::floor((v+.5)*cell/.8)); };
        const auto h=hashCell(VOXEL_LOC(parent(key.x),parent(key.y),parent(key.z)))%5;
        auto& terms=h==0?stage.validation:(h==1?stage.test:stage.training);
        item.second->recut(win_size);
        item.second->tras_opt(terms,win_size);
    }
}
void evaluate(VOX_HESS& terms,const std::vector<IMUST>& poses,
              Eigen::MatrixXd& h,Eigen::VectorXd& g,double& cost) {
    h.resize(6*win_size,6*win_size);g.resize(6*win_size);
    terms.acc_evaluate2(poses,0,int(terms.coeffs.size()),h,g,cost);
}
bool derivativeCheck() {
    win_size=3;
    std::vector<PointCluster> clusters(win_size); PointCluster fixed;
    std::vector<IMUST> poses(win_size);
    for(int i=0;i<win_size;++i) {
        poses[i].R=Exp(V3(.01*i,-.02*i,.005*i));
        poses[i].p=V3(.1*i,-.03*i,.015*i);
        for(int a=0;a<12;++a)for(int b=0;b<12;++b)
            clusters[i].push(V3(.04*a,.04*b,.002*std::sin(a+b+i)));
    }
    VOX_HESS terms;terms.push_voxel(&clusters,&fixed,0,0);
    Eigen::MatrixXd h;Eigen::VectorXd g;double cost;
    evaluate(terms,poses,h,g,cost);
    double maxError=0;
    for(int k=0;k<6*win_size;++k) {
        auto plus=poses,minus=poses;constexpr double e=1e-6;
        if(k%6<3) {
            V3 d=V3::Zero();d[k%6]=e;
            plus[k/6].R*=Exp(d);minus[k/6].R*=Exp(-d);
        } else { plus[k/6].p[k%6-3]+=e;minus[k/6].p[k%6-3]-=e; }
        const double numerical=(residual(terms,plus)-residual(terms,minus))/(2*e);
        maxError=std::max(maxError,std::abs(numerical-g[k]));
    }
    std::cout<<"BALM gradient finite difference maximum error="<<maxError<<std::endl;
    return maxError<1e-6 && h.allFinite() && g.allFinite();
}
double priorCost(const std::vector<IMUST>& poses,const std::vector<IMUST>& original) {
    double cost=0;
    for(int i=1;i<win_size;++i)
        cost+=.000144*((poses[i].p-original[i].p).squaredNorm()/.1/.1+
                      Log(original[i].R.transpose()*poses[i].R).squaredNorm()/.03/.03);
    return cost;
}
void addPrior(const std::vector<IMUST>& poses,const std::vector<IMUST>& original,
              Eigen::MatrixXd& h,Eigen::VectorXd& g) {
    for(int i=1;i<win_size;++i) {
        const V3 angle=Log(original[i].R.transpose()*poses[i].R);
        const M3 j=jr_inv(original[i].R.transpose()*poses[i].R);
        h.block<3,3>(6*i,6*i)+=2*.000144/.03/.03*j.transpose()*j;
        g.segment<3>(6*i)+=2*.000144/.03/.03*j.transpose()*angle;
        h.block<3,3>(6*i+3,6*i+3).diagonal().array()+=2*.000144/.1/.1;
        g.segment<3>(6*i+3)+=2*.000144/.1/.1*(poses[i].p-original[i].p);
    }
}

int main(int argc,char**argv) {
    try {
        std::cout<<std::unitbuf<<std::setprecision(12);
        if(!derivativeCheck())throw std::runtime_error("upstream derivative check failed");
        if(argc==2 && std::string(argv[1])=="--self-test")return 0;
        if(argc<3)throw std::runtime_error("balm_replay AUDIT NEW_OUTPUT [SCANS_PER_NODE=5]");
        const fs::path input=argv[1],output=argv[2];
        if(fs::exists(output))throw std::runtime_error("output already exists");
        const int group=argc>3?std::stoi(argv[3]):5;
        if(group<1 || group>30)throw std::runtime_error("invalid scans per node");
        std::ifstream csv(input/"poses.csv");std::string header,line;std::getline(csv,header);
        std::vector<Scan> scans;std::map<int,std::size_t> byId;
        std::vector<IMUST> original;
        bool moving=false;int movingCount=0;
        while(std::getline(csv,line)) {
            auto row=split(line);if(row.size()!=13)throw std::runtime_error("invalid pose row");
            if(row[3]!="1")continue;
            Scan s;s.id=std::stoi(row[0]);s.locked=row[2]=="1";s.csv=line;
            s.pose.R=Eigen::Quaterniond(std::stod(row[12]),std::stod(row[9]),std::stod(row[10]),std::stod(row[11])).normalized().toRotationMatrix();
            s.pose.p=V3(std::stod(row[6]),std::stod(row[7]),std::stod(row[8]));
            if(s.locked) {
                if(moving)throw std::runtime_error("non-prefix stationary interval");
                if(original.empty())original.push_back(s.pose);
                s.node=0;
            } else {
                if(original.empty())throw std::runtime_error("validated static anchor required");
                moving=true;
                if(movingCount++%group==0)original.push_back(s.pose);
                s.node=int(original.size())-1;
            }
            byId[s.id]=scans.size();scans.push_back(std::move(s));
        }
        win_size=int(original.size());
        if(win_size<3 || win_size>150)throw std::runtime_error("unsupported node count");
        std::vector<pcl::PointCloud<PointType>> clouds(win_size);
        std::ifstream data(input/"observations.bin",std::ios::binary);Record record{};
        if(!data)throw std::runtime_error("cannot read observations");
        // Every third return is used for fitting, with all returns kept in
        // export. Sampling changes neither the final point count nor geometry.
        std::uint64_t total=0;
        while(data.read(reinterpret_cast<char*>(&record),sizeof(record))) {
            if(!byId.count(int(record.id)))throw std::runtime_error("unknown scan id");
            const auto& s=scans[byId.at(int(record.id))];
            if(total++%3)continue;
            const auto& pose=original[s.node];
            V3 q=pose.R.transpose()*(V3(record.xyz[0],record.xyz[1],record.xyz[2])-pose.p);
            PointType p{};p.x=float(q.x());p.y=float(q.y());p.z=float(q.z());clouds[s.node].push_back(p);
        }
        if(!data.eof() || total==0)throw std::runtime_error("invalid observations stream");
        std::cout<<"nodes="<<win_size<<" scans="<<scans.size()<<" returns="<<total<<std::endl;
        auto poses=original;
        Stage baseline; makeStage(baseline,clouds,poses,.8);
        if(baseline.validation.coeffs.size()<30 || baseline.test.coeffs.size()<30)
            throw std::runtime_error("insufficient held-out geometry");
        const double validationBefore=residual(baseline.validation,original);
        const double testBefore=residual(baseline.test,original);
        double bestValidation=validationBefore;
        auto best=original;
        bool accepted=false;
        fs::create_directories(output);
        std::ofstream trials(output/"iterations.csv");
        trials<<"cell,iteration,training_before,training_after,validation_ratio,test_ratio,translation_max,rotation_max\n";
        for(double cell:{.8,.4}) {
            Stage stage;makeStage(stage,clouds,poses,cell);
            std::cout<<"cell="<<cell<<" training_planes="<<stage.training.coeffs.size()<<std::endl;
            double damping=.01;
            for(int iteration=0;iteration<10;++iteration) {
                Eigen::MatrixXd h;Eigen::VectorXd g;double cost;
                evaluate(stage.training,poses,h,g,cost);addPrior(poses,original,h,g);
                const double before=cost+priorCost(poses,original);
                if(!h.allFinite() || !g.allFinite())throw std::runtime_error("non-finite BALM system");
                bool changed=false;
                for(int attempt=0;attempt<7;++attempt) {
                    Eigen::MatrixXd system=h;
                    system.diagonal().array()+=damping*h.diagonal().cwiseAbs().cwiseMax(1e-5).array();
                    // Fix all startup observations through their shared node.
                    system.topRows(6).setZero();system.leftCols(6).setZero();system.topLeftCorner(6,6).setIdentity();
                    Eigen::VectorXd rhs=-g;rhs.head(6).setZero();
                    const Eigen::VectorXd step=system.ldlt().solve(rhs);
                    if(!step.allFinite()){damping*=10;continue;}
                    auto trial=poses;bool bounded=true;double mt=0,mr=0;
                    for(int i=1;i<win_size;++i) {
                        trial[i].R*=Exp(V3(step.segment<3>(6*i)));
                        trial[i].p+=step.segment<3>(6*i+3);
                        mt=std::max(mt,(trial[i].p-original[i].p).norm());
                        mr=std::max(mr,Log(original[i].R.transpose()*trial[i].R).norm());
                        bounded&=mt<=.15 && mr<=.035;
                    }
                    const double after=bounded?residual(stage.training,trial)+priorCost(trial,original):1e100;
                    if(after>=before){damping*=5;continue;}
                    poses=std::move(trial);damping=std::max(1e-7,damping/3);changed=true;
                    const double v=residual(baseline.validation,poses),t=residual(baseline.test,poses);
                    trials<<cell<<','<<iteration<<','<<before<<','<<after<<','<<v/validationBefore<<','<<t/testBefore<<','<<mt<<','<<mr<<'\n';
                    std::cout<<"iteration="<<iteration<<" train="<<before<<" -> "<<after<<" validation="<<v/validationBefore<<" test="<<t/testBefore<<" max_translation="<<mt<<std::endl;
                    // Only validation selects the candidate; test never does.
                    if(v<bestValidation){bestValidation=v;best=poses;}
                    break;
                }
                if(!changed)break;
            }
        }
        accepted=bestValidation<validationBefore*.98;
        if(!accepted)best=original;
        const double testAfter=residual(baseline.test,best);
        std::ofstream report(output/"report.json");report<<std::setprecision(17);
        report<<"{\"experimental_only\":true,\"accepted_by_validation\":"<<(accepted?"true":"false")
              <<",\"nodes\":"<<win_size<<",\"scans\":"<<scans.size()<<",\"raw_returns\":"<<total
              <<",\"validation_variance_ratio\":"<<bestValidation/validationBefore
              <<",\"independent_test_variance_ratio\":"<<testAfter/testBefore<<"}\n";
        std::ofstream corrected(output/"observations.bin",std::ios::binary);
        data.clear();data.seekg(0);
        while(data.read(reinterpret_cast<char*>(&record),sizeof(record))) {
            const int node=scans[byId.at(int(record.id))].node;
            const V3 q=original[node].R.transpose()*(V3(record.xyz[0],record.xyz[1],record.xyz[2])-original[node].p);
            const V3 p=best[node].R*q+best[node].p;
            for(int k=0;k<3;++k)record.xyz[k]=float(p[k]);
            corrected.write(reinterpret_cast<const char*>(&record),sizeof(record));
        }
        std::ofstream updated(output/"poses.csv");updated<<std::setprecision(17)<<header<<'\n';
        for(const auto& s:scans) {
            const auto d=best[s.node].R*original[s.node].R.transpose();
            const auto t=(best[s.node].p-d*original[s.node].p).eval();
            const Eigen::Quaterniond q(d*s.pose.R);
            const V3 p=d*s.pose.p+t;auto row=split(s.csv);
            for(int k=0;k<6;++k)updated<<row[k]<<',';
            updated<<p.x()<<','<<p.y()<<','<<p.z()<<','<<q.x()<<','<<q.y()<<','<<q.z()<<','<<q.w()<<'\n';
        }
        if(!corrected || !updated || !report || !trials)throw std::runtime_error("output write failed");
        std::cout<<"accepted="<<accepted<<" independent_test_variance_ratio="<<testAfter/testBefore<<std::endl;
        return 0;
    }catch(const std::exception& e){std::cerr<<e.what()<<std::endl;return 1;}
}
