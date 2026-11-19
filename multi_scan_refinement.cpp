#include "multi_scan_refinement.h"
#include <Eigen/Cholesky>
#include <Eigen/Eigenvalues>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <map>
#include <unordered_map>

namespace offline_joint {
namespace {
using V3=Eigen::Vector3d;
using M3=Eigen::Matrix3d;
using M4=Eigen::Matrix4d;
using V6=Eigen::Matrix<double,6,1>;
using M6=Eigen::Matrix<double,6,6>;
using Key=std::array<std::int64_t,3>;
struct Hash {
    std::size_t operator()(const Key& k) const {
        std::uint64_t h=1469598103934665603ULL;
        for(auto v:k) {h^=static_cast<std::uint64_t>(v);h*=1099511628211ULL;}
        return static_cast<std::size_t>(h);
    }
};
Key key(const V3& p,double size) {
    return {static_cast<std::int64_t>(std::floor(p.x()/size)),
            static_cast<std::int64_t>(std::floor(p.y()/size)),
            static_cast<std::int64_t>(std::floor(p.z()/size))};
}
M3 skew(const V3& p) {
    M3 a;a<<0,-p.z(),p.y(),p.z(),0,-p.x(),-p.y(),p.x(),0;return a;
}
M3 exp(const V3& v) {
    return v.norm()<1e-12 ? M3::Identity().eval() :
        Eigen::AngleAxisd(v.norm(),v.normalized()).toRotationMatrix();
}
V6 difference(const M4& a,const M4& b) {
    V6 x;
    const Eigen::AngleAxisd rotation(a.block<3,3>(0,0)*b.block<3,3>(0,0).transpose());
    x.head<3>()=rotation.angle()*rotation.axis();
    x.tail<3>()=a.block<3,1>(0,3)-b.block<3,1>(0,3);
    return x;
}
M4 updated(const M4& p,const V6& x) {
    M4 result=p;
    // Rotation is around the sensor origin; translation is in the window frame.
    result.block<3,3>(0,0)=exp(x.head<3>())*p.block<3,3>(0,0);
    result.block<3,1>(0,3)+=x.tail<3>();
    return result;
}
V3 transformed(const M4& p,const Eigen::Vector3f& x) {
    return p.block<3,3>(0,0)*x.cast<double>()+p.block<3,1>(0,3);
}
struct Observation {int frame{};Eigen::Vector3f local;};
struct Cell {std::vector<Observation> points;};
struct Plane {V3 center,normal,u,v;double variance{};};
bool fit(const std::vector<V3>& p,Plane& plane,double sigma,bool associationGate=true) {
    if(p.size()<12) return false;
    plane.center.setZero();
    for(const auto& x:p) plane.center+=x;
    plane.center/=static_cast<double>(p.size());
    M3 covariance=M3::Zero();
    for(const auto& x:p) {const V3 d=x-plane.center;covariance.noalias()+=d*d.transpose();}
    covariance/=static_cast<double>(p.size());
    Eigen::SelfAdjointEigenSolver<M3> eig(covariance);
    if(eig.info()!=Eigen::Success || !eig.eigenvalues().allFinite()) return false;
    const auto values=eig.eigenvalues();
    // A patch must be a sheet, not a line, crease, tube or unresolved double surface.
    if(values[1]<.00008 || values[1]<.02*values[2]) return false;
    if(associationGate && (values[0]>.04*values[1] || values[0]>sigma*sigma)) return false;
    plane.normal=eig.eigenvectors().col(0);
    plane.u=eig.eigenvectors().col(1);plane.v=eig.eigenvectors().col(2);
    plane.variance=values[0];
    return true;
}
struct Validation {
    Observation source;
    std::vector<Observation> target; // Other frames only; associations frozen before solving.
    double before{};
};
double squaredResidual(const Validation& factor,const std::vector<M4>& poses,double sigma,
                       bool associationGate=true) {
    std::vector<V3> target;target.reserve(factor.target.size());
    for(const auto& o:factor.target) target.push_back(transformed(poses[o.frame],o.local));
    Plane p;if(!fit(target,p,sigma,associationGate)) return std::numeric_limits<double>::infinity();
    return std::pow(p.normal.dot(transformed(poses[factor.source.frame],factor.source.local)-p.center),2);
}
}

Report refine(std::vector<Frame>& frames,const Config& config) {
    Report report;
    if(frames.size()<5 || !(config.cell_size>0) || !(config.measurement_sigma>0) ||
       config.iterations<=0 || config.max_points_per_frame<100 ||
       !(config.position_prior_sigma>0) || !(config.rotation_prior_sigma>0) ||
       !(config.relative_position_sigma>0) || !(config.relative_rotation_sigma>0)) return report;
    const std::size_t count=frames.size();
    const M4 anchor=frames.front().pose;
    if(!anchor.allFinite()) return report;
    std::vector<M4> original,poses;
    std::vector<int> variable(count,-1);
    int variables=0;
    for(std::size_t i=0;i<count;++i) {
        if(!frames[i].pose.allFinite()) return report;
        original.push_back(anchor.inverse()*frames[i].pose);
        if(!frames[i].fixed && i>0 && i+1<count) variable[i]=variables++;
    }
    if(!variables) return report;
    poses=original;
    std::unordered_map<Key,Cell,Hash> buckets;
    // Select complete world-space cells for validation. Their returns from
    // every frame are excluded from optimization, including plane estimation.
    // A scan-local hash would split the same physical patch differently when
    // the sensor rotates, leaving validation on the very surfaces being fit.
    for(std::size_t frame=0;frame<count;++frame) {
        std::map<Key,Eigen::Vector3f> sampled;
        for(const auto& p:frames[frame].points) {
            if(!p.allFinite()) continue;
            const auto k=key(p.cast<double>(),.04);
            auto it=sampled.find(k);
            const V3 center((k[0]+.5)*.04,(k[1]+.5)*.04,(k[2]+.5)*.04);
            if(it==sampled.end()) sampled.emplace(k,p);
            else if((p.cast<double>()-center).squaredNorm()<
                    (it->second.cast<double>()-center).squaredNorm()) it->second=p;
        }
        const std::size_t stride=std::max<std::size_t>(1,
            (sampled.size()+config.max_points_per_frame-1)/config.max_points_per_frame);
        std::size_t index=0;
        for(const auto& item:sampled) {
            if(index++%stride) continue;
            Observation o{static_cast<int>(frame),item.second};
            const V3 world=transformed(original[frame],o.local);
            buckets[key(world,config.cell_size)].points.push_back(o);
        }
    }
    std::vector<Cell> cells;
    std::vector<Cell> validationCells;
    std::vector<Key> ordered;
    for(const auto& b:buckets) ordered.push_back(b.first);
    std::sort(ordered.begin(),ordered.end());
    for(const auto& k:ordered) {
        Cell cell;
        // Bound a scan's contribution to a patch so a dense stationary frame
        // cannot dominate the shared plane or its associated pose information.
        std::vector<int> perFrame(count,0);
        for(const auto& o:buckets[k].points) if(perFrame[o.frame]++<16) cell.points.push_back(o);
        std::size_t supported=0;
        for(int n:perFrame) supported+=n>=3;
        if(supported<3) continue;
        std::vector<V3> points;
        for(const auto& o:cell.points) points.push_back(transformed(original[o.frame],o.local));
        Plane p;if(!fit(points,p,config.measurement_sigma)) continue;
        if(Hash{}(k)%5==0) validationCells.push_back(std::move(cell));
        else cells.push_back(std::move(cell));
    }
    report.planes=cells.size();
    report.validation_planes=validationCells.size();
    if(cells.size()<20 || validationCells.size()<8) return report;
    std::vector<Validation> validation;
    for(const auto& cell:validationCells) {
        std::vector<int> sourcesPerFrame(count,0);
        for(const auto& source:cell.points) {
            if(variable[source.frame]<0 || sourcesPerFrame[source.frame]++>=3) continue;
            Validation v;v.source=source;
            std::vector<int> perFrame(count,0);
            for(const auto& target:cell.points)
                if(target.frame!=source.frame) {v.target.push_back(target);++perFrame[target.frame];}
            if(std::count_if(perFrame.begin(),perFrame.end(),[](int n){return n>=3;})<2) continue;
            v.before=squaredResidual(v,original,config.measurement_sigma);
            if(!std::isfinite(v.before) || v.before>.035*.035) continue;
            validation.push_back(std::move(v));
        }
    }
    report.validation_points=validation.size();
    if(validation.size()<200) return report;
    const int dim=variables*6;
    auto priors=[&](const std::vector<M4>& trial,Eigen::MatrixXd* H,Eigen::VectorXd* g) {
        double cost=0;
        V6 information;
        information.head<3>().setConstant(1/std::pow(config.rotation_prior_sigma,2));
        information.tail<3>().setConstant(1/std::pow(config.position_prior_sigma,2));
        V6 relative;
        relative.head<3>().setConstant(1/std::pow(config.relative_rotation_sigma,2));
        relative.tail<3>().setConstant(1/std::pow(config.relative_position_sigma,2));
        std::vector<V6> delta;
        for(std::size_t i=0;i<count;++i) {
            delta.push_back(difference(trial[i],original[i]));
            cost+=(delta.back().array().square()*information.array()).sum();
            if(H && variable[i]>=0) {
                H->block<6,6>(variable[i]*6,variable[i]*6)+=information.asDiagonal();
                g->segment<6>(variable[i]*6)+=information.cwiseProduct(delta.back());
            }
        }
        for(std::size_t i=1;i<count;++i) {
            const V6 r=delta[i]-delta[i-1];
            cost+=(r.array().square()*relative.array()).sum();
            if(!H) continue;
            const int a=variable[i],b=variable[i-1];
            if(a>=0) {
                H->block<6,6>(a*6,a*6)+=relative.asDiagonal();
                g->segment<6>(a*6)+=relative.cwiseProduct(r);
            }
            if(b>=0) {
                H->block<6,6>(b*6,b*6)+=relative.asDiagonal();
                g->segment<6>(b*6)-=relative.cwiseProduct(r);
            }
            if(a>=0 && b>=0) {
                H->block<6,6>(a*6,b*6)-=relative.asDiagonal();
                H->block<6,6>(b*6,a*6)-=relative.asDiagonal();
            }
        }
        return cost;
    };
    // Compare the same observations throughout the solve. Reapplying the
    // initial planarity gate after moving poses can silently remove hard
    // patches and make a worse trajectory appear to have a lower objective.
    // Huber weights below are IRLS weights for this explicit Huber objective.
    const auto objective=[&](const std::vector<M4>& trial) {
        double cost=priors(trial,nullptr,nullptr);
        for(const auto& cell:cells) {
            std::vector<V3> points;
            for(const auto& o:cell.points) points.push_back(transformed(trial[o.frame],o.local));
            Plane plane;
            if(!fit(points,plane,config.measurement_sigma,false))
                return std::numeric_limits<double>::infinity();
            for(const auto& point:points) {
                const double r=std::abs(plane.normal.dot(point-plane.center));
                cost+=(r<=.015 ? r*r : .030*r-.015*.015)/
                      std::pow(config.measurement_sigma,2);
            }
        }
        return cost;
    };
    report.objective_before=objective(poses);
    report.objective_after=report.objective_before;
    if(!std::isfinite(report.objective_before)) {report.reason="invalid_objective";return report;}
    for(int iteration=0;iteration<config.iterations;++iteration) {
        Eigen::MatrixXd H=Eigen::MatrixXd::Zero(dim,dim);
        Eigen::VectorXd g=Eigen::VectorXd::Zero(dim);
        std::vector<M3> translationInformation(count,M3::Zero());
        std::vector<M3> rotationInformation(count,M3::Zero());
        priors(poses,&H,&g);
        std::size_t usable=0;
        for(const auto& cell:cells) {
            std::vector<V3> points;
            for(const auto& o:cell.points) points.push_back(transformed(poses[o.frame],o.local));
            Plane plane;if(!fit(points,plane,config.measurement_sigma,false)) {
                report.reason="degenerate_fixed_patch";return report;
            }
            ++usable;
            M3 planeH=M3::Zero();V3 planeG=V3::Zero();
            Eigen::MatrixXd cross=Eigen::MatrixXd::Zero(dim,3);
            for(std::size_t j=0;j<cell.points.size();++j) {
                const auto& o=cell.points[j];const V3& p=points[j];
                const double residual=plane.normal.dot(p-plane.center);
                const double robust=std::abs(residual)<=.015 ? 1. : .015/std::abs(residual);
                const double weight=robust/std::pow(config.measurement_sigma,2);
                const V3 centered=p-plane.center;
                const V3 Jplane(centered.dot(plane.u),centered.dot(plane.v),1.);
                planeH.noalias()+=weight*Jplane*Jplane.transpose();
                planeG.noalias()+=weight*Jplane*residual;
                const int id=variable[o.frame];
                if(id<0) continue;
                V6 J;
                J.head<3>()=skew(p-poses[o.frame].block<3,1>(0,3))*plane.normal;
                J.tail<3>()=plane.normal;
                translationInformation[o.frame].noalias()+=J.tail<3>()*J.tail<3>().transpose();
                rotationInformation[o.frame].noalias()+=J.head<3>()*J.head<3>().transpose();
                H.block<6,6>(id*6,id*6).noalias()+=weight*J*J.transpose();
                g.segment<6>(id*6).noalias()+=weight*J*residual;
                cross.block(id*6,0,6,3).noalias()+=weight*J*Jplane.transpose();
            }
            planeH.diagonal().array()+=1e-8;
            const Eigen::LDLT<M3> schur(planeH);
            if(schur.info()!=Eigen::Success || !schur.isPositive()) return report;
            H.noalias()-=cross*schur.solve(cross.transpose());
            g.noalias()-=cross*schur.solve(planeG);
        }
        if(usable<20) return report;
        H=(.5*(H+H.transpose())).eval();H.diagonal().array()+=1e-6;
        const Eigen::LDLT<Eigen::MatrixXd> solver(H);
        if(solver.info()!=Eigen::Success || !solver.isPositive()) return report;
        Eigen::VectorXd step=solver.solve(-g);
        if(!step.allFinite()) return report;
        // Priors alone must not turn a numerically tilted wall patch into an
        // observable tangential translation or a rotation about its normal.
        // Project only the measurement-supported directions; retain the
        // original odometry component in every weak direction.
        const auto observable=[](const M3& information) {
            Eigen::SelfAdjointEigenSolver<M3> eig(information);
            M3 projection=M3::Zero();
            if(eig.info()!=Eigen::Success) return projection;
            const double gate=std::max(1e-8,eig.eigenvalues().maxCoeff()*.01);
            for(int axis=0;axis<3;++axis) if(eig.eigenvalues()[axis]>gate)
                projection.noalias()+=eig.eigenvectors().col(axis)*eig.eigenvectors().col(axis).transpose();
            return projection;
        };
        for(std::size_t i=0;i<count;++i) if(variable[i]>=0) {
            const int offset=variable[i]*6;
            step.segment<3>(offset)=observable(rotationInformation[i])*step.segment<3>(offset).eval();
            step.segment<3>(offset+3)=observable(translationInformation[i])*step.segment<3>(offset+3).eval();
        }
        double scale=1;
        for(int id:variable) if(id>=0) {
            scale=std::min(scale,.008/std::max(.008,step.segment<3>(id*6+3).norm()));
            scale=std::min(scale,.002/std::max(.002,step.segment<3>(id*6).norm()));
        }
        bool descending=false;
        for(int backtrack=0;backtrack<10;++backtrack) {
            auto trial=poses;
            for(std::size_t i=0;i<count;++i) if(variable[i]>=0)
                trial[i]=updated(poses[i],scale*step.segment<6>(variable[i]*6));
            const double cost=objective(trial);
            if(std::isfinite(cost) && cost<report.objective_after) {
                poses=std::move(trial);report.objective_after=cost;
                ++report.iterations;descending=true;break;
            }
            scale*=.5;
        }
        if(!descending) break;
        if(step.norm()*scale<1e-5) break;
    }
    // Treat the complete window as one transaction. If the unconstrained step
    // sacrifices a frame or continuity, reduce the complete correction rather
    // than clipping individual poses (which would introduce discontinuities).
    const auto solved=poses;
    bool passed=false;
    for(double trust=1.;trust>=.0625;trust*=.5) {
        if(trust<1.) for(std::size_t i=0;i<count;++i)
            poses[i]=updated(original[i],trust*difference(solved[i],original[i]));
        double before=0,after=0;
        std::vector<double> frameBefore(count,0),frameAfter(count,0);
        std::vector<std::size_t> frameCount(count,0);
        bool finite=true;
        for(const auto& v:validation) {
            const double value=squaredResidual(v,poses,config.measurement_sigma,false);
            if(!std::isfinite(value)) {finite=false;break;}
            before+=v.before;after+=value;
            frameBefore[v.source.frame]+=v.before;frameAfter[v.source.frame]+=value;
            ++frameCount[v.source.frame];
        }
        if(!finite) {report.reason="invalid_validation";continue;}
        report.validation_before=std::sqrt(before/validation.size());
        report.validation_after=std::sqrt(after/validation.size());
        report.max_translation=0;report.max_rotation=0;
        bool bounded=true;
        for(std::size_t i=0;i<count;++i) {
            const V6 delta=difference(poses[i],original[i]);
            report.max_translation=std::max(report.max_translation,delta.tail<3>().norm());
            report.max_rotation=std::max(report.max_rotation,delta.head<3>().norm());
            if(delta.tail<3>().norm()>config.max_translation || delta.head<3>().norm()>config.max_rotation) {
                report.reason="pose_bound";bounded=false;break;
            }
            if(frameCount[i]>=30 && frameAfter[i]>frameBefore[i]*1.05+frameCount[i]*1e-7) {
                report.reason="frame_validation_regressed";bounded=false;break;
            }
            if(i>0) {
                const V6 previous=difference(poses[i-1],original[i-1]);
                if((delta.tail<3>()-previous.tail<3>()).norm()>.008 ||
                   (delta.head<3>()-previous.head<3>()).norm()>.003) {
                    report.reason="continuity_bound";bounded=false;break;
                }
            }
        }
        if(!bounded) continue;
        const double cost=objective(poses);
        if(!(after<before*.995) || !(cost<report.objective_before)) {
            report.reason="no_validation_gain";continue;
        }
        report.objective_after=cost;passed=true;break;
    }
    if(!passed) return report;
    for(std::size_t i=0;i<count;++i) if(variable[i]>=0) frames[i].pose=anchor*poses[i];
    report.accepted=true;
    report.reason="accepted";
    return report;
}
}
