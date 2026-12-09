#include "../src/surface_fusion.h"
#include <Eigen/Dense>
#include <algorithm>
#include <cmath>
#include <iostream>
#include <fstream>
#include <iomanip>
#include <numeric>
#include <random>

int main(int argc,char** argv) {
    using Point=offline_surface::Point;
    using V=Eigen::Vector3d;
    int failures=0;
    auto check=[&](bool ok,const char* message){std::cout<<(ok?"PASS: ":"FAIL: ")<<message<<std::endl;if(!ok)++failures;};
    const Eigen::Matrix3d rotation=(Eigen::AngleAxisd(.37,V::UnitX())*Eigen::AngleAxisd(.61,V::UnitZ())).toRotationMatrix();
    const V translation(.013,.027,.019);
    auto make=[&](const V& local,const V& view,float weight=1.f) {
        const V p=rotation*local+translation,v=rotation*view;
        Point result;result.x=float(p.x());result.y=float(p.y());result.z=float(p.z());
        result.r=20;result.g=100;result.b=220;result.weight=weight;result.count=4;
        result.vx=float(v.x());result.vy=float(v.y());result.vz=float(v.z());
        result.sourceImage=7;result.intensity=0;
        return result;
    };
    auto local=[&](const Point& p)->V {return rotation.transpose()*(V(p.x,p.y,p.z)-translation);};
    offline_surface::Config config;config.reconstructSurface=true;
    config.reconstructionWideSupport=argc>2&&std::string(argv[2])=="wide";
    config.reconstructionLayers=argc>2&&(std::string(argv[2])=="layers"||std::string(argv[2])=="features");
    config.reconstructionDetails=argc>2&&(std::string(argv[2])=="details"||config.reconstructionLayers);
    config.reconstructionCorners=argc>2&&(std::string(argv[2])=="corners"||std::string(argv[2])=="features");
    config.reconstructionFineGuard=argc>2&&(std::string(argv[2])=="guarded"||config.reconstructionCorners||config.reconstructionDetails);
    config.reconstructionMultiscale=argc>2&&(std::string(argv[2])=="multiscale"||config.reconstructionFineGuard);
    if(config.reconstructionMultiscale)config.reconstructionWideSupport=true;
    offline_surface::Stats stats;
    std::mt19937 random(42);std::normal_distribution<double> noise(0,.004);
    std::vector<Point> points;std::vector<int> core;
    // Two passes on a known plane: grazing observations have biased range and
    // lower normal precision; reliable observations must determine the sheet.
    for(int pass=0;pass<2;++pass)for(int x=-42;x<=42;++x)for(int y=-42;y<=42;++y) {
        const V p(x*.009,y*.009,noise(random)+(pass?.020:0));
        points.push_back(make(p,pass?V(.95,0,.31225):V(0,0,1)));
        if(std::abs(x)<24&&std::abs(y)<24)core.push_back(int(points.size()-1));
    }
    auto output=offline_surface::fuse(points,core,config,stats);
    double before=0,after=0,bias=0,tangent=0;
    for(std::size_t i=0;i<output.size();++i) {
        const V a=local(points[core[i]]),b=local(output[i]);
        before+=a.z()*a.z();after+=b.z()*b.z();bias+=b.z();tangent=std::max(tangent,(a-b).head<2>().norm());
        check(output[i].sourceImage==7&&output[i].intensity==0&&output[i].r==20&&output[i].b==220,"surface reconstruction preserves measurement attributes");
        // One attribute check is enough; avoid thousands of redundant lines.
        if(i==0)break;
    }
    before=after=bias=tangent=0;
    for(std::size_t i=0;i<output.size();++i) {
        const V a=local(points[core[i]]),b=local(output[i]);
        before+=a.z()*a.z();after+=b.z()*b.z();bias+=b.z();tangent=std::max(tangent,(a-b).head<2>().norm());
    }
    std::cout<<"biased revisit plane RMS="<<std::sqrt(before/core.size())<<" -> "<<std::sqrt(after/core.size())
             <<" bias="<<bias/core.size()<<" corrected="<<stats.corrected<<std::endl;
    check(output.size()==core.size()&&after<before*.3&&std::abs(bias/core.size())<.004&&tangent<.002,
          "repeated plane gets thinner using reliable incidence without tangential averaging");
    if(config.reconstructionDetails)check(std::sqrt(after/core.size())<.003,
          "biased same-side revisit remains below 3 mm truth RMS");
    if(config.reconstructionLayers)check(stats.layerCorrected==0,
          "same-side biased revisit is not reconstructed as two physical faces");
    // Two actual sheets with a 40 mm separation must not become one.
    points.clear();core.clear();
    for(int side=0;side<2;++side)for(int x=-35;x<=35;++x)for(int y=-35;y<=35;++y) {
        points.push_back(make(V(x*.01,y*.01,side*.04),V(0,0,side?-1:1)));
        if(std::abs(x)<20&&std::abs(y)<20)core.push_back(int(points.size()-1));
    }
    output=offline_surface::fuse(points,core,config,stats);double maxError=0;
    for(std::size_t i=0;i<output.size();++i)maxError=std::max(maxError,std::abs(local(output[i]).z()-local(points[core[i]]).z()));
    check(output.size()==core.size()&&maxError<.002,"40 mm double sheet remains two surfaces");
    // A rotated right-angle corner must not be represented as a quadratic arc.
    points.clear();core.clear();std::vector<int> face;
    for(int side=0;side<2;++side)for(int y=-35;y<=35;++y)for(int x=0;x<=40;++x) {
        points.push_back(make(side?V(0,y*.009,x*.009):V(x*.009,y*.009,0),side?V(1,0,0):V(0,0,1)));
        if(x<12&&std::abs(y)<22){core.push_back(int(points.size()-1));face.push_back(side);}
    }
    output=offline_surface::fuse(points,core,config,stats);maxError=0;
    for(std::size_t i=0;i<output.size();++i)maxError=std::max(maxError,std::abs(local(output[i])[face[i]?0:2]));
    std::cout<<"crease max face error="<<maxError<<std::endl;
    check(output.size()==core.size()&&maxError<.003,"right-angle edge is not rounded");
    // A small pipe does not have a locally planar cross-section at this scale.
    points.clear();core.clear();
    for(int y=-35;y<=35;++y)for(int a=0;a<48;++a) {
        const double angle=a*6.283185307179586/48;
        points.push_back(make(V(.018*std::cos(angle),y*.009,.018*std::sin(angle)),V(std::cos(angle),0,std::sin(angle))));
        core.push_back(int(points.size()-1));
    }
    output=offline_surface::fuse(points,core,config,stats);maxError=0;
    for(const auto& p:output){const V q=local(p);maxError=std::max(maxError,std::abs(std::hypot(q.x(),q.z())-.018));}
    check(output.size()==core.size()&&maxError<.002,"36 mm pipe keeps its diameter");
    // Sparse real features above a broad wall must not be pulled onto it.
    points.clear();core.clear();
    for(int x=-35;x<=35;++x)for(int y=-35;y<=35;++y)points.push_back(make(V(x*.01,y*.01,0),V(0,0,1)));
    for(int x=-15;x<=15;++x){points.push_back(make(V(x*.01,0,.03),V(0,0,1)));core.push_back(int(points.size()-1));}
    output=offline_surface::fuse(points,core,config,stats);maxError=0;
    for(const auto& p:output)maxError=std::max(maxError,std::abs(local(p).z()-.03));
    check(output.size()==core.size()&&maxError<.003,"sparse protrusion is not collapsed into wall");
    if(argc>1) {
        std::ofstream fixture(argv[1]);
        fixture<<"kind,x_before,y_before,z_before,x_after,y_after,z_after\n"<<std::setprecision(10);
        for(std::size_t i=0;i<points.size()-core.size();++i) {
            const V p=local(points[i]);
            fixture<<"wall,"<<p.x()<<','<<p.y()<<','<<p.z()<<','<<p.x()<<','<<p.y()<<','<<p.z()<<'\n';
        }
        for(std::size_t i=0;i<core.size();++i) {
            const V a=local(points[core[i]]),b=local(output[i]);
            fixture<<"feature,"<<a.x()<<','<<a.y()<<','<<a.z()<<','<<b.x()<<','<<b.y()<<','<<b.z()<<'\n';
        }
        if(!fixture) {std::cerr<<"Cannot write fixture export\n";return 2;}
        std::cout<<"fixture exported: "<<argv[1]<<" maximum feature error="<<maxError<<std::endl;
    }
    // Real surfaces have range noise; protection must not depend on perfectly
    // separated, noiseless layers or on axis-aligned geometry.
    points.clear();core.clear();std::vector<double> trueDepth;
    for(int side=0;side<2;++side)for(int x=-30;x<=30;++x)for(int y=-30;y<=30;++y) {
        const double depth=side*.03;
        points.push_back(make(V(x*.01,y*.01,depth+noise(random)*.65),V(0,0,side?-1:1)));
        if(std::abs(x)<15&&std::abs(y)<15){core.push_back(int(points.size()-1));trueDepth.push_back(depth);}
    }
    output=offline_surface::fuse(points,core,config,stats);before=after=0;
    for(std::size_t i=0;i<output.size();++i) {
        before+=std::pow(local(points[core[i]]).z()-trueDepth[i],2);
        after+=std::pow(local(output[i]).z()-trueDepth[i],2);
    }
    check(output.size()==core.size()&&after<before*1.25,"noisy 30 mm double sheet keeps both physical faces");
    points.clear();core.clear();
    for(int y=-30;y<=30;++y)for(int a=0;a<48;++a) {
        const double angle=a*6.283185307179586/48,r=.018+noise(random)*.45;
        points.push_back(make(V(r*std::cos(angle),y*.009,r*std::sin(angle)),V(std::cos(angle),0,std::sin(angle))));
        core.push_back(int(points.size()-1));
    }
    output=offline_surface::fuse(points,core,config,stats);before=after=0;
    for(std::size_t i=0;i<output.size();++i) {
        const V a=local(points[core[i]]),b=local(output[i]);
        before+=std::pow(std::hypot(a.x(),a.z())-.018,2);after+=std::pow(std::hypot(b.x(),b.z())-.018,2);
    }
    check(output.size()==core.size()&&after<before*1.25,"noisy 36 mm pipe is not collapsed by broad surface models");
    if(config.reconstructionMultiscale) {
        // A thick but continuous range distribution must be reconstructed,
        // rather than simply skipped as an unresolved noisy band.
        points.clear();core.clear();
        std::normal_distribution<double> thickNoise(0,.012);
        for(int x=-55;x<=55;++x)for(int y=-55;y<=55;++y) {
            points.push_back(make(V(x*.009,y*.009,thickNoise(random)),V(0,0,1)));
            if(std::abs(x)<25&&std::abs(y)<25)core.push_back(int(points.size()-1));
        }
        output=offline_surface::fuse(points,core,config,stats);before=after=0;
        for(std::size_t i=0;i<output.size();++i) {
            before+=std::pow(local(points[core[i]]).z(),2);
            after+=std::pow(local(output[i]).z(),2);
        }
        std::cout<<"thick wall RMS="<<std::sqrt(before/core.size())<<" -> "<<std::sqrt(after/core.size())
                 <<" corrected="<<stats.corrected<<" no_support="<<stats.reconstructionNoSupport
                 <<" conflict="<<stats.reconstructionDepthConflict<<" protected="<<stats.reconstructionProtected<<std::endl;
        check(output.size()==core.size()&&std::sqrt(after/core.size())<.003,
              "continuous 40 mm wall band reconstructed below 3 mm RMS");
        points.clear();core.clear();trueDepth.clear();
        for(int x=-55;x<=55;++x)for(int y=-55;y<=55;++y) {
            const double u=x*.009,v=y*.009,depth=.45*u*u+.15*v*v;
            points.push_back(make(V(u,v,depth+thickNoise(random)),V(0,0,1)));
            if(std::abs(x)<25&&std::abs(y)<25){core.push_back(int(points.size()-1));trueDepth.push_back(depth);}
        }
        output=offline_surface::fuse(points,core,config,stats);before=after=bias=0;
        for(std::size_t i=0;i<output.size();++i) {
            const V a=local(points[core[i]]),b=local(output[i]);
            const double truth=.45*b.x()*b.x()+.15*b.y()*b.y();
            before+=std::pow(a.z()-trueDepth[i],2);after+=std::pow(b.z()-truth,2);bias+=b.z()-truth;
        }
        std::cout<<"curved wall RMS="<<std::sqrt(before/core.size())<<" -> "<<std::sqrt(after/core.size())
                 <<" bias="<<bias/core.size()<<std::endl;
        check(output.size()==core.size()&&std::sqrt(after/core.size())<.003&&std::abs(bias/core.size())<.002,
              "thick curved wall is denoised without being flattened");
        // Noise-aware protection must still recognize a sparse real ledge;
        // the noiseless feature fixture alone cannot validate this change.
        points.clear();core.clear();
        for(int x=-35;x<=35;++x)for(int y=-35;y<=35;++y)
            points.push_back(make(V(x*.01,y*.01,noise(random)*.5),V(0,0,1)));
        for(int x=-15;x<=15;++x) {
            points.push_back(make(V(x*.01,0,.03+noise(random)*.5),V(0,0,1)));
            core.push_back(int(points.size()-1));
        }
        output=offline_surface::fuse(points,core,config,stats);maxError=0;
        for(std::size_t i=0;i<output.size();++i)
            maxError=std::max(maxError,std::abs(local(output[i]).z()-local(points[core[i]]).z()));
        std::cout<<"noisy protrusion max movement="<<maxError<<std::endl;
        check(output.size()==core.size()&&maxError<.003,
              "noise-aware component test preserves a sparse noisy protrusion");
        points.clear();core.clear();face.clear();
        for(int side=0;side<2;++side)for(int y=-35;y<=35;++y)for(int x=0;x<=45;++x) {
            const double error=noise(random)*.65;
            points.push_back(make(side?V(error,y*.009,x*.009):V(x*.009,y*.009,error),
                                  side?V(1,0,0):V(0,0,1)));
            if(x<12&&std::abs(y)<22){core.push_back(int(points.size()-1));face.push_back(side);}
        }
        output=offline_surface::fuse(points,core,config,stats);before=after=0;maxError=0;
        for(std::size_t i=0;i<output.size();++i) {
            const int axis=face[i]?0:2;
            const double a=local(points[core[i]])[axis],b=local(output[i])[axis];
            before+=a*a;after+=b*b;maxError=std::max(maxError,std::abs(b));
        }
        std::cout<<"noisy corner RMS="<<std::sqrt(before/core.size())<<" -> "<<std::sqrt(after/core.size())
                 <<" max face residual="<<maxError<<std::endl;
        check(output.size()==core.size()&&after<before*1.25&&maxError<.012,
              "noisy right-angle corner retains its two original faces");
    }
    if(config.reconstructionFineGuard) {
        // A broad model must not erase a smooth, resolved shallow feature.
        // Analytic truth lets us distinguish denoising from mere thinning.
        points.clear();core.clear();
        const auto shape=[](double x,double y) {
            return .012*std::exp(-(x*x+y*y)/(.065*.065));
        };
        std::normal_distribution<double> fineNoise(0,.0008);
        for(int x=-55;x<=55;++x)for(int y=-55;y<=55;++y) {
            const double u=x*.006,v=y*.006;
            points.push_back(make(V(u,v,shape(u,v)+fineNoise(random)),V(0,0,1)));
            if(std::abs(x)<28&&std::abs(y)<28)core.push_back(int(points.size()-1));
        }
        output=offline_surface::fuse(points,core,config,stats);before=after=0;maxError=0;
        for(std::size_t i=0;i<output.size();++i) {
            const V a=local(points[core[i]]),b=local(output[i]);
            before+=std::pow(a.z()-shape(a.x(),a.y()),2);
            const double error=b.z()-shape(b.x(),b.y());
            after+=error*error;maxError=std::max(maxError,std::abs(error));
        }
        std::cout<<"resolved shallow feature RMS="<<std::sqrt(before/core.size())<<" -> "<<std::sqrt(after/core.size())
                 <<" max error="<<maxError<<std::endl;
        check(std::sqrt(after/core.size())<.0015 && maxError<.004,
              "resolved 12 mm shallow feature retains its analytic shape");
    }
    if(config.reconstructionFineGuard) {
        // Explicit size/error checks: keeping a noisy small object untouched
        // is not sufficient evidence that its surface has improved.
        std::ofstream detailCsv;
        if(argc>1) {
            detailCsv.open(std::string(argv[1])+".objects.csv");
            detailCsv<<"kind,x_before,y_before,z_before,x_after,y_after,z_after,error_before,error_after\n"<<std::setprecision(10);
        }
        const bool requireImprovement=config.reconstructionDetails;
        for(int kind=0;kind<4;++kind) {
            points.clear();core.clear();std::vector<int> faces;
            std::normal_distribution<double> objectNoise(0,.0018);
            if(kind==0 || kind==1) {
                const double r=kind==0?.018:.045;
                for(int y=-35;y<=35;++y)for(int angle=0;angle<72;++angle) {
                    const double theta=angle*6.283185307179586/72,measured=r+objectNoise(random);
                    points.push_back(make(V(measured*std::cos(theta),y*.004,measured*std::sin(theta)),V(std::cos(theta),0,std::sin(theta))));
                    if(std::abs(y)<24)core.push_back(int(points.size()-1));
                }
            } else if(kind==2) {
                // A small block, 80 x 60 x 70 mm, with three visible faces.
                for(int face=0;face<3;++face)for(int u=-15;u<=15;++u)for(int v=-15;v<=15;++v) {
                    V q;V view=V::Zero();view[face]=1;
                    if(face==0)q=V(.040+objectNoise(random),u*.002,v*.002333333333);
                    if(face==1)q=V(u*.002666666667,.030+objectNoise(random),v*.002333333333);
                    if(face==2)q=V(u*.002666666667,v*.002,.035+objectNoise(random));
                    points.push_back(make(q,view));core.push_back(int(points.size()-1));faces.push_back(face);
                }
            } else {
                // Two sides of an 8 mm plate; never merge them to the middle.
                for(int face=0;face<2;++face)for(int u=-20;u<=20;++u)for(int v=-20;v<=20;++v) {
                    points.push_back(make(V(u*.0025,v*.0025,(face?.004:-.004)+objectNoise(random)*.4),V(0,0,face?1:-1)));
                    core.push_back(int(points.size()-1));faces.push_back(face);
                }
            }
            output=offline_surface::fuse(points,core,config,stats);before=after=bias=0;
            const std::string label=kind==0?"pipe36":kind==1?"pipe90":kind==2?"block80":"plate8";
            const auto error=[&](const V& q,std::size_t i) {
                if(kind<2)return std::hypot(q.x(),q.z())-(kind==0?.018:.045);
                return kind==2?q[faces[i]]-(faces[i]==0?.040:faces[i]==1?.030:.035):q.z()-(faces[i]?.004:-.004);
            };
            for(std::size_t i=0;i<output.size();++i) {
                const V a=local(points[core[i]]),b=local(output[i]);
                const double ea=error(a,i),eb=error(b,i);before+=ea*ea;after+=eb*eb;bias+=eb;
                if(detailCsv)detailCsv<<label<<','<<a.x()<<','<<a.y()<<','<<a.z()<<','<<b.x()<<','<<b.y()<<','<<b.z()<<','<<ea<<','<<eb<<'\n';
            }
            const double rmsBefore=std::sqrt(before/core.size()),rmsAfter=std::sqrt(after/core.size());
            std::cout<<label<<" RMS="<<rmsBefore<<" -> "<<rmsAfter<<" bias="<<bias/core.size()
                     <<" detail_corrected="<<stats.detailCorrected<<" corner_corrected="<<stats.cornerCorrected<<" layer_corrected="<<stats.layerCorrected<<std::endl;
            check(output.size()==core.size() && rmsAfter<rmsBefore*1.15 && std::abs(bias/core.size())<.001,
                  (label+" retains its measured size and faces").c_str());
            if(config.reconstructionLayers && kind==3)check(rmsAfter<rmsBefore*.65 && stats.layerCorrected>0,"8 mm plate denoised independently on both faces");
            if(requireImprovement && kind<3)check(rmsAfter<rmsBefore*.8,(label+" noise decreases by at least 20 percent").c_str());
            if(config.reconstructionLayers && kind==3) {
                // Identical positions, but all rays from one side: geometry
                // cannot distinguish revisits from a physical thin plate.
                // It must fall back exactly to the validated detail branch.
                const auto checkFallback=[&](bool unknown) {
                    auto ambiguous=points;
                    const V view=rotation*V(0,0,1);
                    for(auto& p:ambiguous){p.vx=unknown?0:float(view.x());p.vy=unknown?0:float(view.y());p.vz=unknown?0:float(view.z());}
                    auto controlConfig=config;controlConfig.reconstructionLayers=false;
                    offline_surface::Stats controlStats,candidateStats;
                    const auto control=offline_surface::fuse(ambiguous,core,controlConfig,controlStats);
                    const auto candidate=offline_surface::fuse(ambiguous,core,config,candidateStats);
                    bool equal=control.size()==candidate.size();
                    for(std::size_t j=0;j<control.size()&&equal;++j)
                        equal=control[j].x==candidate[j].x&&control[j].y==candidate[j].y&&control[j].z==candidate[j].z;
                    check(equal&&candidateStats.layerModels==0&&candidateStats.layerCorrected==0,
                          unknown?"unknown views fall back exactly to validated geometry":"same-facing dual layers fall back exactly to validated geometry");
                };
                checkFallback(false);checkFallback(true);
            }
        }
        if(detailCsv.is_open()&&!detailCsv)throw std::runtime_error("cannot write object fixture");
    }
    return failures?1:0;
}
