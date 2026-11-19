#pragma once
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <stdexcept>

namespace offline_intensity {
struct Range { double low{0.}, high{255.}; std::uint64_t valid{}, invalid{}; };

// Bounded-memory global display histogram; never modify the scalar itself.
// Quarter-unit bins retain useful precision for fused, fractional reflectivity.
class Histogram {
    std::array<std::uint64_t,1024> bins_{};
    std::uint64_t count_{}, invalid_{};
    double percentile(double fraction) const {
        const auto target=std::max<std::uint64_t>(1,static_cast<std::uint64_t>(std::ceil(fraction*count_)));
        std::uint64_t cumulative=0;
        for(std::size_t i=0;i<bins_.size();++i) {
            cumulative+=bins_[i];
            if(cumulative>=target)return std::min(255.,double(i)*.25+.125);
        }
        return 255.;
    }
public:
    void add(float value) {
        if(!std::isfinite(value)||value<0||value>255){++invalid_;return;}
        ++bins_[std::min<std::size_t>(1023,static_cast<std::size_t>(value*4))];++count_;
    }
    Range range(double lowQuantile=.02,double highQuantile=.98) const {
        if(!std::isfinite(lowQuantile)||!std::isfinite(highQuantile)||
           lowQuantile<0||highQuantile>1||lowQuantile>=highQuantile)
            throw std::invalid_argument("invalid intensity display percentiles");
        Range result;result.valid=count_;result.invalid=invalid_;
        if(!count_)return result;
        result.low=percentile(lowQuantile);result.high=percentile(highQuantile);
        // Avoid amplifying tiny numerical differences in a uniform material.
        if(result.high-result.low<8.) {
            const double center=(result.low+result.high)*.5;
            result.low=std::clamp(center-4.,0.,247.);result.high=result.low+8.;
        }
        return result;
    }
};

// CloudCompare's standard Blue > Green > Yellow > Red scalar colour scale.
// Keep scalar reflectivity separate from RGB: averaging palette colours is
// not equivalent to colouring the fused reflectivity measurement.
inline std::array<float,3> color(float intensity, double low = 0., double high = 255.,
                                bool gray = false) {
    if (!std::isfinite(intensity)) return {110.f,185.f,220.f};
    const float t = std::clamp(float((intensity-low)/std::max(.001,high-low)),0.f,1.f);
    if (gray) return {255*t,255*t,255*t};
    constexpr std::array<std::array<float,3>,4> stops{{
        {0,0,255},{0,255,0},{255,255,0},{255,0,0}}};
    const float scaled=t*3;
    const int i=std::min(2,int(scaled));
    const float alpha=scaled-i;
    std::array<float,3> rgb{};
    for (int c=0;c<3;++c) rgb[c]=(1-alpha)*stops[i][c]+alpha*stops[i+1][c];
    return rgb;
}
}
