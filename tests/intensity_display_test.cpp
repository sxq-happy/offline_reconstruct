#include "../src/intensity_color.h"
#include <iostream>
#include <limits>
#include <stdexcept>
void check(bool value,const char* message) {
    if(!value)throw std::runtime_error(message);std::cout<<"PASS: "<<message<<std::endl;
}
int main() {
    offline_intensity::Histogram h,reversed;
    for(int i=0;i<10000;++i)h.add(float(i%51));
    for(int i=9999;i>=0;--i)reversed.add(float(i%51));
    for(int i=0;i<10;++i){h.add(255);reversed.add(255);}
    auto a=h.range(),b=reversed.range();
    check(a.low>=0&&a.low<3&&a.high>47&&a.high<52,"weak-return map spans the palette despite rare 255 outliers");
    check(a.low==b.low&&a.high==b.high,"global display limits are independent of point ordering");
    const auto color=offline_intensity::color(25.f,a.low,a.high);
    check(color[1]>200&&color[2]<30,"mid-strength returns no longer remain blue");
    h.add(std::numeric_limits<float>::quiet_NaN());h.add(-1);h.add(256);
    a=h.range();check(a.valid==10010&&a.invalid==3,"invalid scalar values do not corrupt display limits");
    offline_intensity::Histogram uniform;for(int i=0;i<100;++i)uniform.add(17);
    a=uniform.range();check(a.high-a.low>=8,"uniform materials do not amplify tiny intensity noise");
    offline_intensity::Histogram empty;a=empty.range();check(a.low==0&&a.high==255&&a.valid==0,"empty intensity histogram has a finite fallback");
    auto gray=offline_intensity::color(25.f,0,50,true);check(gray[0]==gray[1]&&gray[1]==gray[2],"optional grayscale remains available");
    bool rejected=false;try{h.range(.98,.02);}catch(const std::invalid_argument&){rejected=true;}
    check(rejected,"invalid display percentile ranges are rejected");
    return 0;
}
