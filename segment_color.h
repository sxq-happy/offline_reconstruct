#pragma once
#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>

namespace offline_segment {
// Uniform blue fallback for points without a reliable geometric region.
// The legacy name is retained for callers; coordinates never cycle the hue.
std::array<float, 3> spatialColor(float x, float y, float z);
struct Config {
    double voxel{0.04};
    double normalRadius{0.12};
    double connectionRadius{0.10};
    double planeDistance{0.018};
    double normalAngleDeg{25.0};
    std::size_t minRegionCells{12};
    std::size_t maxModelCells{600000};
};
struct Stats {
    std::uint64_t inputPoints{};
    std::size_t modelCells{}, reliableNormals{}, regions{}, assignedCells{};
    double effectiveVoxel{};
};
// A bounded global colour model; never changes or removes input geometry.
// Regions are geometric surface patches, not semantic object identities.
class Model {
public:
    explicit Model(Config config = {});
    ~Model();
    void add(float x, float y, float z);
    void finish();
    std::array<float, 3> color(float x, float y, float z) const;
    std::uint32_t label(float x, float y, float z) const;
    const Stats& stats() const;
private:
    class Impl;
    std::unique_ptr<Impl> impl_;
};
} // namespace offline_segment
