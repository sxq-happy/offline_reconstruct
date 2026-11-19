// Small no-ROS compatibility layer.  It intentionally implements only the
// message/publisher surface needed by the upstream BTC implementation; the
// offline program never advertises or publishes ROS messages.
#pragma once
#include <iostream>
#include <geometry_msgs/Quaternion.h>

namespace ros {
struct Time { Time() = default; };
struct Duration { Duration() = default; };
struct Publisher {
  template <typename T>
  void publish(const T&) const {}
};
}  // namespace ros

#define ROS_ERROR_STREAM(value) do { std::cerr << value << std::endl; } while (0)
