#pragma once
#include <string>
#include <vector>
#include <ros/ros.h>
#include <geometry_msgs/Quaternion.h>

namespace visualization_msgs {
struct Marker {
  struct Header { std::string frame_id; ros::Time stamp; } header;
  struct Color { double r = 0.0; double g = 0.0; double b = 0.0; double a = 0.0; } color;
  struct Scale { double x = 0.0; double y = 0.0; double z = 0.0; } scale;
  struct Position { double x = 0.0; double y = 0.0; double z = 0.0; };
  struct Pose { Position position; geometry_msgs::Quaternion orientation; } pose;
  std::string ns;
  int id = 0;
  int type = 0;
  int action = 0;
  std::vector<geometry_msgs::Point> points;
  std::string text;
  ros::Duration lifetime;
  static constexpr int ADD = 0;
  static constexpr int CUBE = 1;
  static constexpr int LINE_LIST = 5;
  static constexpr int TEXT_VIEW_FACING = 9;
};
}  // namespace visualization_msgs
