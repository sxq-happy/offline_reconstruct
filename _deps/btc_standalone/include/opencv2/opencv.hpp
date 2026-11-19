// Minimal FileStorage API used by the upstream BTC source's unused ROS
// configuration loader.  The offline application supplies ConfigSetting
// directly, so no OpenCV library is required for this port.
#pragma once
#include <string>

namespace cv {
class FileNode {
 public:
  template <typename T>
  operator T() const { return T{}; }
};

class FileStorage {
 public:
  enum { READ = 0 };
  FileStorage(const std::string&, int) {}
  bool isOpened() const { return false; }
  FileNode operator[](const char*) const { return FileNode{}; }
};
}  // namespace cv
