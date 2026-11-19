"""Prepare a narrow driver patch against the exact source read from the board."""
from pathlib import Path

root = Path(__file__).resolve().parents[1] / '_commercial_compare_20261115/board_packet_clock_20261115'
cpp = (root / 'deployed_pub_handler.cpp').read_text(encoding='utf8')
header = (root / 'deployed_pub_handler.h').read_text(encoding='utf8')
header = header.replace('#include "comm/comm.h"', '#include "comm/comm.h"\n#include "comm/device_clock.h"')
old = '  static uint64_t GetEthPacketTimestamp(uint8_t timestamp_type, uint8_t* time_stamp, uint8_t size);'
new = '''  uint64_t GetEthPacketTimestamp(uint32_t handle, uint8_t timestamp_type,
                                 uint8_t* time_stamp, uint8_t size);
  std::mutex device_clock_mutex_;
  std::map<uint32_t, DeviceClockMapper> device_clocks_;'''
assert header.count(old) == 1
header = header.replace(old, new)
assert cpp.count('GetEthPacketTimestamp(data->time_type,') == 2
cpp = cpp.replace('GetEthPacketTimestamp(data->time_type,', 'self->GetEthPacketTimestamp(handle, data->time_type,')
begin = cpp.index('uint64_t PubHandler::GetEthPacketTimestamp(')
end = cpp.index('\n/*******************************/', begin)
cpp = cpp[:begin] + '''uint64_t PubHandler::GetEthPacketTimestamp(uint32_t handle, uint8_t timestamp_type,
                                         uint8_t* time_stamp, uint8_t size) {
  LdsStamp time{};
  memcpy(time.stamp_bytes, time_stamp, size);

  if (timestamp_type == kTimestampTypeGptpOrPtp ||
      timestamp_type == kTimestampTypeGps) {
    return time.stamp;
  }

  const uint64_t host_ns = std::chrono::duration_cast<std::chrono::nanoseconds>(
      std::chrono::system_clock::now().time_since_epoch()).count();
  if (timestamp_type != kTimestampTypeNoSync) return host_ns;
  std::lock_guard<std::mutex> lock(device_clock_mutex_);
  const auto mapped = device_clocks_[handle].Map(time.stamp, host_ns);
  if (mapped.anchored) {
    std::cout << "[Livox sample clock v1] handle=" << handle
              << " shared LiDAR/IMU epoch, device_ns=" << time.stamp
              << " ros_ns=" << mapped.stamp
              << (mapped.reset ? " DEVICE_CLOCK_RESET" : " INITIAL_ANCHOR")
              << "; fixed offset, no camera drift correction" << std::endl;
  }
  return mapped.stamp;
}
''' + cpp[end:]
(root / 'pub_handler.cpp').write_text(cpp, encoding='utf8')
(root / 'pub_handler.h').write_text(header, encoding='utf8')
print('Prepared pub_handler.cpp/.h; only timestamp mapping changed')
