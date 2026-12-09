// SPDX-FileCopyrightText: NVIDIA CORPORATION & AFFILIATES
// Copyright (c) 2023-2024 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
// http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.
//
// SPDX-License-Identifier: Apache-2.0
//
// Modified by BAL-ORX in 2026: see README.md for the changes.

#ifndef ISAAC_ROS_NITROS_BRIDGE_ROS2__IMAGE_CONVERTER_NODE_HPP_
#define ISAAC_ROS_NITROS_BRIDGE_ROS2__IMAGE_CONVERTER_NODE_HPP_

#include <cuda_runtime_api.h>

#include <map>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "rclcpp/rclcpp.hpp"

#include "isaac_ros_common/qos.hpp"

#include "ipc_buffer_manager.hpp"
#include "sensor_msgs/msg/image.hpp"
#include "isaac_ros_nitros_bridge_interfaces/msg/nitros_bridge_image.hpp"
#include "isaac_ros_nitros_image_type/nitros_image.hpp"


namespace nvidia
{
namespace isaac_ros
{
namespace nitros_bridge
{

class ImageConverterNode : public rclcpp::Node
{
public:
  explicit ImageConverterNode(const rclcpp::NodeOptions options = rclcpp::NodeOptions());

  ~ImageConverterNode();

private:
  // Convert stub message into NITROS image message
  void BridgeToROSCallback(
    const isaac_ros_nitros_bridge_interfaces::msg::NitrosBridgeImage::SharedPtr msg);

  // Copy NITROS image data into IPC memory pool and convert to bridge message
  void ROSToBridgeCallback(const nvidia::isaac_ros::nitros::NitrosImage::SharedPtr msg);

  // The callbacks' bodies. They may throw; the callbacks log and skip instead,
  // so that one bad message doesn't end the whole component container.
  void BridgeToROS(
    const isaac_ros_nitros_bridge_interfaces::msg::NitrosBridgeImage::SharedPtr msg);
  void ROSToBridge(const nvidia::isaac_ros::nitros::NitrosImage::SharedPtr msg);

  // A sender's buffer mapped into this process
  struct ImportedBuffer
  {
    CUdeviceptr ptr;
    size_t size;
  };

  // Map the sender's buffer (pid, fd) of at least `size` bytes into this
  // process. Returns false, having logged why and undone any partial work, if
  // that fails.
  bool ImportBuffer(int32_t pid, int32_t fd, size_t size, ImportedBuffer & imported);

  // Unmap the buffers of senders that have exited. A restarted sender
  // allocates new buffers, and the old mappings would keep the old ones alive.
  void ReleaseBuffersOfExitedSenders();

  // Publisher for output NitrosImage messages
  rclcpp::Publisher<nvidia::isaac_ros::nitros::NitrosImage>::SharedPtr nitros_pub_;
  // Publisher for output bridge messages
  rclcpp::Publisher<isaac_ros_nitros_bridge_interfaces::msg::NitrosBridgeImage>::SharedPtr
    bridge_image_pub_;
  // Subscription to input NitrosImage messages
  rclcpp::Subscription<nvidia::isaac_ros::nitros::NitrosImage>::SharedPtr nitros_sub_;
  // Subscription to input bridge messages
  rclcpp::Subscription<isaac_ros_nitros_bridge_interfaces::msg::NitrosBridgeImage>::SharedPtr
    bridge_image_sub_;

  // Number of blocks of the device memory pool
  int64_t num_blocks_;
  // Timeout in microsec to waiting for a buffer to be available
  int64_t timeout_;
  // Map from the sender's (PID, FD) to the imported device memory
  std::map<std::pair<int32_t, int32_t>, ImportedBuffer> handle_ptr_map_;
  // CUDA IPC memory pool manager
  std::shared_ptr<IPCBufferManager> ipc_buffer_manager_;
  // If received the first message
  bool first_msg_received_ = false;
  // CUDA driver context
  CUcontext ctx_;
  // CUDA IPC event handle sent by the sender
  cudaIpcEventHandle_t ipc_event_handle_;
  // CUDA event export from IPC event to synchronize the upstream
  cudaEvent_t event_;
  cudaStream_t cuda_stream_{nullptr};
  // QoS for NITROS bridge publishers and subscribers
  rclcpp::QoS bridge_pub_qos_;
  rclcpp::QoS bridge_sub_qos_;
  // QoS for NITROS publishers and subscribers
  rclcpp::QoS nitros_pub_qos_;
  rclcpp::QoS nitros_sub_qos_;
};

}  // namespace nitros_bridge
}  // namespace isaac_ros
}  // namespace nvidia

#endif  // ISAAC_ROS_NITROS_BRIDGE_ROS2__IMAGE_CONVERTER_NODE_HPP_
