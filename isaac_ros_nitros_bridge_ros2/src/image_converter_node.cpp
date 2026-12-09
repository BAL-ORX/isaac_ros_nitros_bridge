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


#include <cuda_runtime_api.h>
#include <signal.h>
#include <sys/un.h>
#include <unistd.h>

#include <cerrno>
#include <cstring>
#include <exception>
#include <set>
#include <string>
#include <utility>

#include "isaac_ros_nitros_bridge_ros2/image_converter_node.hpp"
#include "sensor_msgs/image_encodings.hpp"

#define SYS_pidfd_getfd_nitros_bridge 438


namespace nvidia
{
namespace isaac_ros
{
namespace nitros_bridge
{

ImageConverterNode::ImageConverterNode(const rclcpp::NodeOptions options)
: rclcpp::Node("image_converter_node", options),
  num_blocks_(declare_parameter<int64_t>("num_blocks", 40)),
  // Timeout in microseconds: duration to wait after refcount reaches 0 before recycling the buffer
  timeout_(declare_parameter<int64_t>("timeout", 500)),
  bridge_pub_qos_{::isaac_ros::common::AddQosParameter(*this, "DEFAULT", "bridge_pub_qos")},
  bridge_sub_qos_{::isaac_ros::common::AddQosParameter(*this, "DEFAULT", "bridge_sub_qos")},
  nitros_pub_qos_{::isaac_ros::common::AddQosParameter(*this, "DEFAULT", "nitros_pub_qos")},
  nitros_sub_qos_{::isaac_ros::common::AddQosParameter(*this, "DEFAULT", "nitros_sub_qos")}
{
  cudaSetDevice(0);
  cuDevicePrimaryCtxRetain(&ctx_, 0);
  auto cuda_err = cudaStreamCreateWithFlags(&cuda_stream_, cudaStreamNonBlocking);
  if (cuda_err != cudaSuccess) {
    throw std::runtime_error("[NITROS Bridge] cudaStreamCreateWithFlags Error");
  }

  cudaEventCreateWithFlags(&event_, cudaEventInterprocess | cudaEventDisableTiming);
  cudaIpcGetEventHandle(reinterpret_cast<cudaIpcEventHandle_t *>(&ipc_event_handle_), event_);

  rclcpp::PublisherOptions nitros_pub_options;
  nitros_pub_options.use_intra_process_comm = rclcpp::IntraProcessSetting::Enable;
  rclcpp::SubscriptionOptions nitros_sub_options;
  nitros_sub_options.use_intra_process_comm = rclcpp::IntraProcessSetting::Enable;

  bridge_image_pub_ = create_publisher<isaac_ros_nitros_bridge_interfaces::msg::NitrosBridgeImage>(
    "ros2_output_bridge_image", bridge_pub_qos_);

  bridge_image_sub_ = create_subscription<
    isaac_ros_nitros_bridge_interfaces::msg::NitrosBridgeImage>(
    "ros2_input_bridge_image", bridge_sub_qos_,
    std::bind(&ImageConverterNode::BridgeToROSCallback, this, std::placeholders::_1));

  nitros_pub_ = create_publisher<nvidia::isaac_ros::nitros::NitrosImage>(
    "ros2_output_image", nitros_pub_qos_, nitros_pub_options);

  nitros_sub_ = create_subscription<nvidia::isaac_ros::nitros::NitrosImage>(
    "ros2_input_image", nitros_sub_qos_,
    std::bind(&ImageConverterNode::ROSToBridgeCallback, this, std::placeholders::_1),
    nitros_sub_options);
}

ImageConverterNode::~ImageConverterNode()
{
  cuCtxSetCurrent(ctx_);
  for (const auto & entry : handle_ptr_map_) {
    cuMemUnmap(entry.second.ptr, entry.second.size);
    cuMemAddressFree(entry.second.ptr, entry.second.size);
  }
  if (cuda_stream_ != nullptr) {
    cudaStreamDestroy(cuda_stream_);
  }
}

namespace
{
// Logs a CUDA driver error and returns true if `err` is one.
bool cuda_failed(const rclcpp::Logger & logger, CUresult err, const char * call)
{
  if (err == CUDA_SUCCESS) {
    return false;
  }
  const char * error_str = nullptr;
  cuGetErrorString(err, &error_str);
  RCLCPP_ERROR(logger, "%s failed: %s", call, error_str ? error_str : "unknown error");
  return true;
}
}  // namespace

bool ImageConverterNode::ImportBuffer(
  int32_t pid, int32_t fd, size_t size, ImportedBuffer & imported)
{
  const auto logger = get_logger();

  int pidfd = syscall(SYS_pidfd_open, pid, 0);
  if (pidfd < 0) {
    RCLCPP_ERROR(
      logger, "pidfd_open(%d) failed: %s. Both containers need --pid host.",
      pid, strerror(errno));
    return false;
  }
  int imported_fd = syscall(SYS_pidfd_getfd_nitros_bridge, pidfd, fd, 0);
  const int getfd_errno = errno;
  close(pidfd);
  if (imported_fd < 0) {
    RCLCPP_ERROR(
      logger,
      "pidfd_getfd(%d, %d) failed: %s. The receiver needs ptrace rights over the sender "
      "(CAP_SYS_PTRACE).", pid, fd, strerror(getfd_errno));
    return false;
  }

  CUmemGenericAllocationHandle handle;
  auto err = cuMemImportFromShareableHandle(
    &handle, reinterpret_cast<void *>((uintptr_t)imported_fd),
    CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR);
  // The imported allocation handle keeps the memory alive without the FD.
  close(imported_fd);
  if (cuda_failed(logger, err, "cuMemImportFromShareableHandle")) {
    return false;
  }

  CUmemAllocationProp prop = {};
  prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
  prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
  prop.location.id = 0;
  prop.requestedHandleTypes = CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR;
  size_t granularity = 0;
  err = cuMemGetAllocationGranularity(&granularity, &prop, CU_MEM_ALLOC_GRANULARITY_MINIMUM);
  if (cuda_failed(logger, err, "cuMemGetAllocationGranularity")) {
    cuMemRelease(handle);
    return false;
  }
  // The alloc size must be the integral multiple of granularity
  const size_t alloc_size = size - (size % granularity) + granularity;

  CUdeviceptr ptr = 0ULL;
  err = cuMemAddressReserve(&ptr, alloc_size, 0, 0, 0);
  if (cuda_failed(logger, err, "cuMemAddressReserve")) {
    cuMemRelease(handle);
    return false;
  }
  err = cuMemMap(ptr, alloc_size, 0, handle, 0);
  // The mapping holds its own reference to the memory, so the handle can go
  // now; unmapping then frees the memory, once the sender has freed it too.
  cuMemRelease(handle);
  if (cuda_failed(logger, err, "cuMemMap")) {
    cuMemAddressFree(ptr, alloc_size);
    return false;
  }

  CUmemAccessDesc access_desc = {};
  access_desc.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
  access_desc.location.id = 0;
  access_desc.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
  err = cuMemSetAccess(ptr, alloc_size, &access_desc, 1);
  if (cuda_failed(logger, err, "cuMemSetAccess")) {
    cuMemUnmap(ptr, alloc_size);
    cuMemAddressFree(ptr, alloc_size);
    return false;
  }

  imported = ImportedBuffer{ptr, alloc_size};
  return true;
}

void ImageConverterNode::ReleaseBuffersOfExitedSenders()
{
  // A sender's last images are long encoded by the time a restarted sender's
  // first image arrives, which is when this runs.
  std::set<int32_t> exited;
  for (auto it = handle_ptr_map_.begin(); it != handle_ptr_map_.end(); ) {
    const int32_t pid = it->first.first;
    if (kill(pid, 0) != 0 && errno == ESRCH) {
      cuMemUnmap(it->second.ptr, it->second.size);
      cuMemAddressFree(it->second.ptr, it->second.size);
      exited.insert(pid);
      it = handle_ptr_map_.erase(it);
    } else {
      ++it;
    }
  }
  for (const auto pid : exited) {
    RCLCPP_INFO(get_logger(), "Released the GPU buffers of sender PID %d, which has exited", pid);
  }
}

void ImageConverterNode::BridgeToROSCallback(
  const isaac_ros_nitros_bridge_interfaces::msg::NitrosBridgeImage::SharedPtr msg)
{
  try {
    BridgeToROS(msg);
  } catch (const std::exception & e) {
    RCLCPP_ERROR(get_logger(), "Skipped a bridge message: %s", e.what());
  }
}

void ImageConverterNode::ROSToBridgeCallback(
  const nvidia::isaac_ros::nitros::NitrosImage::SharedPtr msg)
{
  try {
    ROSToBridge(msg);
  } catch (const std::exception & e) {
    RCLCPP_ERROR(get_logger(), "Skipped an image: %s", e.what());
  }
}

void ImageConverterNode::BridgeToROS(
  const isaac_ros_nitros_bridge_interfaces::msg::NitrosBridgeImage::SharedPtr msg)
{
  cuCtxSetCurrent(ctx_);

  if (msg->data.size() < 2) {
    RCLCPP_ERROR(this->get_logger(), "Bridge message without (PID, FD), skip.");
    return;
  }
  const int32_t pid = msg->data[0];
  const int32_t fd = msg->data[1];

  auto msg_uid = msg->uid;

  // Wait for the sender's CUDA IPC event, if it sent one
  if (msg->cuda_event_handle.size() != 0) {
    if (msg->cuda_event_handle.size() != sizeof(cudaIpcEventHandle_t)) {
      RCLCPP_ERROR(this->get_logger(), "Invalid event handle size.");
      return;
    }
    cudaIpcEventHandle_t event_handle;
    memcpy(&event_handle, msg->cuda_event_handle.data(), sizeof(cudaIpcEventHandle_t));
    cudaEvent_t event;
    auto err = cudaIpcOpenEventHandle(&event, event_handle);
    if (err != cudaSuccess) {
      RCLCPP_ERROR(
        this->get_logger(), "cudaIpcOpenEventHandle failed: %s",
        cudaGetErrorString(err));
      return;
    }

    // The event may record the completion of the previous operation
    err = cudaEventSynchronize(event);
    cudaEventDestroy(event);
    if (err != cudaSuccess) {
      RCLCPP_ERROR(
        this->get_logger(), "CUDA event synchronize failed: %s",
        cudaGetErrorString(err));
      return;
    }
  }

  // Compare UID if exists. The shared memory object is gone if the sender
  // has exited since it sent this message; opening it then throws.
  std::shared_ptr<HostIPCBuffer> host_ipc_buffer;
  if (!msg_uid.empty()) {
    std::string shm_name = std::to_string(pid) + std::to_string(fd);
    host_ipc_buffer = std::make_shared<HostIPCBuffer>(shm_name, HostIPCBuffer::Mode::OPEN);
    if (!host_ipc_buffer->refcoun_inc_if_uid_match(msg_uid)) {
      RCLCPP_WARN(this->get_logger(), "Failed to match UID, skip.");
      return;
    }
  }

  // Hands back the reference taken above if this returns or throws before
  // the image's deleter takes it over.
  struct ReferenceGuard
  {
    std::shared_ptr<HostIPCBuffer> buffer;
    ~ReferenceGuard()
    {
      if (buffer) {
        buffer->refcount_dec();
      }
    }
  } reference_guard{host_ipc_buffer};

  // Key by the sender's PID as well as its FD: a restarted sender reuses FD
  // numbers for new allocations.
  const auto handle_key = std::make_pair(pid, fd);
  const size_t image_size = static_cast<size_t>(msg->height) * msg->step;
  auto found = handle_ptr_map_.find(handle_key);
  CUdeviceptr gpu_buffer = 0ULL;
  if (found != handle_ptr_map_.end()) {
    if (image_size > found->second.size) {
      RCLCPP_ERROR(
        this->get_logger(), "Image of %zu bytes does not fit the sender's %zu-byte buffer, skip.",
        image_size, found->second.size);
      return;
    }
    gpu_buffer = found->second.ptr;
    RCLCPP_DEBUG(this->get_logger(), "Found FD in local map.");
  } else {
    bool new_sender = true;
    for (const auto & entry : handle_ptr_map_) {
      if (entry.first.first == pid) {
        new_sender = false;
        break;
      }
    }
    if (new_sender) {
      ReleaseBuffersOfExitedSenders();
    }

    ImportedBuffer imported;
    if (!ImportBuffer(pid, fd, image_size, imported)) {
      return;
    }
    handle_ptr_map_[handle_key] = imported;
    gpu_buffer = imported.ptr;
  }

  auto host_ipc_buffer_ptr = host_ipc_buffer;
  auto deleter = [host_ipc_buffer_ptr](uint8_t * p) {
      (void)p;
      if (host_ipc_buffer_ptr) {
        host_ipc_buffer_ptr->refcount_dec();
      }
    };

  nvidia::isaac_ros::nitros::NitrosImage nitros_image;
  {
    [[maybe_unused]] auto write_handle = nitros_image.from_external(
      reinterpret_cast<void *>(gpu_buffer),
      msg->height * msg->step,
      msg->width, msg->height, msg->step, msg->encoding, cuda_stream_, deleter);
  }
  // The image's deleter releases the reference from here on.
  reference_guard.buffer.reset();
  nitros_image.timestamp_sec = msg->header.stamp.sec;
  nitros_image.timestamp_nsec = msg->header.stamp.nanosec;
  nitros_image.frame_id = msg->header.frame_id;

  nitros_pub_->publish(nitros_image);

  RCLCPP_DEBUG(this->get_logger(), "NITROS Image is Published from NITROS Bridge.");
}

void ImageConverterNode::ROSToBridge(
  const nvidia::isaac_ros::nitros::NitrosImage::SharedPtr msg)
{
  cuCtxSetCurrent(ctx_);

  const size_t image_size_bytes = msg->get_data_size();

  if (first_msg_received_ == false) {
    ipc_buffer_manager_ = std::make_shared<IPCBufferManager>(
      num_blocks_, image_size_bytes, timeout_);
    first_msg_received_ = true;
  }

  // The buffers are sized for the first image.
  if (image_size_bytes > ipc_buffer_manager_->buffer_size()) {
    RCLCPP_ERROR_THROTTLE(
      this->get_logger(), *this->get_clock(), 1000,
      "Image of %zu bytes is larger than the %zu-byte buffers sized for the first image; "
      "dropping it. Restart the container after a resolution change.",
      image_size_bytes, ipc_buffer_manager_->buffer_size());
    return;
  }

  auto ipc_buffer = ipc_buffer_manager_->find_next_available_buffer();
  if (!ipc_buffer) {
    RCLCPP_WARN_THROTTLE(
      this->get_logger(), *this->get_clock(), 1000,
      "Receivers hold all %ld bridge buffers; dropping the image", num_blocks_);
    return;
  }

  isaac_ros_nitros_bridge_interfaces::msg::NitrosBridgeImage img_msg;
  img_msg.header.frame_id = msg->get_frame_id();
  img_msg.header.stamp.sec = msg->get_timestamp_sec();
  img_msg.header.stamp.nanosec = msg->get_timestamp_nsec();
  img_msg.height = msg->height;
  img_msg.width = msg->width;
  img_msg.encoding = msg->encoding;
  img_msg.step = msg->step;

  auto read_handle = msg->get_read_handle(cuda_stream_);
  auto cuda_err = cudaMemcpyAsync(
    reinterpret_cast<void *>(ipc_buffer->d_ptr),
    read_handle.get_ptr(),
    image_size_bytes,
    cudaMemcpyDeviceToDevice,
    cuda_stream_);
  if (cudaSuccess != cuda_err) {
    RCLCPP_ERROR(
      this->get_logger(), "Failed to call cudaMemcpyAsync %s",
      cudaGetErrorString(cuda_err));
    throw std::runtime_error("[NITROS Bridge] cudaMemcpyAsync Error");
  }

  cuda_err = cudaStreamSynchronize(cuda_stream_);
  if (cudaSuccess != cuda_err) {
    RCLCPP_ERROR(
      this->get_logger(), "Failed to synchronize CUDA stream %s",
      cudaGetErrorString(cuda_err));
    throw std::runtime_error("[NITROS Bridge] cudaStreamSynchronize Error");
  }

  img_msg.data.push_back(ipc_buffer->pid);
  img_msg.data.push_back(ipc_buffer->fd);
  img_msg.uid = ipc_buffer->uid;
  img_msg.device_id = 0;

  bridge_image_pub_->publish(img_msg);
}

}  // namespace nitros_bridge
}  // namespace isaac_ros
}  // namespace nvidia

// Register as component
#include "rclcpp_components/register_node_macro.hpp"
RCLCPP_COMPONENTS_REGISTER_NODE(nvidia::isaac_ros::nitros_bridge::ImageConverterNode)
