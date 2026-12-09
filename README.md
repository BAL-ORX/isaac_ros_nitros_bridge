# isaac_ros_nitros_bridge (BAL-ORX fork)

Moves GPU images between ROS 2 processes on one host without copying them
through DDS: the sender copies each `NitrosImage` into a pool of CUDA buffers
exported as POSIX file descriptors and publishes a small `NitrosBridgeImage`
message (PID, FD); the receiver maps the same buffer with `pidfd_getfd` and
publishes it as a `NitrosImage` again.

This is NVIDIA's NITROS Bridge from
[isaac_ros_nitros](https://github.com/NVIDIA-ISAAC-ROS/isaac_ros_nitros)
`release-4.5` (commit 4dedb7e), directory `isaac_ros_nitros_bridge`, under its
Apache-2.0 licence. From Isaac ROS 4.0 on, NVIDIA ships the bridge there; its
own repository, which this one forks, stops at 3.1. It is built from source
because NVIDIA's deb depends on `isaac_ros_test`, which pulls in PyTorch
(about 7 GB).

## Use

Add this repository as a submodule under your workspace's `src/`, in both the
container that publishes the images and the one that receives them. colcon
builds one package, `isaac_ros_nitros_bridge_ros2`, with one component,
`nvidia::isaac_ros::nitros_bridge::ImageConverterNode`:

- `ros2_input_image` (`NitrosImage`) to `ros2_output_bridge_image`
  (`NitrosBridgeImage`): the sending side.
- `ros2_input_bridge_image` to `ros2_output_image`: the receiving side.

Both sides need the message package from apt,
`ros-jazzy-isaac-ros-nitros-bridge-interfaces`, and Boost (`libboost-dev`).
The containers must run on the same host and GPU, with `--pid host`,
`--ipc host` (the reference counts live in `/dev/shm`), and ptrace rights for
the receiver (root, or `CAP_SYS_PTRACE`). The Isaac ROS workspace template's
`dockerargs` provide all three.

## Changes from NVIDIA's version

All in `isaac_ros_nitros_bridge_ros2`, except that the sample bags in
`resources/` (Git LFS, about 420 MB) are removed. The other files are
NVIDIA's, unchanged.

- Only the image converter is built; the tensor-list converter, tests and
  launch files are removed. No `isaac_ros_test` or
  `isaac_ros_nitros_tensor_list_type`.
- The receiver keys imported buffers by the sender's (PID, FD), not FD alone,
  so a restarted sender's buffers are not confused with the old ones.
- The receiver closes the pidfd and the imported FD, reports `pidfd_open` and
  `pidfd_getfd` failures with their cause, and releases the buffer's
  reference when it skips a message.
- Neither side lets an exception out of a callback: a message or image that
  can't be used is logged and skipped. In NVIDIA's version one bad message
  ends the whole component container.
- The receiver releases its imported allocation handles once mapped, unmaps
  the buffers of senders that have exited when a new sender appears, and
  unmaps everything when it is destroyed. Before, every sender restart left
  the old sender's GPU memory allocated. It also destroys the CUDA IPC event
  it opens per message, and checks that an image fits the mapped buffer.
- The sender skips buffers that a receiver still holds, and drops the image
  if receivers hold all of them for 100 ms. Before, it waited forever for the
  next buffer in turn, so one buffer held by a crashed receiver stalled it.
  It also drops images larger than its buffers, which are sized for the first
  image.
- The sender's buffer timestamp is 64-bit. It was an `int`, which overflowed,
  so the 500 µs minimum before a buffer is reused never applied.

The wire format and shared memory names are NVIDIA's, so either side works
with NVIDIA's version of the other.

## Known limitations

Inherited from NVIDIA's version:

- The shared memory name is the sender's PID and FD written one after the
  other, so two sender processes can collide (PID 12 with FD 345, and PID 123
  with FD 45). Changing it would need both sides updated together.
- A buffer that a crashed receiver held stays held until the sender restarts;
  the sender just has one buffer fewer.
- Any node on the DDS domain can publish to a bridge topic, and the receiver
  imports whatever (PID, FD) a message names, with ptrace rights over the
  host's processes. Keep bridge topics on a trusted domain.
