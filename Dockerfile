# BEV-LIO(LC) (IROS 2025) on ROS Noetic, headless demo on the complete M2DGR street_08 sequence.
#
#   docker build -t bevlio-demo .
#   python3 docker/fetch_data.py <data>        # 5.4 GB: all LiDAR + IMU messages, and the ground truth
#   docker run --rm --init --gpus all --user "$(id -u):$(id -g)" -v <data>:/data:ro -v <out>:/out bevlio-demo
#
# An NVIDIA GPU is needed (the node moves the network to CUDA device 0).
# Options (-e): RATE (bag speed, default 0.5), BEV_SCALE (default 0.001, the value of config/m2dgr.yaml),
# TIME_UNIT (default 2, the value of config/m2dgr.yaml), LOOP=true (loop closure).
# <out> gets the trajectory and the scores.
#
# For local use only: OpenCV is built here with its "non-free" option (SURF, which the node creates at
# start) and linked with GPL-2.0 code. Do not publish the built image.
FROM ros:noetic-ros-core-focal AS base
SHELL ["/bin/bash", "-o", "pipefail", "-c"]
ENV DEBIAN_FRONTEND=noninteractive
RUN echo 'Acquire::Retries "8";' > /etc/apt/apt.conf.d/80retries
# GTSAM 4.0.3 comes from the PPA of its authors.
RUN apt-get update \
 && apt-get install -y --no-install-recommends ca-certificates curl gnupg \
 && curl -fsSL --retry 5 "https://keyserver.ubuntu.com/pks/lookup?op=get&search=0x4545AE2E66D6266DA83C8DF9E67B3C12ACDAD9C5" \
      | gpg --dearmor -o /usr/share/keyrings/gtsam.gpg \
 && echo "deb [signed-by=/usr/share/keyrings/gtsam.gpg] https://ppa.launchpadcontent.net/borglab/gtsam-release-4.0/ubuntu focal main" \
      > /etc/apt/sources.list.d/gtsam.list \
 && apt-get update \
 && apt-get install -y --no-install-recommends \
      libgomp1 libgtsam-dev libopencv-contrib-dev libpcl-dev python3-numpy \
      ros-noetic-cv-bridge ros-noetic-eigen-conversions ros-noetic-geometry-msgs \
      ros-noetic-nav-msgs ros-noetic-pcl-ros ros-noetic-rosbag ros-noetic-sensor-msgs \
      ros-noetic-tf ros-noetic-visualization-msgs \
 && rm -rf /var/lib/apt/lists/*

FROM base AS build
# The compiler and headers of CUDA 11.8 are only needed to configure LibTorch.
RUN curl -fsSL https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2004/x86_64/3bf863cc.pub \
      | gpg --dearmor -o /usr/share/keyrings/cuda.gpg \
 && echo "deb [signed-by=/usr/share/keyrings/cuda.gpg] https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2004/x86_64 /" \
      > /etc/apt/sources.list.d/cuda.list \
 && apt-get update \
 && apt-get install -y --no-install-recommends \
      build-essential python3-dev python3-pip unzip \
      cuda-cudart-dev-11-8 cuda-nvcc-11-8 cuda-nvrtc-dev-11-8 cuda-nvtx-11-8 \
      libcublas-dev-11-8 libcufft-dev-11-8 \
 && rm -rf /var/lib/apt/lists/*
# LibTorch needs CMake 3.18 or newer; Ubuntu 20.04 has 3.16.
RUN pip3 install --no-cache-dir cmake==3.24.3
# The version of the README, with the edit of vision.h that the README asks for.
RUN curl -fsSL --retry 5 -o /opt/libtorch.zip \
      "https://download.pytorch.org/libtorch/cu118/libtorch-cxx11-abi-shared-with-deps-2.7.1%2Bcu118.zip" \
 && unzip -q /opt/libtorch.zip -d /opt && rm /opt/libtorch.zip \
 && sed -i '19s/.*/typedef std::variant<enumtype::kBilinear, enumtype::kNearest, enumtype::kBicubic> mode_t;/' \
      /opt/libtorch/include/torch/csrc/api/include/torch/nn/options/vision.h \
 && sed -n '15,22p' /opt/libtorch/include/torch/csrc/api/include/torch/nn/options/vision.h

# GTSAMConfig.cmake checks that the unstable library is there, although nothing here uses it.
RUN apt-get update && apt-get install -y --no-install-recommends libgtsam-unstable-dev \
 && rm -rf /var/lib/apt/lists/*

# OpenCV of Ubuntu 20.04 has no xfeatures2d. The node creates SURF and SIFT objects at start,
# which also needs the "non-free" option. Same version (4.2.0) as the one of cv_bridge.
RUN mkdir /opt/cv && for r in opencv opencv_contrib; do \
      curl -fsSL --retry 5 "https://github.com/opencv/$r/archive/refs/tags/4.2.0.tar.gz" | tar xz -C /opt/cv; done \
 && cmake -S /opt/cv/opencv-4.2.0 -B /opt/cv/build -DCMAKE_BUILD_TYPE=Release \
      -DOPENCV_EXTRA_MODULES_PATH=/opt/cv/opencv_contrib-4.2.0/modules -DBUILD_LIST=xfeatures2d,highgui,calib3d,video \
      -DOPENCV_ENABLE_NONFREE=ON -DOPENCV_GENERATE_PKGCONFIG=OFF -DBUILD_TESTS=OFF -DBUILD_PERF_TESTS=OFF \
      -DBUILD_EXAMPLES=OFF -DBUILD_opencv_apps=OFF -DBUILD_opencv_python3=OFF -DWITH_CUDA=OFF -DWITH_GTK=OFF \
      -DWITH_FFMPEG=OFF -DWITH_GSTREAMER=OFF -DWITH_OPENEXR=OFF -DWITH_PROTOBUF=OFF -DWITH_IPP=OFF \
 && cmake --build /opt/cv/build -j2 && cmake --install /opt/cv/build && rm -rf /opt/cv

# Headers that ATen/cuda/CUDAContextLight.h includes.
RUN apt-get update \
 && apt-get install -y --no-install-recommends libcusolver-dev-11-8 libcusparse-dev-11-8 \
 && rm -rf /var/lib/apt/lists/*

# Only the messages of livox_ros_driver are used; the driver itself needs the Livox SDK.
WORKDIR /ws/src/livox_ros_driver
RUN mkdir msg && for m in CustomMsg CustomPoint; do \
      curl -fsSL --retry 5 -o "msg/$m.msg" \
        "https://raw.githubusercontent.com/Livox-SDK/livox_ros_driver/v2.6.0/livox_ros_driver/msg/$m.msg"; done
COPY docker/livox_msgs/ ./

WORKDIR /ws/src/bev_lio_lc
COPY CMakeLists.txt package.xml ./
COPY config/ config/
COPY include/ include/
COPY launch/ launch/
COPY Log/ Log/
COPY models/ models/
COPY msg/ msg/
COPY src/ src/
# Paths of the authors' computer; the config file that m2dgr.launch names (sjtu.yaml) is m2dgr.yaml.
RUN sed -i -e 's#"home/chx/Downloads/libtorch"#/opt/libtorch/share/cmake/Torch#' \
           -e 's#/home/chx/Downloads/libtorch#/opt/libtorch#g' CMakeLists.txt \
 && sed -i 's#/home/chx/bevlio/src/BEV_LIO#/ws/src/bev_lio_lc#' include/REM.hpp \
 && cp config/m2dgr.yaml config/sjtu.yaml
WORKDIR /ws
# The messages first: the library of the node has no dependency on them.
RUN source /opt/ros/noetic/setup.bash \
 && export PATH=/usr/local/cuda-11.8/bin:$PATH CUDA_PATH=/usr/local/cuda-11.8 \
 && ARGS="-DCUDA_TOOLKIT_ROOT_DIR=/usr/local/cuda-11.8 -DPYTHON_EXECUTABLE=/usr/bin/python3 -DOpenCV_DIR=/usr/local/lib/cmake/opencv4" \
 && catkin_make -j2 $ARGS livox_ros_driver_generate_messages_cpp bev_lio_lc_generate_messages_cpp \
 && catkin_make -j2 $ARGS \
 && find /opt/libtorch/lib -name '*.a' -delete

FROM base
COPY --from=build /opt/libtorch/lib /opt/libtorch/lib
COPY --from=build /usr/local/lib/libopencv_*.so.4.2* /usr/local/lib/
COPY --from=build /ws/devel /ws/devel
COPY --from=build /ws/src /ws/src
COPY docker/ /ws/src/bev_lio_lc/docker/
# The node opens debug files in Log/ of its source folder.
# One CUDA runtime in the process: the node uses the copy that LibTorch brings.
# LibTorch opens NVRTC and its builtins by their plain names, which the zip does not have.
RUN ldconfig && ln -s "$(basename /opt/libtorch/lib/libcudart-*.so.11.0)" /opt/libtorch/lib/libcudart.so.11.0 \
 && ln -s "$(basename /opt/libtorch/lib/libnvrtc-*.so.11.2)" /opt/libtorch/lib/libnvrtc.so.11.2 \
 && ln -s "$(basename /opt/libtorch/lib/libnvrtc-builtins-*.so.11.8)" /opt/libtorch/lib/libnvrtc-builtins.so.11.8 \
 && chmod -R a+rwX /ws/src/bev_lio_lc/Log \
 && useradd -m bevlio && mkdir -p /out && chown bevlio /out
ENV HOME=/tmp ROSCONSOLE_STDOUT_LINE_BUFFERED=1 ROS_LOG_DIR=/tmp/ros_log LD_LIBRARY_PATH=/opt/libtorch/lib
USER bevlio
CMD ["/ws/src/bev_lio_lc/docker/run_demo.sh"]
