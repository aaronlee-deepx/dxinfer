// Result types the model post-processors attach to a Packet as metadata.
// All coordinates are in ORIGINAL-FRAME pixels unless noted otherwise.
// No OpenCV, no dx-runtime.
#pragma once

#include "pipeline/geometry.hpp"

#include <array>
#include <cstdint>
#include <vector>

namespace dxmodels {

struct Box {
    float x1 = 0, y1 = 0, x2 = 0, y2 = 0;
    float score = 0;
    int class_id = 0;

    float area() const { return (x2 > x1 && y2 > y1) ? (x2 - x1) * (y2 - y1) : 0.f; }
};

float iou(const Box& a, const Box& b);

struct Keypoint {
    float x = 0, y = 0, conf = 0;
};

constexpr int kPoseKeypoints = 17;  ///< COCO keypoints

struct Pose {
    Box box;  ///< class_id is always 0 (person)
    std::array<Keypoint, kPoseKeypoints> kps{};
};

/// One instance mask. The mask covers the detection box in NETWORK-INPUT pixels
/// (roi_* below) at input resolution, 0/255; the renderer maps it to the frame.
struct InstanceMask {
    Box box;  ///< frame pixels
    int roi_x = 0, roi_y = 0, roi_w = 0, roi_h = 0;  ///< network-input pixels
    std::vector<uint8_t> mask;                        ///< roi_w * roi_h
};

// ---- packet metadata (Packet::set_meta / meta) ----------------------------
struct Detections {
    std::vector<Box> boxes;
};
struct Poses {
    std::vector<Pose> poses;
};
struct InstanceMasks {
    std::vector<InstanceMask> items;
    dxpipe::Letterbox lb;  ///< to map roi_* from network input to the frame
};

}  // namespace dxmodels
