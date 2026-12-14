// yolov8 output decoders, ported from dx_app (dx-runtime/dx_app/src/postprocess/):
//   yolov8_ppu/yolov8_ppu_postprocess.cpp   -> decode_ppu + nms
//   yolov8pose/yolov8pose_postprocess.cpp   -> decode_pose + nms_poses
//   yolov8seg/yolov8seg_postprocess.cpp     -> decode_seg + nms_seg + build_mask
// rewritten to take raw output pointers + shapes (what dxinfer hands back) instead of
// dxrt::TensorPtrs. Boxes come out in NETWORK-INPUT pixels; unletterbox() maps them
// to the original frame. No OpenCV, no dx-runtime: unit-tested on the host.
#pragma once

#include "models/types.hpp"
#include "pipeline/geometry.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace dxmodels {

/// One PPU detection, byte-for-byte dxrt::DeviceBoundingBox_t (dxrt_cxx_api.h, 32 bytes).
/// x, y, w, h: box centre and size in network-input pixels (yolov8 PPU).
struct PpuBox {
    float x, y, w, h;
    uint8_t grid_y, grid_x, box_idx, layer_idx;
    float score;
    uint32_t label;
    char padding[4];
};
static_assert(sizeof(PpuBox) == 32, "PpuBox must match dxrt::DeviceBoundingBox_t");

/// PPU output (dtype BBOX, shape [1, count]): score filter, centre -> corners.
std::vector<Box> decode_ppu(const PpuBox* boxes, size_t count, float score_thr, int num_classes);

/// Greedy NMS by score, class-agnostic (as dx_app's yolov8 post-processors).
std::vector<Box> nms(std::vector<Box> boxes, float iou_thr);

/// yolov8 pose: one tensor [1, 56, N] (or [1, N, 56] / [N, 56]):
/// cx, cy, w, h, score, 17 x (x, y, conf). 57 columns = end-to-end (x1, y1, x2, y2, score, cls, kps).
std::vector<Pose> decode_pose(const float* data, const std::vector<int64_t>& shape, float score_thr);
std::vector<Pose> nms_poses(std::vector<Pose> poses, float iou_thr);

/// yolov8 seg candidate before its mask is built.
struct SegCandidate {
    Box box;                 ///< network-input pixels
    std::vector<float> coef; ///< mask coefficients (32)
};

/// yolov8 seg detection tensor [1, 4 + C + 32, N] (cx, cy, w, h, C class scores, 32 coefficients),
/// or end-to-end [1, N, 4 + 1 + 1 + 32] (x1, y1, x2, y2, score, class, coefficients).
std::vector<SegCandidate> decode_seg(const float* data, const std::vector<int64_t>& shape, float score_thr);
std::vector<SegCandidate> nms_seg(std::vector<SegCandidate> c, float iou_thr);

/// Mask of one candidate from the prototypes [proto_c, mh, mw]: coefficients . prototypes over the
/// box ROI only, sigmoid, bilinear upsample to the box at network-input resolution, threshold 0.5.
InstanceMask build_mask(const SegCandidate& c, const float* proto, int proto_c, int mh, int mw, int in_w, int in_h);

/// Network-input pixels -> original-frame pixels, clamped to the frame.
void unletterbox(Box& b, const dxpipe::Letterbox& lb);
void unletterbox(Pose& p, const dxpipe::Letterbox& lb);

}  // namespace dxmodels
