// yolov8 output decoders, ported from dx_app (dx-runtime/dx_app/src/postprocess/):
//   yolov8_ppu/yolov8_ppu_postprocess.cpp   -> decode_ppu + nms
//   yolov8pose/yolov8pose_postprocess.cpp   -> decode_pose + nms_poses
//   yolov8seg/yolov8seg_postprocess.cpp     -> decode_seg + nms_seg + build_mask
// rewritten to take raw output pointers + shapes (what dxinfer hands back) instead of
// dxrt::TensorPtrs. Boxes come out in NETWORK-INPUT pixels; unletterbox() maps them
// to the original frame. No OpenCV, no dx-runtime: unit-tested on the host.
#pragma once

#include "pipeline/models/types.hpp"
#include "pipeline/geometry.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <string>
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

// ---------------------------------------------------------------- raw heads (ONNX Runtime off)
// With ONNX Runtime off, a yolov8 pose / seg model returns its NPU task's outputs: per scale
// (strides 8, 16, 32) a 64-channel DFL box tensor, a class-logit tensor and a keypoint (51) or
// mask-coefficient (32) tensor, plus the seg prototypes - in no particular order. The decoders below
// do the model's CPU step themselves: best class on the raw logits first, then the box (DFL) and
// keypoints / coefficients only for the anchors above the threshold. Same results as the ONNX output
// fed to decode_pose / decode_seg, without decoding all 8400 anchors.

/// One raw output tensor: FLOAT [1, C, H, W], channel-major.
struct RawTensor {
    const float* data = nullptr;
    std::vector<int64_t> shape;
};

/// One scale of a yolov8 head: channel-major planes of h * w.
struct RawScale {
    const float* box = nullptr;    ///< 64 planes: 4 sides x 16 DFL bins
    const float* cls = nullptr;    ///< `classes` planes of logits
    const float* extra = nullptr;  ///< `extra` planes: keypoints (x, y, conf) x 17, or mask coefficients
    int h = 0, w = 0, stride = 0;
};

struct RawHeads {
    std::vector<RawScale> scales;  ///< ascending stride
    int classes = 0;
    int extra = 0;
    const float* proto = nullptr;  ///< seg prototypes [proto_c, proto_h, proto_w]
    int proto_c = 0, proto_h = 0, proto_w = 0;
};

/// Sort raw tensors into heads by shape: channels tell the role (64 = box, `classes` = class logits,
/// `extra` = keypoints / coefficients), input size / H the stride. With want_proto the `extra`-channel
/// tensor at stride 4 is taken as the seg prototypes. Returns false and says why when the tensors do
/// not form this layout (e.g. a model compiled with the box decode on the NPU).
bool group_raw_heads(const std::vector<RawTensor>& tensors, int in_w, int in_h, int classes, int extra,
                     bool want_proto, RawHeads* out, std::string* why);

/// yolov8 pose from raw heads (classes 1, extra 51): network-input pixels, before NMS.
std::vector<Pose> decode_pose_raw(const RawHeads& h, float score_thr);
/// yolov8 seg from raw heads (extra 32): candidates with their coefficients, before NMS.
std::vector<SegCandidate> decode_seg_raw(const RawHeads& h, float score_thr);

/// Network-input pixels -> original-frame pixels, clamped to the frame.
void unletterbox(Box& b, const dxpipe::Letterbox& lb);
void unletterbox(Pose& p, const dxpipe::Letterbox& lb);

}  // namespace dxmodels
