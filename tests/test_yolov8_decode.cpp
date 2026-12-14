// Host tests for the yolov8 decoders (examples/common/models/yolov8_decode.*),
// ported from dx_app's yolov8_ppu / yolov8pose / yolov8seg post-processing.
// Synthetic tensors only: no NPU, no OpenCV.
#include "test_common.hpp"

#include "models/yolov8_decode.hpp"

#include <cmath>
#include <cstddef>
#include <cstring>
#include <vector>

using namespace dxmodels;
using dxpipe::letterbox_params;

static bool near(float a, float b, float eps = 1e-3f) { return std::fabs(a - b) < eps; }

static PpuBox ppu(float x, float y, float w, float h, float score, uint32_t label)
{
    PpuBox b;
    std::memset(&b, 0, sizeof(b));
    b.x = x;
    b.y = y;
    b.w = w;
    b.h = h;
    b.score = score;
    b.label = label;
    return b;
}

static void ppu_layout_matches_device_struct()
{
    CHECK(sizeof(PpuBox) == 32);
    CHECK(offsetof(PpuBox, score) == 20 && offsetof(PpuBox, label) == 24);
}

static void ppu_decode_threshold_and_corners()
{
    const std::vector<PpuBox> raw = {ppu(100, 100, 20, 40, 0.9f, 2), ppu(300, 300, 10, 10, 0.1f, 0)};
    const std::vector<Box> d = decode_ppu(raw.data(), raw.size(), 0.4f, 80);
    CHECK(d.size() == 1);
    if (d.size() == 1) {
        CHECK(near(d[0].x1, 90) && near(d[0].y1, 80) && near(d[0].x2, 110) && near(d[0].y2, 120));
        CHECK(d[0].class_id == 2 && near(d[0].score, 0.9f));
    }
    const std::vector<PpuBox> bad = {ppu(10, 10, 5, 5, 0.9f, 500)};  // label out of range: dropped
    CHECK(decode_ppu(bad.data(), bad.size(), 0.4f, 80).empty());
}

static void nms_keeps_best_of_overlapping()
{
    std::vector<Box> in(3);
    in[0] = Box{0, 0, 100, 100, 0.8f, 1};
    in[1] = Box{2, 2, 102, 102, 0.9f, 1};      // overlaps in[0], better score
    in[2] = Box{300, 300, 350, 350, 0.5f, 1};  // separate
    const std::vector<Box> out = nms(in, 0.5f);
    CHECK(out.size() == 2);
    if (out.size() == 2) CHECK(near(out[0].score, 0.9f) && near(out[1].score, 0.5f));
}

// [1, 56, N] or [1, N, 56]: cx, cy, w, h, score, 17 x (x, y, conf)
static std::vector<float> pose_tensor(bool transposed)
{
    const int N = 3, F = 56;
    std::vector<float> rows(static_cast<size_t>(N) * F, 0.f);  // row-major [N][F]
    auto set_anchor = [&](int a, float score) {
        float* r = &rows[static_cast<size_t>(a) * F];
        r[0] = 100;
        r[1] = 100;
        r[2] = 50;
        r[3] = 100;
        r[4] = score;
        for (int j = 0; j < 17; ++j) {
            r[5 + 3 * j] = 10.f + j;
            r[5 + 3 * j + 1] = 20.f + j;
            r[5 + 3 * j + 2] = 0.5f;
        }
    };
    set_anchor(0, 0.9f);
    set_anchor(1, 0.2f);  // below threshold
    set_anchor(2, 0.8f);  // duplicate of 0 -> NMS
    if (transposed) return rows;
    std::vector<float> cols(rows.size());
    for (int a = 0; a < N; ++a)
        for (int f = 0; f < F; ++f) cols[static_cast<size_t>(f) * N + a] = rows[static_cast<size_t>(a) * F + f];
    return cols;
}

static void pose_both_layouts()
{
    const std::vector<float> std_layout = pose_tensor(false);
    const std::vector<float> ort_layout = pose_tensor(true);
    const std::vector<Pose> a = nms_poses(decode_pose(std_layout.data(), {1, 56, 3}, 0.3f), 0.45f);
    const std::vector<Pose> b = nms_poses(decode_pose(ort_layout.data(), {1, 3, 56}, 0.3f), 0.45f);
    CHECK(a.size() == 1 && b.size() == 1);
    if (a.size() == 1 && b.size() == 1) {
        CHECK(near(a[0].box.x1, 75) && near(a[0].box.y1, 50) && near(a[0].box.x2, 125) && near(a[0].box.y2, 150));
        CHECK(near(a[0].box.score, 0.9f));
        CHECK(near(a[0].kps[0].x, 10) && near(a[0].kps[16].y, 36) && near(a[0].kps[5].conf, 0.5f));
        CHECK(near(a[0].box.x1, b[0].box.x1) && near(a[0].kps[16].x, b[0].kps[16].x));
    }
    CHECK(decode_pose(std_layout.data(), {1, 20, 3}, 0.3f).empty());  // too few features
}

static void seg_decode_and_mask()
{
    const int N = 4, C = 80, F = 4 + C + 32;
    std::vector<float> det(static_cast<size_t>(F) * N, 0.f);  // [1, F, N]
    auto at = [&](int f, int a) -> float& { return det[static_cast<size_t>(f) * N + a]; };
    at(0, 1) = 320;      // cx
    at(1, 1) = 320;      // cy
    at(2, 1) = 64;       // w
    at(3, 1) = 64;       // h
    at(4 + 5, 1) = 0.8f;  // class 5
    at(4 + C + 0, 1) = 1.f;  // mask coefficient 0
    const int MH = 160, MW = 160;
    std::vector<float> proto(static_cast<size_t>(32) * MH * MW, 0.f);
    for (int i = 0; i < MH * MW; ++i) proto[static_cast<size_t>(i)] = 10.f;  // plane 0: sigmoid ~ 1

    std::vector<SegCandidate> c = nms_seg(decode_seg(det.data(), {1, F, N}, 0.3f), 0.45f);
    CHECK(c.size() == 1);
    if (c.size() != 1) return;
    CHECK(c[0].box.class_id == 5 && near(c[0].box.x1, 288) && near(c[0].box.y2, 352));
    CHECK(c[0].coef.size() == 32 && near(c[0].coef[0], 1.f));

    const InstanceMask m = build_mask(c[0], proto.data(), 32, MH, MW, 640, 640);
    CHECK(m.roi_x == 288 && m.roi_y == 288 && m.roi_w == 64 && m.roi_h == 64);
    CHECK(m.mask.size() == 64u * 64u);
    bool all_on = !m.mask.empty();
    for (uint8_t v : m.mask) all_on = all_on && v == 255;
    CHECK(all_on);

    std::vector<float> low = det;
    low[static_cast<size_t>(4 + 5) * N + 1] = 0.1f;
    CHECK(decode_seg(low.data(), {1, F, N}, 0.3f).empty());
}

static void unletterbox_to_frame()
{
    const dxpipe::Letterbox lb = letterbox_params(1920, 1080, 640, 640);
    Box b{0, 140, 640, 500, 0.9f, 0};
    unletterbox(b, lb);
    CHECK(near(b.x1, 0) && near(b.y1, 0) && near(b.x2, 1920) && near(b.y2, 1080));
    Box out{-50, 100, 700, 600, 0.9f, 0};  // outside the image area: clamped
    unletterbox(out, lb);
    CHECK(near(out.x1, 0) && near(out.y1, 0) && near(out.x2, 1920) && near(out.y2, 1080));
    Pose p;
    p.box = Box{320, 320, 330, 330, 0.9f, 0};
    p.kps[0] = Keypoint{320, 320, 0.9f};
    unletterbox(p, lb);
    CHECK(near(p.kps[0].x, 960) && near(p.kps[0].y, 540));
}

int main()
{
    RUN(ppu_layout_matches_device_struct);
    RUN(ppu_decode_threshold_and_corners);
    RUN(nms_keeps_best_of_overlapping);
    RUN(pose_both_layouts);
    RUN(seg_decode_and_mask);
    RUN(unletterbox_to_frame);
    return report("test_yolov8_decode");
}
