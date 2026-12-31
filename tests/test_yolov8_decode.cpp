// Host tests for the yolov8 decoders (pipeline/models/yolov8_decode.*),
// ported from dx_app's yolov8_ppu / yolov8pose / yolov8seg post-processing.
// Synthetic tensors only: no NPU, no OpenCV.
#include "test_common.hpp"

#include "pipeline/models/yolov8_decode.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstring>
#include <random>
#include <string>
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

// ---------------------------------------------------------------- raw heads (ONNX Runtime off)
// A small model: 64x64 input, strides 8 / 16 / 32 -> grids 8x8, 4x4, 2x2 (84 anchors).
namespace {

const int kIn = 64;
const int kStrides[3] = {8, 16, 32};

struct RawModel {
    int classes, extra;
    std::vector<std::vector<float>> box, cls, ext;  // per scale, channel-major [C][H*W]
    std::vector<float> proto;                       // [32][16][16] for seg
};

float sig(float x) { return 1.f / (1.f + std::exp(-x)); }

RawModel random_model(int classes, int extra, bool proto, unsigned seed, int hot)
{
    std::mt19937 rng(seed);
    std::normal_distribution<float> cold(-8.f, 1.f), any(0.f, 1.5f);
    std::uniform_real_distribution<float> warm(0.5f, 4.f);
    RawModel m{classes, extra, {}, {}, {}, {}};
    for (int st : kStrides) {
        const int g = kIn / st, hw = g * g;
        std::vector<float> b(static_cast<size_t>(64) * hw), c(static_cast<size_t>(classes) * hw),
            e(static_cast<size_t>(extra) * hw);
        for (float& v : b) v = any(rng);
        for (float& v : c) v = cold(rng);
        for (float& v : e) v = any(rng);
        m.box.push_back(b);
        m.cls.push_back(c);
        m.ext.push_back(e);
    }
    std::uniform_int_distribution<int> pick_scale(0, 2), pick_cls(0, classes - 1);
    for (int k = 0; k < hot; ++k) {  // a few anchors well above any threshold
        const int s = pick_scale(rng), g = kIn / kStrides[s], hw = g * g;
        std::uniform_int_distribution<int> pick_i(0, hw - 1);
        m.cls[static_cast<size_t>(s)][static_cast<size_t>(pick_cls(rng)) * hw + static_cast<size_t>(pick_i(rng))] = warm(rng);
    }
    if (proto) {
        m.proto.resize(static_cast<size_t>(32) * 16 * 16);
        for (float& v : m.proto) v = any(rng);
    }
    return m;
}

/// The raw tensors in a deliberately scrambled order (the NPU's order is not by scale either).
std::vector<RawTensor> tensors_of(const RawModel& m)
{
    std::vector<RawTensor> t;
    for (int s = 2; s >= 0; --s) {
        const int64_t g = kIn / kStrides[s];
        t.push_back(RawTensor{m.ext[static_cast<size_t>(s)].data(), {1, m.extra, g, g}});
        t.push_back(RawTensor{m.cls[static_cast<size_t>(s)].data(), {1, m.classes, g, g}});
        if (s == 1 && !m.proto.empty()) t.push_back(RawTensor{m.proto.data(), {1, 32, 16, 16}});
        t.push_back(RawTensor{m.box[static_cast<size_t>(s)].data(), {1, 64, g, g}});
    }
    return t;
}

/// Independent reference: what the model's ONNX CPU step computes, [4 + classes + extra, N]
/// (cx, cy, w, h, sigmoid(class)..., keypoints decoded / mask coefficients as is).
std::vector<float> full_decode(const RawModel& m, bool pose, int* anchors)
{
    int n = 0;
    for (int st : kStrides) n += (kIn / st) * (kIn / st);
    *anchors = n;
    const int rows = 4 + m.classes + m.extra;
    std::vector<float> out(static_cast<size_t>(rows) * n);
    int a = 0;
    for (int s = 0; s < 3; ++s) {
        const int g = kIn / kStrides[s], hw = g * g;
        const float st = static_cast<float>(kStrides[s]);
        for (int i = 0; i < hw; ++i, ++a) {
            float d[4];
            for (int side = 0; side < 4; ++side) {  // DFL: softmax over 16 bins, expected bin
                double sum = 0, acc = 0;
                for (int k = 0; k < 16; ++k) {
                    const double e = std::exp(m.box[static_cast<size_t>(s)][static_cast<size_t>(side * 16 + k) * hw + i]);
                    sum += e;
                    acc += e * k;
                }
                d[side] = static_cast<float>(acc / sum);
            }
            const float ax = static_cast<float>(i % g) + 0.5f, ay = static_cast<float>(i / g) + 0.5f;
            const float x1 = ax - d[0], y1 = ay - d[1], x2 = ax + d[2], y2 = ay + d[3];
            auto at = [&](int row) -> float& { return out[static_cast<size_t>(row) * n + a]; };
            at(0) = (x1 + x2) * 0.5f * st;
            at(1) = (y1 + y2) * 0.5f * st;
            at(2) = (x2 - x1) * st;
            at(3) = (y2 - y1) * st;
            for (int c = 0; c < m.classes; ++c) at(4 + c) = sig(m.cls[static_cast<size_t>(s)][static_cast<size_t>(c) * hw + i]);
            for (int e = 0; e < m.extra; ++e) {
                const float v = m.ext[static_cast<size_t>(s)][static_cast<size_t>(e) * hw + i];
                float r = v;
                if (pose) r = (e % 3 == 0) ? (v * 2.f + (ax - 0.5f)) * st : (e % 3 == 1) ? (v * 2.f + (ay - 0.5f)) * st : sig(v);
                at(4 + m.classes + e) = r;
            }
        }
    }
    return out;
}

template <class T, class K>
void sort_by_score(std::vector<T>& v, K key)
{
    std::sort(v.begin(), v.end(), [&](const T& a, const T& b) { return key(a).score > key(b).score; });
}

}  // namespace

static void raw_heads_grouping()
{
    const RawModel pose = random_model(1, 51, false, 1, 3);
    RawHeads h;
    std::string why;
    CHECK(group_raw_heads(tensors_of(pose), kIn, kIn, 1, 51, false, &h, &why));
    CHECK(why.empty());
    CHECK(h.scales.size() == 3);
    for (size_t s = 0; s < h.scales.size(); ++s) {
        CHECK(h.scales[s].stride == kStrides[s]);  // sorted 8, 16, 32 whatever the input order
        CHECK(h.scales[s].box == pose.box[s].data());
        CHECK(h.scales[s].cls == pose.cls[s].data());
        CHECK(h.scales[s].extra == pose.ext[s].data());
    }
    CHECK(h.proto == nullptr);

    const RawModel seg = random_model(80, 32, true, 2, 3);
    CHECK(group_raw_heads(tensors_of(seg), kIn, kIn, 80, 32, true, &h, &why));
    CHECK(h.proto == seg.proto.data() && h.proto_c == 32 && h.proto_h == 16 && h.proto_w == 16);
    CHECK(h.scales.size() == 3 && h.scales[0].extra == seg.ext[0].data());

    // refused, with a reason: a scale's class tensor missing
    std::vector<RawTensor> t = tensors_of(pose);
    t.erase(std::remove_if(t.begin(), t.end(), [](const RawTensor& x) { return x.shape[1] == 1 && x.shape[2] == 4; }), t.end());
    why.clear();
    CHECK(!group_raw_heads(t, kIn, kIn, 1, 51, false, &h, &why));
    CHECK(!why.empty());
    // refused: box decode already done on the NPU (n-pose style [1,1,4,N] distances)
    std::vector<float> dist(4 * 84);
    t = tensors_of(pose);
    t.erase(std::remove_if(t.begin(), t.end(), [](const RawTensor& x) { return x.shape[1] == 64; }), t.end());
    t.push_back(RawTensor{dist.data(), {1, 1, 4, 84}});
    why.clear();
    CHECK(!group_raw_heads(t, kIn, kIn, 1, 51, false, &h, &why));
    CHECK(!why.empty());
    // refused: seg without prototypes
    t = tensors_of(seg);
    t.erase(std::remove_if(t.begin(), t.end(), [](const RawTensor& x) { return x.shape[2] == 16; }), t.end());
    CHECK(!group_raw_heads(t, kIn, kIn, 80, 32, true, &h, &why));
}

static void pose_raw_known_values()
{
    RawModel m = random_model(1, 51, false, 3, 0);  // all cold: nothing above threshold
    const int g = 8, hw = g * g, i = 2 * g + 3;     // stride 8, cell x 3, y 2
    std::vector<float>& box = m.box[0];
    const int want[4] = {1, 2, 3, 4};               // left, top, right, bottom in cells
    for (int side = 0; side < 4; ++side)
        for (int k = 0; k < 16; ++k) box[static_cast<size_t>(side * 16 + k) * hw + i] = (k == want[side]) ? 30.f : 0.f;
    m.cls[0][static_cast<size_t>(i)] = 2.f;
    m.ext[0][static_cast<size_t>(0) * hw + i] = 0.25f;   // keypoint 0 x
    m.ext[0][static_cast<size_t>(1) * hw + i] = -0.25f;  // keypoint 0 y
    m.ext[0][static_cast<size_t>(2) * hw + i] = 0.f;     // keypoint 0 conf
    RawHeads h;
    std::string why;
    CHECK(group_raw_heads(tensors_of(m), kIn, kIn, 1, 51, false, &h, &why));
    const std::vector<Pose> p = decode_pose_raw(h, 0.3f);
    CHECK(p.size() == 1);
    if (p.size() != 1) return;
    // centre (3.5, 2.5) cells, stride 8
    CHECK(near(p[0].box.x1, 20.f) && near(p[0].box.y1, 4.f) && near(p[0].box.x2, 52.f) && near(p[0].box.y2, 52.f));
    CHECK(near(p[0].box.score, sig(2.f)));
    CHECK(near(p[0].kps[0].x, 28.f) && near(p[0].kps[0].y, 12.f) && near(p[0].kps[0].conf, 0.5f));
}

static void pose_raw_matches_full_decode()
{
    for (unsigned seed = 10; seed < 15; ++seed) {
        const RawModel m = random_model(1, 51, false, seed, 12);
        int n = 0;
        const std::vector<float> full = full_decode(m, true, &n);
        std::vector<Pose> ref = decode_pose(full.data(), {1, 56, n}, 0.3f);
        RawHeads h;
        std::string why;
        CHECK(group_raw_heads(tensors_of(m), kIn, kIn, 1, 51, false, &h, &why));
        std::vector<Pose> got = decode_pose_raw(h, 0.3f);
        CHECK(!ref.empty());
        CHECK(got.size() == ref.size());
        if (got.size() != ref.size()) continue;
        auto key = [](const Pose& p) -> const Box& { return p.box; };
        sort_by_score(ref, key);
        sort_by_score(got, key);
        for (size_t k = 0; k < ref.size(); ++k) {
            CHECK(near(got[k].box.x1, ref[k].box.x1) && near(got[k].box.y1, ref[k].box.y1));
            CHECK(near(got[k].box.x2, ref[k].box.x2) && near(got[k].box.y2, ref[k].box.y2));
            CHECK(near(got[k].box.score, ref[k].box.score));
            for (int j = 0; j < kPoseKeypoints; ++j) {
                CHECK(near(got[k].kps[static_cast<size_t>(j)].x, ref[k].kps[static_cast<size_t>(j)].x));
                CHECK(near(got[k].kps[static_cast<size_t>(j)].y, ref[k].kps[static_cast<size_t>(j)].y));
                CHECK(near(got[k].kps[static_cast<size_t>(j)].conf, ref[k].kps[static_cast<size_t>(j)].conf));
            }
        }
    }
}

static void seg_raw_matches_full_decode()
{
    for (unsigned seed = 20; seed < 25; ++seed) {
        const RawModel m = random_model(80, 32, true, seed, 12);
        int n = 0;
        const std::vector<float> full = full_decode(m, false, &n);
        std::vector<SegCandidate> ref = decode_seg(full.data(), {1, 116, n}, 0.3f);
        RawHeads h;
        std::string why;
        CHECK(group_raw_heads(tensors_of(m), kIn, kIn, 80, 32, true, &h, &why));
        std::vector<SegCandidate> got = decode_seg_raw(h, 0.3f);
        CHECK(!ref.empty());
        CHECK(got.size() == ref.size());
        if (got.size() != ref.size()) continue;
        auto key = [](const SegCandidate& c) -> const Box& { return c.box; };
        sort_by_score(ref, key);
        sort_by_score(got, key);
        for (size_t k = 0; k < ref.size(); ++k) {
            CHECK(near(got[k].box.x1, ref[k].box.x1) && near(got[k].box.y1, ref[k].box.y1));
            CHECK(near(got[k].box.x2, ref[k].box.x2) && near(got[k].box.y2, ref[k].box.y2));
            CHECK(near(got[k].box.score, ref[k].box.score) && got[k].box.class_id == ref[k].box.class_id);
            CHECK(got[k].coef.size() == 32 && got[k].coef == ref[k].coef);
        }
    }
}

int main()
{
    RUN(ppu_layout_matches_device_struct);
    RUN(ppu_decode_threshold_and_corners);
    RUN(nms_keeps_best_of_overlapping);
    RUN(pose_both_layouts);
    RUN(seg_decode_and_mask);
    RUN(unletterbox_to_frame);
    RUN(raw_heads_grouping);
    RUN(pose_raw_known_values);
    RUN(pose_raw_matches_full_decode);
    RUN(seg_raw_matches_full_decode);
    return report("test_yolov8_decode");
}
