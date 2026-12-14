#include "models/yolov8_decode.hpp"

#include <algorithm>
#include <cmath>
#include <numeric>
#include <utility>

namespace dxmodels {

float iou(const Box& a, const Box& b)
{
    const float l = std::max(a.x1, b.x1), t = std::max(a.y1, b.y1);
    const float r = std::min(a.x2, b.x2), btm = std::min(a.y2, b.y2);
    if (r <= l || btm <= t) return 0.f;
    const float inter = (r - l) * (btm - t);
    const float uni = a.area() + b.area() - inter;
    return uni > 0 ? inter / uni : 0.f;
}

namespace {

/// Greedy NMS by box score over any item type with a Box reachable through `box_of`.
template <class T, class BoxOf>
std::vector<T> greedy_nms(std::vector<T> items, float iou_thr, BoxOf box_of)
{
    std::vector<size_t> idx(items.size());
    std::iota(idx.begin(), idx.end(), 0);
    std::stable_sort(idx.begin(), idx.end(),
                     [&](size_t a, size_t b) { return box_of(items[a]).score > box_of(items[b]).score; });
    std::vector<bool> suppressed(items.size(), false);
    std::vector<T> kept;
    for (size_t i = 0; i < idx.size(); ++i) {
        if (suppressed[idx[i]]) continue;
        kept.push_back(std::move(items[idx[i]]));
        const Box& k = box_of(kept.back());
        for (size_t j = i + 1; j < idx.size(); ++j)
            if (!suppressed[idx[j]] && iou(k, box_of(items[idx[j]])) > iou_thr) suppressed[idx[j]] = true;
    }
    return kept;
}

float sigmoid(float x) { return 1.f / (1.f + std::exp(-x)); }

}  // namespace

// ---------------------------------------------------------------- PPU (yolov8_ppu_postprocess.cpp)

std::vector<Box> decode_ppu(const PpuBox* boxes, size_t count, float score_thr, int num_classes)
{
    std::vector<Box> out;
    if (!boxes) return out;
    for (size_t i = 0; i < count; ++i) {
        const PpuBox& p = boxes[i];
        if (p.score < score_thr) continue;
        if (static_cast<int>(p.label) >= num_classes) continue;
        Box b;
        b.x1 = p.x - p.w / 2;  // yolov8 PPU: centre format
        b.y1 = p.y - p.h / 2;
        b.x2 = p.x + p.w / 2;
        b.y2 = p.y + p.h / 2;
        b.score = p.score;
        b.class_id = static_cast<int>(p.label);
        out.push_back(b);
    }
    return out;
}

std::vector<Box> nms(std::vector<Box> boxes, float iou_thr)
{
    return greedy_nms(std::move(boxes), iou_thr, [](const Box& b) -> const Box& { return b; });
}

// ---------------------------------------------------------------- pose (yolov8pose_postprocess.cpp)

std::vector<Pose> decode_pose(const float* data, const std::vector<int64_t>& shape, float score_thr)
{
    std::vector<Pose> out;
    if (!data) return out;
    const int kps_count = kPoseKeypoints * 3;  // 51
    int features = 0, anchors = 0;
    bool transposed = false;  // true: [N, F] rows; false: [F, N] columns
    if (shape.size() == 3) {
        const int d1 = static_cast<int>(shape[1]), d2 = static_cast<int>(shape[2]);
        if (d1 == 5 + kps_count || d1 == 6 + kps_count) {
            features = d1;
            anchors = d2;
        } else {
            anchors = d1;
            features = d2;
            transposed = true;
        }
    } else if (shape.size() == 2) {
        anchors = static_cast<int>(shape[0]);
        features = static_cast<int>(shape[1]);
        transposed = true;
    } else {
        return out;
    }
    if (features < 5 + kps_count || anchors <= 0) return out;
    const bool end_to_end = features > 5 + kps_count;  // 57: x1,y1,x2,y2,score,cls,kps
    const int kps_start = end_to_end ? 6 : 5;

    for (int i = 0; i < anchors; ++i) {
        auto v = [&](int f) {
            return transposed ? data[static_cast<size_t>(i) * features + f] : data[static_cast<size_t>(f) * anchors + i];
        };
        const float score = v(4);
        if (score < score_thr) continue;
        Pose p;
        if (end_to_end) {
            p.box.x1 = v(0);
            p.box.y1 = v(1);
            p.box.x2 = v(2);
            p.box.y2 = v(3);
        } else {
            const float cx = v(0), cy = v(1), w = v(2), h = v(3);
            p.box.x1 = cx - w * 0.5f;
            p.box.y1 = cy - h * 0.5f;
            p.box.x2 = cx + w * 0.5f;
            p.box.y2 = cy + h * 0.5f;
        }
        p.box.score = score;
        p.box.class_id = 0;
        for (int k = 0; k < kPoseKeypoints; ++k) {
            p.kps[static_cast<size_t>(k)].x = v(kps_start + 3 * k);
            p.kps[static_cast<size_t>(k)].y = v(kps_start + 3 * k + 1);
            p.kps[static_cast<size_t>(k)].conf = v(kps_start + 3 * k + 2);
        }
        out.push_back(p);
    }
    return out;
}

std::vector<Pose> nms_poses(std::vector<Pose> poses, float iou_thr)
{
    return greedy_nms(std::move(poses), iou_thr, [](const Pose& p) -> const Box& { return p.box; });
}

// ---------------------------------------------------------------- seg (yolov8seg_postprocess.cpp)

std::vector<SegCandidate> decode_seg(const float* data, const std::vector<int64_t>& shape, float score_thr)
{
    std::vector<SegCandidate> out;
    if (!data || shape.size() < 3) return out;
    const int d1 = static_cast<int>(shape[shape.size() - 2]);
    const int d2 = static_cast<int>(shape[shape.size() - 1]);
    const int kMasks = 32;

    // end-to-end rows have exactly 4 + 1 + 1 + 32 = 38 columns. (dx_app tests "d2 < 100", which
    // misreads a pre-NMS tensor with few anchors; real pre-NMS output is [1, 116, 8400].)
    if (d2 == 6 + kMasks) {  // end-to-end [1, N, 38]
        const int rows = d1, cols = d2, coefs = cols - 6;
        if (coefs <= 0) return out;
        for (int i = 0; i < rows; ++i) {
            const float* r = data + static_cast<size_t>(i) * cols;
            if (r[4] < score_thr) continue;
            SegCandidate c;
            c.box = Box{r[0], r[1], r[2], r[3], r[4], static_cast<int>(r[5])};
            c.coef.assign(r + 6, r + 6 + coefs);
            out.push_back(std::move(c));
        }
        return out;
    }

    // pre-NMS [1, 4 + C + 32, N]
    const int features = d1, anchors = d2;
    const int classes = features - 4 - kMasks;
    if (classes <= 0) return out;
    std::vector<float> best(static_cast<size_t>(anchors), 0.f);
    std::vector<int> best_cls(static_cast<size_t>(anchors), -1);
    for (int c = 0; c < classes; ++c) {  // class-major: sequential memory access
        const float* s = data + static_cast<size_t>(4 + c) * anchors;
        for (int i = 0; i < anchors; ++i) {
            if (s[i] > best[static_cast<size_t>(i)]) {
                best[static_cast<size_t>(i)] = s[i];
                best_cls[static_cast<size_t>(i)] = c;
            }
        }
    }
    const float* coef_base = data + static_cast<size_t>(4 + classes) * anchors;
    for (int i = 0; i < anchors; ++i) {
        const float score = best[static_cast<size_t>(i)];
        if (score < score_thr || best_cls[static_cast<size_t>(i)] < 0) continue;
        const float cx = data[i], cy = data[static_cast<size_t>(anchors) + i];
        const float w = data[static_cast<size_t>(2) * anchors + i], h = data[static_cast<size_t>(3) * anchors + i];
        SegCandidate c;
        c.box = Box{cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2, score, best_cls[static_cast<size_t>(i)]};
        c.coef.resize(kMasks);
        for (int j = 0; j < kMasks; ++j) c.coef[static_cast<size_t>(j)] = coef_base[static_cast<size_t>(j) * anchors + i];
        out.push_back(std::move(c));
    }
    return out;
}

std::vector<SegCandidate> nms_seg(std::vector<SegCandidate> c, float iou_thr)
{
    return greedy_nms(std::move(c), iou_thr, [](const SegCandidate& s) -> const Box& { return s.box; });
}

InstanceMask build_mask(const SegCandidate& c, const float* proto, int proto_c, int mh, int mw, int in_w, int in_h)
{
    InstanceMask m;
    m.box = c.box;
    if (!proto || proto_c <= 0 || mh <= 0 || mw <= 0 || in_w <= 0 || in_h <= 0) return m;
    if (static_cast<int>(c.coef.size()) != proto_c) return m;

    // 1. box in network-input pixels (target ROI)
    const int x1 = std::max(0, static_cast<int>(c.box.x1));
    const int y1 = std::max(0, static_cast<int>(c.box.y1));
    const int x2 = std::min(in_w, static_cast<int>(c.box.x2));
    const int y2 = std::min(in_h, static_cast<int>(c.box.y2));
    if (x1 >= x2 || y1 >= y2) return m;

    // 2. the same ROI in prototype space (source ROI)
    const float sx = static_cast<float>(mw) / static_cast<float>(in_w);
    const float sy = static_cast<float>(mh) / static_cast<float>(in_h);
    const int mx1 = std::max(0, static_cast<int>(std::floor(static_cast<float>(x1) * sx)));
    const int my1 = std::max(0, static_cast<int>(std::floor(static_cast<float>(y1) * sy)));
    const int mx2 = std::min(mw, static_cast<int>(std::ceil(static_cast<float>(x2) * sx)));
    const int my2 = std::min(mh, static_cast<int>(std::ceil(static_cast<float>(y2) * sy)));
    const int rw = mx2 - mx1, rh = my2 - my1;
    if (rw <= 0 || rh <= 0) return m;

    // 3. coefficients . prototypes over the source ROI only, then sigmoid
    std::vector<float> roi(static_cast<size_t>(rw) * rh, 0.f);
    const size_t plane = static_cast<size_t>(mh) * mw;
    for (int k = 0; k < proto_c; ++k) {
        const float coef = c.coef[static_cast<size_t>(k)];
        const float* p = proto + static_cast<size_t>(k) * plane;
        for (int y = 0; y < rh; ++y) {
            const float* src = p + static_cast<size_t>(my1 + y) * mw + mx1;
            float* dst = roi.data() + static_cast<size_t>(y) * rw;
            for (int x = 0; x < rw; ++x) dst[x] += coef * src[x];
        }
    }
    for (float& v : roi) v = sigmoid(v);

    // 4. bilinear upsample to the box at input resolution, binarize at 0.5
    m.roi_x = x1;
    m.roi_y = y1;
    m.roi_w = x2 - x1;
    m.roi_h = y2 - y1;
    m.mask.assign(static_cast<size_t>(m.roi_w) * m.roi_h, 0);
    for (int y = y1; y < y2; ++y) {
        const float fy = static_cast<float>(y) * sy - static_cast<float>(my1);
        int y0 = static_cast<int>(fy);
        const int y1i = std::min(y0 + 1, rh - 1);
        const float dy = fy - static_cast<float>(y0);
        y0 = std::max(0, std::min(y0, rh - 1));
        uint8_t* row = m.mask.data() + static_cast<size_t>(y - y1) * m.roi_w;
        for (int x = x1; x < x2; ++x) {
            const float fx = static_cast<float>(x) * sx - static_cast<float>(mx1);
            int x0 = static_cast<int>(fx);
            const int x1i = std::min(x0 + 1, rw - 1);
            const float dx = fx - static_cast<float>(x0);
            x0 = std::max(0, std::min(x0, rw - 1));
            const float v00 = roi[static_cast<size_t>(y0) * rw + x0], v01 = roi[static_cast<size_t>(y0) * rw + x1i];
            const float v10 = roi[static_cast<size_t>(y1i) * rw + x0], v11 = roi[static_cast<size_t>(y1i) * rw + x1i];
            const float v = (v00 * (1 - dx) + v01 * dx) * (1 - dy) + (v10 * (1 - dx) + v11 * dx) * dy;
            row[x - x1] = v > 0.5f ? 255 : 0;
        }
    }
    return m;
}

// ---------------------------------------------------------------- letterbox -> frame

namespace {
float clampf(float v, float lo, float hi) { return std::max(lo, std::min(v, hi)); }
}  // namespace

void unletterbox(Box& b, const dxpipe::Letterbox& lb)
{
    if (lb.scale <= 0) return;
    const float W = static_cast<float>(lb.orig_w), H = static_cast<float>(lb.orig_h);
    b.x1 = clampf(lb.to_orig_x(b.x1), 0, W);
    b.y1 = clampf(lb.to_orig_y(b.y1), 0, H);
    b.x2 = clampf(lb.to_orig_x(b.x2), 0, W);
    b.y2 = clampf(lb.to_orig_y(b.y2), 0, H);
}

void unletterbox(Pose& p, const dxpipe::Letterbox& lb)
{
    unletterbox(p.box, lb);
    if (lb.scale <= 0) return;
    const float W = static_cast<float>(lb.orig_w), H = static_cast<float>(lb.orig_h);
    for (Keypoint& k : p.kps) {
        k.x = clampf(lb.to_orig_x(k.x), 0, W);
        k.y = clampf(lb.to_orig_y(k.y), 0, H);
    }
}

}  // namespace dxmodels
