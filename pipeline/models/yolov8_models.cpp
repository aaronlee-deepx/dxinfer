#include "pipeline/models/yolov8_models.hpp"

#include "pipeline/models/coco.hpp"
#include "pipeline/models/yolov8_decode.hpp"

#include <dxrt/dxrt_cxx_api.h>

#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <sstream>
#include <stdexcept>

namespace dxmodels {

static_assert(sizeof(PpuBox) == sizeof(dxrt::DeviceBoundingBox_t), "PpuBox must match dxrt::DeviceBoundingBox_t");
static_assert(offsetof(PpuBox, score) == offsetof(dxrt::DeviceBoundingBox_t, score), "PpuBox::score offset");
static_assert(offsetof(PpuBox, label) == offsetof(dxrt::DeviceBoundingBox_t, label), "PpuBox::label offset");

namespace {

std::string describe_outputs(const dxinfer::Result& r)
{
    std::ostringstream s;
    for (const dxinfer::TensorView& t : r.tensors()) {
        s << "  " << t.name << " " << dxrt::DataTypeToString(t.dtype) << " [";
        for (size_t i = 0; i < t.shape.size(); ++i) s << (i ? "," : "") << t.shape[i];
        s << "]\n";
    }
    return s.str();
}

cv::Scalar class_color(int id)  // stable, distinct colours per class (BGR)
{
    static const cv::Scalar palette[] = {{56, 56, 255}, {151, 157, 255}, {31, 112, 255}, {29, 178, 255},
                                         {49, 210, 207}, {10, 249, 72},  {23, 204, 146}, {134, 219, 61},
                                         {52, 147, 26},  {187, 212, 0},  {168, 153, 44}, {255, 194, 0},
                                         {147, 69, 52},  {255, 115, 100}, {236, 24, 0},  {255, 56, 132}};
    return palette[(id < 0 ? -id : id) % 16];
}

int line_width(const cv::Mat& img) { return std::max(1, static_cast<int>(std::lround(std::min(img.cols, img.rows) / 400.0))); }

void label(cv::Mat& img, const std::string& text, cv::Point at, const cv::Scalar& bg)
{
    const double scale = std::max(0.4, std::min(img.cols, img.rows) / 1200.0);
    const int thick = std::max(1, static_cast<int>(scale * 2));
    int base = 0;
    const cv::Size ts = cv::getTextSize(text, cv::FONT_HERSHEY_SIMPLEX, scale, thick, &base);
    const int y = std::max(at.y, ts.height + 4);
    cv::rectangle(img, cv::Point(at.x, y - ts.height - 4), cv::Point(at.x + ts.width + 4, y), bg, cv::FILLED);
    cv::putText(img, text, cv::Point(at.x + 2, y - 3), cv::FONT_HERSHEY_SIMPLEX, scale, cv::Scalar(255, 255, 255), thick,
                cv::LINE_AA);
}

void draw_box(cv::Mat& img, const Box& b, float sx, float sy, const cv::Scalar& c, const std::string& text)
{
    const cv::Point p1(static_cast<int>(b.x1 * sx), static_cast<int>(b.y1 * sy));
    const cv::Point p2(static_cast<int>(b.x2 * sx), static_cast<int>(b.y2 * sy));
    cv::rectangle(img, p1, p2, c, line_width(img));
    if (!text.empty()) label(img, text, p1, c);
}

std::string score_text(const char* name, float score)
{
    char t[96];
    std::snprintf(t, sizeof(t), "%s %.2f", name, score);
    return t;
}

const dxinfer::TensorView* find_float(const dxinfer::Result& r, int rank, int dim1)
{
    for (const dxinfer::TensorView& t : r.tensors())
        if (t.dtype == dxrt::DataType::FLOAT && static_cast<int>(t.shape.size()) == rank &&
            (dim1 < 0 || (t.shape.size() > 1 && t.shape[1] == dim1)))
            return &t;
    return nullptr;
}

/// The FLOAT [1,C,H,W] outputs: the raw NPU heads when ONNX Runtime is off.
std::vector<RawTensor> raw_tensors(const dxinfer::Result& r)
{
    std::vector<RawTensor> out;
    for (const dxinfer::TensorView& t : r.tensors())
        if (t.dtype == dxrt::DataType::FLOAT && t.shape.size() == 4)
            out.push_back(RawTensor{t.as<float>(), t.shape});
    return out;
}

}  // namespace

// ---------------------------------------------------------------- preprocessing

void LetterboxPreprocessor::run(const cv::Mat& bgr, const dxpipe::InputSpec& spec, uint8_t* dst,
                                dxpipe::Letterbox* lb) const
{
    if (spec.channels != 3 || spec.dtype != "UINT8" || spec.planar)
        throw std::invalid_argument("LetterboxPreprocessor: needs a 3-channel UINT8 NHWC input, network wants " + spec.str());
    if (bgr.empty() || bgr.type() != CV_8UC3) throw std::invalid_argument("LetterboxPreprocessor: needs a BGR8 frame");
    *lb = dxpipe::letterbox_params(bgr.cols, bgr.rows, spec.width, spec.height);
    cv::Mat out(spec.height, spec.width, CV_8UC3, dst);
    const cv::Rect inner(lb->pad_x, lb->pad_y, lb->new_w, lb->new_h);
    cv::Mat roi = out(inner);
    const uint8_t* const roi_data = roi.data;
    if (bgr.cols == lb->new_w && bgr.rows == lb->new_h) bgr.copyTo(roi);
    else cv::resize(bgr, roi, inner.size(), 0, 0, cv::INTER_LINEAR);  // writes into the ROI: same size and type
    if (roi.data != roi_data) throw std::logic_error("LetterboxPreprocessor: resize reallocated the destination");
    cv::cvtColor(roi, roi, cv::COLOR_BGR2RGB);  // in place
    const cv::Scalar pad(114, 114, 114);
    if (inner.y > 0) out.rowRange(0, inner.y).setTo(pad);
    if (inner.y + inner.height < out.rows) out.rowRange(inner.y + inner.height, out.rows).setTo(pad);
    if (inner.x > 0) out(cv::Rect(0, inner.y, inner.x, inner.height)).setTo(pad);
    if (inner.x + inner.width < out.cols)
        out(cv::Rect(inner.x + inner.width, inner.y, out.cols - inner.x - inner.width, inner.height)).setTo(pad);
}

// ---------------------------------------------------------------- post-processing

void Yolov8PpuPostprocessor::process(const InferOutput& out, dxpipe::Packet& p) const
{
    const dxinfer::Result& r = out.result;
    const dxinfer::TensorView* bbox = nullptr;
    for (const dxinfer::TensorView& t : r.tensors())
        if (t.dtype == dxrt::DataType::BBOX) bbox = &t;
    if (!bbox)
        throw std::runtime_error("yolov8 PPU: no BBOX output; this post-processor needs a PPU-compiled model. Outputs:\n" +
                                 describe_outputs(r));
    size_t count = static_cast<size_t>(bbox->bytes / sizeof(PpuBox));
    if (bbox->shape.size() >= 2 && bbox->shape[1] >= 0) count = std::min(count, static_cast<size_t>(bbox->shape[1]));
    std::vector<Box> boxes = nms(decode_ppu(bbox->as<PpuBox>(), count, score_, classes_), nms_);
    for (Box& b : boxes) unletterbox(b, out.lb);
    std::shared_ptr<Detections> d = std::make_shared<Detections>();
    d->boxes = std::move(boxes);
    p.set_meta<Detections>(std::move(d));
}

void Yolov8PosePostprocessor::process(const InferOutput& out, dxpipe::Packet& p) const
{
    const dxinfer::Result& r = out.result;
    const dxinfer::TensorView* t = nullptr;
    for (const dxinfer::TensorView& v : r.tensors()) {
        if (v.dtype != dxrt::DataType::FLOAT || v.shape.size() < 2 || v.shape.size() > 3) continue;
        for (int64_t d : v.shape)
            if (d == 56 || d == 57) t = &v;
        if (t) break;
    }
    std::vector<Pose> poses;
    if (t) {  // ONNX Runtime on: the model's own decoded output
        poses = nms_poses(decode_pose(t->as<float>(), t->shape, score_), nms_);
    } else {  // ONNX Runtime off: the raw NPU heads, decoded here
        RawHeads h;
        std::string why;
        if (!group_raw_heads(raw_tensors(r), out.lb.in_w, out.lb.in_h, 1, kPoseKeypoints * 3, false, &h, &why))
            throw std::runtime_error("yolov8 pose: neither the decoded output [1,56,N] (ONNX Runtime on) nor the "
                                     "raw yolov8 heads (ONNX Runtime off): " + why +
                                     ". Run this model with ONNX Runtime on (multi_net_stream: --ort on). Outputs:\n" +
                                     describe_outputs(r));
        poses = nms_poses(decode_pose_raw(h, score_), nms_);
    }
    for (Pose& ps : poses) unletterbox(ps, out.lb);
    std::shared_ptr<Poses> m = std::make_shared<Poses>();
    m->poses = std::move(poses);
    p.set_meta<Poses>(std::move(m));
}

void Yolov8SegPostprocessor::process(const InferOutput& out, dxpipe::Packet& p) const
{
    const dxinfer::Result& r = out.result;
    const dxinfer::TensorView* det = find_float(r, 3, -1);
    const dxinfer::TensorView* proto = find_float(r, 4, 32);
    const float* proto_data = nullptr;
    int mh = 0, mw = 0;
    std::vector<SegCandidate> cands;
    if (det && proto) {  // ONNX Runtime on: the model's own decoded output + prototypes
        proto_data = proto->as<float>();
        mh = static_cast<int>(proto->shape[2]);
        mw = static_cast<int>(proto->shape[3]);
        cands = nms_seg(decode_seg(det->as<float>(), det->shape, score_), nms_);
    } else {  // ONNX Runtime off: the raw NPU heads, decoded here
        const std::vector<RawTensor> raw = raw_tensors(r);
        int classes = 0;  // the one channel count that is neither the box (64) nor the coefficients (32)
        for (const RawTensor& t : raw)
            if (t.shape[1] != 64 && t.shape[1] != 32) classes = static_cast<int>(t.shape[1]);
        RawHeads h;
        std::string why = "no class tensor";
        if (classes <= 0 || !group_raw_heads(raw, out.lb.in_w, out.lb.in_h, classes, 32, true, &h, &why))
            throw std::runtime_error("yolov8 seg: neither the decoded outputs [1,116,N] + [1,32,MH,MW] (ONNX Runtime on) "
                                     "nor the raw yolov8 heads (ONNX Runtime off): " + why +
                                     ". Run this model with ONNX Runtime on (multi_net_stream: --ort on). Outputs:\n" +
                                     describe_outputs(r));
        proto_data = h.proto;
        mh = h.proto_h;
        mw = h.proto_w;
        cands = nms_seg(decode_seg_raw(h, score_), nms_);
    }
    std::shared_ptr<InstanceMasks> m = std::make_shared<InstanceMasks>();
    m->lb = out.lb;
    m->items.reserve(cands.size());
    for (const SegCandidate& c : cands) {
        InstanceMask im = build_mask(c, proto_data, 32, mh, mw, out.lb.in_w, out.lb.in_h);
        unletterbox(im.box, out.lb);
        m->items.push_back(std::move(im));
    }
    p.set_meta<InstanceMasks>(std::move(m));
}

// ---------------------------------------------------------------- visualizers

void DetectionVisualizer::draw(cv::Mat& img, const dxpipe::Packet& p, float sx, float sy) const
{
    const Detections* d = p.meta<Detections>();
    if (!d) return;
    for (const Box& b : d->boxes) draw_box(img, b, sx, sy, class_color(b.class_id), score_text(coco_name(b.class_id), b.score));
}

void PoseVisualizer::draw(cv::Mat& img, const dxpipe::Packet& p, float sx, float sy) const
{
    const Poses* m = p.meta<Poses>();
    if (!m) return;
    const int lw = line_width(img);
    for (const Pose& ps : m->poses) {
        draw_box(img, ps.box, sx, sy, cv::Scalar(255, 128, 0), score_text("person", ps.box.score));
        auto pt = [&](int k) {
            const Keypoint& kp = ps.kps[static_cast<size_t>(k)];
            return cv::Point(static_cast<int>(kp.x * sx), static_cast<int>(kp.y * sy));
        };
        size_t limb = 0;
        for (const auto& l : coco_skeleton()) {
            if (ps.kps[static_cast<size_t>(l.first)].conf >= kp_conf_ && ps.kps[static_cast<size_t>(l.second)].conf >= kp_conf_)
                cv::line(img, pt(l.first), pt(l.second), class_color(static_cast<int>(limb)), lw + 1, cv::LINE_AA);
            ++limb;
        }
        for (int k = 0; k < kPoseKeypoints; ++k)
            if (ps.kps[static_cast<size_t>(k)].conf >= kp_conf_)
                cv::circle(img, pt(k), lw + 2, cv::Scalar(0, 255, 255), cv::FILLED, cv::LINE_AA);
    }
}

void InstanceSegVisualizer::draw(cv::Mat& img, const dxpipe::Packet& p, float sx, float sy) const
{
    const InstanceMasks* m = p.meta<InstanceMasks>();
    if (!m) return;
    const cv::Rect bounds(0, 0, img.cols, img.rows);
    for (const InstanceMask& it : m->items) {
        const cv::Scalar c = class_color(it.box.class_id);
        if (!it.mask.empty() && it.roi_w > 0 && it.roi_h > 0) {
            // mask ROI: network input -> frame -> canvas
            const float fx1 = m->lb.to_orig_x(static_cast<float>(it.roi_x)) * sx;
            const float fy1 = m->lb.to_orig_y(static_cast<float>(it.roi_y)) * sy;
            const float fx2 = m->lb.to_orig_x(static_cast<float>(it.roi_x + it.roi_w)) * sx;
            const float fy2 = m->lb.to_orig_y(static_cast<float>(it.roi_y + it.roi_h)) * sy;
            const cv::Rect full(static_cast<int>(std::floor(fx1)), static_cast<int>(std::floor(fy1)),
                                std::max(1, static_cast<int>(std::lround(fx2 - fx1))),
                                std::max(1, static_cast<int>(std::lround(fy2 - fy1))));
            const cv::Rect vis = full & bounds;
            if (vis.area() > 0) {
                const cv::Mat src(it.roi_h, it.roi_w, CV_8UC1, const_cast<uint8_t*>(it.mask.data()));
                cv::Mat scaled;
                cv::resize(src, scaled, full.size(), 0, 0, cv::INTER_NEAREST);
                const cv::Mat mask = scaled(cv::Rect(vis.x - full.x, vis.y - full.y, vis.width, vis.height));
                cv::Mat roi = img(vis);
                cv::Mat blended;
                cv::addWeighted(roi, 1.0 - alpha_, cv::Mat(roi.size(), roi.type(), c), alpha_, 0.0, blended);
                blended.copyTo(roi, mask);
            }
        }
        draw_box(img, it.box, sx, sy, c, score_text(coco_name(it.box.class_id), it.box.score));
    }
}

// ---------------------------------------------------------------- factories

namespace {
std::shared_ptr<const IPreprocessor> letterbox() { return std::make_shared<LetterboxPreprocessor>(); }
}  // namespace

std::shared_ptr<const IPreprocessor> Yolov8PpuFactory::createPreprocessor() const { return letterbox(); }
std::shared_ptr<const IPostprocessor> Yolov8PpuFactory::createPostprocessor() const
{
    return std::make_shared<Yolov8PpuPostprocessor>(score_, nms_);
}
std::shared_ptr<const IVisualizer> Yolov8PpuFactory::createVisualizer() const
{
    return std::make_shared<DetectionVisualizer>();
}

std::shared_ptr<const IPreprocessor> Yolov8PoseFactory::createPreprocessor() const { return letterbox(); }
std::shared_ptr<const IPostprocessor> Yolov8PoseFactory::createPostprocessor() const
{
    return std::make_shared<Yolov8PosePostprocessor>(score_, nms_);
}
std::shared_ptr<const IVisualizer> Yolov8PoseFactory::createVisualizer() const
{
    return std::make_shared<PoseVisualizer>();
}

std::shared_ptr<const IPreprocessor> Yolov8SegFactory::createPreprocessor() const { return letterbox(); }
std::shared_ptr<const IPostprocessor> Yolov8SegFactory::createPostprocessor() const
{
    return std::make_shared<Yolov8SegPostprocessor>(score_, nms_);
}
std::shared_ptr<const IVisualizer> Yolov8SegFactory::createVisualizer() const
{
    return std::make_shared<InstanceSegVisualizer>();
}

}  // namespace dxmodels
