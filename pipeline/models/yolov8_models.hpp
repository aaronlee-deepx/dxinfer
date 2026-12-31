// yolov8 model plug-ins: letterbox preprocessing, PPU detection, pose, instance segmentation.
// Thresholds default to dx_app's config.json of each model:
//   yolov8-n_640x640_ppu  score 0.4 / nms 0.5   (object_detection, PPU)
//   yolov8-s-pose_640x640 score 0.3 / nms 0.45  (pose_estimation)
//   yolov8-n-seg_640x640  score 0.3 / nms 0.45  (instance_segmentation)
#pragma once

#include "pipeline/models/model_api.hpp"
#include "pipeline/models/types.hpp"

#include <memory>
#include <string>

namespace dxmodels {

/// dx_app's LetterboxPreprocessor: aspect-preserving resize, BGR -> RGB, pad 114 (UINT8, 3 channels).
/// Writes straight into the destination buffer: no temporary full-size image.
class LetterboxPreprocessor : public IPreprocessor {
public:
    std::string kind() const override { return "letterbox_rgb_pad114"; }
    void run(const cv::Mat& bgr, const dxpipe::InputSpec& spec, uint8_t* dst, dxpipe::Letterbox* lb) const override;
};

// ---------------------------------------------------------------- post-processors

class Yolov8PpuPostprocessor : public IPostprocessor {
public:
    Yolov8PpuPostprocessor(float score, float nms, int num_classes = 80)
        : score_(score), nms_(nms), classes_(num_classes) {}
    void process(const InferOutput& out, dxpipe::Packet& p) const override;  ///< -> Detections

private:
    float score_, nms_;
    int classes_;
};

class Yolov8PosePostprocessor : public IPostprocessor {
public:
    Yolov8PosePostprocessor(float score, float nms) : score_(score), nms_(nms) {}
    void process(const InferOutput& out, dxpipe::Packet& p) const override;  ///< -> Poses

private:
    float score_, nms_;
};

class Yolov8SegPostprocessor : public IPostprocessor {
public:
    Yolov8SegPostprocessor(float score, float nms) : score_(score), nms_(nms) {}
    void process(const InferOutput& out, dxpipe::Packet& p) const override;  ///< -> InstanceMasks

private:
    float score_, nms_;
};

// ---------------------------------------------------------------- visualizers

class DetectionVisualizer : public IVisualizer {
public:
    void draw(cv::Mat& img, const dxpipe::Packet& p, float sx, float sy) const override;
};

class PoseVisualizer : public IVisualizer {
public:
    explicit PoseVisualizer(float kp_conf = 0.5f) : kp_conf_(kp_conf) {}
    void draw(cv::Mat& img, const dxpipe::Packet& p, float sx, float sy) const override;

private:
    float kp_conf_;
};

class InstanceSegVisualizer : public IVisualizer {
public:
    explicit InstanceSegVisualizer(float alpha = 0.45f) : alpha_(alpha) {}
    void draw(cv::Mat& img, const dxpipe::Packet& p, float sx, float sy) const override;

private:
    float alpha_;
};

// ---------------------------------------------------------------- factories

class Yolov8PpuFactory : public IFactory {
public:
    explicit Yolov8PpuFactory(float score = 0.4f, float nms = 0.5f) : score_(score), nms_(nms) {}
    std::shared_ptr<const IPreprocessor> createPreprocessor() const override;
    std::shared_ptr<const IPostprocessor> createPostprocessor() const override;
    std::shared_ptr<const IVisualizer> createVisualizer() const override;
    std::string getModelName() const override { return "yolov8-n_640x640_ppu"; }
    std::string getTaskType() const override { return "object_detection"; }

private:
    float score_, nms_;
};

class Yolov8PoseFactory : public IFactory {
public:
    explicit Yolov8PoseFactory(float score = 0.3f, float nms = 0.45f) : score_(score), nms_(nms) {}
    std::shared_ptr<const IPreprocessor> createPreprocessor() const override;
    std::shared_ptr<const IPostprocessor> createPostprocessor() const override;
    std::shared_ptr<const IVisualizer> createVisualizer() const override;
    std::string getModelName() const override { return "yolov8-s-pose_640x640"; }
    std::string getTaskType() const override { return "pose_estimation"; }

private:
    float score_, nms_;
};

class Yolov8SegFactory : public IFactory {
public:
    explicit Yolov8SegFactory(float score = 0.3f, float nms = 0.45f) : score_(score), nms_(nms) {}
    std::shared_ptr<const IPreprocessor> createPreprocessor() const override;
    std::shared_ptr<const IPostprocessor> createPostprocessor() const override;
    std::shared_ptr<const IVisualizer> createVisualizer() const override;
    std::string getModelName() const override { return "yolov8-n-seg_640x640"; }
    std::string getTaskType() const override { return "instance_segmentation"; }

private:
    float score_, nms_;
};

}  // namespace dxmodels
