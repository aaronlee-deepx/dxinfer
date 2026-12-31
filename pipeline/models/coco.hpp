// COCO class names (80) and the 17-keypoint person skeleton.
#pragma once

#include <array>
#include <string>
#include <utility>

namespace dxmodels {

inline const char* coco_name(int id)
{
    static const char* const kNames[80] = {
        "person",        "bicycle",      "car",           "motorcycle",    "airplane",     "bus",
        "train",         "truck",        "boat",          "traffic light", "fire hydrant", "stop sign",
        "parking meter", "bench",        "bird",          "cat",           "dog",          "horse",
        "sheep",         "cow",          "elephant",      "bear",          "zebra",        "giraffe",
        "backpack",      "umbrella",     "handbag",       "tie",           "suitcase",     "frisbee",
        "skis",          "snowboard",    "sports ball",   "kite",          "baseball bat", "baseball glove",
        "skateboard",    "surfboard",    "tennis racket", "bottle",        "wine glass",   "cup",
        "fork",          "knife",        "spoon",         "bowl",          "banana",       "apple",
        "sandwich",      "orange",       "broccoli",      "carrot",        "hot dog",      "pizza",
        "donut",         "cake",         "chair",         "couch",         "potted plant", "bed",
        "dining table",  "toilet",       "tv",            "laptop",        "mouse",        "remote",
        "keyboard",      "cell phone",   "microwave",     "oven",          "toaster",      "sink",
        "refrigerator",  "book",         "clock",         "vase",          "scissors",     "teddy bear",
        "hair drier",    "toothbrush"};
    return (id >= 0 && id < 80) ? kNames[id] : "?";
}

/// Limb pairs (0-based keypoint indices): nose, eyes, ears, shoulders, elbows, wrists, hips, knees, ankles.
inline const std::array<std::pair<int, int>, 19>& coco_skeleton()
{
    static const std::array<std::pair<int, int>, 19> kLimbs = {{{15, 13}, {13, 11}, {16, 14}, {14, 12}, {11, 12},
                                                                {5, 11},  {6, 12},  {5, 6},   {5, 7},   {6, 8},
                                                                {7, 9},   {8, 10},  {1, 2},   {0, 1},   {0, 2},
                                                                {1, 3},   {2, 4},   {3, 5},   {4, 6}}};
    return kLimbs;
}

}  // namespace dxmodels
