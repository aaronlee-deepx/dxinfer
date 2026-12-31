// Where the examples' model files are: <program folder>/models, else the source tree's models folder.
#pragma once

#include <fstream>
#include <string>

namespace clipev {

struct ModelPaths {
    std::string image, text, merges;
};

inline ModelPaths model_paths(const std::string& dir)
{
    return {dir + "/clip-img_vit-b32_256x256_datacomp-s34b-b86k.dxnn", dir + "/clip-text_vit-b32_datacomp-s34b-b86k.onnx",
            dir + "/clip-bpe-merges.txt"};
}

inline std::string default_models_dir(const std::string& program_dir)
{
    const std::string beside = program_dir + "/models";
    if (std::ifstream(model_paths(beside).merges).good()) return beside;
#ifdef CLIP_EVENTS_MODELS_DIR
    return CLIP_EVENTS_MODELS_DIR;
#else
    return beside;
#endif
}

}  // namespace clipev
