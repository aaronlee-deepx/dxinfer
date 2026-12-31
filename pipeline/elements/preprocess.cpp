#include "pipeline/elements/preprocess.hpp"

#include <opencv2/core.hpp>

#include <ostream>
#include <stdexcept>

namespace dxelements {

PreprocessElement::PreprocessElement(Config c, std::shared_ptr<const dxmodels::IPreprocessor> pre)
    : Element(c.name, c.workers, true), cfg_(std::move(c)), pre_(std::move(pre))
{
    if (!pre_) throw std::invalid_argument("PreprocessElement: no preprocessor");
    if (cfg_.pool_tensors < 2) cfg_.pool_tensors = 2;
}

void PreprocessElement::on_start()
{
    specs_.clear();
    pools_.clear();
    for (const dxpipe::Element* d : downstream()) {
        const auto* prov = dynamic_cast<const dxpipe::InputSpecProvider*>(d);
        if (!prov) continue;
        const dxpipe::InputSpec s = prov->input_spec();
        bool known = false;
        for (const auto& k : specs_) known = known || k == s;
        if (!known) specs_.push_back(s);
    }
    if (specs_.empty()) throw std::runtime_error("no downstream element needs a network input");
    for (const auto& s : specs_) pools_.push_back(dxinfer::BufferPool::create(s.bytes(), cfg_.pool_tensors));
}

void PreprocessElement::process(dxpipe::Packet&& p)
{
    const dxpipe::Frame* f = p.frame();
    if (!f) throw std::runtime_error("packet without a frame");
    // read-only header over the shared frame: no copy
    const cv::Mat bgr(f->height(), f->width(), CV_8UC3, const_cast<uint8_t*>(f->data()), f->stride());
    for (size_t i = 0; i < specs_.size(); ++i) {
        dxinfer::PooledBuffer b = pools_[i]->acquire();
        if (!b) return;  // pool shut down: stopping
        auto t = std::make_shared<dxpipe::Tensor>();
        t->spec = specs_[i];
        t->buf = std::move(b);
        pre_->run(bgr, t->spec, t->mutable_data(), &t->lb);
        p.add_input(std::move(t));
        ++tensors_;
    }
    emit(std::move(p));
}

void PreprocessElement::interrupt()
{
    for (auto& pool : pools_) pool->shutdown();
}

void PreprocessElement::report(std::ostream& os) const
{
    os << "[" << name() << "] " << pre_->kind() << ", " << specs_.size() << " input spec(s):";
    for (const auto& s : specs_) os << " " << s.str();
    os << "  tensors made " << tensors_.load() << "\n";
}

}  // namespace dxelements
