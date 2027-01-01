#ifndef AGNES_3_1_PRO_PROBE_HPP_
#define AGNES_3_1_PRO_PROBE_HPP_

#include <gufo/ext/gguf_reader.hpp>
#include <gufo/ext/text.hpp>
#include <optional>
#include <string_view>

namespace gufo::models::agnes_3_1_pro {

[[nodiscard]] bool ProbeAgnes(std::string_view model_root);
/// An Agnes 3.1 Pro `qwen4exp` GGUF (2560-wide stream, 56-layer trunk) whose
/// trunk experts this engine can load.
[[nodiscard]] bool ProbeAgnesGguf(const core::GgufReader& reader);
/// The model card's sampling defaults (the shared Qwen3.8 preset until the
/// model card pins its own).
[[nodiscard]] std::optional<sampling::TextSamplingDefaults>
AgnesSamplingDefaults();
[[nodiscard]] std::optional<sampling::TextSamplingDefaults>
AgnesSamplingDefaults(const core::GgufReader& reader);

}  // namespace gufo::models::agnes_3_1_pro

#endif  // AGNES_3_1_PRO_PROBE_HPP_
