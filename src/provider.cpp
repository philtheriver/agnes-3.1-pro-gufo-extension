#include <gufo/ext/generated/agnes_3_1_pro_constants.hpp>
#include <gufo/ext/registry.hpp>
#include <gufo/ext/text.hpp>
#include <memory>
#include <string>

#include "probe.hpp"

namespace gufo::models::agnes_3_1_pro {
namespace {

std::shared_ptr<ext::TextModelRunner> CreateRunner(
    const ext::TextRunnerOptions&, std::string* error) {
  if (error != nullptr) {
    *error =
        "Agnes 3.1 Pro inference is not available yet: this extension "
        "currently registers only its GPU-free probe. It needs the planned "
        "gufo core support for the 56-layer qwen4exp geometry, IQ4_NL routed "
        "experts and a public qwen4exp runner API";
  }
  return nullptr;
}

}  // namespace
}  // namespace gufo::models::agnes_3_1_pro

void agnes_3_1_pro_provider_register(gufo::ext::Registry& registry) {
  const auto& provider =
      gufo::ext::generated::extension_agnes_3_1_pro::kProvider_agnes_3_1_pro_q4;
  registry.AddProvider(provider);
  const gufo::ext::TextSamplingDefaultsProbe sampling_defaults =
      &gufo::models::agnes_3_1_pro::AgnesSamplingDefaults;
  registry.AddTextProvider({
      .id = provider.id,
      .probe = &gufo::models::agnes_3_1_pro::ProbeAgnes,
      .probe_gguf = &gufo::models::agnes_3_1_pro::ProbeAgnesGguf,
      .create = &gufo::models::agnes_3_1_pro::CreateRunner,
      .sampling_defaults = sampling_defaults,
  });
}
