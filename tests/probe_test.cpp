// The Agnes 3.1 Pro provider claims only its own `qwen4exp` geometry: a
// 2560-wide 48-layer Flash-Next or 2048-wide Qwen4-35B-A3B GGUF stays with
// that model's extension, whatever the provider order.
#include "probe.hpp"

#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {

using gufo::core::GgmlType;
using Tensor = std::pair<std::string, GgmlType>;

void Require(bool condition, const char* message) {
  if (!condition)
    throw std::runtime_error(message);
}

// Independent GGUF fixture: each tensor has one 256-element row and enough
// payload for every tested storage format. The probe never reads its values.
bool Probe(const std::vector<Tensor>& tensors,
           std::optional<std::uint32_t> blocks = 56,
           std::optional<std::uint32_t> nextn = std::nullopt,
           const std::string& architecture = "qwen4exp",
           std::optional<std::uint32_t> width = 2560) {
  std::vector<std::uint8_t> bytes;
  const auto pod = [&]<class T>(T value) {
    const auto offset = bytes.size();
    bytes.resize(offset + sizeof(value));
    std::memcpy(bytes.data() + offset, &value, sizeof(value));
  };
  const auto text = [&](const std::string& value) {
    pod(std::uint64_t{value.size()});
    bytes.insert(bytes.end(), value.begin(), value.end());
  };
  pod(std::uint32_t{0x46554747});
  pod(std::uint32_t{3});
  pod(std::uint64_t{tensors.size()});
  pod(std::uint64_t{1} + blocks.has_value() + nextn.has_value() +
      width.has_value());
  text("general.architecture");
  pod(std::uint32_t{8});
  text(architecture);
  for (const auto& [key, value] :
       {std::pair{"qwen4exp.block_count", blocks},
        std::pair{"qwen4exp.nextn_predict_layers", nextn},
        std::pair{"qwen4exp.embedding_length", width}}) {
    if (value) {
      text(key);
      pod(std::uint32_t{4});
      pod(*value);
    }
  }
  std::uint64_t offset = 0;
  for (const auto& [name, type] : tensors) {
    text(name);
    pod(std::uint32_t{1});
    pod(std::uint64_t{256});
    pod(static_cast<std::uint32_t>(type));
    pod(offset);
    offset += 2048;
  }
  bytes.resize((bytes.size() + 31) / 32 * 32 + offset);
  std::string error;
  const auto reader =
      gufo::core::GgufReader::OpenMemory(bytes.data(), bytes.size(), &error);
  Require(reader != nullptr, error.c_str());
  return gufo::models::agnes_3_1_pro::ProbeAgnesGguf(*reader);
}

void CheckExpertFormats() {
  for (const auto* role : {"gate", "up", "down"}) {
    const auto name = std::string("blk.55.ffn_") + role + "_exps.weight";
    for (const auto type :
         {GgmlType::kQ4_K, GgmlType::kQ5_K, GgmlType::kQ6_K, GgmlType::kQ5_1,
          GgmlType::kQ8_0, GgmlType::kIQ4_NL}) {
      Require(Probe({{name, type}}), "supported expert format declined");
    }
    for (const auto type : {GgmlType::kIQ3_S, GgmlType::kIQ4_XS, GgmlType::kF16,
                            GgmlType::kQ2_K}) {
      Require(!Probe({{name, type}}), "unsupported trunk expert claimed");
    }
  }
  // All 56 routed down projections in the real Q4_K_M artifact are IQ4_NL.
  Require(Probe({{"blk.0.ffn_down_exps.weight", GgmlType::kIQ4_NL},
                 {"blk.55.ffn_down_exps.weight", GgmlType::kIQ4_NL}}),
          "the artifact's IQ4_NL down experts declined");
  Require(!Probe({{"blk.0.ffn_gate_exps.weight", GgmlType::kQ4_K},
                  {"blk.55.ffn_down_exps.weight", GgmlType::kIQ3_S}}),
          "unsupported later expert missed after a supported expert");
}

void CheckIgnoredTensors() {
  const std::vector<Tensor> trunk = {
      {"blk.0.ffn_gate_exps.weight", GgmlType::kQ4_K},
      {"blk.55.ffn_down_exps.weight", GgmlType::kIQ4_NL}};
  for (const auto* name :
       {"blk.56.ffn_gate_exps.weight",  // Appended MTP layer.
        "blk.57.ffn_up_exps.weight",    // Beyond the model's layer count.
        "blk.4294967296.ffn_gate_exps.weight",
        "blk.00.ffn_gate_exps.weight",  // Noncanonical layer spelling.
        "blk.-1.ffn_gate_exps.weight", "blk.+0.ffn_gate_exps.weight",
        "blk..ffn_gate_exps.weight", "blk.", "other.blk.0.ffn_gate_exps.weight",
        "blk.0.ffn_gate_exps.weight.extra", "blk.0.extra.ffn_gate_exps.weight",
        "per_layer_token_embd.weight"}) {
    auto tensors = trunk;
    tensors.emplace_back(name, GgmlType::kIQ3_S);
    Require(Probe(tensors), "unused tensor incorrectly declined the trunk");
  }
  Require(Probe({{"blk.56.ffn_up_exps.weight", GgmlType::kIQ3_S}}, 57, 1),
          "appended MTP layer was not excluded from block_count");
  Require(!Probe({{"blk.55.ffn_up_exps.weight", GgmlType::kIQ3_S}}, 56,
                 std::nullopt),
          "absent nextn metadata incorrectly excluded the final trunk layer");
}

void CheckMetadata() {
  Require(!Probe({}, 56, std::nullopt, "qwen3"),
          "unrelated architecture claimed");
  Require(Probe({}, 56, std::nullopt, "qwen4exp", 2560),
          "Agnes's 56-layer 2560-wide geometry declined");
  Require(Probe({}, 57, 1, "qwen4exp", 2560),
          "a 56-layer trunk with one MTP block declined");
  Require(!Probe({}, 49, 1, "qwen4exp", 2560),
          "Flash-Next's 48-layer trunk claimed");
  Require(!Probe({}, 56, std::nullopt, "qwen4exp", 2048),
          "Qwen4-35B-A3B's 2048-wide geometry claimed");
  Require(!Probe({}, 56, std::nullopt, "qwen4exp", std::nullopt),
          "missing embedding_length claimed");
  Require(!Probe({}, 56, 1, "qwen4exp", 2560), "a 55-layer trunk claimed");
  Require(!Probe({}, 48, std::nullopt, "qwen4exp", 2560),
          "Flash-Next's 48-layer geometry claimed without nextn");
  Require(!Probe({}, std::nullopt), "missing block_count claimed");
  Require(!Probe({}, 0, 0), "zero block_count claimed");
  Require(!Probe({}, 56, 56), "empty trunk claimed");
  Require(!Probe({}, 56, 57), "nextn count underflowed");
  Require(Probe({}), "probe unexpectedly required complete weights");
}

}  // namespace

int main() {
  try {
    CheckExpertFormats();
    CheckIgnoredTensors();
    CheckMetadata();
    if (const char* path = std::getenv("AGNES_3_1_PRO_MODEL");
        path != nullptr && *path != '\0') {
      std::string error;
      const auto reader = gufo::core::GgufReader::OpenFile(path, &error);
      Require(reader != nullptr, error.c_str());
      Require(gufo::models::agnes_3_1_pro::ProbeAgnesGguf(*reader),
              "the real Agnes 3.1 Pro GGUF was not claimed");
      Require(gufo::models::agnes_3_1_pro::ProbeAgnes(path),
              "ProbeAgnes declined the real file path");
    }
  } catch (const std::exception& error) {
    std::cerr << "FAIL: " << error.what() << '\n';
    return 1;
  }
  std::cout << "Agnes 3.1 Pro probe checks passed.\n";
  return 0;
}
