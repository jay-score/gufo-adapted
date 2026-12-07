#include <cstdint>
#include <iostream>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

#include "src/families/qwen/qwen4exp_model/weights.hpp"
#include "tests/fixtures/gguf_builder.hpp"

namespace gufo::models::qwen4exp::detail {
struct ModelWeightsTestAccess {
  static std::optional<TensorRef> Bind(const core::GgufReader& reader,
                                       std::string_view name,
                                       const Config& config, bool required,
                                       std::string* error) {
    return ModelWeights::BindDense(reader, name, config, required, error);
  }
};
}  // namespace gufo::models::qwen4exp::detail

namespace {

using gufo::core::GgmlType;
using gufo::test_fixture::GgufBuilder;

void Require(bool condition, const char* message) {
  if (!condition)
    throw std::runtime_error(message);
}

void CheckFormat(GgmlType type) {
  constexpr std::uint64_t kHidden = 2560;
  constexpr std::uint64_t kVocab = 8;
  const std::uint64_t bytes =
      gufo::core::EncodedSizeBytes(type, kHidden * kVocab);
  GgufBuilder builder;
  builder.AddTensor("token_embd.weight", {kHidden, kVocab}, type, 0);
  builder.AddTensor("output.weight", {kHidden, kVocab}, type, bytes);
  const auto image = builder.Build();
  std::string error;
  const auto reader =
      gufo::core::GgufReader::OpenMemory(image.data(), image.size(), &error);
  Require(reader != nullptr, error.c_str());
  gufo::models::qwen4exp::Config config;
  config.hidden_size = static_cast<std::uint32_t>(kHidden);
  config.vocab_size = static_cast<std::uint32_t>(kVocab);
  const auto embedding =
      gufo::models::qwen4exp::detail::ModelWeightsTestAccess::Bind(
          *reader, "token_embd.weight", config, true, &error);
  Require(embedding.has_value(), "IQ token_embd.weight was rejected");
  Require(embedding->type == type, "token embedding format changed");
  Require(embedding->cols == kHidden && embedding->rows == kVocab,
          "token embedding shape changed");
  const auto output =
      gufo::models::qwen4exp::detail::ModelWeightsTestAccess::Bind(
          *reader, "output.weight", config, true, &error);
  Require(output.has_value(), "IQ output.weight was rejected");
  Require(output->type == type, "LM head format changed");
}

}  // namespace

int main() {
  try {
    for (const auto type :
         {GgmlType::kIQ3_S, GgmlType::kIQ4_XS, GgmlType::kIQ4_NL}) {
      CheckFormat(type);
    }
    // A format outside the dense list still fails at the same binding point.
    GgufBuilder builder;
    builder.AddTensor("token_embd.weight", {2560, 8}, GgmlType::kQ2_K, 0);
    const auto image = builder.Build();
    std::string error;
    const auto reader =
        gufo::core::GgufReader::OpenMemory(image.data(), image.size(), &error);
    Require(reader != nullptr, error.c_str());
    gufo::models::qwen4exp::Config config;
    config.hidden_size = 2560;
    config.vocab_size = 8;
    Require(!gufo::models::qwen4exp::detail::ModelWeightsTestAccess::Bind(
                 *reader, "token_embd.weight", config, true, &error)
                 .has_value(),
            "unsupported token embedding format was accepted");
    std::cout << "token_embedding_quant_test: IQ3_S/IQ4_XS/IQ4_NL token "
                 "embedding and LM head accepted\n";
    return 0;
  } catch (const std::exception& error) {
    std::cerr << "token_embedding_quant_test: " << error.what() << '\n';
    return 1;
  }
}
