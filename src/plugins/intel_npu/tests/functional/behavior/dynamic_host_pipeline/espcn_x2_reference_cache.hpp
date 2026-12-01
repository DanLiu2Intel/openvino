// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include <chrono>
#include <cstdint>
#include <cstring>
#include <exception>
#include <filesystem>
#include <fstream>
#include <functional>
#include <future>
#include <iomanip>
#include <map>
#include <mutex>
#include <sstream>
#include <string>
#include <thread>
#include <tuple>

#include "common/npu_test_env_cfg.hpp"
#include "common_test_utils/ov_plugin_cache.hpp"
#include "common_test_utils/test_constants.hpp"
#include "espcn_x2_model.hpp"
#include "openvino/core/version.hpp"
#include "openvino/openvino.hpp"
#include "openvino/pass/manager.hpp"
#include "openvino/pass/serialize.hpp"

namespace ov::test::behavior {

// TEMPLATE reference outputs depend only on the model and the input data, never on the NPU configuration under test,
// so each distinct input is inferred on TEMPLATE once per cache instance.
// Optional on-disk layer: IE_NPU_TESTS_IMPORT_REF=1 reads and IE_NPU_TESTS_EXPORT_REF=1 writes reference files in
// IE_NPU_TESTS_DUMP_PATH. Files are keyed by OpenVINO build, model content and input data, so stale files never match.
class EspcnReferenceCache {
public:
    // Compiled once per process and shared by all tests; throws ov::Exception if TEMPLATE is unavailable.
    static ov::CompiledModel getCompiledModel(const std::string& modelName) {
        static ReferenceModels models;
        std::lock_guard<std::mutex> lock(models.mutex);
        auto it = models.compiled.find(modelName);
        if (it == models.compiled.end()) {
            auto compiledModel =
                models.core.compile_model(createESPCNX2ModelByName(modelName), ov::test::utils::DEVICE_TEMPLATE);
            it = models.compiled.emplace(modelName, std::move(compiledModel)).first;
        }
        return it->second;
    }

    // Thread-safe; concurrent lookups of the same input wait for a single TEMPLATE inference.
    ov::Tensor getOutput(const std::string& modelName, const ov::Tensor& input) {
        const uint64_t inputHash = fnv1a(input.data(), input.get_byte_size(), kFnvOffset);
        const Key key{modelName, input.get_shape().to_string(), inputHash};

        std::promise<ov::Tensor> promise;
        std::shared_future<ov::Tensor> output;
        bool owner = false;
        {
            std::lock_guard<std::mutex> lock(_mutex);
            auto [it, inserted] = _outputs.try_emplace(key);
            if (inserted) {
                it->second = promise.get_future().share();
                owner = true;
            }
            output = it->second;
        }

        if (owner) {
            try {
                promise.set_value(loadOrInfer(modelName, input, inputHash));
            } catch (...) {
                promise.set_exception(std::current_exception());
            }
        }
        return output.get();
    }

private:
    static constexpr uint64_t kFnvOffset = 14695981039346656037ull;
    static constexpr uint32_t kFileFormatVersion = 1;
    static constexpr char kFileMagic[8] = {'E', 'S', 'P', 'C', 'N', 'R', 'E', 'F'};

    // FNV-1a is used instead of std::hash so that file keys are identical across compilers and processes.
    static uint64_t fnv1a(const void* data, size_t size, uint64_t hash) {
        const auto* bytes = static_cast<const unsigned char*>(data);
        for (size_t i = 0; i < size; ++i) {
            hash ^= bytes[i];
            hash *= 1099511628211ull;
        }
        return hash;
    }

    static uint64_t fnv1a(const std::string& text, uint64_t hash) {
        return fnv1a(text.data(), text.size(), hash);
    }

    static ov::Tensor inferOnTemplate(const std::string& modelName, const ov::Tensor& input) {
        auto request = getCompiledModel(modelName).create_infer_request();
        request.set_input_tensor(input);
        request.infer();
        const auto result = request.get_output_tensor();
        ov::Tensor copy(result.get_element_type(), result.get_shape());
        result.copy_to(copy);
        return copy;
    }

    static ov::Tensor loadOrInfer(const std::string& modelName, const ov::Tensor& input, uint64_t inputHash) {
        const auto& env = ov::test::utils::NpuTestEnvConfig::getInstance();
        if (!env.IE_NPU_TESTS_IMPORT_REF && !env.IE_NPU_TESTS_EXPORT_REF) {
            return inferOnTemplate(modelName, input);
        }
        OPENVINO_ASSERT(!env.IE_NPU_TESTS_DUMP_PATH.empty(),
                        "IE_NPU_TESTS_DUMP_PATH must be set when IE_NPU_TESTS_IMPORT_REF or IE_NPU_TESTS_EXPORT_REF is "
                        "enabled");

        const uint64_t fileKey = referenceFileKey(modelName, input, inputHash);
        std::ostringstream fileName;
        fileName << "espcn_ref_" << modelName << "_" << std::hex << std::setw(16) << std::setfill('0') << fileKey
                 << ".bin";
        const auto path = std::filesystem::path(env.IE_NPU_TESTS_DUMP_PATH) / fileName.str();

        if (env.IE_NPU_TESTS_IMPORT_REF && std::filesystem::exists(path)) {
            return readReference(path, fileKey);
        }
        auto output = inferOnTemplate(modelName, input);
        if (env.IE_NPU_TESTS_EXPORT_REF) {
            writeReference(path, fileKey, output);
        }
        return output;
    }

    static uint64_t referenceFileKey(const std::string& modelName, const ov::Tensor& input, uint64_t inputHash) {
        const uint64_t modelHash = modelFingerprint(modelName);
        uint64_t hash = fnv1a(&kFileFormatVersion, sizeof(kFileFormatVersion), kFnvOffset);
        hash = fnv1a(std::string(ov::get_openvino_version().buildNumber), hash);
        hash = fnv1a(&modelHash, sizeof(modelHash), hash);
        hash = fnv1a(input.get_element_type().to_string(), hash);
        hash = fnv1a(input.get_shape().to_string(), hash);
        return fnv1a(&inputHash, sizeof(inputHash), hash);
    }

    // Covers weights, topology and attributes, so editing the model generator invalidates old files.
    static uint64_t modelFingerprint(const std::string& modelName) {
        static std::mutex mutex;
        static std::map<std::string, uint64_t> fingerprints;
        std::lock_guard<std::mutex> lock(mutex);
        if (const auto it = fingerprints.find(modelName); it != fingerprints.end()) {
            return it->second;
        }

        auto model = createESPCNX2ModelByName(modelName);
        // Default friendly names embed a process-global node counter; replace them to keep the hash stable.
        size_t index = 0;
        for (const auto& op : model->get_ordered_ops()) {
            op->set_friendly_name("op" + std::to_string(index++));
        }
        std::stringstream xml;
        std::stringstream bin;
        ov::pass::Manager manager;
        manager.register_pass<ov::pass::Serialize>(xml, bin);
        manager.run_passes(model);

        const uint64_t hash = fnv1a(bin.str(), fnv1a(xml.str(), kFnvOffset));
        fingerprints.emplace(modelName, hash);
        return hash;
    }

    template <typename T>
    static void writeValue(std::ostream& out, const T& value) {
        out.write(reinterpret_cast<const char*>(&value), sizeof(T));
    }

    template <typename T>
    static T readValue(std::istream& in) {
        T value{};
        in.read(reinterpret_cast<char*>(&value), sizeof(T));
        return value;
    }

    // Layout: magic, key, element type, rank, dims, byte size, raw data (native endianness).
    static void writeReference(const std::filesystem::path& path, uint64_t fileKey, const ov::Tensor& output) {
        std::filesystem::create_directories(path.parent_path());
        // Unique temp file + rename: an interrupted or concurrent writer never leaves a partial file at `path`.
        auto tmpPath = path;
        tmpPath += ".tmp" + std::to_string(std::hash<std::thread::id>{}(std::this_thread::get_id())) + "_" +
                   std::to_string(std::chrono::steady_clock::now().time_since_epoch().count());
        {
            std::ofstream out(tmpPath, std::ios::binary | std::ios::trunc);
            const std::string type = output.get_element_type().to_string();
            const auto& shape = output.get_shape();
            out.write(kFileMagic, sizeof(kFileMagic));
            writeValue(out, fileKey);
            writeValue(out, static_cast<uint32_t>(type.size()));
            out.write(type.data(), type.size());
            writeValue(out, static_cast<uint32_t>(shape.size()));
            for (const auto dim : shape) {
                writeValue(out, static_cast<uint64_t>(dim));
            }
            writeValue(out, static_cast<uint64_t>(output.get_byte_size()));
            out.write(static_cast<const char*>(output.data()), output.get_byte_size());
            out.close();
            if (!out) {
                std::error_code ignored;
                std::filesystem::remove(tmpPath, ignored);
                OPENVINO_THROW("Failed to write reference file ", tmpPath.string());
            }
        }

        std::error_code ec;
        std::filesystem::rename(tmpPath, path, ec);
        if (ec) {
            std::error_code ignored;
            std::filesystem::remove(tmpPath, ignored);
            // A concurrent process may have published the same key first (and may hold it open on Windows).
            OPENVINO_ASSERT(std::filesystem::exists(path),
                            "Failed to publish reference file ",
                            path.string(),
                            ": ",
                            ec.message());
        }
    }

    // The file is external input: validate every header field before allocating or trusting the data.
    static ov::Tensor readReference(const std::filesystem::path& path, uint64_t fileKey) {
        const auto invalid = [&path](const char* reason) {
            OPENVINO_THROW("Invalid reference file ",
                           path.string(),
                           " (",
                           reason,
                           "). Delete it or regenerate it with IE_NPU_TESTS_EXPORT_REF=1.");
        };
        constexpr uint32_t kMaxTypeNameLength = 16;
        constexpr uint32_t kMaxRank = 8;

        const auto fileSize = std::filesystem::file_size(path);
        std::ifstream in(path, std::ios::binary);
        OPENVINO_ASSERT(in, "Cannot open reference file ", path.string());

        char magic[sizeof(kFileMagic)] = {};
        in.read(magic, sizeof(magic));
        if (!in || std::memcmp(magic, kFileMagic, sizeof(kFileMagic)) != 0) {
            invalid("bad magic");
        }
        if (readValue<uint64_t>(in) != fileKey) {
            invalid("key mismatch");
        }
        const auto typeLength = readValue<uint32_t>(in);
        if (!in || typeLength == 0 || typeLength > kMaxTypeNameLength) {
            invalid("bad element type");
        }
        std::string typeName(typeLength, '\0');
        in.read(typeName.data(), typeLength);
        const auto rank = readValue<uint32_t>(in);
        if (!in || rank > kMaxRank) {
            invalid("bad rank");
        }
        ov::Shape shape(rank);
        for (auto& dim : shape) {
            dim = static_cast<size_t>(readValue<uint64_t>(in));
        }
        const auto byteSize = readValue<uint64_t>(in);
        if (!in || static_cast<uint64_t>(in.tellg()) + byteSize != fileSize) {
            invalid("truncated or trailing data");
        }

        ov::Tensor tensor;
        try {
            tensor = ov::Tensor(ov::element::Type(typeName), shape);
        } catch (const ov::Exception&) {
            invalid("bad element type");
        }
        if (tensor.get_byte_size() != byteSize) {
            invalid("size does not match shape");
        }
        in.read(static_cast<char*>(tensor.data()), static_cast<std::streamsize>(byteSize));
        if (!in) {
            invalid("read failed");
        }
        return tensor;
    }

    struct ReferenceModels {
        ReferenceModels() {
#if !defined(OPENVINO_STATIC_LIBRARY) && !defined(USE_STATIC_IE)
            ov::test::utils::register_template_plugin(core);
#endif  // !OPENVINO_STATIC_LIBRARY && !USE_STATIC_IE
        }

        ov::Core core;
        std::mutex mutex;
        std::map<std::string, ov::CompiledModel> compiled;
    };

    // Model name, input shape and hash of the input bytes.
    using Key = std::tuple<std::string, std::string, uint64_t>;

    std::mutex _mutex;
    std::map<Key, std::shared_future<ov::Tensor>> _outputs;
};

}  // namespace ov::test::behavior
