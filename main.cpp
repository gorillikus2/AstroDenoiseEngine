#include <iostream>
#include <fstream>
#include <vector>
#include <array>
#include <cmath>
#include <algorithm>
#include <string>
#include <exception>
#include <onnxruntime_cxx_api.h>

inline float mtf(float x, float m) {
    x = std::clamp(x, 0.0f, 1.0f);
    return ((m - 1.0f) * x) / (((2.0f * m - 1.0f) * x) - m + 1e-8f);
}

inline float inverse_mtf(float y, float m) {
    y = std::clamp(y, 0.0f, 1.0f);
    return (m * y) / (((2.0f * m - 1.0f) * y) - m + 1.0f + 1e-8f);
}

int main(int argc, char* argv[]) {
    try {
        if (argc < 11) {
            std::cerr << "Invalid arguments.\n";
            return 1;
        }

        std::string in_bin     = argv[1];
        std::string out_bin    = argv[2];
        std::string model_path = argv[3];
        int W = std::stoi(argv[4]);
        int H = std::stoi(argv[5]);
        int C = std::stoi(argv[6]);
        float strength = std::stof(argv[7]);
        float detail   = std::stof(argv[8]);

        std::vector<float> shadows(C), midtones(C);
        for (int c = 0; c < C; ++c) {
            shadows[c]  = std::stof(argv[9 + c * 2]);
            midtones[c] = std::stof(argv[10 + c * 2]);
        }

        size_t plane_size = static_cast<size_t>(W) * H;
        std::vector<float> img_in(plane_size * C);
        std::ifstream fin(in_bin, std::ios::binary);
        if (!fin) {
            std::cerr << "Cannot open input binary: " << in_bin << "\n";
            return 2;
        }
        fin.read(reinterpret_cast<char*>(img_in.data()), img_in.size() * sizeof(float));
        fin.close();

        Ort::Env env(ORT_LOGGING_LEVEL_WARNING, "AstroDenoise");
        Ort::SessionOptions session_options;
        session_options.SetIntraOpNumThreads(4);
        session_options.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);

        std::wstring w_model_path(model_path.begin(), model_path.end());
        Ort::Session session(env, w_model_path.c_str(), session_options);

        Ort::AllocatorWithDefaultOptions allocator;
        auto in_name_alloc  = session.GetInputNameAllocated(0, allocator);
        auto out_name_alloc = session.GetOutputNameAllocated(0, allocator);
        const char* input_names[]  = {in_name_alloc.get()};
        const char* output_names[] = {out_name_alloc.get()};

        auto type_info = session.GetInputTypeInfo(0);
        auto tensor_info = type_info.GetTensorTypeAndShapeInfo();
        auto model_shape = tensor_info.GetShape();

        int TILE = 256;
        if (model_shape.size() >= 4 && model_shape[2] > 0) {
            TILE = static_cast<int>(model_shape[2]);
        }
        int OVERLAP = std::max(32, TILE / 8);
        int STRIDE  = TILE - OVERLAP;

        Ort::MemoryInfo memory_info = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
        std::array<int64_t, 4> input_shape = {1, 1, TILE, TILE};

        std::vector<float> win_1d(TILE);
        for (int i = 0; i < TILE; ++i) {
            win_1d[i] = 0.5f * (1.0f - std::cos(2.0f * 3.14159265f * i / (TILE - 1))) + 1e-3f;
        }
        std::vector<float> win_2d(TILE * TILE);
        for (int y = 0; y < TILE; ++y)
            for (int x = 0; x < TILE; ++x)
                win_2d[y * TILE + x] = win_1d[y] * win_1d[x];

        std::vector<float> img_out(plane_size * C, 0.0f);

        for (int c = 0; c < C; ++c) {
            const float* src_plane = img_in.data() + c * plane_size;
            float* dst_plane       = img_out.data() + c * plane_size;
            float sh = shadows[c];
            float mt = midtones[c];

            std::vector<float> stf_plane(plane_size);
            for (size_t i = 0; i < plane_size; ++i) {
                float v = (src_plane[i] - sh) / (1.0f - sh + 1e-8f);
                stf_plane[i] = mtf(v, mt);
            }

            std::vector<float> accum(plane_size, 0.0f);
            std::vector<float> weights(plane_size, 0.0f);
            std::vector<float> tile_in(TILE * TILE, 0.0f);

            for (int y = 0; y < H; y += STRIDE) {
                for (int x = 0; x < W; x += STRIDE) {
                    int y1 = std::min(y, std::max(0, H - TILE));
                    int x1 = std::min(x, std::max(0, W - TILE));
                    int ph = std::min(TILE, H - y1);
                    int pw = std::min(TILE, W - x1);

                    for (int ty = 0; ty < TILE; ++ty) {
                        int sy = (ty < ph) ? (y1 + ty) : (y1 + std::max(0, 2 * ph - ty - 2));
                        sy = std::clamp(sy, 0, H - 1);
                        for (int tx = 0; tx < TILE; ++tx) {
                            int sx = (tx < pw) ? (x1 + tx) : (x1 + std::max(0, 2 * pw - tx - 2));
                            sx = std::clamp(sx, 0, W - 1);
                            tile_in[ty * TILE + tx] = stf_plane[sy * W + sx];
                        }
                    }

                    Ort::Value input_tensor = Ort::Value::CreateTensor<float>(
                        memory_info, tile_in.data(), tile_in.size(), input_shape.data(), input_shape.size());

                    auto output_tensors = session.Run(
                        Ort::RunOptions{nullptr}, input_names, &input_tensor, 1, output_names, 1);

                    float* pred = output_tensors[0].GetTensorMutableData<float>();

                    for (int ty = 0; ty < ph; ++ty) {
                        for (int tx = 0; tx < pw; ++tx) {
                            size_t idx = static_cast<size_t>(y1 + ty) * W + (x1 + tx);
                            float w_val = win_2d[ty * TILE + tx];
                            accum[idx]   += pred[ty * TILE + tx] * w_val;
                            weights[idx] += w_val;
                        }
                    }
                }
            }

            for (size_t i = 0; i < plane_size; ++i) {
                float clean_stf = accum[i] / weights[i];
                float orig_stf  = stf_plane[i];

                float noise_diff = orig_stf - clean_stf;
                float signal_weight = std::clamp((orig_stf - 0.25f) * 2.0f, 0.0f, 1.0f);
                float effective_strength = strength * (1.0f - detail * 0.45f * signal_weight);

                float blended_stf = orig_stf - effective_strength * noise_diff;
                float linear_val  = inverse_mtf(blended_stf, mt) * (1.0f - sh) + sh;
                dst_plane[i] = std::clamp(linear_val, 0.0f, 1.0f);
            }
        }

        std::ofstream fout(out_bin, std::ios::binary);
        fout.write(reinterpret_cast<const char*>(img_out.data()), img_out.size() * sizeof(float));
        fout.close();

        return 0;
    } catch (const std::exception& e) {
        std::cerr << "Engine Exception: " << e.what() << "\n";
        return 99;
    }
}
