#define NOMINMAX
#include <windows.h>
#include <iostream>
#include <fstream>
#include <vector>
#include <string>
#include <cmath>
#include <algorithm>
#include <array>
#include <onnxruntime_cxx_api.h>

typedef OrtStatus* (ORT_API_CALL *PFN_OrtSessionOptionsAppendExecutionProvider_DML)(OrtSessionOptions* options, int device_id);

float mtf(float x, float m) {
    if (x <= 0.0f) return 0.0f;
    if (x >= 1.0f) return 1.0f;
    return ((m - 1.0f) * x) / (((2.0f * m - 1.0f) * x) - m);
}

int main(int argc, char* argv[]) {
    try {
        if (argc < 11) {
            std::cerr << "Usage: AstroDenoiseEngine <in> <out> <model> <W> <H> <C> <strength> <detail> <s0> <m0> ..." << std::endl;
            return 1;
        }

        std::string inPath    = argv[1];
        std::string outPath   = argv[2];
        std::string modelPath = argv[3];
        int W = std::stoi(argv[4]);
        int H = std::stoi(argv[5]);
        int C = std::stoi(argv[6]);
        float strength = std::stof(argv[7]);
        float detail   = std::stof(argv[8]);

        std::vector<float> shadows(C), midtones(C);
        bool isLinear = false;
        for (int c = 0; c < C; ++c) {
            shadows[c]  = std::stof(argv[9 + c * 2]);
            midtones[c] = std::stof(argv[10 + c * 2]);
            if (std::abs(midtones[c] - 0.5f) > 1e-4f || shadows[c] > 0.0f) {
                isLinear = true;
            }
        }

        size_t planeSize = static_cast<size_t>(W) * H;
        std::vector<float> img(planeSize * C);
        std::ifstream fIn(inPath, std::ios::binary);
        if (!fIn) {
            std::cerr << "Cannot open input file." << std::endl;
            return 1;
        }
        fIn.read(reinterpret_cast<char*>(img.data()), img.size() * sizeof(float));
        fIn.close();

        std::vector<float> origImg = img;
        if (isLinear) {
            for (int c = 0; c < C; ++c) {
                float s = shadows[c];
                float m = midtones[c];
                for (size_t i = 0; i < planeSize; ++i) {
                    float v = (img[c * planeSize + i] - s) / (1.0f - s + 1e-8f);
                    img[c * planeSize + i] = mtf(std::clamp(v, 0.0f, 1.0f), m);
                }
            }
        }

        Ort::Env env(ORT_LOGGING_LEVEL_WARNING, "AstroDenoise");
        Ort::SessionOptions sessionOptions;
        sessionOptions.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);
        sessionOptions.DisableMemPattern();
        sessionOptions.SetExecutionMode(ExecutionMode::ORT_SEQUENTIAL);

        bool usingGPU = false;
        HMODULE hOrt = GetModuleHandleA("onnxruntime.dll");
        if (!hOrt) hOrt = LoadLibraryA("onnxruntime.dll");
        if (hOrt) {
            auto fnDml = reinterpret_cast<PFN_OrtSessionOptionsAppendExecutionProvider_DML>(
                GetProcAddress(hOrt, "OrtSessionOptionsAppendExecutionProvider_DML")
            );
            if (fnDml) {
                OrtStatus* status = fnDml(sessionOptions, 0);
                if (status == nullptr) {
                    usingGPU = true;
                    std::cout << "[GPU] DirectML (NVIDIA GPU) ενεργοποιήθηκε!" << std::endl;
                } else {
                    Ort::GetApi().ReleaseStatus(status);
                }
            }
        }

        if (!usingGPU) {
            std::cout << "[CPU] Fallback σε CPU." << std::endl;
        }

        std::wstring wModelPath(modelPath.begin(), modelPath.end());
        Ort::Session session(env, wModelPath.c_str(), sessionOptions);
        Ort::MemoryInfo memInfo = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);

        const int TILE = 512;
        const int OVERLAP = 32;
        const int STEP = TILE - OVERLAP;

        int tilesX = (W <= TILE) ? 1 : ((W - OVERLAP + STEP - 1) / STEP);
        int tilesY = (H <= TILE) ? 1 : ((H - OVERLAP + STEP - 1) / STEP);
        int totalTiles = tilesX * tilesY * C;
        int doneTiles = 0;
        int lastPct = -1;

        std::vector<float> outAccum(planeSize * C, 0.0f);
        std::vector<float> weightAccum(planeSize * C, 0.0f);

        std::vector<float> win1D(TILE, 1.0f);
        for (int i = 0; i < OVERLAP; ++i) {
            float w = static_cast<float>(i + 1) / (OVERLAP + 1);
            win1D[i] = w;
            win1D[TILE - 1 - i] = w;
        }

        Ort::AllocatorWithDefaultOptions allocator;
        auto inNamePtr  = session.GetInputNameAllocated(0, allocator);
        auto outNamePtr = session.GetOutputNameAllocated(0, allocator);
        const char* inputNames[]  = { inNamePtr.get() };
        const char* outputNames[] = { outNamePtr.get() };

        std::array<int64_t, 4> inputShape = { 1, 1, TILE, TILE };
        std::vector<float> tileIn(TILE * TILE);

        for (int c = 0; c < C; ++c) {
            for (int y = 0; y < H; y += STEP) {
                int y0 = std::min(y, std::max(0, H - TILE));
                for (int x = 0; x < W; x += STEP) {
                    int x0 = std::min(x, std::max(0, W - TILE));

                    for (int ty = 0; ty < TILE; ++ty) {
                        int sy = std::min(y0 + ty, H - 1);
                        for (int tx = 0; tx < TILE; ++tx) {
                            int sx = std::min(x0 + tx, W - 1);
                            tileIn[ty * TILE + tx] = img[c * planeSize + sy * W + sx];
                        }
                    }

                    Ort::Value inputTensor = Ort::Value::CreateTensor<float>(
                        memInfo, tileIn.data(), tileIn.size(), inputShape.data(), inputShape.size()
                    );
                    auto outputTensors = session.Run(
                        Ort::RunOptions{ nullptr }, inputNames, &inputTensor, 1, outputNames, 1
                    );
                    float* tileOut = outputTensors[0].GetTensorMutableData<float>();

                    for (int ty = 0; ty < TILE; ++ty) {
                        int sy = y0 + ty;
                        if (sy >= H) continue;
                        for (int tx = 0; tx < TILE; ++tx) {
                            int sx = x0 + tx;
                            if (sx >= W) continue;
                            float w = win1D[ty] * win1D[tx];
                            size_t idx = static_cast<size_t>(sy) * W + sx;
                            weightAccum[c * planeSize + idx] += w;
                            outAccum[c * planeSize + idx] += tileOut[ty * TILE + tx] * w;
                        }
                    }

                    doneTiles++;
                    int pct = (doneTiles * 100) / std::max(1, totalTiles);
                    if (pct >= lastPct + 10 || doneTiles == totalTiles) {
                        lastPct = pct;
                        std::cout << "Πρόοδος: " << std::min(100, pct) << "%" << std::endl;
                    }

                    if (x0 + TILE >= W) break;
                }
                if (y0 + TILE >= H) break;
            }
        }

        std::vector<float> result(planeSize * C);
        for (int c = 0; c < C; ++c) {
            float s = shadows[c];
            float m = midtones[c];
            float invM = 1.0f - m;
            for (size_t i = 0; i < planeSize; ++i) {
                float denoisedStretched = outAccum[c * planeSize + i] / (weightAccum[c * planeSize + i] + 1e-8f);
                float finalVal = denoisedStretched;
                if (isLinear) {
                    float unstretched = mtf(std::clamp(denoisedStretched, 0.0f, 1.0f), invM);
                    finalVal = unstretched * (1.0f - s) + s;
                }
                float orig = origImg[c * planeSize + i];
                float blended = orig * (1.0f - strength) + finalVal * strength;
                if (detail > 0.0f) {
                    float highFreq = orig - finalVal;
                    blended += highFreq * detail * strength;
                }
                result[c * planeSize + i] = std::clamp(blended, 0.0f, 1.0f);
            }
        }

        std::ofstream fOut(outPath, std::ios::binary);
        fOut.write(reinterpret_cast<const char*>(result.data()), result.size() * sizeof(float));
        fOut.close();
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "ERROR: " << e.what() << std::endl;
        return 1;
    }
}
