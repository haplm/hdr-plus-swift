#include "dng_camera_profile.h"
#include "dng_date_time.h"
#include "dng_exif.h"
#include "dng_file_stream.h"
#include "dng_host.h"
#include "dng_image_writer.h"
#include "dng_info.h"
#include "dng_matrix.h"
#include "dng_negative.h"
#include "dng_orientation.h"
#include "dng_simple_image.h"
#include "dng_tag_values.h"
#include "dng_xmp_sdk.h"
#include "dng_sdk_wrapper.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

static float sample_scene(float x, float y, int w, int h) {
    // Rich high-contrast scene: vertical/horizontal bars, concentric rings, fine grid, and a flat dark patch in top-left for SNR measurement
    if (x < w * 0.25f && y < h * 0.25f) {
        return 1200.0f; // flat dark region for noise measurement
    }
    float v = 1800.0f;
    // Crisp architectural stripes
    float gx = sinf(x * 0.14f) * sinf(x * 0.031f);
    float gy = cosf(y * 0.12f) * sinf(y * 0.027f);
    v += 2200.0f * (gx > 0.2f ? 1.0f : 0.0f) + 1800.0f * (gy > 0.2f ? 1.0f : 0.0f);

    // Sharp circular target near center
    float dx = x - w * 0.55f;
    float dy = y - h * 0.52f;
    float r = sqrtf(dx * dx + dy * dy);
    if (r < 180.0f) {
        v += (sinf(r * 0.35f) > 0.0f) ? 3500.0f : 0.0f;
    }

    // Crisp corner markers to test wrist-roll rotation alignment
    if ((fabsf(x - w * 0.82f) < 40.0f && fabsf(y - h * 0.20f) < 40.0f) ||
        (fabsf(x - w * 0.82f) < 40.0f && fabsf(y - h * 0.80f) < 40.0f) ||
        (fabsf(x - w * 0.18f) < 40.0f && fabsf(y - h * 0.80f) < 40.0f)) {
        int bx = (int)floorf(x / 8.0f);
        int by = (int)floorf(y / 8.0f);
        v += ((bx + by) & 1) ? 4500.0f : 0.0f;
    }
    return v;
}

static void write_synthetic_dng(const std::string& path, int w, int h,
                                float shift_x, float shift_y, float angle_deg,
                                int blur_radius, float noise_sigma, uint32_t seed,
                                uint32_t sec_offset) {
    std::mt19937 rng(seed);
    std::normal_distribution<float> gauss(0.0f, noise_sigma);

    float rad = angle_deg * 3.1415926535f / 180.0f;
    float ct = cosf(rad), st = sinf(rad);
    float cx = 0.5f * (w - 1), cy = 0.5f * (h - 1);

    // Pre-render transformed clean scene
    std::vector<float> clean((size_t)w * h, 0.0f);
    for (int y = 0; y < h; y++) {
        for (int x = 0; x < w; x++) {
            float rx = (float)x - cx - shift_x;
            float ry = (float)y - cy - shift_y;
            // Inverse transform: comp(x, y) = ref(R(-theta)*(p - c - d) + c)
            float sx = ct * rx + st * ry + cx;
            float sy = -st * rx + ct * ry + cy;
            clean[(size_t)y * w + x] = sample_scene(sx, sy, w, h);
        }
    }

    // Optional directional motion blur (simulating handheld camera shake)
    std::vector<float> blurred = clean;
    if (blur_radius > 0) {
        for (int y = 0; y < h; y++) {
            for (int x = 0; x < w; x++) {
                float acc = 0.0f;
                int cnt = 0;
                for (int k = -blur_radius; k <= blur_radius; k++) {
                    int nx = std::max(0, std::min(w - 1, x + k));
                    int ny = std::max(0, std::min(h - 1, y + k / 2));
                    acc += clean[(size_t)ny * w + nx];
                    cnt++;
                }
                blurred[(size_t)y * w + x] = acc / cnt;
            }
        }
    }

    dng_host host;
    host.SetSaveDNGVersion(dngVersion_SaveDefault);
    AutoPtr<dng_negative> negative(host.Make_dng_negative());
    dng_rect bounds(0, 0, h, w);
    AutoPtr<dng_simple_image> image_ptr(new dng_simple_image(bounds, 1, ttShort, host.Allocator()));
    uint16* dst = (uint16*)image_ptr->fBuffer.DirtyPixel(0, 0);

    const float black = 512.0f;
    for (int y = 0; y < h; y++) {
        for (int x = 0; x < w; x++) {
            float val = black + blurred[(size_t)y * w + x] + gauss(rng);
            if (val < 0.0f) val = 0.0f;
            if (val > 16383.0f) val = 16383.0f;
            dst[(size_t)y * w + x] = (uint16)lroundf(val);
        }
    }

    AutoPtr<dng_image> stage1(image_ptr.Release());
    negative->SetStage1Image(stage1);
    negative->SetRGB();
    negative->SetBayerMosaic(1); // RGGB
    negative->SetActiveArea(bounds);
    negative->SetDefaultCropOrigin(0, 0);
    negative->SetDefaultCropSize(w, h);
    negative->SetDefaultScale(dng_urational(1, 1), dng_urational(1, 1));
    negative->SetQuadBlacks(512, 512, 512, 512);
    negative->SetWhiteLevel(16383);
    negative->SetCameraNeutral(dng_vector_3(0.5, 1.0, 0.65));

    AutoPtr<dng_camera_profile> prof(new dng_camera_profile);
    prof->SetName("Test D65");
    prof->SetCalibrationIlluminant1(lsD65);
    prof->SetColorMatrix1(dng_matrix_3by3(0.8, -0.2, -0.1, -0.3, 1.1, 0.1, 0.05, -0.2, 0.9));
    negative->AddProfile(prof);

    negative->SetModelName("Sony DSC-RX1 Sim");
    negative->SetLocalName("Sony DSC-RX1 Sim");
    negative->SetBaseOrientation(dng_orientation::Normal());

    dng_exif* exif = negative->GetExif();
    if (exif) {
        exif->fMake.Set("SONY");
        exif->fModel.Set("DSC-RX1");
        exif->fISOSpeedRatings[0] = 12800;
        exif->SetExposureTime(1.0 / 50.0, false);
        exif->SetFNumber(2.0);
        exif->fExposureBiasValue = dng_srational(0, 100);
        dng_date_time dt(2026, 12, 24, 21, 0, sec_offset);
        dng_date_time_info dti;
        dti.SetDateTime(dt);
        exif->fDateTimeOriginal = dti;
    }

    negative->SynchronizeMetadata();
    host.SetSaveLinearDNG(false);
    host.SetKeepOriginalFile(false);
    dng_file_stream stream_out(path.c_str(), true);
    dng_image_writer writer;
    writer.WriteDNG(host, stream_out, *negative.Get());
}

static void measure_flat_noise(const char* path) {
    void* pixels = nullptr;
    int w = 0, h = 0, mpw = 0, wl = 0, eb = 0;
    int bl[36] = {0}, ma[16] = {-1};
    float iso_t = 0, cr = 0, cg = 0, cb = 0;
    int rc = read_dng_from_disk(path, &pixels, &w, &h, &mpw, &wl, bl, ma, &eb, &iso_t, &cr, &cg, &cb);
    if (rc != 0 || !pixels) {
        fprintf(stderr, "Failed to read DNG %s (rc=%d)\n", path, rc);
        exit(1);
    }
    const uint16* p = (const uint16*)pixels;
    double sum = 0.0, sum2 = 0.0;
    int cnt = 0;
    for (int y = 20; y < h / 4 - 20; y += 2) {
        for (int x = 20; x < w / 4 - 20; x += 2) {
            double v = (double)p[(size_t)y * w + x];
            sum += v;
            sum2 += v * v;
            cnt++;
        }
    }
    double mean = sum / cnt;
    double sd = sqrt(std::max(0.0, sum2 / cnt - mean * mean));
    printf("STATS %s: %dx%d white=%d flat_mean=%.1f flat_noise_sd=%.2f\n", path, w, h, wl, mean, sd);
    free(pixels);
}

int main(int argc, char** argv) {
    initialize_xmp_sdk();
    if (argc >= 3 && strcmp(argv[1], "measure") == 0) {
        for (int i = 2; i < argc; i++) measure_flat_noise(argv[i]);
    } else if (argc >= 2) {
        std::string dir = argv[1];
        const int W = 1024, H = 768;
        // 6-frame simulated handheld night burst (ISO 12800):
        // Frame 1 is sharpest (not middle!); Frame 2 is heavily shaken/blurred; Frames 0,3,4 have wrist roll +/- 0.6..0.9 deg
        write_synthetic_dng(dir + "/RX1_0001.dng", W, H,  6.0f, -4.0f,  0.80f, 0, 260.0f, 101, 10);
        write_synthetic_dng(dir + "/RX1_0002.dng", W, H,  0.0f,  0.0f,  0.00f, 0, 260.0f, 102, 10); // SHARPEST REF
        write_synthetic_dng(dir + "/RX1_0003.dng", W, H,  4.0f,  4.0f,  0.20f, 9, 260.0f, 103, 11); // SHAKY BLURRY -> DROP!
        write_synthetic_dng(dir + "/RX1_0004.dng", W, H, -6.0f,  8.0f, -0.90f, 2, 260.0f, 104, 11); // middle frame, slight blur + roll
        write_synthetic_dng(dir + "/RX1_0005.dng", W, H,  4.0f,  6.0f,  0.60f, 0, 260.0f, 105, 12);
        write_synthetic_dng(dir + "/RX1_0006.dng", W, H, -8.0f, -4.0f, -0.45f, 0, 260.0f, 106, 12);
        printf("Generated 6 synthetic RX1 night-burst DNGs in %s\n", dir.c_str());
    }
    terminate_xmp_sdk();
    return 0;
}
