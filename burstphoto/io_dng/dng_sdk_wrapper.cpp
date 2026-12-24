#include "dng_sdk_wrapper.h"
#include "dng_camera_profile.h"
#include "dng_color_space.h"
#include "dng_date_time.h"
#include "dng_exceptions.h"
#include "dng_exif.h"
#include "dng_file_stream.h"
#include "dng_host.h"
#include "dng_ifd.h"
#include "dng_image_writer.h"
#include "dng_info.h"
#include "dng_matrix.h"
#include "dng_negative.h"
#include "dng_orientation.h"
#include "dng_simple_image.h"
#include "dng_tag_values.h"
#include "dng_xmp_sdk.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <memory>
#include <mutex>

static std::mutex g_dng_sdk_mutex;

#ifdef USE_LIBRAW
#include <libraw/libraw.h>
#endif


void initialize_xmp_sdk() {
    dng_xmp_sdk::InitializeSDK();
}


void terminate_xmp_sdk() {
    dng_xmp_sdk::TerminateSDK();
}


int is_libraw_supported() {
#ifdef USE_LIBRAW
    return 1;
#else
    return 0;
#endif
}


int convert_raw_to_dng_libraw(const char* in_path, const char* out_path) {
#ifndef USE_LIBRAW
    (void)in_path;
    (void)out_path;
    return 1;
#else
    try {
        // Heap-allocate LibRaw (~750 KB) so GCD worker threads (512 KB stack on macOS) never overflow.
        std::unique_ptr<LibRaw> raw_ptr(new LibRaw());
        LibRaw& raw = *raw_ptr;
        if (raw.open_file(in_path) != LIBRAW_SUCCESS) {
            fprintf(stderr, "LibRaw: failed to open %s\n", in_path);
            return 1;
        }
        if (raw.unpack() != LIBRAW_SUCCESS) {
            fprintf(stderr, "LibRaw: failed to unpack %s\n", in_path);
            return 1;
        }

        const libraw_rawdata_t& rd = raw.imgdata.rawdata;
        const libraw_iparams_t& idata = raw.imgdata.idata;
        const libraw_colordata_t& color = raw.imgdata.color;
        const libraw_imgother_t& other = raw.imgdata.other;

        if (!rd.raw_image) {
            fprintf(stderr, "LibRaw: non-single-channel raw_image not supported for %s\n", in_path);
            return 1;
        }

        // Only Bayer 2x2 sensors are handled by this fast direct converter;
        // X-Trans (filters == 9) can also be handled below.
        const bool is_xtrans = (idata.filters == 9);
        const bool is_bayer = (!is_xtrans && idata.filters != 0 && idata.colors >= 3);
        if (!is_bayer && !is_xtrans) {
            fprintf(stderr, "LibRaw: unsupported CFA pattern (filters=%u) in %s\n", idata.filters, in_path);
            return 1;
        }

        // Crop to active image area while keeping mosaic phase aligned to even/pattern boundary
        const int pat = is_xtrans ? 6 : 2;
        int top = rd.sizes.top_margin;
        int left = rd.sizes.left_margin;
        int width = rd.sizes.width;
        int height = rd.sizes.height;
        int raw_width = rd.sizes.raw_width;
        int raw_height = rd.sizes.raw_height;

        if (width <= 0 || height <= 0 || left + width > raw_width || top + height > raw_height) {
            top = 0;
            left = 0;
            width = raw_width;
            height = raw_height;
        }

        // Make output width and height exact multiples of mosaic pattern width
        width = (width / pat) * pat;
        height = (height / pat) * pat;

        // Serialize DNG/XMP SDK negative construction & disk write for complete thread safety
        // (LibRaw open_file + unpack above runs fully in parallel across CPU cores)
        std::lock_guard<std::mutex> dng_lock(g_dng_sdk_mutex);

        dng_host host;
        host.SetSaveDNGVersion(dngVersion_SaveDefault);

        AutoPtr<dng_negative> negative(host.Make_dng_negative());

        // Allocate stage 1 16-bit raw image
        dng_rect bounds(0, 0, height, width);
        AutoPtr<dng_simple_image> image_ptr(new dng_simple_image(bounds, 1, ttShort, host.Allocator()));
        dng_simple_image& image = *image_ptr.Get();

        uint16* dst = (uint16*)image.fBuffer.DirtyPixel(0, 0);
        for (int r = 0; r < height; r++) {
            const uint16* src_row = rd.raw_image + (size_t)(top + r) * (size_t)raw_width + left;
            memcpy(dst + (size_t)r * (size_t)width, src_row, (size_t)width * sizeof(uint16));
        }

        AutoPtr<dng_image> stage1_img(image_ptr.Release());
        negative->SetStage1Image(stage1_img);
        negative->SetRGB();
        negative->SetActiveArea(bounds);
        negative->SetDefaultCropOrigin(0, 0);
        negative->SetDefaultCropSize(width, height);
        negative->SetDefaultScale(dng_urational(1, 1), dng_urational(1, 1));

        // Determine CFA pattern at (top, left)
        if (is_bayer) {
            auto cfa_char = [&](int row, int col) -> char {
                int c = raw.COLOR(row, col); // 0=R, 1=G, 2=B, 3=G2
                if (c == 0) return 'R';
                if (c == 2) return 'B';
                return 'G';
            };
            // LibRaw's COLOR(r, c) is indexed in active-area coordinates (0..height-1, 0..width-1)
            char c00 = cfa_char(0, 0);
            char c01 = cfa_char(0, 1);
            char c10 = cfa_char(1, 0);
            char c11 = cfa_char(1, 1);

            // DNG SDK SetBayerMosaic phases (see dng_negative.cpp):
            // 0 = GRBG, 1 = RGGB, 2 = BGGR, 3 = GBRG
            uint32 phase = 1;
            if (c00 == 'G' && c01 == 'R' && c10 == 'B' && c11 == 'G') phase = 0;
            else if (c00 == 'R' && c01 == 'G' && c10 == 'G' && c11 == 'B') phase = 1;
            else if (c00 == 'B' && c01 == 'G' && c10 == 'G' && c11 == 'R') phase = 2;
            else if (c00 == 'G' && c01 == 'B' && c10 == 'R' && c11 == 'G') phase = 3;
            negative->SetBayerMosaic(phase);

            // Per-channel black levels in 2x2 Bayer order (row-major)
            double bl[4];
            for (int rr = 0; rr < 2; rr++) {
                for (int cc = 0; cc < 2; cc++) {
                    int idx = raw.COLOR(rr, cc);
                    double b = (double)color.black;
                    if (idx >= 0 && idx < 4) {
                        b += (double)color.cblack[idx];
                    }
                    // Handle explicit 2x2 cblack table if LibRaw populated it
                    if (color.cblack[4] == 2 && color.cblack[5] == 2) {
                        b = (double)color.black + (double)color.cblack[6 + rr * 2 + cc];
                    }
                    bl[rr * 2 + cc] = b;
                }
            }
            negative->SetQuadBlacks(bl[0], bl[1], bl[2], bl[3]);
        } else {
            // X-Trans 6x6
            negative->SetFujiMosaic6x6(0);
            negative->SetBlackLevel((real64)color.black);
        }

        // White level
        uint32 wl = color.maximum > 0 ? (uint32)color.maximum : 16383;
        if (color.linear_max[0] > 0 && color.linear_max[0] < wl) {
            // Keep camera maximum if valid; linear_max can be slightly conservative
        }
        negative->SetWhiteLevel(wl);

        // Camera Neutral (AsShotNeutral = 1 / cam_mul, normalized so max = 1.0)
        double mul_r = color.cam_mul[0] > 0.0f ? (double)color.cam_mul[0] : 1.0;
        double mul_g = color.cam_mul[1] > 0.0f ? (double)color.cam_mul[1] : 1.0;
        double mul_b = color.cam_mul[2] > 0.0f ? (double)color.cam_mul[2] : 1.0;
        double nr = 1.0 / mul_r;
        double ng = 1.0 / mul_g;
        double nb = 1.0 / mul_b;
        double nmax = fmax(nr, fmax(ng, nb));
        if (nmax > 0.0) {
            nr /= nmax;
            ng /= nmax;
            nb /= nmax;
        }
        dng_vector_3 neutral(nr, ng, nb);
        negative->SetCameraNeutral(neutral);

        // Color profile (ColorMatrix1 = LibRaw cam_xyz, XYZ D65 -> Camera RGB)
        AutoPtr<dng_camera_profile> profile(new dng_camera_profile);
        profile->SetName("LibRaw D65");
        profile->SetCalibrationIlluminant1(lsD65);

        bool has_cam_xyz = false;
        for (int r = 0; r < 3; r++) {
            for (int c = 0; c < 3; c++) {
                if (fabsf(color.cam_xyz[r][c]) > 1e-6f) has_cam_xyz = true;
            }
        }
        if (has_cam_xyz) {
            dng_matrix_3by3 cm(
                color.cam_xyz[0][0], color.cam_xyz[0][1], color.cam_xyz[0][2],
                color.cam_xyz[1][0], color.cam_xyz[1][1], color.cam_xyz[1][2],
                color.cam_xyz[2][0], color.cam_xyz[2][1], color.cam_xyz[2][2]
            );
            profile->SetColorMatrix1(cm);
        } else {
            // Identity fallback (sRGB D65 -> XYZ^-1)
            dng_matrix_3by3 cm(
                 3.2406, -1.5372, -0.4986,
                -0.9689,  1.8758,  0.0415,
                 0.0557, -0.2040,  1.0570
            );
            profile->SetColorMatrix1(cm);
        }
        negative->AddProfile(profile);

        // Model name & orientation
        char unique_model[192];
        if (idata.make[0] && idata.model[0]) {
            snprintf(unique_model, sizeof(unique_model), "%s %s", idata.make, idata.model);
        } else if (idata.model[0]) {
            snprintf(unique_model, sizeof(unique_model), "%s", idata.model);
        } else {
            snprintf(unique_model, sizeof(unique_model), "Unknown Camera");
        }
        negative->SetModelName(unique_model);
        negative->SetLocalName(unique_model);

        dng_orientation orient = dng_orientation::Normal();
        switch (rd.sizes.flip) {
            case 3: orient = dng_orientation::Rotate180(); break;
            case 5: orient = dng_orientation::Rotate90CCW(); break;
            case 6: orient = dng_orientation::Rotate90CW(); break;
            default: orient = dng_orientation::Normal(); break;
        }
        negative->SetBaseOrientation(orient);

        // Populate EXIF metadata
        dng_exif* exif = negative->GetExif();
        if (exif) {
            if (idata.make[0]) exif->fMake.Set(idata.make);
            if (idata.model[0]) exif->fModel.Set(idata.model);
            exif->fSoftware.Set("Burst Photo Mod (LibRaw)");

            if (other.iso_speed > 0.0f) {
                exif->fISOSpeedRatings[0] = (uint32)lroundf(other.iso_speed);
            }
            if (other.shutter > 0.0f) {
                exif->SetExposureTime((real64)other.shutter, false);
            }
            if (other.aperture > 0.0f) {
                exif->SetFNumber((real64)other.aperture);
            }
            if (other.focal_len > 0.0f) {
                exif->fFocalLength.Set_real64((real64)other.focal_len, 100);
            }
            // Exposure bias (default 0 EV if not explicitly present in makernotes)
            exif->fExposureBiasValue = dng_srational(0, 100);
            if (raw.imgdata.makernotes.common.ExposureCalibrationShift != 0.0f) {
                exif->fExposureBiasValue = dng_srational(
                    (int32)lroundf(raw.imgdata.makernotes.common.ExposureCalibrationShift * 100.0f),
                    100
                );
            }
            if (raw.imgdata.lens.Lens[0]) {
                exif->fLensName.Set(raw.imgdata.lens.Lens);
            }
            if (other.timestamp > 0) {
                struct tm tmv;
                localtime_r(&other.timestamp, &tmv);
                dng_date_time dt(
                    (uint32)(tmv.tm_year + 1900),
                    (uint32)(tmv.tm_mon + 1),
                    (uint32)tmv.tm_mday,
                    (uint32)tmv.tm_hour,
                    (uint32)tmv.tm_min,
                    (uint32)tmv.tm_sec
                );
                dng_date_time_info dt_info;
                dt_info.SetDateTime(dt);
                exif->fDateTimeOriginal = dt_info;
                exif->fDateTimeDigitized = dt_info;
                exif->fDateTime = dt_info;
            }
        }

        negative->SynchronizeMetadata();
        negative->RebuildIPTC(true);

        // Write uncompressed/lossless DNG directly to disk
        host.SetSaveLinearDNG(false);
        host.SetKeepOriginalFile(false);
        dng_file_stream stream_out(out_path, true);
        dng_image_writer writer;
        writer.WriteDNG(host, stream_out, *negative.Get());

        raw.recycle();
        return 0;
    } catch (...) {
        fprintf(stderr, "LibRaw->DNG: exception converting %s\n", in_path);
        return 1;
    }
#endif
}


int read_dng_from_disk(const char* in_path, void** pixel_bytes_pointer, int* width, int* height, int* mosaic_pattern_width, int* white_level, int* black_levels, int* masked_areas, int* exposure_bias, float* ISO_exposure_time, float* color_factor_r, float* color_factor_g, float* color_factor_b) {
    
    try {
        
        // read image
        dng_host host;
        dng_info info;
        dng_file_stream stream(in_path);
        AutoPtr<dng_negative> negative; {
            info.Parse(host, stream);
            info.PostParse(host);
            if(!info.IsValidDNG()) {return dng_error_bad_format;}
            negative.Reset(host.Make_dng_negative());
            negative->Parse(host, stream, info);
            negative->PostParse(host, stream, info);
        }
        
        // load pixel buffer
        dng_ifd& rawIFD = *info.fIFD [info.fMainIndex];
        AutoPtr<dng_simple_image> image_pointer (new dng_simple_image(rawIFD.Bounds(), rawIFD.fSamplesPerPixel, rawIFD.PixelType(), host.Allocator()));
        dng_simple_image& image = *image_pointer.Get();
        rawIFD.ReadImage(host, stream, image);
        dng_pixel_buffer pixel_buffer;
        image.GetPixelBuffer(pixel_buffer);
        
        // copy data
        *width = image.Width();
        *height = image.Height();
        int image_size = image.Width() * image.Height() * image.PixelSize();
        void* pixel_bytes = malloc(image_size);
        *pixel_bytes_pointer = pixel_bytes;
        memcpy(pixel_bytes, pixel_buffer.DirtyPixel(0, 0), image_size);
        
        // get size of mosaic pattern
        const dng_mosaic_info* mosaic_info = negative->GetMosaicInfo();
        if (mosaic_info == NULL) {
            *mosaic_pattern_width = 1;
            printf("ERROR: MosaicInfo is null.\n");
            return 1;
        } else {
            dng_point mosaic_pattern_size = negative->fMosaicInfo->fCFAPatternSize;
            *mosaic_pattern_width = mosaic_pattern_size.h;
        }
               
        // Get masked area (fixed upstream stride bug: 4*i instead of i)
        if (rawIFD.fMaskedAreaCount > 0) {
            int count = rawIFD.fMaskedAreaCount < 4 ? rawIFD.fMaskedAreaCount : 4;
            for (int i = 0; i < count; i++) {
                *(masked_areas + 4 * i + 0) = rawIFD.fMaskedArea[i].t;
                *(masked_areas + 4 * i + 1) = rawIFD.fMaskedArea[i].l;
                *(masked_areas + 4 * i + 2) = rawIFD.fMaskedArea[i].b;
                *(masked_areas + 4 * i + 3) = rawIFD.fMaskedArea[i].r;
            }
        }
        
        int mosaic_width = *mosaic_pattern_width;
        // Get black level, white level and color factors for exposure correction
        const dng_linearization_info* linearization_info = negative->GetLinearizationInfo();
        if (linearization_info == NULL) {
            printf("ERROR: LinearizationInfo is null.\n");
            return 1;
        } else {
            *white_level = int(linearization_info->fWhiteLevel[0]);
            
            double black_level_delta_adjust[6*6] = { 0 };
            
            if (linearization_info->RowBlackCount() > 0) {
                for (int row = 0; row < linearization_info->RowBlackCount(); row++) {
                    for (int col = 0; col < mosaic_width; col++) {
                        black_level_delta_adjust[(row % mosaic_width) + col * mosaic_width] += linearization_info->fBlackDeltaV->Buffer_real64()[row];
                    }
                }
                for (int i = 0; i < mosaic_width*mosaic_width; i++) {
                    black_level_delta_adjust[i] /= (linearization_info->RowBlackCount() / mosaic_width);
                }
            }
            
            if (linearization_info->ColumnBlackCount() > 0) {
                for (int col = 0; col < linearization_info->ColumnBlackCount(); col++) {
                    for (int row = 0; row < mosaic_width; row++) {
                        black_level_delta_adjust[(row % mosaic_width) + col * mosaic_width] += linearization_info->fBlackDeltaH->Buffer_real64()[col];
                    }
                }
                
                for (int i = 0; i < mosaic_width*mosaic_width; i++) {
                    black_level_delta_adjust[i] /= (linearization_info->ColumnBlackCount() / mosaic_width);
                }
            }
            
            int num_non_zero_black_levels = 0;
            int last_black_level = 0;
            int _black_level;
            for (int row = 0; row < mosaic_width; row++) {
                for (int col = 0; col < mosaic_width; col++) {
                    double black_level = 0.0;
                    for (int sample_num = 0; sample_num < rawIFD.fSamplesPerPixel; sample_num++) {
                        black_level += linearization_info->fBlackLevel[row][col][sample_num];
                    }
                    black_level /= rawIFD.fSamplesPerPixel;
                    
                    _black_level = (int) (black_level + black_level_delta_adjust[row + col*mosaic_width]);
                    *(black_levels + row + col*mosaic_width) = _black_level;
                    
                    if (_black_level != 0) {
                        num_non_zero_black_levels++;
                        last_black_level = _black_level;
                    }
                }
            }
            
            if (num_non_zero_black_levels == 1) {
                for (int row = 0; row < mosaic_width; row++) {
                    for (int col = 0; col < mosaic_width; col++) {
                        *(black_levels + row + col*mosaic_width) = last_black_level;
                    }
                }
            }
        }
        
        // get color factors for neutral colors in camera color space
        const dng_vector camera_neutral = negative->CameraNeutral();
        if (camera_neutral.IsEmpty()) {
            *color_factor_r = 1.0f;
            *color_factor_g = 1.0f;
            *color_factor_b = 1.0f;
        } else {
            *color_factor_r = float(camera_neutral[0]);
            *color_factor_g = float(camera_neutral[1]);
            *color_factor_b = float(camera_neutral[2]);
        }
        
        // Get exposure bias and ISO * exposure time (guarded against zero denominators)
        const dng_exif* exif = negative->GetExif();
        if (exif == NULL) {
            *exposure_bias = 0;
            *ISO_exposure_time = 0.0f;
        } else {
            const dng_srational exposure_bias_value = exif->fExposureBiasValue;
            if (exposure_bias_value.d != 0) {
                *exposure_bias = (int)(exposure_bias_value.n * 100 / exposure_bias_value.d);
            } else {
                *exposure_bias = 0;
            }
            
            const dng_urational exposure_time_value = exif->fExposureTime;
            const uint32 ISO_speed_value = exif->fISOSpeedRatings[0];
            if (exposure_time_value.d != 0) {
                *ISO_exposure_time = ISO_speed_value * exposure_time_value.n / float(exposure_time_value.d);
            } else {
                *ISO_exposure_time = 0.0f;
            }
        }
        return 0;
    } catch(...) {
        return 1;
    }
}

int write_dng_to_disk(const char *in_path, const char *out_path, void** pixel_bytes_pointer, const int white_level) {
    
    try {
        
        // read image
        dng_host host;
        dng_info info;
        dng_file_stream stream(in_path);
        AutoPtr<dng_negative> negative; {
            info.Parse(host, stream);
            info.PostParse(host);
            if(!info.IsValidDNG()) {return dng_error_bad_format;}
            negative.Reset(host.Make_dng_negative());
            host.SetSaveDNGVersion(dngVersion_SaveDefault);
            negative->Parse(host, stream, info);
            negative->PostParse(host, stream, info);
        }
   
        // load pixel buffer
        dng_ifd& rawIFD = *info.fIFD [info.fMainIndex];
        AutoPtr<dng_simple_image> image_pointer (new dng_simple_image(rawIFD.Bounds(), rawIFD.fSamplesPerPixel, rawIFD.PixelType(), host.Allocator()));
        dng_simple_image& image = *image_pointer.Get();
        
        // read opcode lists (required for lens calibration data)
        negative->ReadOpcodeLists(host, stream, info);
        
        // overwrite pixel buffer
        void* pixel_bytes = *pixel_bytes_pointer;
        int image_size = image.Width() * image.Height() * image.PixelSize();
        memcpy(image.fBuffer.DirtyPixel(0, 0), pixel_bytes, image_size);
                
        // store modified pixel buffer to the negative
        negative->fStage1Image.Reset(image_pointer.Release());
            
        // validate the modified image
        negative->ValidateRawImageDigest(host);
        negative->SynchronizeMetadata();
            
        if (white_level > 0) {
            negative->SetWhiteLevel(white_level, 0);
        }
        
        // write dng
        host.SetSaveLinearDNG(false);
        host.SetKeepOriginalFile(false);
        dng_file_stream stream2(out_path, true); {
            dng_image_writer writer;
            writer.WriteDNG(host, stream2, *negative.Get());
        }

    }
    catch(...) {
        return 1;
    }
    return 0;
}

int read_dng_cfa_pattern(const char* in_path, int* cfa_2x2) {
    try {
        dng_host host;
        dng_info info;
        dng_file_stream stream(in_path);
        info.Parse(host, stream);
        info.PostParse(host);
        if (!info.IsValidDNG()) return 1;
        AutoPtr<dng_negative> negative(host.Make_dng_negative());
        negative->Parse(host, stream, info);
        negative->PostParse(host, stream, info);

        const dng_mosaic_info* mosaic = negative->GetMosaicInfo();
        if (!mosaic || mosaic->fCFAPatternSize.h != 2 || mosaic->fCFAPatternSize.v != 2) {
            // Default RGGB
            cfa_2x2[0] = 0; cfa_2x2[1] = 1; cfa_2x2[2] = 1; cfa_2x2[3] = 2;
            return 0;
        }
        auto map_key = [&](uint8 k) -> int {
            if (k == colorKeyRed) return 0;
            if (k == colorKeyBlue) return 2;
            return 1;
        };
        cfa_2x2[0] = map_key(mosaic->fCFAPattern[0][0]);
        cfa_2x2[1] = map_key(mosaic->fCFAPattern[0][1]);
        cfa_2x2[2] = map_key(mosaic->fCFAPattern[1][0]);
        cfa_2x2[3] = map_key(mosaic->fCFAPattern[1][1]);
        return 0;
    } catch (...) {
        cfa_2x2[0] = 0; cfa_2x2[1] = 1; cfa_2x2[2] = 1; cfa_2x2[3] = 2;
        return 1;
    }
}

int write_linear_rgb_dng_to_disk(const char* in_path, const char* out_path, const void* rgb_uint16_bytes, int out_width, int out_height, int white_level) {
    try {
        std::lock_guard<std::mutex> dng_lock(g_dng_sdk_mutex);

        dng_host host;
        dng_info info;
        dng_file_stream stream(in_path);
        AutoPtr<dng_negative> negative; {
            info.Parse(host, stream);
            info.PostParse(host);
            if (!info.IsValidDNG()) return dng_error_bad_format;
            negative.Reset(host.Make_dng_negative());
            host.SetSaveDNGVersion(dngVersion_SaveDefault);
            negative->Parse(host, stream, info);
            negative->PostParse(host, stream, info);
        }

        // Convert negative from single-plane Bayer CFA to 3-plane Linear RGB DNG
        negative->ClearMosaicInfo();
        negative->ClearLinearizationInfo();
        negative->SetRGB();

        dng_rect bounds(0, 0, out_height, out_width);
        AutoPtr<dng_simple_image> image_ptr(new dng_simple_image(bounds, 3, ttShort, host.Allocator()));
        size_t total_bytes = (size_t)out_width * (size_t)out_height * 3 * sizeof(uint16);
        memcpy(image_ptr->fBuffer.DirtyPixel(0, 0), rgb_uint16_bytes, total_bytes);

        AutoPtr<dng_image> stage1(image_ptr.Release());
        negative->SetStage1Image(stage1);
        negative->SetActiveArea(bounds);
        negative->SetDefaultCropOrigin(0, 0);
        negative->SetDefaultCropSize(out_width, out_height);
        negative->SetDefaultScale(dng_urational(1, 1), dng_urational(1, 1));
        negative->SetBlackLevel(0);
        negative->SetWhiteLevel(white_level > 0 ? (uint32)white_level : 65535);

        negative->ValidateRawImageDigest(host);
        negative->SynchronizeMetadata();

        host.SetSaveLinearDNG(false);
        host.SetKeepOriginalFile(false);
        dng_file_stream stream_out(out_path, true);
        dng_image_writer writer;
        writer.WriteDNG(host, stream_out, *negative.Get());
        return 0;
    } catch (...) {
        fprintf(stderr, "write_linear_rgb_dng_to_disk: exception writing %s\n", out_path);
        return 1;
    }
}
