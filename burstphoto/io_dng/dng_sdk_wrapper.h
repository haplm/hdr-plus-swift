#ifndef __dng_sdk_wrapper__
#define __dng_sdk_wrapper__

// use a c wrapper around c++ code
// https://stackoverflow.com/q/35229149/6495494
#ifdef __cplusplus
extern "C" {
#endif

    // initialize / terminate Adobe XMP SDK
    void initialize_xmp_sdk();
    void terminate_xmp_sdk();

    // returns 1 if built-in LibRaw support is compiled in, 0 otherwise
    int is_libraw_supported();

    // converts a proprietary camera RAW (.ARW, .NEF, .CR2, ...) directly to a standard DNG using LibRaw + Adobe DNG SDK
    int convert_raw_to_dng_libraw(const char* in_path, const char* out_path);

    // function to read a dng image and store its pixel values
    int read_dng_from_disk(const char* in_path, void** pixel_bytes_pointer, int* width, int* height, int* mosaic_pattern_width, int* white_level, int* black_level, int* masked_areas, int* exposure_bias, float* ISO_exposure_time, float* color_factor_r, float* color_factor_g, float* color_factor_b);

    // function to read a dng image, overwrite its pixel values, and save the result
    int write_dng_to_disk(const char *in_path, const char *out_path, void** pixel_bytes_pointer, const int white_level);

    // reads the 2x2 Bayer CFA pattern (row-major: [00, 01, 10, 11], 0=R, 1=G, 2=B)
    int read_dng_cfa_pattern(const char* in_path, int* cfa_2x2);

    // writes a 3-channel interleaved 16-bit Linear RGB DNG (used for Handheld Super-Resolution)
    // preserving camera color profile, AsShotNeutral, EXIF, and orientation from template in_path
    int write_linear_rgb_dng_to_disk(const char* in_path, const char* out_path, const void* rgb_uint16_bytes, int out_width, int out_height, int white_level);

#ifdef __cplusplus
}
#endif


#endif
