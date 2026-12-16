#ifndef OPEN_SVPFLOW_H
#define OPEN_SVPFLOW_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct osvp_context osvp_context;
typedef struct osvp_clip osvp_clip;
typedef struct osvp_frame osvp_frame;

enum {
    OSVP_YUV420P8,
    OSVP_YUV444P8,
    OSVP_YUV420P10,
    OSVP_YUV420P16,
    OSVP_YUV444P16,
    OSVP_YUV444P10
};

enum {
    OSVP_GPU_AVAILABLE = 1 << 0,
    OSVP_GPU_COMPILER = 1 << 1,
    OSVP_GPU_IMAGES = 1 << 2,
    OSVP_GPU_UUID = 1 << 3,
    OSVP_GPU_PCI = 1 << 4
};

typedef struct {
    uint32_t size;
    int32_t index;
    uint32_t vendor_id;
    uint32_t compute_units;
    int32_t unified_memory;
    uint32_t flags;
    char name[256];
    char driver[128];
    uint8_t uuid[16];
    uint32_t pci[4];
} osvp_gpu_info_t;

typedef struct {
    int32_t format;
    int32_t width;
    int32_t height;
    int64_t fps_num;
    int64_t fps_den;
    int32_t num_frames;
} osvp_video_info;

typedef int32_t (*osvp_read)(void *user, int32_t n, uint8_t *const planes[3],
                             const ptrdiff_t strides[3]);
typedef void (*osvp_release)(void *user);
typedef int32_t (*osvp_need)(void *user, int32_t n, int32_t *frames);
typedef int32_t (*osvp_render)(void *user, int32_t n, const osvp_frame *const *inputs,
                               int32_t count, uint8_t *const planes[3],
                               const ptrdiff_t strides[3]);

const char *osvp_error(void);

/* after a call failed on this thread: 1 if the cause was a failing osvp_read or osvp_render
   callback, 0 for any other error */
int32_t osvp_error_callback(void);

/* caps all library threads, 0 uses the cores. free all clips before the last context is destroyed */
void osvp_set_threads(int32_t count);
void *osvp_cl_context(void);
/* with out == NULL, returns the number of deduplicated ranked gpus. otherwise zero-init *out or
   set out->size = sizeof(osvp_gpu_info_t); index is the ranked position and out->index is the raw
   opencl device index for gpuid. returns 1 on success, 0 if index is out of range or size is too small */
int32_t osvp_gpu_info(int32_t index, osvp_gpu_info_t *out);

osvp_context *osvp_create(const char *plugin_dir);
void osvp_destroy(osvp_context *context);

osvp_clip *osvp_source(const osvp_context *context, const osvp_video_info *info, osvp_read read,
                       osvp_release release, void *user);
/* need writes the input frames for frame n, at most 8, and returns their count */
osvp_clip *osvp_map(const osvp_context *context, const osvp_video_info *info,
                    const osvp_clip *input, osvp_need need, osvp_render render,
                    osvp_release release, void *user);

osvp_clip *osvp_smooth_fps(const osvp_context *context, const osvp_clip *source,
                           const char *super_opt, const char *analyse_opt,
                           const char *smooth_opt, int32_t half_analysis);

osvp_clip *osvp_smooth_fps_blend(const osvp_context *context, const osvp_clip *source,
                                 const char *super_opt, const char *analyse_opt,
                                 const char *smooth_opt, int32_t half_analysis,
                                 const double *weights, int32_t weight_count, int64_t fps_num,
                                 int64_t fps_den, double gamma);

osvp_clip *osvp_still(const osvp_context *context, const osvp_clip *clip,
                      const osvp_clip *source, double limit, double edge, double tolerance);

/* 8-bit grey of the size of the clip, black keeps the source frame. needs a context, 0 on failure */
int64_t osvp_mask_create(const uint8_t *pixels, int32_t width, int32_t height);
void osvp_mask_free(int64_t mask);

/* clip is an interpolation of source */
osvp_clip *osvp_hold(const osvp_context *context, const osvp_clip *clip,
                     const osvp_clip *source, int64_t mask);

osvp_clip *osvp_layer(const osvp_context *context, const osvp_clip *source,
                      const char *super_opt, const char *analyse_opt, int32_t half_analysis,
                      double limit);

osvp_clip *osvp_peel(const osvp_context *context, const osvp_clip *source,
                     const osvp_clip *layer);

osvp_clip *osvp_unpeel(const osvp_context *context, const osvp_clip *clip,
                       const osvp_clip *source, const osvp_clip *layer);

void osvp_clip_info(const osvp_clip *clip, osvp_video_info *info);
void osvp_clip_free(osvp_clip *clip);

void osvp_map_parallelism(const osvp_clip *clip, int32_t count);
void osvp_clip_set_end(const osvp_clip *clip, int32_t last);
const osvp_frame *osvp_get_frame(const osvp_clip *clip, int32_t n);
const osvp_frame *osvp_get_frame_step(const osvp_clip *clip, int32_t n, int32_t step);
const uint8_t *osvp_frame_data(const osvp_frame *frame, int32_t plane);
ptrdiff_t osvp_frame_stride(const osvp_frame *frame, int32_t plane);
void osvp_frame_free(const osvp_frame *frame);

#ifdef __cplusplus
}
#endif

#endif
