import json
import math
import os
import shutil
import subprocess
import cupy as cp
import numpy as np
from cupyx.scipy.fft import dctn, idctn
from cupyx.scipy.ndimage import distance_transform_edt, gaussian_filter

INPUT_VIDEO = "badapple.mp4"
FFMPEG_BIN = "ffmpeg"
FFPROBE_BIN = "ffprobe"
PIX_FMT_OUT = "yuv420p"
DCT_NORM = "ortho"

BASE_GRAIN_COUNT = 1000000
BASE_SAND_BUDGET = 0.24
SKIP_EXISTING = True
VARIANTS = (
    ("badapple_sand.mp4", 1.0),
    ("badapple_sand-quarter.mp4", 0.25),
)

SUBSTEPS = 3
FRAME_PAD = 10
COARSE_DIV = 4
HALF_DIV = 2
THREADS_PER_BLOCK = 256
BASE_SIGMA = 1.05
RNG_MASS_SEED = 42
RNG_INIT_SEED = 108

LAMBDA_MAX = 3.4
LAMBDA_STEPS = 48
OT_GAIN = 0.54
MAX_SUBSTEP_SPEED = 44.0
FINE_MID_GAIN = 4.6
FINE_SHARP_GAIN = 1.55
MAX_FINE_FORCE = 6.5
CLEAR_SWEEP_GAIN = 16.5
BARE_THRESH = 0.0025
BARE_RAMP = 400.0
TRAIL_DECAY = 0.82
TRAIL_GAIN = 0.032

NVENC_CQ = "19"
NVENC_PRESET = "p5"
CPU_CRF = "18"

RAW_KERNELS = cp.RawModule(code=r'''
extern "C" {

__global__ void splat_mass(
    const float* __restrict__ px,
    const float* __restrict__ py,
    const float* __restrict__ g_mass,
    float* __restrict__ out_mass,
    const int n,
    const int w,
    const int h
) {
    int i = blockDim.x * blockIdx.x + threadIdx.x;
    if (i >= n) return;
    float x = px[i];
    float y = py[i];
    float m = g_mass[i];
    int x0 = (int)floorf(x);
    int y0 = (int)floorf(y);
    float fx = x - (float)x0;
    float fy = y - (float)y0;
    int x1 = x0 + 1;
    int y1 = y0 + 1;
    x0 = max(0, min(w - 1, x0));
    x1 = max(0, min(w - 1, x1));
    y0 = max(0, min(h - 1, y0));
    y1 = max(0, min(h - 1, y1));
    atomicAdd(&out_mass[y0 * w + x0], m * (1.0f - fx) * (1.0f - fy));
    atomicAdd(&out_mass[y0 * w + x1], m * fx * (1.0f - fy));
    atomicAdd(&out_mass[y1 * w + x0], m * (1.0f - fx) * fy);
    atomicAdd(&out_mass[y1 * w + x1], m * fx * fy);
}

__global__ void splat_render(
    const float* __restrict__ px,
    const float* __restrict__ py,
    const float* __restrict__ vx,
    const float* __restrict__ vy,
    const float* __restrict__ g_mass,
    const float* __restrict__ g_shade,
    float* __restrict__ out_mass,
    float* __restrict__ out_tone,
    float* __restrict__ out_speed,
    const int n,
    const int w,
    const int h
) {
    int i = blockDim.x * blockIdx.x + threadIdx.x;
    if (i >= n) return;
    float x = px[i];
    float y = py[i];
    float m = g_mass[i];
    float t = m * g_shade[i];
    float spd = m * sqrtf(vx[i] * vx[i] + vy[i] * vy[i]);
    int x0 = (int)floorf(x);
    int y0 = (int)floorf(y);
    float fx = x - (float)x0;
    float fy = y - (float)y0;
    int x1 = x0 + 1;
    int y1 = y0 + 1;
    x0 = max(0, min(w - 1, x0));
    x1 = max(0, min(w - 1, x1));
    y0 = max(0, min(h - 1, y0));
    y1 = max(0, min(h - 1, y1));
    float w00 = (1.0f - fx) * (1.0f - fy);
    float w10 = fx * (1.0f - fy);
    float w01 = (1.0f - fx) * fy;
    float w11 = fx * fy;
    int i00 = y0 * w + x0;
    int i10 = y0 * w + x1;
    int i01 = y1 * w + x0;
    int i11 = y1 * w + x1;
    atomicAdd(&out_mass[i00], m * w00);
    atomicAdd(&out_mass[i10], m * w10);
    atomicAdd(&out_mass[i01], m * w01);
    atomicAdd(&out_mass[i11], m * w11);
    atomicAdd(&out_tone[i00], t * w00);
    atomicAdd(&out_tone[i10], t * w10);
    atomicAdd(&out_tone[i01], t * w01);
    atomicAdd(&out_tone[i11], t * w11);
    atomicAdd(&out_speed[i00], spd * w00);
    atomicAdd(&out_speed[i10], spd * w10);
    atomicAdd(&out_speed[i01], spd * w01);
    atomicAdd(&out_speed[i11], spd * w11);
}

__device__ float sample_bilerp(const float* __restrict__ img, float x, float y, int w, int h) {
    x = fmaxf(0.0f, fminf((float)(w - 1), x));
    y = fmaxf(0.0f, fminf((float)(h - 1), y));
    int x0 = (int)floorf(x);
    int y0 = (int)floorf(y);
    int x1 = min(w - 1, x0 + 1);
    int y1 = min(h - 1, y0 + 1);
    float fx = x - (float)x0;
    float fy = y - (float)y0;
    float v00 = img[y0 * w + x0];
    float v10 = img[y0 * w + x1];
    float v01 = img[y1 * w + x0];
    float v11 = img[y1 * w + x1];
    return (v00 * (1.0f - fx) + v10 * fx) * (1.0f - fy) + (v01 * (1.0f - fx) + v11 * fx) * fy;
}

__global__ void step_grains(
    float* __restrict__ px,
    float* __restrict__ py,
    float* __restrict__ vx,
    float* __restrict__ vy,
    const float* __restrict__ g_seed,
    const float* __restrict__ vx_ot,
    const float* __restrict__ vy_ot,
    const float* __restrict__ fx_fine,
    const float* __restrict__ fy_fine,
    const float* __restrict__ rho_star,
    const float* __restrict__ rho_cur,
    const float swirl_phase,
    const float ot_gain,
    const float max_sub_speed,
    const float max_fine,
    const float pad,
    const int n,
    const int w,
    const int h,
    const int wc,
    const int hc
) {
    int i = blockDim.x * blockIdx.x + threadIdx.x;
    if (i >= n) return;
    float x = px[i];
    float y = py[i];
    float cx = x * 0.25f - 0.5f;
    float cy = y * 0.25f - 0.5f;
    float uot = sample_bilerp(vx_ot, cx, cy, wc, hc);
    float vot = sample_bilerp(vy_ot, cx, cy, wc, hc);
    float rs = sample_bilerp(rho_star, x, y, w, h);
    float rc = sample_bilerp(rho_cur, x, y, w, h);

    float s_ot = sqrtf(uot * uot + vot * vot);
    if (s_ot > 3.5f && rs < 0.45f) {
        float transit = fminf(1.0f, (s_ot - 3.5f) * 0.022f) * fmaxf(0.0f, 1.0f - rs * 2.2f);
        float ang = transit * (
            0.22f * sinf(x * 0.0075f + y * 0.0055f + swirl_phase) +
            0.12f * cosf(x * 0.015f - y * 0.012f - swirl_phase * 0.7f) +
            0.08f * sinf(g_seed[i])
        );
        float ca = cosf(ang);
        float sa = sinf(ang);
        float ru = uot * ca - vot * sa;
        float rv = uot * sa + vot * ca;
        uot = ru;
        vot = rv;
    }

    float ux = uot * ot_gain;
    float uy = vot * ot_gain;
    float umag = sqrtf(ux * ux + uy * uy);
    if (umag > max_sub_speed) {
        float sc = max_sub_speed / umag;
        ux *= sc;
        uy *= sc;
    }

    float ffx = sample_bilerp(fx_fine, x, y, w, h);
    float ffy = sample_bilerp(fy_fine, x, y, w, h);
    float fmag = sqrtf(ffx * ffx + ffy * ffy);
    if (fmag > max_fine) {
        float sc = max_fine / fmag;
        ffx *= sc;
        ffy *= sc;
    }

    float cmd_x = ux + ffx;
    float cmd_y = uy + ffy;
    float settled = (rs > 0.14f && s_ot < 3.0f && rc <= rs + 0.30f) ? 1.0f : 0.0f;
    float inertia = settled > 0.5f ? 0.14f : 0.44f;
    float nvx = vx[i] * inertia + cmd_x * (1.0f - inertia);
    float nvy = vy[i] * inertia + cmd_y * (1.0f - inertia);

    float nmag = sqrtf(nvx * nvx + nvy * nvy);
    if (settled > 0.5f && nmag < 0.09f) {
        nvx = 0.0f;
        nvy = 0.0f;
    } else if (nmag > max_sub_speed) {
        float sc = max_sub_speed / nmag;
        nvx *= sc;
        nvy *= sc;
    }

    x += nvx;
    y += nvy;
    float min_x = pad;
    float max_x = (float)(w - 1) - pad;
    float min_y = pad;
    float max_y = (float)(h - 1) - pad;
    if (x < min_x) { x = min_x + (min_x - x) * 0.3f; nvx = fabsf(nvx) * 0.3f; }
    if (x > max_x) { x = max_x - (x - max_x) * 0.3f; nvx = -fabsf(nvx) * 0.3f; }
    if (y < min_y) { y = min_y + (min_y - y) * 0.3f; nvy = fabsf(nvy) * 0.3f; }
    if (y > max_y) { y = max_y - (y - max_y) * 0.3f; nvy = -fabsf(nvy) * 0.3f; }

    px[i] = x;
    py[i] = y;
    vx[i] = nvx;
    vy[i] = nvy;
}

__device__ float hash2d(int x, int y) {
    unsigned int n = (unsigned int)(x * 374761393 + y * 668265263);
    n = (n ^ (n >> 13)) * 1274126177u;
    return (float)(n & 0x00FFFFFFu) / 16777215.0f;
}

__global__ void shade_lightbox(
    const float* __restrict__ mass_sharp,
    const float* __restrict__ mass_base,
    const float* __restrict__ tone_sum,
    const float* __restrict__ trail_map,
    const float* __restrict__ glow_coarse,
    unsigned char* __restrict__ out_rgb,
    const int pad,
    const int w,
    const int h,
    const int wc,
    const int hc
) {
    int idx = blockDim.x * blockIdx.x + threadIdx.x;
    int total = w * h;
    if (idx >= total) return;
    int ix = idx % w;
    int iy = idx / w;

    if (ix < pad || ix >= w - pad || iy < pad || iy >= h - pad) {
        float grain = sinf((float)ix * 0.09f + sinf((float)iy * 0.03f) * 2.5f) * 0.5f + 0.5f;
        int d_edge = min(min(ix, w - 1 - ix), min(iy, h - 1 - iy));
        float bevel = fminf(1.0f, (float)d_edge / (float)pad);
        float wood = (0.075f + 0.022f * grain) * (0.65f + 0.35f * bevel);
        out_rgb[idx * 3 + 0] = (unsigned char)fminf(255.0f, powf(wood * 1.15f, 0.4545f) * 255.0f);
        out_rgb[idx * 3 + 1] = (unsigned char)fminf(255.0f, powf(wood * 0.72f, 0.4545f) * 255.0f);
        out_rgb[idx * 3 + 2] = (unsigned char)fminf(255.0f, powf(wood * 0.44f, 0.4545f) * 255.0f);
        return;
    }

    float nx_uv = ((float)ix / (float)w - 0.5f) * 2.0f;
    float ny_uv = ((float)iy / (float)h - 0.5f) * 2.0f;
    float r2 = nx_uv * nx_uv * 0.52f + ny_uv * ny_uv * 0.62f;
    float vig = fmaxf(0.58f, 1.0f - 0.24f * r2);

    int wall_d = min(min(ix - pad, w - 1 - pad - ix), min(iy - pad, h - 1 - pad - iy));
    float rim_shadow = 0.80f + 0.20f * fminf(1.0f, (float)wall_d / 7.0f);
    float frost = (hash2d(ix, iy) - 0.5f) * 0.022f;

    float bg_r = (1.00f * vig + frost) * rim_shadow;
    float bg_g = (0.89f * vig - 0.03f * r2 + frost * 0.9f) * rim_shadow;
    float bg_b = (0.70f * vig - 0.07f * r2 + frost * 0.7f) * rim_shadow;

    float ms = mass_sharp[idx];
    float mb = mass_base[idx];
    float pack = fminf(1.0f, mb * 1.45f);
    float d_sand = ms * (1.0f - 0.54f * pack) + mb * (0.74f * pack);
    float tone = tone_sum[idx] / (ms + 1e-4f);
    float d_eff = fmaxf(0.0f, d_sand * (1.0f - 0.16f * tone) + trail_map[idx]);

    float tr_r = expf(-3.15f * d_eff);
    float tr_g = expf(-4.55f * d_eff);
    float tr_b = expf(-6.70f * d_eff);

    int xm = max(pad, ix - 1);
    int xp = min(w - 1 - pad, ix + 1);
    int ym = max(pad, iy - 1);
    int yp = min(h - 1 - pad, iy + 1);
    float h_l = 0.36f * mass_sharp[iy * w + xm] + 0.64f * mass_base[iy * w + xm];
    float h_r = 0.36f * mass_sharp[iy * w + xp] + 0.64f * mass_base[iy * w + xp];
    float h_u = 0.36f * mass_sharp[ym * w + ix] + 0.64f * mass_base[ym * w + ix];
    float h_d = 0.36f * mass_sharp[yp * w + ix] + 0.64f * mass_base[yp * w + ix];

    float gx = h_r - h_l;
    float gy = h_d - h_u;
    float slope = fminf(1.2f, sqrtf(gx * gx + gy * gy) * 1.8f);
    float sx = -gx * 1.55f;
    float sy = -gy * 1.55f;
    float sz = 1.0f;
    float inv_n = rsqrtf(sx * sx + sy * sy + sz * sz);
    sx *= inv_n;
    sy *= inv_n;
    sz *= inv_n;

    float ndotl = fmaxf(0.0f, sx * (-0.58f) + sy * (-0.53f) + sz * 0.62f);
    float sand_cov = 1.0f - expf(-3.0f * d_sand);
    float glint = (tone > 0.54f && ndotl > 0.64f) ? (tone - 0.54f) * (ndotl - 0.64f) * 0.38f : 0.0f;
    float relief = (0.0022f + (0.018f + 0.072f * slope) * powf(ndotl, 2.2f) + glint) * sand_cov;

    float glow = sample_bilerp(glow_coarse, (float)ix * 0.25f - 0.5f, (float)iy * 0.25f - 0.5f, wc, hc);
    float ridge_halo = glow * 0.055f * (1.0f - sand_cov * 0.72f);

    float col_r = bg_r * tr_r + relief * 1.08f + ridge_halo * 1.00f;
    float col_g = bg_g * tr_g + relief * 0.77f + ridge_halo * 0.78f;
    float col_b = bg_b * tr_b + relief * 0.49f + ridge_halo * 0.46f;

    col_r = col_r / (1.0f + 0.14f * col_r) * 1.12f;
    col_g = col_g / (1.0f + 0.14f * col_g) * 1.12f;
    col_b = col_b / (1.0f + 0.14f * col_b) * 1.12f;

    col_r = powf(fmaxf(0.0f, fminf(1.0f, col_r)), 0.4545f);
    col_g = powf(fmaxf(0.0f, fminf(1.0f, col_g)), 0.4545f);
    col_b = powf(fmaxf(0.0f, fminf(1.0f, col_b)), 0.4545f);

    out_rgb[idx * 3 + 0] = (unsigned char)(col_r * 255.0f + 0.5f);
    out_rgb[idx * 3 + 1] = (unsigned char)(col_g * 255.0f + 0.5f);
    out_rgb[idx * 3 + 2] = (unsigned char)(col_b * 255.0f + 0.5f);
}

}
''')

K_SPLAT_MASS = RAW_KERNELS.get_function("splat_mass")
K_SPLAT_RENDER = RAW_KERNELS.get_function("splat_render")
K_STEP_GRAINS = RAW_KERNELS.get_function("step_grains")
K_SHADE = RAW_KERNELS.get_function("shade_lightbox")


def probe_video(path):
    cmd = [
        FFPROBE_BIN, "-v", "error", "-select_streams", "v:0",
        "-show_entries", "stream=width,height,r_frame_rate,nb_frames",
        "-of", "json", path
    ]
    info = json.loads(subprocess.check_output(cmd, text=True))["streams"][0]
    return int(info["width"]), int(info["height"]), info["r_frame_rate"], int(info.get("nb_frames", 0))


def has_nvenc():
    if not shutil.which(FFMPEG_BIN):
        return False
    out = subprocess.run(
        [FFMPEG_BIN, "-hide_banner", "-encoders"],
        capture_output=True, text=True
    ).stdout
    return "h264_nvenc" in out


class SandArtEngine:
    def __init__(self, w, h, sand_scale=1.0):
        self.w = w
        self.h = h
        self.sand_scale = float(sand_scale)
        self.grain_count = max(1, int(round(BASE_GRAIN_COUNT * self.sand_scale)))
        self.sand_budget = BASE_SAND_BUDGET * self.sand_scale
        self.wc = w // COARSE_DIV
        self.hc = h // COARSE_DIV
        self.wh = w // HALF_DIV
        self.hh = h // HALF_DIV
        self.total_mass = float(w * h) * self.sand_budget

        yy_h, xx_h = cp.meshgrid(
            cp.linspace(-1.0, 1.0, self.hh, dtype=cp.float32),
            cp.linspace(-1.0, 1.0, self.wh, dtype=cp.float32),
            indexing="ij"
        )
        self.xx_h = xx_h
        self.yy_h = yy_h
        self.center_vig_h = cp.clip(1.0 - 0.35 * (xx_h * xx_h + yy_h * yy_h), 0.35, 1.0)

        yy_f, xx_f = cp.meshgrid(
            cp.arange(h, dtype=cp.float32),
            cp.arange(w, dtype=cp.float32),
            indexing="ij"
        )
        self.glass_mask = (
            (xx_f >= FRAME_PAD) & (xx_f < w - FRAME_PAD) &
            (yy_f >= FRAME_PAD) & (yy_f < h - FRAME_PAD)
        ).astype(cp.float32)

        d_left = xx_f - FRAME_PAD
        d_right = (w - 1 - FRAME_PAD) - xx_f
        d_top = yy_f - FRAME_PAD
        d_bot = (h - 1 - FRAME_PAD) - yy_f
        self.d_wall = cp.maximum(0.0, cp.minimum(cp.minimum(d_left, d_right), cp.minimum(d_top, d_bot)))
        ang_wall = cp.arctan2(yy_f - h * 0.5, xx_f - w * 0.5)
        corner_x = cp.maximum(0.0, cp.minimum(d_left, d_right)) / (w * 0.5)
        corner_y = cp.maximum(0.0, cp.minimum(d_top, d_bot)) / (h * 0.5)
        corner_boost = cp.exp(-(corner_x + corner_y) * 3.4)
        self.wall_width_shape = (
            (56.0 + 16.0 * cp.sin(ang_wall * 5.0 + 0.6) + 10.0 * cp.cos(ang_wall * 9.0 - 1.1))
            * (1.0 + 0.95 * corner_boost)
        )

        ky = cp.arange(self.hc, dtype=cp.float32)[:, None]
        kx = cp.arange(self.wc, dtype=cp.float32)[None, :]
        eig = (2.0 * cp.cos(math.pi * ky / self.hc) - 2.0) + (2.0 * cp.cos(math.pi * kx / self.wc) - 2.0)
        eig[0, 0] = -1.0
        self.inv_eig = (1.0 / eig).astype(cp.float32)
        self.inv_eig[0, 0] = 0.0

        self.lambdas = (cp.linspace(0.0, 1.0, LAMBDA_STEPS, dtype=cp.float32) ** 1.6) * LAMBDA_MAX

        rng = cp.random.RandomState(RNG_MASS_SEED)
        raw_mass = 0.68 + 0.68 * rng.rand(self.grain_count, dtype=cp.float32)
        self.g_mass = raw_mass * (self.total_mass / float(cp.sum(raw_mass)))
        self.g_shade = (rng.rand(self.grain_count, dtype=cp.float32) * 2.0 - 1.0)
        self.g_seed = rng.rand(self.grain_count, dtype=cp.float32) * (2.0 * math.pi)
        self.px = cp.zeros(self.grain_count, dtype=cp.float32)
        self.py = cp.zeros(self.grain_count, dtype=cp.float32)
        self.vx = cp.zeros(self.grain_count, dtype=cp.float32)
        self.vy = cp.zeros(self.grain_count, dtype=cp.float32)

        self.rho_cur = cp.zeros((h, w), dtype=cp.float32)
        self.mass_sharp = cp.zeros((h, w), dtype=cp.float32)
        self.tone_sum = cp.zeros((h, w), dtype=cp.float32)
        self.speed_sum = cp.zeros((h, w), dtype=cp.float32)
        self.trail_map = cp.zeros((h, w), dtype=cp.float32)
        self.out_rgb = cp.zeros((h, w, 3), dtype=cp.uint8)
        self.initialized = False

    def compute_target(self, gray_u8, frame_idx):
        luma = cp.asarray(gray_u8, dtype=cp.float32) * (1.0 / 255.0)
        dark_raw = cp.clip((1.0 - luma) ** 1.15, 0.0, 1.0)
        dark = dark_raw * self.glass_mask

        dark_h = dark_raw.reshape(self.hh, HALF_DIV, self.wh, HALF_DIV).mean(axis=(1, 3))
        dark_bin = dark_h > 0.35
        dark_count = int(cp.count_nonzero(dark_bin))
        half_total = self.hh * self.wh
        bright_count = half_total - dark_count

        phase = frame_idx * 0.010
        arc1 = self.xx_h * 4.4 + 0.55 * (self.yy_h * self.yy_h) * 3.2 + self.yy_h * 3.1
        arc2 = self.yy_h * 7.8 - 0.45 * (self.xx_h * self.xx_h) * 2.8 - self.xx_h * 5.4
        bg_scale = self.sand_scale ** 0.72
        rim_boost = self.sand_scale ** (-0.42)
        halo_falloff = 46.0 * (self.sand_scale ** 0.38)
        far_falloff = 145.0 * (self.sand_scale ** 0.42)
        sweep_h = bg_scale * (
            0.18
            + 0.075 * cp.sin(arc1 + phase)
            + 0.055 * cp.cos(arc2 - phase * 0.6)
            + 0.035 * cp.sin(arc1 * 2.7 - arc2 * 1.4 + 1.3)
            + 0.14 * self.center_vig_h
        )

        if 0 < bright_count < half_total:
            dist_px = distance_transform_edt(dark_bin).astype(cp.float32) * float(HALF_DIV)
            detail_w = min(1.0, float(bright_count) / (0.008 * float(half_total)))
            imp_h = sweep_h + detail_w * (
                (3.10 * rim_boost) * cp.exp(-dist_px / 7.5)
                + 1.65 * cp.exp(-dist_px / halo_falloff)
                + (0.55 * bg_scale) * cp.exp(-dist_px / far_falloff)
            )
        else:
            imp_h = sweep_h + 0.25 * bg_scale * self.center_vig_h

        imp = cp.repeat(cp.repeat(imp_h, HALF_DIV, axis=0), HALF_DIV, axis=1)
        dark_c = dark.reshape(self.hc, COARSE_DIV, self.wc, COARSE_DIV).mean(axis=(1, 3))
        imp_c = imp.reshape(self.hc, COARSE_DIV, self.wc, COARSE_DIV).mean(axis=(1, 3))

        curves = float(COARSE_DIV * COARSE_DIV) * cp.sum(
            dark_c[None, :, :] * cp.tanh(self.lambdas[:, None, None] * imp_c[None, :, :]),
            axis=(1, 2)
        )
        max_fig = float(curves[-1])

        if max_fig <= self.total_mass:
            rho_fig = dark * cp.tanh(LAMBDA_MAX * imp)
            fig_sum = float(cp.sum(rho_fig))
            if fig_sum <= self.total_mass:
                rem = self.total_mass - fig_sum
                rem_frac = rem / self.total_mass
                w_dyn = self.wall_width_shape * (0.28 + 1.35 * math.sqrt(rem_frac))
                bank = (cp.clip(1.0 - self.d_wall / w_dyn, 0.0, 1.0) ** 1.65) * self.glass_mask
                bank = bank * cp.clip(1.10 - rho_fig, 0.02, 1.10)
                bank_sum = float(cp.sum(bank))
                rho_star = rho_fig + (rem / max(bank_sum, 1e-5)) * bank
            else:
                rho_star = rho_fig * (self.total_mass / max(fig_sum, 1e-5))
        else:
            idx = int(cp.searchsorted(curves, self.total_mass))
            idx = max(1, min(LAMBDA_STEPS - 1, idx))
            c0 = float(curves[idx - 1])
            c1 = float(curves[idx])
            l0 = float(self.lambdas[idx - 1])
            l1 = float(self.lambdas[idx])
            frac = max(0.0, min(1.0, (self.total_mass - c0) / max(c1 - c0, 1e-5)))
            lam = l0 + frac * (l1 - l0)
            rho_fig = dark * cp.tanh(lam * imp)
            fig_sum = float(cp.sum(rho_fig))
            rho_star = rho_fig * (self.total_mass / max(fig_sum, 1e-5))

        return rho_star.astype(cp.float32)

    def seed_particles(self, rho_star):
        flat = cp.maximum(rho_star.ravel(), 0.0)
        cdf = cp.cumsum(flat, dtype=cp.float64)
        cdf /= cdf[-1]
        rng = cp.random.RandomState(RNG_INIT_SEED)
        u = (cp.arange(self.grain_count, dtype=cp.float64) + rng.rand(self.grain_count)) / float(self.grain_count)
        rng.shuffle(u)
        pix_idx = cp.searchsorted(cdf, u).astype(cp.int32)
        pix_idx = cp.clip(pix_idx, 0, self.w * self.h - 1)
        iy = (pix_idx // self.w).astype(cp.float32)
        ix = (pix_idx % self.w).astype(cp.float32)
        self.px = cp.clip(ix + rng.rand(self.grain_count, dtype=cp.float32) - 0.5, FRAME_PAD, self.w - 1 - FRAME_PAD)
        self.py = cp.clip(iy + rng.rand(self.grain_count, dtype=cp.float32) - 0.5, FRAME_PAD, self.h - 1 - FRAME_PAD)
        self.vx.fill(0.0)
        self.vy.fill(0.0)
        self.initialized = True

    def solve_ot_velocity(self, rho_cur_c, rho_star_c, sweep_x, sweep_y):
        rhs = rho_cur_c - rho_star_c
        phi_hat = dctn(rhs, norm=DCT_NORM) * self.inv_eig
        phi = idctn(phi_hat, norm=DCT_NORM)

        jx = cp.zeros_like(phi)
        jy = cp.zeros_like(phi)
        jx[:, 1:-1] = 0.5 * (phi[:, 2:] - phi[:, :-2])
        jx[:, 0] = phi[:, 1] - phi[:, 0]
        jx[:, -1] = phi[:, -1] - phi[:, -2]
        jy[1:-1, :] = 0.5 * (phi[2:, :] - phi[:-2, :])
        jy[0, :] = phi[1, :] - phi[0, :]
        jy[-1, :] = phi[-1, :] - phi[-2, :]

        rho_sm = gaussian_filter(rho_cur_c, 0.85)
        denom = cp.sqrt(rho_sm * rho_sm + 0.0085 * 0.0085)
        vx_ot = (float(COARSE_DIV) * jx / denom).astype(cp.float32)
        vy_ot = (float(COARSE_DIV) * jy / denom).astype(cp.float32)

        if sweep_x is not None:
            straggler_w = cp.clip(1.0 - rho_sm * 6.0, 0.15, 1.0)
            vx_ot = vx_ot + straggler_w * sweep_x
            vy_ot = vy_ot + straggler_w * sweep_y

        return vx_ot, vy_ot

    def step_frame(self, gray_u8, frame_idx):
        rho_star = self.compute_target(gray_u8, frame_idx)
        if not self.initialized:
            self.seed_particles(rho_star)

        rho_star_c = rho_star.reshape(self.hc, COARSE_DIV, self.wc, COARSE_DIV).mean(axis=(1, 3))
        bare = rho_star_c < BARE_THRESH
        if int(cp.count_nonzero(bare)) > 0:
            cdist = distance_transform_edt(bare).astype(cp.float32)
            cy_g, cx_g = cp.gradient(cdist)
            gnorm = cp.sqrt(cx_g * cx_g + cy_g * cy_g + 1e-4)
            bare_w = cp.clip(1.0 - rho_star_c * BARE_RAMP, 0.0, 1.0)
            sweep_x = -CLEAR_SWEEP_GAIN * bare_w * (cx_g / gnorm)
            sweep_y = -CLEAR_SWEEP_GAIN * bare_w * (cy_g / gnorm)
        else:
            sweep_x = None
            sweep_y = None

        blocks_g = (self.grain_count + THREADS_PER_BLOCK - 1) // THREADS_PER_BLOCK

        for sub in range(SUBSTEPS):
            self.rho_cur.fill(0.0)
            K_SPLAT_MASS(
                (blocks_g,), (THREADS_PER_BLOCK,),
                (self.px, self.py, self.g_mass, self.rho_cur, self.grain_count, self.w, self.h)
            )
            rho_cur_c = self.rho_cur.reshape(self.hc, COARSE_DIV, self.wc, COARSE_DIV).mean(axis=(1, 3))
            vx_ot, vy_ot = self.solve_ot_velocity(rho_cur_c, rho_star_c, sweep_x, sweep_y)

            res_sharp = cp.clip(rho_star, 0.0, 1.35) - gaussian_filter(self.rho_cur, BASE_SIGMA)
            res_mid = gaussian_filter(res_sharp, 2.4)
            pot = FINE_MID_GAIN * res_mid + FINE_SHARP_GAIN * res_sharp
            fy_fine, fx_fine = cp.gradient(pot)

            K_STEP_GRAINS(
                (blocks_g,), (THREADS_PER_BLOCK,),
                (
                    self.px, self.py, self.vx, self.vy, self.g_seed,
                    vx_ot, vy_ot,
                    cp.ascontiguousarray(fx_fine, dtype=cp.float32),
                    cp.ascontiguousarray(fy_fine, dtype=cp.float32),
                    rho_star, self.rho_cur,
                    cp.float32(frame_idx * 0.045 + sub * 0.2),
                    cp.float32(OT_GAIN),
                    cp.float32(MAX_SUBSTEP_SPEED),
                    cp.float32(MAX_FINE_FORCE),
                    cp.float32(FRAME_PAD),
                    self.grain_count, self.w, self.h, self.wc, self.hc
                )
            )

        self.mass_sharp.fill(0.0)
        self.tone_sum.fill(0.0)
        self.speed_sum.fill(0.0)
        K_SPLAT_RENDER(
            (blocks_g,), (THREADS_PER_BLOCK,),
            (
                self.px, self.py, self.vx, self.vy, self.g_mass, self.g_shade,
                self.mass_sharp, self.tone_sum, self.speed_sum,
                self.grain_count, self.w, self.h
            )
        )

        mass_base = gaussian_filter(self.mass_sharp, BASE_SIGMA)
        avg_spd = self.speed_sum / (self.mass_sharp + 1e-4)
        self.trail_map = self.trail_map * TRAIL_DECAY + TRAIL_GAIN * cp.clip(avg_spd / 28.0, 0.0, 1.0) * cp.clip(self.mass_sharp, 0.0, 1.0)

        bright_c = cp.exp(-3.2 * mass_base.reshape(self.hc, COARSE_DIV, self.wc, COARSE_DIV).mean(axis=(1, 3)))
        glow_c = cp.ascontiguousarray(gaussian_filter(bright_c, 4.2), dtype=cp.float32)

        blocks_px = (self.w * self.h + THREADS_PER_BLOCK - 1) // THREADS_PER_BLOCK
        K_SHADE(
            (blocks_px,), (THREADS_PER_BLOCK,),
            (
                self.mass_sharp, mass_base, self.tone_sum, self.trail_map, glow_c,
                self.out_rgb, FRAME_PAD, self.w, self.h, self.wc, self.hc
            )
        )
        return cp.asnumpy(self.out_rgb)


def build_encoder_cmd(w, h, fps_str, use_nvenc, out_path):
    base = [
        FFMPEG_BIN, "-y", "-hide_banner", "-loglevel", "error",
        "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}", "-r", fps_str, "-i", "-",
        "-i", INPUT_VIDEO,
        "-map", "0:v:0", "-map", "1:a:0?"
    ]
    if use_nvenc:
        enc = [
            "-c:v", "h264_nvenc", "-preset", NVENC_PRESET, "-rc", "vbr",
            "-cq", NVENC_CQ, "-b:v", "0", "-pix_fmt", PIX_FMT_OUT
        ]
    else:
        enc = ["-c:v", "libx264", "-crf", CPU_CRF, "-preset", "fast", "-pix_fmt", PIX_FMT_OUT]
    return base + enc + ["-c:a", "copy", "-shortest", out_path]


def run_pipeline(w, h, fps_str, use_gpu, out_path, sand_scale):
    engine = SandArtEngine(w, h, sand_scale=sand_scale)
    frame_bytes = w * h
    dec_cmd = [FFMPEG_BIN, "-hide_banner", "-loglevel", "error"]
    if use_gpu:
        dec_cmd += ["-hwaccel", "cuda"]
    dec_cmd += ["-i", INPUT_VIDEO, "-f", "rawvideo", "-pix_fmt", "gray", "-"]

    decoder = subprocess.Popen(dec_cmd, stdout=subprocess.PIPE, bufsize=frame_bytes * 8)
    encoder = subprocess.Popen(
        build_encoder_cmd(w, h, fps_str, use_gpu, out_path),
        stdin=subprocess.PIPE, bufsize=frame_bytes * 24
    )
    idx = 0
    try:
        while True:
            buf = decoder.stdout.read(frame_bytes)
            if len(buf) < frame_bytes:
                break
            gray = np.frombuffer(buf, dtype=np.uint8).reshape(h, w)
            rgb = engine.step_frame(gray, idx)
            encoder.stdin.write(rgb.tobytes())
            idx += 1
    finally:
        decoder.stdout.close()
        decoder.wait()
        encoder.stdin.close()
        rc = encoder.wait()
    return rc


def render_video():
    w, h, fps_str, _ = probe_video(INPUT_VIDEO)
    use_gpu = has_nvenc()
    for out_path, sand_scale in VARIANTS:
        if SKIP_EXISTING and os.path.exists(out_path):
            continue
        rc = run_pipeline(w, h, fps_str, use_gpu, out_path, sand_scale)
        if rc != 0 and use_gpu:
            run_pipeline(w, h, fps_str, False, out_path, sand_scale)


if __name__ == "__main__":
    render_video()
