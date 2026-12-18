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
