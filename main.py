import json
import math
import os
import shutil
import subprocess
import cupy as cp
import numpy as np
from cupyx.scipy.fft import dctn, idctn
from cupyx.scipy.ndimage import distance_transform_edt, gaussian_filter

VARIANTS = (
    ("badapple.mp4", "badapple_sand.mp4", 1.0),
    ("badapple.mp4", "badapple_sand-quarter.mp4", 0.25),
)
KERNEL_FILE = "kernels.c"
FFMPEG_BIN = "ffmpeg"
FFPROBE_BIN = "ffprobe"
PIX_FMT_OUT = "yuv420p"
DCT_NORM = "ortho"

BASE_GRAIN_COUNT = 1000000
BASE_SAND_BUDGET = 0.24
SKIP_EXISTING = True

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

with open(KERNEL_FILE, encoding="utf-8") as f:
    RAW_KERNELS = cp.RawModule(code=f.read())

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


def build_encoder_cmd(w, h, fps_str, use_nvenc, in_path, out_path):
    base = [
        FFMPEG_BIN, "-y", "-hide_banner", "-loglevel", "error",
        "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}", "-r", fps_str, "-i", "-",
        "-i", in_path,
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


def run_pipeline(w, h, fps_str, use_gpu, in_path, out_path, sand_scale):
    engine = SandArtEngine(w, h, sand_scale=sand_scale)
    frame_bytes = w * h
    dec_cmd = [FFMPEG_BIN, "-hide_banner", "-loglevel", "error"]
    if use_gpu:
        dec_cmd += ["-hwaccel", "cuda"]
    dec_cmd += ["-i", in_path, "-f", "rawvideo", "-pix_fmt", "gray", "-"]

    decoder = subprocess.Popen(dec_cmd, stdout=subprocess.PIPE, bufsize=frame_bytes * 8)
    encoder = subprocess.Popen(
        build_encoder_cmd(w, h, fps_str, use_gpu, in_path, out_path),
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
    use_gpu = has_nvenc()
    for in_path, out_path, sand_scale in VARIANTS:
        if SKIP_EXISTING and os.path.exists(out_path):
            continue
        w, h, fps_str, _ = probe_video(in_path)
        rc = run_pipeline(w, h, fps_str, use_gpu, in_path, out_path, sand_scale)
        if rc != 0 and use_gpu:
            run_pipeline(w, h, fps_str, False, in_path, out_path, sand_scale)


if __name__ == "__main__":
    render_video()
