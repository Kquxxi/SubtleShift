import argparse
import math
import os
import uuid
import subprocess
import json
import shutil
from pathlib import Path
import secrets
import io
import numpy as np
from PIL import Image, ImageOps

try:
    import piexif
except Exception:
    piexif = None

VIDEO_EXTS = {".mp4", ".mov", ".mkv", ".webm"}
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp"}

def which_or(path_hint: str | None, default: str) -> str:
    if path_hint:
        p = Path(path_hint)
        return str(p) if p.exists() else shutil.which(default) or default
    return shutil.which(default) or default

def is_video(p: Path) -> bool:
    return p.suffix.lower() in VIDEO_EXTS

def is_image(p: Path) -> bool:
    return p.suffix.lower() in IMAGE_EXTS

def ffprobe_json(ffprobe: str, path: Path, entries: str) -> dict:
    cmd = [ffprobe, "-v", "error", "-print_format", "json", "-show_entries", entries, str(path)]
    try:
        r = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, shell=False, check=False)
        return json.loads(r.stdout.decode("utf-8") or "{}")
    except Exception:
        return {}

def get_media_info(ffprobe: str, path: Path) -> tuple[float | None, int | None, bool]:
    data = ffprobe_json(ffprobe, path, "format=duration,bit_rate:stream=codec_type,bit_rate")
    duration = None
    bitrate = None
    try:
        f = data.get("format", {})
        duration = float(f.get("duration")) if f.get("duration") else None
        bitrate = int(f.get("bit_rate")) if f.get("bit_rate") else None
    except Exception:
        pass
    if not bitrate and duration and path.exists():
        try:
            size_bits = path.stat().st_size * 8
            bitrate = int(size_bits / duration)
        except Exception:
            bitrate = None
    streams = data.get("streams", []) or []
    has_audio = any(s.get("codec_type") == "audio" for s in streams)
    return duration, bitrate, has_audio

def get_video_stream_props(ffprobe: str, path: Path) -> tuple[str | None, str | None, str | None, str | None]:
    data = ffprobe_json(ffprobe, path, "stream=codec_type,pix_fmt,color_primaries,color_trc,colorspace")
    streams = data.get("streams", []) or []
    for s in streams:
        if s.get("codec_type") == "video":
            return s.get("pix_fmt"), s.get("color_primaries"), s.get("color_trc"), s.get("colorspace")
    return None, None, None, None

def select_best_streams(ffprobe: str, path: Path) -> tuple[int | None, int | None]:
    data = ffprobe_json(ffprobe, path, "stream=index,codec_type,width,height,bit_rate,disposition")
    streams = data.get("streams", []) or []
    best_v_global = None
    best_v_score = -1.0
    best_a_global = None
    v_positions: dict[int, int] = {}
    a_positions: dict[int, int] = {}
    vpos = 0
    apos = 0
    for s in streams:
        t = s.get("codec_type")
        if t == "video":
            v_positions[s.get("index")] = vpos
            vpos += 1
            disp = s.get("disposition") or {}
            if disp.get("attached_pic") == 1:
                continue
            try:
                w = int(s.get("width") or 0)
                h = int(s.get("height") or 0)
                br = float(s.get("bit_rate") or 0)
            except Exception:
                w = 0; h = 0; br = 0.0
            area = w * h
            score = area + (br / 1000.0)
            if score > best_v_score:
                best_v_score = score
                best_v_global = s.get("index")
        elif t == "audio":
            a_positions[s.get("index")] = apos
            apos += 1
            if best_a_global is None:
                best_a_global = s.get("index")
    vid_pos = (v_positions.get(best_v_global) if best_v_global in v_positions else None)
    aud_pos = (a_positions.get(best_a_global) if best_a_global in a_positions else None)
    return vid_pos, aud_pos

def random_params(for_video: bool) -> dict:
    rng = secrets.SystemRandom()
    
    # POPRAWKA: Tylko parzyste wartości (2 lub 4 piksele)
    # yuv420p wymaga wymiarów podzielnych przez 2!
    crop_x = rng.choice([2, 4]) 
    crop_y = rng.choice([2, 4])
    angle_deg = rng.uniform(0.02, 0.05) if for_video else rng.uniform(0.05, 0.2)
    angle_rad = angle_deg * math.pi / 180.0
    brightness = rng.uniform(-0.01, 0.01)
    saturation = rng.uniform(0.98, 1.02)
    
    off_x = rng.choice([-1, 0, 1])
    off_y = rng.choice([-1, 0, 1])
    
    if for_video:
        noise_strength = 0
        speed = 1.0
        return {
            "crop_x": crop_x,
            "crop_y": crop_y,
            "angle_rad": angle_rad,
            "brightness": brightness,
            "saturation": saturation,
            "noise_strength": noise_strength,
            "speed": speed,
            "off_x": off_x,
            "off_y": off_y,
        }
    
    noise_amount = rng.uniform(0.003, 0.01)
    return {
        "crop_x": crop_x,
        "crop_y": crop_y,
        "angle_rad": angle_rad,
        "noise_amount": noise_amount,
        "off_x": off_x,
        "off_y": off_y,
    }

def build_filter(params: dict, has_audio: bool, vid_index: int | None = None, aud_index: int | None = None, sharpen: bool = False) -> str:
    cx = params["crop_x"]
    cy = params["crop_y"]
    x = max(0, int(cx // 2 + params.get("off_x", 0)))
    y = max(0, int(cy // 2 + params.get("off_y", 0)))
    angle = params["angle_rad"]
    bri = params.get("brightness", 0.0)
    sat = params.get("saturation", 1.0)
    noise = params.get("noise_strength", 0)
    speed = params.get("speed", 1.0)
    vsel = f"[0:v:{vid_index}]" if (vid_index is not None) else "[0:v]"
    sharp = ",unsharp=5:5:0.3:3:3:0.1" if sharpen else ""
    v_chain = f"{vsel}rotate={angle}:bilinear=0:ow=iw:oh=ih:c=none,crop=iw-{cx}:ih-{cy}:{x}:{y},eq=brightness={bri}:saturation={sat}{sharp},setpts=PTS/{speed},setsar=1[v]"
    if has_audio:
        asel = f"[0:a:{aud_index}]" if (aud_index is not None) else "[0:a]"
        a_chain = f"{asel}atempo={round(speed,3)},aresample=48000[a]"
        return f"{v_chain};{a_chain}"
    return f"{v_chain}"

def encode_video(ffmpeg: str, ffprobe: str, inp: Path, outp: Path, params: dict, crf: int, sharpen: bool = False) -> tuple[bool, int | None, int | None]:
    duration_in, bitrate_in, has_audio = get_media_info(ffprobe, inp)
    pix_fmt_in, cp, ctrc, cs = get_video_stream_props(ffprobe, inp)
    v_idx, a_idx = select_best_streams(ffprobe, inp)
    fc = build_filter(params, has_audio, v_idx, a_idx, sharpen=sharpen)
    cmd: list[str] = [ffmpeg, "-hide_banner", "-loglevel", "error", "-nostdin", "-y", "-i", str(inp), "-filter_complex", fc, "-map", "[v]"]
    if has_audio:
        cmd += ["-map", "[a]"]
    cmd += ["-c:v", "libx264", "-crf", str(crf), "-preset", "slow", "-pix_fmt", "yuv420p", "-tune", "grain", "-x264-params", "deblock=-1:-1:psy-rd=1.0:aq-mode=3:aq-strength=0.8"]
    if cp:
        cmd += ["-color_primaries", cp]
    if ctrc:
        cmd += ["-color_trc", ctrc]
    if cs:
        cmd += ["-colorspace", cs]
    if has_audio:
        cmd += ["-c:a", "aac", "-b:a", "192k", "-ar", "48000"]
    cmd += ["-movflags", "+faststart", "-map_metadata", "-1", "-map_chapters", "-1", str(outp)]
    r = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, shell=False, check=False)
    if r.returncode != 0:
        try:
            print(r.stderr.decode("utf-8", errors="ignore"))
        except Exception:
            pass
        return False, None, None
    duration_out, bitrate_out, _ = get_media_info(ffprobe, outp)
    return True, bitrate_in, bitrate_out

def encode_video_bitrate(ffmpeg: str, ffprobe: str, inp: Path, outp: Path, params: dict, target_bps: int, sharpen: bool = False) -> tuple[bool, int | None, int | None]:
    duration_in, bitrate_in, has_audio = get_media_info(ffprobe, inp)
    v_idx, a_idx = select_best_streams(ffprobe, inp)
    fc = build_filter(params, has_audio, v_idx, a_idx, sharpen=sharpen)
    cmd: list[str] = [ffmpeg, "-hide_banner", "-loglevel", "error", "-nostdin", "-y", "-i", str(inp), "-filter_complex", fc, "-map", "[v]"]
    if has_audio:
        cmd += ["-map", "[a]"]
    kbps = max(1000, int(target_bps / 1000))
    cmd += ["-c:v", "libx264", "-b:v", f"{kbps}k", "-maxrate:v", f"{kbps}k", "-bufsize:v", f"{kbps*2}k", "-preset", "slow", "-pix_fmt", "yuv420p", "-tune", "grain", "-x264-params", "deblock=-1:-1:psy-rd=1.0:aq-mode=3:aq-strength=0.8"]
    if has_audio:
        cmd += ["-c:a", "aac", "-b:a", "192k", "-ar", "48000"]
    cmd += ["-movflags", "+faststart", "-map_metadata", "-1", "-map_chapters", "-1", str(outp)]
    r = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, shell=False, check=False)
    if r.returncode != 0:
        try:
            print(r.stderr.decode("utf-8", errors="ignore"))
        except Exception:
            pass
        return False, None, None
    _, bitrate_out, _ = get_media_info(ffprobe, outp)
    return True, bitrate_in, bitrate_out

def target_bpp_for_resolution(w: int, h: int) -> float:
    m = max(w, h)
    if m >= 1920:
        return 0.12
    if m >= 1280:
        return 0.10
    return 0.08

def process_video(ffmpeg: str, ffprobe: str, inp: Path, out_dir: Path) -> bool:
    params = random_params(True)
    outp = out_dir / (inp.stem + ".mp4")
    ok, b_in, b_out = encode_video(ffmpeg, ffprobe, inp, outp, params, 18, sharpen=False)
    if not ok:
        return False
    if b_in and b_out and b_out < int(0.9 * b_in):
        ok2, _, b_out2 = encode_video(ffmpeg, ffprobe, inp, outp, params, 16, sharpen=False)
        if not ok2:
            return False
        if b_in and b_out2 and b_out2 < int(0.9 * b_in):
            ok3, _, b_out3 = encode_video(ffmpeg, ffprobe, inp, outp, params, 14, sharpen=False)
            if not ok3:
                return False
            if b_in and b_out3 and b_out3 < int(0.9 * b_in):
                # Ustal minimalny bitrate na podstawie BPP dla najlepszego strumienia wideo
                vpos, _ = select_best_streams(ffprobe, inp)
                info_in = ffprobe_json(ffprobe, inp, "stream=index,codec_type,width,height,r_frame_rate")
                win = hin = 0
                fps = 30.0
                if vpos is not None:
                    vc = 0
                    for s in info_in.get("streams", []) or []:
                        if s.get("codec_type") == "video":
                            if vc == vpos:
                                try:
                                    win = int(s.get("width") or 0)
                                    hin = int(s.get("height") or 0)
                                    fps_str = s.get("r_frame_rate") or "30/1"
                                    num, den = map(int, fps_str.split("/"))
                                    fps = (num / den) if den else 30.0
                                except Exception:
                                    pass
                                break
                            vc += 1
                target_bps = int(win * hin * fps * target_bpp_for_resolution(win, hin))
                if b_in:
                    target_bps = max(target_bps, int(0.9 * b_in))
                ok4, _, _ = encode_video_bitrate(ffmpeg, ffprobe, inp, outp, params, target_bps, sharpen=False)
                if not ok4:
                    return False
    dur_in, _, _ = get_media_info(ffprobe, inp)
    dur_out, _, _ = get_media_info(ffprobe, outp)
    if dur_in and dur_out:
        ss_in = float(dur_in) * 0.5
        ss_out = float(dur_out) * 0.5
        samples = []
        for k in [0.2, 0.5, 0.8]:
            gi = extract_gray_frame(ffmpeg, inp, float(dur_in) * k)
            go = extract_gray_frame(ffmpeg, outp, float(dur_out) * k)
            if gi is not None and go is not None:
                samples.append((tenengrad(gi), tenengrad(go)))
        if samples:
            s_in = float(np.mean([a for a, _ in samples]))
            s_out = float(np.mean([b for _, b in samples]))
            if s_out < 0.95 * s_in:
                vpos, _ = select_best_streams(ffprobe, inp)
                info_in = ffprobe_json(ffprobe, inp, "stream=index,codec_type,width,height,r_frame_rate")
                win = hin = 0
                fps = 30.0
                if vpos is not None:
                    vc = 0
                    for s in info_in.get("streams", []) or []:
                        if s.get("codec_type") == "video":
                            if vc == vpos:
                                try:
                                    win = int(s.get("width") or 0)
                                    hin = int(s.get("height") or 0)
                                    fps_str = s.get("r_frame_rate") or "30/1"
                                    num, den = map(int, fps_str.split("/"))
                                    fps = (num / den) if den else 30.0
                                except Exception:
                                    pass
                                break
                            vc += 1
                tbpp = target_bpp_for_resolution(win, hin)
                tbpp = max(tbpp, 0.16)
                target_bps2 = int(win * hin * fps * tbpp)
                ok5, _, _ = encode_video_bitrate(ffmpeg, ffprobe, inp, outp, params, target_bps2, sharpen=True)
                if not ok5:
                    return False
    return True

def run_realesrgan(exe: str, inp: Path, out_tmp: Path, model: str = "realesrgan-x4plus", scale: int = 2) -> bool:
    cmd = [exe, "-i", str(inp), "-o", str(out_tmp), "-n", model, "-s", str(scale)]
    r = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, shell=False, check=False)
    return r.returncode == 0 and out_tmp.exists()

def to_gray(arr: np.ndarray) -> np.ndarray:
    w = np.array([0.299, 0.587, 0.114], dtype=np.float32)
    g = arr @ w
    return g

def psnr(a: np.ndarray, b: np.ndarray) -> float:
    diff = a - b
    mse = float(np.mean(diff * diff))
    if mse == 0.0:
        return 100.0
    return 20.0 * float(np.log10(255.0)) - 10.0 * float(np.log10(mse))

def tenengrad(gray: np.ndarray) -> float:
    kx = np.array([[1, 0, -1], [2, 0, -2], [1, 0, -1]], dtype=np.float32)
    ky = np.array([[1, 2, 1], [0, 0, 0], [-1, -2, -1]], dtype=np.float32)
    p = np.pad(gray, ((1, 1), (1, 1)), mode="edge")
    gx = (
        kx[0, 0] * p[:-2, :-2] + kx[0, 1] * p[:-2, 1:-1] + kx[0, 2] * p[:-2, 2:] +
        kx[1, 0] * p[1:-1, :-2] + kx[1, 1] * p[1:-1, 1:-1] + kx[1, 2] * p[1:-1, 2:] +
        kx[2, 0] * p[2:, :-2] + kx[2, 1] * p[2:, 1:-1] + kx[2, 2] * p[2:, 2:]
    )
    gy = (
        ky[0, 0] * p[:-2, :-2] + ky[0, 1] * p[:-2, 1:-1] + ky[0, 2] * p[:-2, 2:] +
        ky[1, 0] * p[1:-1, :-2] + ky[1, 1] * p[1:-1, 1:-1] + ky[1, 2] * p[1:-1, 2:] +
        ky[2, 0] * p[2:, :-2] + ky[2, 1] * p[2:, 1:-1] + ky[2, 2] * p[2:, 2:]
    )
    mag = np.sqrt(gx * gx + gy * gy)
    return float(np.mean(mag))

def rms_contrast(gray: np.ndarray) -> float:
    m = float(np.mean(gray))
    s = float(np.std(gray))
    return s / (m + 1e-9)

def process_image(inp: Path, out_dir: Path, use_ai: bool = False, realesrgan_exe: str | None = None) -> bool:
    img = Image.open(inp)
    img = ImageOps.exif_transpose(img)
    orig_size = img.size
    img = img.convert("RGB")
    if use_ai and realesrgan_exe and Path(realesrgan_exe).exists():
        tmp_out = out_dir / (uuid.uuid4().hex + ".png")
        if run_realesrgan(realesrgan_exe, inp, tmp_out):
            img = Image.open(tmp_out).convert("RGB")
            img = img.resize(orig_size, resample=Image.BICUBIC)
            try:
                tmp_out.unlink(missing_ok=True)
            except Exception:
                pass
    params = random_params(False)
    arr = np.array(img).astype(np.float32)
    noise = np.random.normal(0.0, 1.0, arr.shape).astype(np.float32)
    arr = np.clip(arr + (params["noise_amount"] * 255.0) * noise, 0, 255)
    img = Image.fromarray(arr.astype(np.uint8), mode="RGB")
    angle_deg = params["angle_rad"] * 180.0 / math.pi
    img = img.rotate(angle_deg, resample=Image.BICUBIC, expand=False)
    cx = params["crop_x"]
    cy = params["crop_y"]
    off_x = params["off_x"]
    off_y = params["off_y"]
    left = max(0, int(cx // 2 + off_x))
    top = max(0, int(cy // 2 + off_y))
    right = img.width - (cx - left)
    bottom = img.height - (cy - top)
    right = max(right, left + 1)
    bottom = max(bottom, top + 1)
    img = img.crop((left, top, right, bottom))
    original_size_bytes = inp.stat().st_size if inp.exists() else None
    suffix = inp.suffix.lower()
    if suffix in {".jpg", ".jpeg"}:
        q_candidates = [97, 99, 100]
        chosen_bytes = None
        exif_bytes = None
        if piexif:
            empty_exif = {"0th": {}, "Exif": {}, "GPS": {}, "1st": {}, "thumbnail": None}
            exif_bytes = piexif.dump(empty_exif)
        arr_ref = np.array(img).astype(np.float32)
        best_buf = None
        for q in q_candidates:
            b = io.BytesIO()
            if exif_bytes:
                img.save(b, format="JPEG", quality=q, progressive=True, optimize=True, subsampling=0, exif=exif_bytes)
            else:
                img.save(b, format="JPEG", quality=q, progressive=True, optimize=True, subsampling=0)
            data = b.getvalue()
            img2 = Image.open(io.BytesIO(data)).convert("RGB")
            arr2 = np.array(img2).astype(np.float32)
            mse = np.mean((arr_ref - arr2) ** 2)
            psnr = 100.0 if mse == 0 else (20.0 * np.log10(255.0) - 10.0 * np.log10(mse))
            ratio_ok = True
            if original_size_bytes:
                ratio_ok = (len(data) / original_size_bytes) >= 0.6
            if psnr >= 40.0 and ratio_ok:
                best_buf = data
                break
            best_buf = data
        outp = out_dir / inp.name
        with open(outp, "wb") as f:
            f.write(best_buf)
    elif suffix == ".png":
        outp = out_dir / inp.name
        img.save(outp, format="PNG", optimize=True, compress_level=6)
    elif suffix == ".webp":
        outp = out_dir / inp.name
        img.save(outp, format="WEBP", quality=95, method=6)
    else:
        q = 98
        exif_bytes = None
        if piexif:
            empty_exif = {"0th": {}, "Exif": {}, "GPS": {}, "1st": {}, "thumbnail": None}
            exif_bytes = piexif.dump(empty_exif)
        outp = out_dir / inp.name
        if exif_bytes:
            img.save(outp, format="JPEG", quality=q, progressive=True, optimize=True, subsampling=0, exif=exif_bytes)
        else:
            img.save(outp, format="JPEG", quality=q, progressive=True, optimize=True, subsampling=0)
    return True

def ensure_output_subdirs(base: Path) -> tuple[Path, Path]:
    vids = base / "videos"
    imgs = base / "images"
    vids.mkdir(parents=True, exist_ok=True)
    imgs.mkdir(parents=True, exist_ok=True)
    return vids, imgs

def run_ai_benchmark(in_dir: Path, realesrgan_exe: str, limit: int = 10, report_path: Path | None = None) -> dict:
    results = []
    count = 0
    for p in sorted(in_dir.iterdir()):
        if p.is_file() and is_image(p):
            img = Image.open(p)
            img = ImageOps.exif_transpose(img).convert("RGB")
            orig_size = img.size
            arr_o = np.array(img).astype(np.float32)
            g_o = to_gray(arr_o)
            bic_up = img.resize((orig_size[0] * 2, orig_size[1] * 2), resample=Image.BICUBIC)
            bic_dn = bic_up.resize(orig_size, resample=Image.BICUBIC)
            arr_b = np.array(bic_dn).astype(np.float32)
            g_b = to_gray(arr_b)
            psnr_b = psnr(arr_o, arr_b)
            ten_b = tenengrad(g_b)
            rms_b = rms_contrast(g_b)
            esr_psnr = None
            esr_ten = None
            esr_rms = None
            tmp_out = in_dir / (uuid.uuid4().hex + ".png")
            ok = False
            if realesrgan_exe and Path(realesrgan_exe).exists():
                ok = run_realesrgan(realesrgan_exe, p, tmp_out)
            if ok:
                img_e = Image.open(tmp_out).convert("RGB")
                img_e = img_e.resize(orig_size, resample=Image.BICUBIC)
                arr_e = np.array(img_e).astype(np.float32)
                g_e = to_gray(arr_e)
                esr_psnr = psnr(arr_o, arr_e)
                esr_ten = tenengrad(g_e)
                esr_rms = rms_contrast(g_e)
            try:
                if tmp_out.exists():
                    tmp_out.unlink()
            except Exception:
                pass
            results.append({
                "file": str(p.name),
                "bicubic": {"psnr": psnr_b, "tenengrad": ten_b, "rms_contrast": rms_b},
                "esrgan": {"psnr": esr_psnr, "tenengrad": esr_ten, "rms_contrast": esr_rms},
                "improvement": {
                    "psnr": (None if esr_psnr is None else esr_psnr - psnr_b),
                    "tenengrad": (None if esr_ten is None else esr_ten - ten_b),
                    "rms_contrast": (None if esr_rms is None else esr_rms - rms_b),
                }
            })
            count += 1
            if count >= limit:
                break
    avg = {
        "count": len(results),
        "bicubic": {
            "psnr": float(np.nanmean([r["bicubic"]["psnr"] for r in results])) if results else None,
            "tenengrad": float(np.nanmean([r["bicubic"]["tenengrad"] for r in results])) if results else None,
            "rms_contrast": float(np.nanmean([r["bicubic"]["rms_contrast"] for r in results])) if results else None,
        },
        "esrgan": {
            "psnr": float(np.nanmean([r["esrgan"]["psnr"] for r in results if r["esrgan"]["psnr"] is not None])) if results else None,
            "tenengrad": float(np.nanmean([r["esrgan"]["tenengrad"] for r in results if r["esrgan"]["tenengrad"] is not None])) if results else None,
            "rms_contrast": float(np.nanmean([r["esrgan"]["rms_contrast"] for r in results if r["esrgan"]["rms_contrast"] is not None])) if results else None,
        },
        "improvement": {
            "psnr": float(np.nanmean([r["improvement"]["psnr"] for r in results if r["improvement"]["psnr"] is not None])) if results else None,
            "tenengrad": float(np.nanmean([r["improvement"]["tenengrad"] for r in results if r["improvement"]["tenengrad"] is not None])) if results else None,
            "rms_contrast": float(np.nanmean([r["improvement"]["rms_contrast"] for r in results if r["improvement"]["rms_contrast"] is not None])) if results else None,
        }
    }
    report = {"average": avg, "results": results}
    if report_path:
        try:
            with open(report_path, "w", encoding="utf-8") as f:
                json.dump(report, f, ensure_ascii=False, indent=2)
        except Exception:
            pass
    return report

def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True)
    ap.add_argument("--output", required=False)
    ap.add_argument("--ffmpeg", required=False)
    ap.add_argument("--ffprobe", required=False)
    ap.add_argument("--enable_ai", action="store_true")
    ap.add_argument("--realesrgan_exe", required=False)
    ap.add_argument("--benchmark_ai", action="store_true")
    ap.add_argument("--benchmark_limit", type=int, default=10)
    ap.add_argument("--benchmark_report", required=False)
    #
    args = ap.parse_args()
    in_dir = Path(args.input)
    out_dir = Path(args.output) if args.output else in_dir / "processed"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_vids, out_imgs = ensure_output_subdirs(out_dir)
    ffmpeg = which_or(args.ffmpeg, "ffmpeg")
    ffprobe = which_or(args.ffprobe, "ffprobe")
    if args.benchmark_ai:
        exepath = args.realesrgan_exe if args.realesrgan_exe and Path(args.realesrgan_exe).exists() else None
        if exepath is None:
            print("AI benchmark: realesrgan executable not found, running baseline-only metrics")
        report_path = Path(args.benchmark_report) if args.benchmark_report else None
        report = run_ai_benchmark(in_dir, exepath if exepath else "", limit=args.benchmark_limit, report_path=report_path)
        avg = report.get("average", {})
        print("AI benchmark average:")
        print(json.dumps(avg, ensure_ascii=False, indent=2))
        return
    count_ok = 0
    count_fail = 0
    for p in sorted(in_dir.iterdir()):
        if p.is_file():
            try:
                if is_video(p):
                    ok = process_video(ffmpeg, ffprobe, p, out_vids)
                elif is_image(p):
                    ok = process_image(p, out_imgs, use_ai=args.enable_ai, realesrgan_exe=args.realesrgan_exe)
                else:
                    ok = False
                if ok:
                    count_ok += 1
                else:
                    count_fail += 1
            except Exception:
                count_fail += 1
    print(f"done ok={count_ok} fail={count_fail}")

if __name__ == "__main__":
    main()
def extract_gray_frame(ffmpeg: str, path: Path, ss: float) -> np.ndarray | None:
    cmd = [ffmpeg, "-hide_banner", "-loglevel", "error", "-nostdin", "-ss", f"{ss:.3f}", "-i", str(path), "-frames:v", "1", "-f", "image2pipe", "-vcodec", "png", "-"]
    r = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, shell=False, check=False)
    if r.returncode != 0 or not r.stdout:
        return None
    try:
        img = Image.open(io.BytesIO(r.stdout)).convert("RGB")
        arr = np.array(img).astype(np.float32)
        return to_gray(arr)
    except Exception:
        return None
