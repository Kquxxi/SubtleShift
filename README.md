# SubtleShift

Aplikacja do subtelnej modyfikacji obrazów i wideo w celu zmiany fingerprintu/hashy przy zachowaniu percepcyjnej jakości oraz szerokiej kompatybilności odtwarzania.

## Najważniejsze Funkcje
- Obrazy: korekta EXIF orientacji, delikatny szum, bardzo mała rotacja, mikro‑crop, zapis z kontrolą jakości (PSNR/rozmiar).
- Wideo: wybór najlepszego strumienia wejściowego przy wielu trackach, rotacja bez wygładzania (`bilinear=0`), kontrola bitrate (CRF → ABR z minimalnym BPP), zachowanie detali (`tune=grain` + parametry x264), zachowanie nazwy pliku.
- Nazwy wyjściowe: obrazy zachowują oryginalną nazwę; wideo zapisuje się jako `oryginalna_nazwa_bez_rozszerzenia.mp4`.
- Struktura wyjścia: `output/videos` i `output/images`.

## Wymagania
- Python 3.10+
- FFmpeg i FFprobe dostępne w systemie (lub podane ścieżkami w parametrach).
- Zależności Python: `pip install -r requirements.txt`.
- Opcjonalnie Real‑ESRGAN NCNN Vulkan do pre‑upscale obrazów.

## Instalacja
```bash
python -m venv .venv
.venv\\Scripts\\activate
pip install -r requirements.txt
```

## Użycie
- Podstawowe:
```bash
python media_engine.py --input c:\\path\\to\\media_in --output c:\\path\\to\\media_out
```
- Z FFmpeg/FFprobe poza PATH:
```bash
python media_engine.py \
  --input c:\\path\\to\\media_in \
  --output c:\\path\\to\\media_out \
  --ffmpeg C:\\ffmpeg\\bin\\ffmpeg.exe \
  --ffprobe C:\\ffmpeg\\bin\\ffprobe.exe
```
- Włączenie AI (Real‑ESRGAN):
```bash
python media_engine.py \
  --input c:\\path\\to\\media_in \
  --output c:\\path\\to\\media_out \
  --enable_ai \
  --realesrgan_exe C:\\path\\to\\realesrgan-ncnn-vulkan.exe
```
- Benchmark AI (obrazy):
```bash
python media_engine.py \
  --input c:\\path\\to\\media_in \
  --benchmark_ai \
  --benchmark_limit 10 \
  --benchmark_report c:\\path\\to\\media_out\\ai_report.json
```

## Parametry CLI
- `--input` katalog wejściowy (wymagany)
- `--output` katalog wyjściowy (domyślnie `input/processed`)
- `--ffmpeg` ścieżka do `ffmpeg.exe`
- `--ffprobe` ścieżka do `ffprobe.exe`
- `--enable_ai` włącza etap AI dla obrazów
- `--realesrgan_exe` ścieżka do `realesrgan-ncnn-vulkan.exe`
- `--benchmark_ai` uruchamia benchmark dla obrazów
- `--benchmark_limit` liczba obrazów w benchmarku
- `--benchmark_report` ścieżka pliku raportu (JSON)

## Szczegóły Techniczne (odniesienia do kodu)
- Selekcja najlepszego strumienia wideo: `media_engine.py:70–106`
- Parametry losowe obraz/wideo: `media_engine.py:108–146`
- Łańcuch filtrów wideo (rotacja bez wygładzania, EQ, setpts, setsar): `media_engine.py:148–164`
- Enkodowanie wideo (`libx264`, `yuv420p`, `tune=grain`, parametry x264): `media_engine.py:166–181`
- Fallback CRF (18→16→14) i ABR z minimalnym BPP: `media_engine.py:218–247`
- Kontrola ostrości (Tenengrad) i re‑encode gdy spadek <95%: `media_engine.py:247–285`
- Przetwarzanie obrazu (szum, rotacja, crop, zapis): `media_engine.py:288–369`
- Benchmark AI (PSNR, Tenengrad, RMS kontrast): `media_engine.py:378–370` (sekcja raportowania)

## Przykłady
- Obrazy bez AI:
```bash
python media_engine.py --input media_in --output media_out
```
- Obrazy z AI:
```bash
python media_engine.py --input media_in --output media_out --enable_ai --realesrgan_exe C:\\tools\\realesrgan-ncnn-vulkan.exe
```
- Wideo z własnym FFmpeg:
```bash
python media_engine.py --input media_in --output media_out --ffmpeg C:\\ffmpeg\\bin\\ffmpeg.exe --ffprobe C:\\ffmpeg\\bin\\ffprobe.exe
```

## Przygotowanie do GitHub
1. Zainicjuj repozytorium lokalnie:
```bash
git init
git branch -M main
```
2. Dodaj pliki (bez mediów – ignorowane przez `.gitignore`):
```bash
git add media_engine.py requirements.txt .gitignore README.md
git commit -m "Initial commit: SubtleShift media engine"
```
3. Podepnij zdalne repo i wypchnij:
```bash
git remote add origin https://github.com/Kquxxi/SubtleShift.git
git push -u origin main
```

## Uwaga
- Katalogi `media_in/` i `media_out/` oraz pliki multimedialne są ignorowane przez `.gitignore`. Trzymaj dane testowe lokalnie lub w release assets (opcjonalnie).
