# Столкновение Земли и Тейи

Нужны Linux, видеокарта NVIDIA с драйвером, CUDA Toolkit с nvcc, компилятор C++20, CMake 3.25+, Make и библиотеки разработки OpenSSL и json-c.

Из каталога с этим README запустите:

```bash
bash run.sh
```

Скрипт соберёт программу и рассчитает три часа движения 22 000 частиц. В `impact/archive` появится 91 снимок с интервалом 120 с, в `impact/balance.csv` — параметры системы. Для повторного запуска укажите новое имя каталога, например `bash run.sh impact-2`.

## Видео

Для рендера нужны Python 3, FFmpeg с libx264 и шрифт DejaVu Sans. После завершения расчёта выполните:

```bash
python3 -m venv .venv
.venv/bin/python -m pip install numpy scipy Pillow
.venv/bin/python tools/render_series.py impact
```

Готовый файл — `impact/Earth-Theia-3h.mp4`.
# phys-project
# phys-project
# phys-project
