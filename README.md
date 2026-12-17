# ND1 – garso klasifikavimas CNN tinklu (TensorFlow pavyzdys)

Šaltinis: https://www.tensorflow.org/tutorials/audio/simple_audio

## 1. Aplinkos paruošimas (Windows, PowerShell)

```powershell
# Python 3.11–3.13 (https://www.python.org/downloads/), diegiant pažymėti „Add python.exe to PATH“
python --version

mkdir nd1; cd nd1
python -m venv .venv
.\.venv\Scripts\Activate.ps1      # jei blokuoja: Set-ExecutionPolicy -Scope CurrentUser RemoteSigned
python -m pip install --upgrade pip
pip install tensorflow matplotlib seaborn
python -c "import tensorflow as tf; print(tf.__version__)"
```

Linux / macOS: `python3 -m venv .venv && source .venv/bin/activate`, toliau tos pačios komandos.

## 2. Originalus pavyzdys (8 žodžių atpažinimas)

Į aplanką `nd1` įdėkite `simple_audio.py` ir paleiskite:

```powershell
python simple_audio.py
```

Duomenys (~180 MB) atsisiunčiami automatiškai. Rezultatai įrašomi į `results_speech\`
(grafikai `1_…6_*.png` ir `metrics.txt`). Tikėtinas testo tikslumas – apie 82 %.
