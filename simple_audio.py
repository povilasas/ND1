"""
Garso klasifikavimas konvoliuciniu neuronų tinklu (CNN).

Šaltinis: oficialus TensorFlow pavyzdys „Simple audio recognition: Recognizing keywords“,
https://www.tensorflow.org/tutorials/audio/simple_audio

Kodas perkeltas iš Jupyter užrašinės į paprastą Python skriptą. Pakeitimai, palyginti su originalu:
  1. Pataisytas duomenų kelias: naujoje Keras 3 versijoje get_file(..., extract=True)
     išarchyvuoja į aplanką „mini_speech_commands_extracted“, todėl originalus kelias neegzistuoja.
  2. plt.show() pakeistas į paveikslų įrašymą į aplanką (--out), nes skriptas paleidžiamas be užrašinės.
  3. Pašalintas IPython garso grotuvas (display.Audio), nes jis veikia tik užrašinėje.
  4. Pridėtas argumentas --data, kad tą patį pavyzdį būtų galima paleisti su kitais duomenimis
     (pvz., dronų garsų rinkiniu), ir metrikų (preciziškumo, atkūrimo, F1) išvedimas.
Modelio architektūra, požymiai (STFT spektrograma) ir mokymo parametrai nepakeisti.

Paleidimas:
  python simple_audio.py                                    # originalus pavyzdys (mini Speech Commands)
  python simple_audio.py --data DroneAudioDataset/Binary_Drone_Audio --out results_drone
"""
import argparse
import os
import pathlib
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import tensorflow as tf

from tensorflow.keras import layers
from tensorflow.keras import models

parser = argparse.ArgumentParser()
parser.add_argument("--data", default=None, help="aplankas su poaplankiais pagal klases (*.wav, 16 kHz)")
parser.add_argument("--out", default="results_speech", help="rezultatų aplankas")
parser.add_argument("--epochs", type=int, default=10)
args = parser.parse_args()
OUT = pathlib.Path(args.out)
OUT.mkdir(parents=True, exist_ok=True)
t_start = time.time()

print("TensorFlow:", tf.__version__, "| GPU:", tf.config.list_physical_devices("GPU"))

# Set the seed value for experiment reproducibility.
seed = 42
tf.random.set_seed(seed)
np.random.seed(seed)

# ---------------------------------------------------------------- duomenys
if args.data is None:
    DATASET_PATH = "data/mini_speech_commands"
    data_dir = pathlib.Path(DATASET_PATH)
    if not data_dir.exists():
        extracted = pathlib.Path("data/mini_speech_commands_extracted/mini_speech_commands")
        if not extracted.exists():
            tf.keras.utils.get_file(
                "mini_speech_commands.zip",
                origin="http://storage.googleapis.com/download.tensorflow.org/data/mini_speech_commands.zip",
                extract=True,
                cache_dir=".", cache_subdir="data")
        # PATAISYMAS: Keras 3 išarchyvuoja į *_extracted aplanką
        data_dir = extracted
else:
    data_dir = pathlib.Path(args.data)
print("Duomenų aplankas:", data_dir.resolve())

commands = np.array(tf.io.gfile.listdir(str(data_dir)))
commands = commands[(commands != "README.md") & (commands != ".DS_Store")]
print("Commands:", commands)

train_ds, val_ds = tf.keras.utils.audio_dataset_from_directory(
    directory=data_dir,
    batch_size=64,
    validation_split=0.2,
    seed=0,
    output_sequence_length=16000,
    subset="both")

label_names = np.array(train_ds.class_names)
print()
print("label names:", label_names)


def squeeze(audio, labels):
    audio = tf.squeeze(audio, axis=-1)
    return audio, labels


train_ds = train_ds.map(squeeze, tf.data.AUTOTUNE)
val_ds = val_ds.map(squeeze, tf.data.AUTOTUNE)

test_ds = val_ds.shard(num_shards=2, index=0)
val_ds = val_ds.shard(num_shards=2, index=1)

for example_audio, example_labels in train_ds.take(1):
    print(example_audio.shape)
    print(example_labels.shape)

plt.figure(figsize=(16, 10))
rows = 3
cols = 3
n = rows * cols
for i in range(n):
    plt.subplot(rows, cols, i + 1)
    audio_signal = example_audio[i]
    plt.plot(audio_signal)
    plt.title(label_names[example_labels[i]])
    plt.yticks(np.arange(-1.2, 1.2, 0.2))
    plt.ylim([-1.1, 1.1])
plt.tight_layout()
plt.savefig(OUT / "1_waveforms.png", dpi=110)
plt.close()


# ---------------------------------------------------------------- požymiai: STFT spektrograma
def get_spectrogram(waveform):
    # Convert the waveform to a spectrogram via a STFT.
    spectrogram = tf.signal.stft(
        waveform, frame_length=255, frame_step=128)
    # Obtain the magnitude of the STFT.
    spectrogram = tf.abs(spectrogram)
    # Add a `channels` dimension, so that the spectrogram can be used
    # as image-like input data with convolution layers.
    spectrogram = spectrogram[..., tf.newaxis]
    return spectrogram


for i in range(3):
    label = label_names[example_labels[i]]
    waveform = example_audio[i]
    spectrogram = get_spectrogram(waveform)
    print("Label:", label)
    print("Waveform shape:", waveform.shape)
    print("Spectrogram shape:", spectrogram.shape)


def plot_spectrogram(spectrogram, ax):
    if len(spectrogram.shape) > 2:
        assert len(spectrogram.shape) == 3
        spectrogram = np.squeeze(spectrogram, axis=-1)
    # Convert the frequencies to log scale and transpose, so that the time is
    # represented on the x-axis (columns). Add an epsilon to avoid taking a log of zero.
    log_spec = np.log(spectrogram.T + np.finfo(float).eps)
    height = log_spec.shape[0]
    width = log_spec.shape[1]
    X = np.linspace(0, np.size(spectrogram), num=width, dtype=int)
    Y = range(height)
    ax.pcolormesh(X, Y, log_spec)


fig, axes = plt.subplots(2, figsize=(12, 8))
timescale = np.arange(waveform.shape[0])
axes[0].plot(timescale, waveform.numpy())
axes[0].set_title("Waveform")
axes[0].set_xlim([0, 16000])
plot_spectrogram(spectrogram.numpy(), axes[1])
axes[1].set_title("Spectrogram")
plt.suptitle(str(label).title())
plt.savefig(OUT / "2_waveform_spectrogram.png", dpi=110)
plt.close()


def make_spec_ds(ds):
    return ds.map(
        map_func=lambda audio, label: (get_spectrogram(audio), label),
        num_parallel_calls=tf.data.AUTOTUNE)


train_spectrogram_ds = make_spec_ds(train_ds)
val_spectrogram_ds = make_spec_ds(val_ds)
test_spectrogram_ds = make_spec_ds(test_ds)

for example_spectrograms, example_spect_labels in train_spectrogram_ds.take(1):
    break

rows = 3
cols = 3
n = rows * cols
fig, axes = plt.subplots(rows, cols, figsize=(16, 9))
for i in range(n):
    r = i // cols
    c = i % cols
    ax = axes[r][c]
    plot_spectrogram(example_spectrograms[i].numpy(), ax)
    ax.set_title(label_names[example_spect_labels[i].numpy()])
plt.tight_layout()
plt.savefig(OUT / "3_spectrograms.png", dpi=110)
plt.close()

train_spectrogram_ds = train_spectrogram_ds.cache().shuffle(10000).prefetch(tf.data.AUTOTUNE)
val_spectrogram_ds = val_spectrogram_ds.cache().prefetch(tf.data.AUTOTUNE)
test_spectrogram_ds = test_spectrogram_ds.cache().prefetch(tf.data.AUTOTUNE)

# ---------------------------------------------------------------- modelis (CNN)
input_shape = example_spectrograms.shape[1:]
print("Input shape:", input_shape)
num_labels = len(label_names)

# Instantiate the `tf.keras.layers.Normalization` layer and fit it to the spectrograms.
norm_layer = layers.Normalization()
norm_layer.adapt(data=train_spectrogram_ds.map(map_func=lambda spec, label: spec))

model = models.Sequential([
    layers.Input(shape=input_shape),
    # Downsample the input.
    layers.Resizing(32, 32),
    # Normalize.
    norm_layer,
    layers.Conv2D(32, 3, activation="relu"),
    layers.Conv2D(64, 3, activation="relu"),
    layers.MaxPooling2D(),
    layers.Dropout(0.25),
    layers.Flatten(),
    layers.Dense(128, activation="relu"),
    layers.Dropout(0.5),
    layers.Dense(num_labels),
])
model.summary()

model.compile(
    optimizer=tf.keras.optimizers.Adam(),
    loss=tf.keras.losses.SparseCategoricalCrossentropy(from_logits=True),
    metrics=["accuracy"],
)

EPOCHS = args.epochs
history = model.fit(
    train_spectrogram_ds,
    validation_data=val_spectrogram_ds,
    epochs=EPOCHS,
    callbacks=tf.keras.callbacks.EarlyStopping(verbose=1, patience=2),
)

metrics = history.history
plt.figure(figsize=(16, 6))
plt.subplot(1, 2, 1)
plt.plot(history.epoch, metrics["loss"], metrics["val_loss"])
plt.legend(["loss", "val_loss"])
plt.ylim([0, max(plt.ylim())])
plt.xlabel("Epoch")
plt.ylabel("Loss [CrossEntropy]")
plt.subplot(1, 2, 2)
plt.plot(history.epoch, 100 * np.array(metrics["accuracy"]), 100 * np.array(metrics["val_accuracy"]))
plt.legend(["accuracy", "val_accuracy"])
plt.ylim([0, 100])
plt.xlabel("Epoch")
plt.ylabel("Accuracy [%]")
plt.savefig(OUT / "4_training.png", dpi=110)
plt.close()

# ---------------------------------------------------------------- vertinimas
test_result = model.evaluate(test_spectrogram_ds, return_dict=True)
print("TEST:", test_result)

y_pred = model.predict(test_spectrogram_ds)
y_pred = tf.argmax(y_pred, axis=1)
y_true = tf.concat(list(test_spectrogram_ds.map(lambda s, lab: lab)), axis=0)

confusion_mtx = tf.math.confusion_matrix(y_true, y_pred)
plt.figure(figsize=(10, 8))
sns.heatmap(confusion_mtx, xticklabels=label_names, yticklabels=label_names, annot=True, fmt="g")
plt.xlabel("Prediction")
plt.ylabel("Label")
plt.savefig(OUT / "5_confusion_matrix.png", dpi=110)
plt.close()

# Papildomai: preciziškumas, atkūrimas ir F1 kiekvienai klasei (iš klaidų matricos)
cm = confusion_mtx.numpy().astype(float)
lines = ["TensorFlow %s" % tf.__version__,
         "Test accuracy: %.4f, test loss: %.4f" % (test_result["accuracy"], test_result["loss"]),
         "Test examples: %d, epochs trained: %d" % (int(cm.sum()), len(history.epoch)),
         "", "class          precision  recall  F1     support"]
for k, name in enumerate(label_names):
    tp = cm[k, k]
    prec = tp / cm[:, k].sum() if cm[:, k].sum() else 0.0
    rec = tp / cm[k, :].sum() if cm[k, :].sum() else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    lines.append("%-14s %.3f      %.3f   %.3f  %d" % (name, prec, rec, f1, int(cm[k, :].sum())))
lines += ["", "Confusion matrix (rows = true, cols = predicted):", str(confusion_mtx.numpy()),
          "", "Total run time: %.1f s" % (time.time() - t_start)]
(OUT / "metrics.txt").write_text("\n".join(lines), encoding="utf-8")
print("\n".join(lines))

# ---------------------------------------------------------------- vieno failo atpažinimas
if args.data is None:
    x_path = data_dir / "no/01bb6a2a_nohash_0.wav"
else:
    x_path = sorted((data_dir / label_names[-1]).glob("*.wav"))[0]
x = tf.io.read_file(str(x_path))
x, sample_rate = tf.audio.decode_wav(x, desired_channels=1, desired_samples=16000)
x = tf.squeeze(x, axis=-1)
waveform = x
x = get_spectrogram(x)
x = x[tf.newaxis, ...]
prediction = model(x)
plt.figure(figsize=(8, 4))
plt.bar(label_names, tf.nn.softmax(prediction[0]))
plt.title("%s (tikroji klasė: %s)" % (x_path.name, x_path.parent.name))
plt.savefig(OUT / "6_single_prediction.png", dpi=110)
plt.close()
print("Single file:", x_path, "->", dict(zip(label_names, np.round(tf.nn.softmax(prediction[0]).numpy(), 3))))
print("Rezultatai įrašyti į:", OUT.resolve())
