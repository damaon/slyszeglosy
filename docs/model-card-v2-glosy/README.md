---
license: apache-2.0
language:
- pl
pipeline_tag: text-to-speech
tags:
- text-to-speech
- onnx
- polish
base_model: Damaon/slyszeglosy-v2
---
# słyszę głosy V2: głosy z Common Voice

Mały polski model syntezy mowy (TTS) z **dziesięcioma kobiecymi głosami**
douczonymi z nagrań Mozilla Common Voice. Bazą są wagi
[słyszę głosy V2](https://huggingface.co/Damaon/slyszeglosy-v2): ta sama
architektura (4,5 mln parametrów, generator źródło-filtr), ten sam plik ONNX
(22,4 MB) i te same wejścia. Zmienia się tylko numer głosu.

**Wagi są na licencji Apache-2.0**: można ich używać w dowolnym celu, także
komercyjnym.

<audio controls src="https://huggingface.co/Damaon/slyszeglosy-v2-glosy/resolve/main/samples/lokomotywa-zosia.wav"></audio>

- Kod: https://github.com/damaon/slyszeglosy
- Lektor V2 (głos męski `MC`): https://huggingface.co/Damaon/slyszeglosy-v2

| | |
|---|---|
| Parametry | 4 536 523 |
| Głosy | `agata`, `bogna`, `celina`, `daria`, `ewa`, `fela`, `gosia`, `zosia`, `iza`, `jola` (numery 0–9) |
| Wyjście | 24 kHz mono |
| Wejście | Tekst zamieniany na głoski przez `wymowa`, tak samo jak w V2 |
| Licencja | Apache-2.0 (wagi i kod) |

Imiona są umowne: to nie są imiona osób, które nagrywały.

## Pliki

| Plik | Rozmiar | Zawartość |
|---|---:|---|
| `slyszeglosy-v2-glosy.pt` | 18,2 MB | Wagi PyTorch, float32 |
| `onnx/slyszeglosy-v2-glosy.onnx` | 22,4 MB | Eksport ONNX, float32, opset 17 |
| `onnx/slyszeglosy-v2-glosy.json` | | Metadane eksportu: słownik głosek, głosy, wejścia i wyjścia |
| `config.json` | | Ustawienia modelu |
| `LICENSE`, `NOTICE` | | Tekst licencji Apache-2.0 i informacja o autorach |
| `samples/` | | Próbki z tej strony |

SHA256:

- `slyszeglosy-v2-glosy.pt`: `c707f177e21ad5a8b082aa82494228da46ef81a939440d2ea7d3afb49941b236`
- `onnx/slyszeglosy-v2-glosy.onnx`: `97702e952fe841ca382a4f1c534b519382ae643017adc69144849069120e4bb4`

## Próbki

„Dzień dobry! Spotkanie zaczyna się o 15:30 w sali nr 4.”

| Głos | |
|---|---|
| `agata` | <audio controls src="https://huggingface.co/Damaon/slyszeglosy-v2-glosy/resolve/main/samples/agata-1.wav"></audio> |
| `bogna` | <audio controls src="https://huggingface.co/Damaon/slyszeglosy-v2-glosy/resolve/main/samples/bogna-1.wav"></audio> |
| `celina` | <audio controls src="https://huggingface.co/Damaon/slyszeglosy-v2-glosy/resolve/main/samples/celina-1.wav"></audio> |
| `daria` | <audio controls src="https://huggingface.co/Damaon/slyszeglosy-v2-glosy/resolve/main/samples/daria-1.wav"></audio> |
| `ewa` | <audio controls src="https://huggingface.co/Damaon/slyszeglosy-v2-glosy/resolve/main/samples/ewa-1.wav"></audio> |
| `fela` | <audio controls src="https://huggingface.co/Damaon/slyszeglosy-v2-glosy/resolve/main/samples/fela-1.wav"></audio> |
| `gosia` | <audio controls src="https://huggingface.co/Damaon/slyszeglosy-v2-glosy/resolve/main/samples/gosia-1.wav"></audio> |
| `zosia` | <audio controls src="https://huggingface.co/Damaon/slyszeglosy-v2-glosy/resolve/main/samples/zosia-1.wav"></audio> |
| `iza` | <audio controls src="https://huggingface.co/Damaon/slyszeglosy-v2-glosy/resolve/main/samples/iza-1.wav"></audio> |
| `jola` | <audio controls src="https://huggingface.co/Damaon/slyszeglosy-v2-glosy/resolve/main/samples/jola-1.wav"></audio> |

| Tekst | `zosia` |
|---|---|
| Czy możesz kupić 2 kg jabłek i 1,5 l mleka? | <audio controls src="https://huggingface.co/Damaon/slyszeglosy-v2-glosy/resolve/main/samples/zosia-2.wav"></audio> |
| Zadzwoń pod numer 600 123 456 albo napisz maila. | <audio controls src="https://huggingface.co/Damaon/slyszeglosy-v2-glosy/resolve/main/samples/zosia-3.wav"></audio> |
| Tuwim, „Lokomotywa” (początek) | <audio controls src="https://huggingface.co/Damaon/slyszeglosy-v2-glosy/resolve/main/samples/lokomotywa-zosia.wav"></audio> |

## Użycie

### PyTorch

```bash
pip install git+https://github.com/damaon/slyszeglosy
hf download Damaon/slyszeglosy-v2-glosy --local-dir slyszeglosy-v2-glosy

python -m tiny_voca.infer --checkpoint slyszeglosy-v2-glosy/slyszeglosy-v2-glosy.pt \
  --voice zosia --text "Dzień dobry! Spotkanie zaczyna się o 15:30." --output dzien-dobry.wav
```

Opcje `--speed`, `--pitch-shift`, `--pitch-range` i `--text-file` działają jak w V2.

### ONNX

Tak jak w V2. Numer głosu to jego pozycja na liście `voices` w
`onnx/slyszeglosy-v2-glosy.json`:

```python
import json, numpy as np, onnxruntime as ort, soundfile as sf
from tiny_voca.text import phonemize

meta = json.load(open("slyszeglosy-v2-glosy/onnx/slyszeglosy-v2-glosy.json"))
phones = phonemize("Dzień dobry! Tu słyszę głosy.")
one = lambda value: np.array([value], dtype=np.float32)
session = ort.InferenceSession("slyszeglosy-v2-glosy/onnx/slyszeglosy-v2-glosy.onnx")
audio, durations = session.run(None, {
    "tokens": np.array([phones.ids], dtype=np.int64),
    "stress": np.array([phones.stress], dtype=np.int64),
    "voice": np.array([meta["voices"].index("zosia")], dtype=np.int64),
    "speed": one(1.0), "pitch_shift": one(0.0), "pitch_range": one(1.0),
})
audio = audio[0] * min(1.0, 0.99 / np.abs(audio[0]).max())
sf.write("dzien-dobry.wav", audio, 24000)
```

Słownik głosek i odcisk front-endu (`frontend_fingerprint`) są takie same
jak w V2, więc program, który czyta V2, czyta też ten plik.

## Trening

Douczanie wag V2, bez trenowania od zera:

| | |
|---|---|
| Dane | 7409 nagrań, ok. 8,3 h, 11 mówczyń z Common Voice 27.0 (pl) |
| Kroki | 6000 (pierwszy run, 7 głosów) + 30 000 (drugi run, 11 głosów) |
| Sprzęt | Jedna karta A100 (Colab) |
| Trenowane | Dekoder prozodii i akustyki, generator fali, wektory głosów |
| Zamrożone z V2 | Enkoder tekstu i predyktor długości głosek |
| Straty | Wielorozdzielcze straty widmowe i strata adwersarialna (jak w V2) |

Każda mówczyni ma własny wektor głosu, a dekoder jest wspólny. Dlatego głosy z
kilkoma minutami nagrań brzmią dobrze, a mówczynie z dużą liczbą nagrań uczą
model słów i połączeń głosek. Trzy głosy (`daria`, `ewa`, `gosia`)
nagrywano w wąskim paśmie (8–11 kHz). Strata widziała u nich tylko to pasmo,
a górę pasma model bierze z pozostałych głosów.

Jedenasta mówczyni brała udział w treningu, ale nie ma jej w wydaniu
(przesterowane nagrania). Nie ma też lektora `MC`: jego wektor nie był
douczany, a wspólny dekoder przesunął się w stronę głosów kobiecych. Lektor
pozostaje w [V2](https://huggingface.co/Damaon/slyszeglosy-v2).

| Głos | Nagrania | Minuty |
|---|---:|---:|
| `agata` | 1372 | 113 |
| `bogna` | 378 | 30 |
| `celina` | 127 | 7 |
| `daria` | 104 | 9 |
| `ewa` | 87 | 8 |
| `fela` | 74 | 6 |
| `gosia` | 77 | 6 |
| `zosia` | 1462 | 75 |
| `iza` | 1440 | 85 |
| `jola` | 1024 | 66 |

## Ocena

CER w transkrypcji Whisper large-v3-turbo na 27 zdaniach testowych spoza
danych: krótkie frazy, sybilanty, nosówki, liczby, daty, pytania i długie
zdania (`scripts/eval_texts_pl.txt`):

| Głos | CER |
|---|---:|
| `agata` | 1,69% |
| `bogna` | 0,46% |
| `celina` | 0,51% |
| `daria` | 1,79% |
| `ewa` | 1,69% |
| `fela` | 2,06% |
| `gosia` | 1,74% |
| `zosia` | 1,34% |
| `iza` | 0,67% |
| `jola` | 1,67% |
| V2 `MC` (dla porównania) | 0,55% |

Pominięto zdanie „I co, łyso?”. Na nim Whisper przy kilku głosach zmyśla
tekst w innych językach, a samo „łyso” jest słabo wymawiane we wszystkich
głosach. Mały zbiór: to kontrola poprawności, nie benchmark. Nie przeprowadzono
formalnego testu odsłuchowego.

## Ograniczenia

- Tylko polski. Głosy nie klonują nikogo nowego.
- Lekki „brzęczący” posmak generatora źródło-filtr. Część rzadkich słów
  wymawiana jest słabiej niż w V2 (np. „łyso”), bo enkoder i długości
  głosek pochodzą z V2 i nie były douczane.
- Pozostałe ograniczenia jak w V2: ten sam tekst jest zawsze czytany tak
  samo, obce nazwy bywają czytane źle, bez strumieniowania.

## Głosy i odpowiedzialne użycie

Głosy należą do prawdziwych osób, które przekazały nagrania do Common Voice w
domenie publicznej. Warunkiem korzystania z Common Voice jest **zakaz
ustalania tożsamości mówców**. Nie próbuj ich rozpoznawać, nie podszywaj się
pod nie i nie przedstawiaj wygenerowanej mowy jako ich wypowiedzi.

## Licencja

Wagi i kod: **Apache-2.0** (https://www.apache.org/licenses/LICENSE-2.0),
także do użytku komercyjnego. Kto rozpowszechnia wagi lub ich zmienioną
wersję, dołącza tekst licencji i plik `NOTICE` oraz zaznacza swoje zmiany.

Licencja wynika ze źródeł: wagi bazowe V2 są na licencji Apache-2.0, a
nagrania Common Voice to domena publiczna (CC0). Model nie korzysta z wag V1
ani z nagrań OmniVoice (CC-BY-NC). Aligner i Whisper służyły tylko do
przygotowania danych i oceny.

## Podziękowania

Głosy: Mozilla Common Voice 27.0, polski (CC0), z Mozilla Data Collective.
Baza: słyszę głosy V2 (MC Speech, Mateusz Czyżnikiewicz, CC0; VoxCPM2,
OpenBMB, Apache-2.0). Architektura: tiny-voca (Muhammed Nazeem, Apache-2.0).
Aligner: `facebook/wav2vec2-lv-60-espeak-cv-ft` (Apache-2.0). Ocena: Whisper
(OpenAI, MIT).
