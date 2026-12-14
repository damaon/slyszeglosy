# Głosy w douczaniu na Common Voice (run „cv8h”, grudzień 2026)

Model: wagi V2 (Apache-2.0) douczone wielogłosowo na nagraniach z Mozilla Common
Voice. Jeden wspólny dekoder i wokoder, osobny wektor głosu (embedding) dla
każdej mówczyni. Enkoder tekstu i długości głosek są zamrożone z V2.

## Źródło i licencja

- **Zbiór**: Common Voice Scripted Speech 27.0, polski
  (`cv-corpus-27.0-2026-09-11`), z Mozilla Data Collective (identyfikator
  `cmu5wsxwp00e0nq07m8v0274j`). Archiwum ma sumę SHA-256
  `c9071ed61cf1836ccabf03a9a9cfeab827f8b7b4342b02a809dceb7597303e57`.
- **Licencja**: CC0. Wolno używać komercyjnie, podanie źródła nie jest
  wymagane. Warunek pobrania: **nie wolno ustalać tożsamości mówców**. Dlatego
  głosy mają tylko skrócone pseudonimowe identyfikatory z Common Voice (pierwsze
  10 znaków `client_id`), bez prób łączenia ich z osobami.
- **Płeć i wiek** zadeklarowały same nagrywające. U wszystkich wybranych płeć to
  `female_feminine`.

## Głosy

Sloty w kolejności z `config.json` (`speakers`). Slot 0 (`MC`) to lektor V2, nie
trenowany w tym runie.

| Slot | Głos | Rola | Klipy w treningu | Minuty | F0 (mediana) | Pasmo nagrań | Margines mowa/tło | Wiek |
|---:|---|---|---:|---:|---:|---|---:|---|
| 1 | c666546bae | główny, wybrany | 1372 | 113 | 192 Hz | 15,6 kHz (48 kHz) | 57 dB | 30–39 |
| 2 | a66ecee2c5 | główny, wybrany | 378 | 30 | 207 Hz | 16,7 kHz (48 kHz) | 50 dB | 20–29 |
| 3 | 1ade2c0a0f | wybrany | 127 | 7 | 216 Hz | 16,0 kHz (48 kHz) | 65 dB | 20–29 |
| 4 | a6c35f97ef | wybrany, wąskie pasmo | 104 | 9 | 210 Hz | 11,1 kHz (32 kHz) | 56 dB | 30–39 |
| 5 | f9a347f822 | wybrany, wąskie pasmo | 87 | 8 | 203 Hz | 11,2 kHz (32 kHz) | 58 dB | 20–29 |
| 6 | c73e9afb25 | wybrany | 74 | 6 | 212 Hz | 16,3 kHz (48 kHz) | 35 dB | 20–29 |
| 7 | da72c54ad7 | wybrany, wąskie pasmo | 77 | 6 | 207 Hz | 8,3 kHz (32 kHz) | 61 dB | 30–39 |
| 8 | d9c9132152 | pomocniczy, nie do użytku | 1264 | 95 | 232 Hz | 16,2 kHz (48 kHz) | 35 dB | 20–29 |
| 9 | 2c818dfafa | pomocniczy | 1462 | 75 | 190 Hz | 15,3 kHz (48 kHz) | 68 dB | 30–39 |
| 10 | 6caf100b98 | pomocniczy | 1440 | 85 | 190 Hz | 16,6 kHz (48 kHz) | 66 dB | 20–29 |
| 11 | 72a8725537 | pomocniczy | 1024 | 66 | 168 Hz | 16,4 kHz (48 kHz) | 38 dB | 20–29 |

Razem 7409 klipów, ok. 8,3 h. Kolumny:

- **Klipy i minuty**: po filtrach i wyrównaniu, czyli to, co faktycznie trafia
  do treningu.
- **F0, pasmo, margines**: zmierzone na 8 losowych klipach mówczyni.
  - Pasmo to najwyższa częstotliwość, w której sygnał jest nie więcej niż 45 dB
    pod poziomem pasma 1–3 kHz.
  - Margines to różnica między 95. a 10. percentylem głośności ramek.

### Role

- **Główne**: c666546bae i a66ecee2c5. Słuchacz ocenił je jako „bardzo dobre” i
  „super” już po pierwszym runie (2 h danych).
- **Wybrane**: siedem głosów wskazanych przez słuchacza z listy 25 kandydatek.
  Pięć z nich ma tylko 6–9 minut nagrań. Brzmią dobrze dzięki wspólnemu
  dekoderowi, ale ich wektor głosu jest słabiej wyuczony.
- **Pomocnicze**: dodane w drugim runie, żeby dekoder nauczył się więcej słów
  i połączeń głosek. Brak danych objawiał się niedouczonymi słowami, np. „łyso”,
  „rozumiesz”.
  - **d9c9132152 nie do użytku.** Brzmi przesterowanie. W nagraniach nie ma
    cyfrowego obcięcia (crest ok. 17 dB, jak u innych), więc to raczej
    mikrofon albo telefon z automatyką głośności. Słuchacz potwierdził, że
    pozostałe trzy nowe głosy (2c818dfafa, 6caf100b98, 72a8725537) brzmią
    czysto.
- **Wąskie pasmo**: a6c35f97ef, f9a347f822 i da72c54ad7 nagrywały w 32 kHz z
  realnym pasmem 8–11 kHz. Strata widmowa i krytycy widzą u nich tylko to pasmo
  (`--cutoffs`: 10,5 kHz dla dwóch pierwszych, 7,6 kHz dla da72c54ad7).
  Wysokie pasmo tych głosów model bierze z głosów nagranych w pełnym paśmie.

## Jak wybrano nagrania

1. Z `validated.tsv` brane są klipy bez głosów przeciw (`down_votes = 0`) o
   długości 1,5–14 s, do 1500 na mówczynię w losowej kolejności (ziarno 0).
   W pierwszym runie limit wynosił 700.
2. Każde nagranie przechodzi tę samą obróbkę:
   - konwersja mp3 → 24 kHz mono;
   - przycięcie ciszy (próg 35 dB) z marginesem 0,15 s z każdej strony;
   - wyrównanie głośności do RMS 0,1 liczonego na fragmentach mowy;
   - szczyt ograniczony do 0,98.
3. Cechy akustyczne (`tiny_voca.prepare`) i wyrównanie głosek
   (`tiny_voca.annotate`, aligner `facebook/wav2vec2-lv-60-espeak-cv-ft`) mają
   złagodzone progi: `--max-weak-phone-fraction 0.5`,
   `--min-token-probability 0.2`, `--max-phone-frames 120`.
   - Odrzucono 907 z 8316 klipów.
   - Najczęstsze powody: niedźwięczne samogłoski (784) i za długa głoska (86).
4. Teksty pochodzą z Common Voice, bez zmian. Te same zdania czytały różne
   osoby, dlatego w annotate nie ma osobnej walidacji (wspólne zdania zostałyby
   uznane za przeciek).

## Przepis treningu

Skrypt: `train_multi.py`. Na razie leży poza repo, w katalogu roboczym sesji.

| | Run 1 („cv2h”) | Run 2 („cv8h”) |
|---|---|---|
| Głosy | MC + 7 wybranych | MC + 7 wybranych + 4 pomocnicze |
| Dane | ok. 2 h, 1489 klipów | ok. 8,3 h, 7409 klipów |
| Start | wagi V2; nowe wektory głosu = kopia MC | run 1, krok 6000; nowe wektory = średnia głosów 1–7 |
| Kroki | 6000 | 5000, potem wznowienie na kolejne 25 000 (pierwsza maszyna zniknęła) |
| Krytycy (MPD + MRD) | od kroku 1000, GAN od 2000 | od początku, GAN od kroku 1500 |
| Sprzęt | Colab A100, 19 min | Colab L4, potem A100 |

Wspólne dla obu runów:

- Paczka 16 klipów; każdy klip z losowo wybranej mówczyni (równe szanse dla
  głosów).
- LR 1e-4, AdamW.
- Połowa przykładów z nagraną melodią, połowa z przewidzianą.
- Gradient GAN skalowany do 0,7 gradientu rekonstrukcji, jak w treningu V2.

Wyniki pomiarów są w `docs/ulepszenia.md`, sekcja 5.

## Wydanie (slyszeglosy-v2-glosy)

Z checkpointu końcowego (krok 25 000 drugiego runu) `scripts/cv/make_release.py`
zostawia dziesięć głosów i nadaje im umowne imiona. Usuwa `MC`, bo jego wektor
nie był douczany i brzmi już inaczej niż lektor V2 (mediana F0 214 Hz zamiast
118 Hz). Usuwa też d9c9132152 (przesterowany).

| Numer | Imię | Głos z Common Voice |
|---:|---|---|
| 0 | agata | c666546bae |
| 1 | bogna | a66ecee2c5 |
| 2 | celina | 1ade2c0a0f |
| 3 | daria | a6c35f97ef |
| 4 | ewa | f9a347f822 |
| 5 | fela | c73e9afb25 |
| 6 | gosia | da72c54ad7 |
| 7 | zosia | 2c818dfafa |
| 8 | iza | 6caf100b98 |
| 9 | jola | 72a8725537 |

Karta modelu: `docs/model-card-v2-glosy/README.md`. Demo: `web/` (trzeci model,
`model-v2-glosy.onnx`).
