# Co i jak można poprawić: notatki z eksperymentów (grudzień 2026)

Notatki z prac nad barwą głosu: edycja wag, douczanie na prawdziwych głosach,
porównanie z podobnym modelem i przegląd nowych publikacji. Liczby to małe próby
(kilkanaście–kilkadziesiąt zdań): kontrola kierunku, nie benchmark.

## 1. Czego się dowiedzieliśmy

### Edycja wag bez treningu

- **Bezpieczne**: przesunięcia biasów, nachylenie widma (−5 dB), szerokość
  melodii (×1,07), wysokość (bias głowicy prozodii), tempo (bias długości),
  statyczny korektor przez cepstrum minimalnofazowe dodane do biasu obwiedni.
  Tę edycję przyjęliśmy dla głosu V2.
- **Niebezpieczne**: każda liniowa zmiana współczynników cepstralnych
  (wyostrzanie, liniowe przesunięcie formantów, ekstrapolacja wektora douczenia
  λ ≥ 1,5). Wokoder obcina log-amplitudę do [−14, 6] i model używa dolnej
  granicy jako „wyciszenia” (13–23% pasm poniżej −14, do −26). Liniowa zmiana
  wyciąga te pasma ponad próg, co daje świsty +12…+70 dB na krótkich frazach
  i zamkniętych samogłoskach.
- **Nauczone przesunięcie formantów** z uwzględnieniem obcięcia (macierz
  dopasowana do obciętej obwiedni, wtopiona w wagi) działa bez świstów
  (≤ +4 dB), ale V1 zna tylko dwa głosy, więc suwaki barwy są w praktyce
  jednowymiarowe i za słabe.

### Douczanie V2 na prawdziwych kobiecych głosach

- **MLS (16 kHz, CC-BY)**: wymaga obcięcia straty do 7,6 kHz. Górne pasmo
  zostaje z męskiego V2, kotwica do wag V2 trzyma barwę lektora, a douczanie bez
  dyskryminatora wygładza obwiednię o ok. 25% (GV mel-cepstrum), co słychać
  jako brzęczenie. Przydech i więcej szumu nie pomagają, bo aperiodyczność była
  już na poziomie nagrań.
- **Common Voice PL 27.0 (CC0, pełne pasmo)**: wyraźnie lepiej. Jeden model,
  osobny wektor głosu na mówczynię, wspólny dekoder. Zamrożone: enkoder tekstu
  i długości. Mówczynie z wąskim pasmem (telefon, 32 kHz) mają stratę i krytyków
  ograniczonych do swojego pasma.
- **Dyskryminator jest konieczny.** Wersja z GAN (krok 6000) brzmi dużo lepiej
  niż bez (krok 2000). Ostrość pików widma rośnie z ok. 11 do ok. 14 dB,
  nagrania mają 14–16 dB.
- Pozostałe wady to niedouczone słowa („łyso”, „rozumiesz”) przy 2 h danych.
  Odpowiedź: więcej danych (8,3 h, 11 głosów, w tym 4 pomocnicze).
- Głos d9c9132152 brzmi przesterowanie przez mikrofon nagrywającej, nie przez
  model. Zostaje jako głos pomocniczy do nauki wymowy, nie do wyboru.
- Słuchacz ocenił a66ecee2c5 i c666546bae jako bardzo dobre już przy 2 h danych.

### Infrastruktura

- **Lokalnie (M1)**: wokoder liczy fazę w float64, więc nie działa na MPS.
  CPU daje ok. 2 s na krok bez GAN i 7–10 s z GAN.
- **Colab A100**: ok. 0,1 s na krok bez GAN i 0,2–0,3 s z GAN. L4 jest ok. 2–3
  razy wolniejsza.
- **Pułapki Colaba**:
  - maszyna znika po ok. 30–45 min bez komórki; wysyłanie plików nie liczy się
    jako aktywność;
  - pojedynczy plik ok. 500 MB odpada z błędem 400, trzeba dzielić na części po
    40 MB;
  - wysyłka do odległego regionu idzie ok. 0,2 MB/s.
- **Lekarstwo**: komórka podtrzymująca po każdej części i co kilka minut,
  checkpointy pobierane od razu, dane w zwięzłej postaci (FLAC zamiast float32,
  mel przeliczany na maszynie: 4 GB → 1 GB, bitowo identycznie).
- **Na przyszłość**: przy dużych zbiorach maszyna powinna pobierać dane sama
  (krótko ważny link z Mozilla Data Collective) i sama liczyć cechy.

## 2. Porównanie z lion-ai/wilga (stan z 10.12.2026)

Wilga to również polski model na bazie tiny-voca: 5,95 mln parametrów, 24 kHz.

| | Wilga v0.3.0 | słyszę głosy V2 |
|---|---|---|
| Licencja wag | CC BY-NC 4.0 (od 6 dni; nic w ich danych tego nie wymusza) | Apache-2.0 |
| Wokoder | neuronowy iSTFT (ConvNeXt, 6 bloków, 160 kanałów) | źródło-filtr (impulsy + obwiednia cepstralna) |
| Głosy PL | 7, zaprojektowane w VoxCPM2 z opisu tekstowego, 18,3 h | 1 lektor (MC Speech) + douczane głosy CV |
| Rozmiar / szybkość CPU | 24 MB / ok. 70× | 21 MB / ok. 150× |
| Front-end | liczebniki z odmianą i klasyfikatorem, PoliMorf, cyrylica i greka | wymowa: liczby, telefony, odmiana po przyimkach |
| Dystrybucja | pip bez PyTorcha, CLI, WebAssembly | PyTorch, ONNX, demo w przeglądarce |
| Ocena | WER 9,05% na 1500 zdaniach z Wikipedii, UTMOS 3,68 | CER 0,3–0,6% na naszych zbiorach (inne zdania, nieporównywalne) |

Warto przejąć: wokoder iSTFT oraz projektowanie głosów w VoxCPM2 (bez kopiowania
prawdziwej osoby). Nasza przewaga to licencja komercyjna, rozmiar i szybkość.

## 3. Co mówią nowe publikacje

- **Antalia-2 Mini** ([arXiv 2611.13811](https://arxiv.org/abs/2611.13811)),
  turecki, 7,6 mln parametrów, wyłącznie dane syntetyczne z VoxCPM2:
  - ok. 1800 h danych na jeden głos daje CER 0,22% przy 0,20% u nauczyciela;
  - wokoder w stylu Vocos (amplituda + faza → iSTFT, 3,9 mln parametrów);
  - największy zysk: douczenie wokodera na cechach przewidzianych przez model
    akustyczny, nie z nagrań (WER 3,9% → 1,75%);
  - błędy skupiały się w zdaniach 3–4-wyrazowych, stąd osobny zbiór krótkich zdań;
  - wady nauczyciela (źle czytane słowa) przechodzą na ucznia.
- **sanoTTS** ([arXiv 2608.21378](https://arxiv.org/abs/2608.21378)):
  - dekoder iSTFT z 0,33 mln parametrów wystarcza na mikrokontroler, ale
    pojemność dekodera jest wąskim gardłem jakości (UTMOS 2,8 przy 4,4 u
    nauczyciela);
  - syczące wychodzą „świszczące”, bo deterministyczny dekoder za bardzo
    wygładza szum.
- **Thai fixed-voice TTS** ([arXiv 2609.03502](https://arxiv.org/abs/2609.03502)):
  weryfikacja danych od nauczyciela modelem CTC na poziomie głosek, nie Whisperem
  (Whisper domyśla się słowa z kontekstu). Odrzucone nagrania generować ponownie
  zamiast wyrzucać, bo samo wyrzucanie zmniejsza pokrycie trudnych słów.
- **Purely synthetic data** ([arXiv 2512.17356](https://arxiv.org/abs/2512.17356)):
  - różnorodność tekstów ważniejsza niż powtórzenia;
  - mowa poniżej ok. 30 dB SNR szkodzi już przy udziale powyżej 0,1% danych;
  - styl czytany daje najlepszy WER;
  - zysk z liczby mówców kończy się przy ok. 50.

## 4. Plan (od największego wpływu)

1. **Wokoder iSTFT zamiast źródło-filtr**:
   - ok. 1–1,5 mln parametrów, przewiduje amplitudę i fazę;
   - trening end-to-end z dyskryminatorami;
   - mniejszy udział nagranej melodii w warunkowaniu, żeby wokoder uczył się na
     własnych przewidywaniach.

   Usuwa źródło brzęczenia i świstów. Koszt: ok. 6 mln parametrów i ok. 2 razy
   wolniej (wciąż ok. 70× czasu rzeczywistego).
2. **Dane V3**:
   - 3–4 kobiece głosy zaprojektowane w VoxCPM2 (Apache-2.0), po 10–20 h;
   - każde zdanie inne, wszystkie głoski pokryte;
   - osobny zbiór krótkich fraz (1–4 słowa);
   - weryfikacja na poziomie głosek (posterior CTC z alignera), złe nagrania
     generowane ponownie.
3. **Trening od zera** (albo z odmrożonym enkoderem i długościami), żeby rytm i
   wymowa nie były lektora. Colab A100, dane pobierane i liczone na maszynie.
4. **Czystość danych prawdziwych**: odrzucać klipy Common Voice z SNR poniżej
   30 dB i z przesterem mikrofonu.
5. **Ocena** (`scripts/eval_voice.py`) przy każdym checkpoincie: porównanie z
   poprzednią wersją na tych samych zdaniach plus wspólny zbiór z Wilgą
   (zdania z Wikipedii).

## 5. Pomiary: `scripts/eval_voice.py`

Kroki: `render` → `score` → `asr` → `report`. Zdania są w
`scripts/eval_texts_pl.txt`.

- **Wymowa**: aligner CTC na głoskach (wav2vec2 espeak), posterior i GOP każdej
  głoski, słowo tak słabe jak najsłabsza głoska, PER z rozpoznania bez
  podpowiedzi.
- **Artefakty**:
  - świsty: 99,9 percentyl wybicia pasma ponad medianę sąsiednich pasm, powyżej
    3 kHz;
  - poziom tła w pauzach;
  - przester.
- **Jakość bez wzorca**: SQUIM z torchaudio (szacowany PESQ, STOI, SI-SDR).
- **Zrozumiałość**: CER i WER z Whisper large-v3-turbo.
- **Kalibracja**: prawdziwe nagrania można dodać jako osobny „system”.

Ograniczenie: aligner jest wielojęzyczny i słabo zna część polskich głosek.
Nawet w prawdziwych nagraniach 17–24% głosek wychodzi jako „słabe”, a ok. 90
słów jest słabych we wszystkich systemach. Dlatego raport wskazuje jako wadę
modelu tylko słowa słabe w danym systemie, które inny system przy tym samym
zdaniu wymawia dobrze.

Pierwszy pomiar (30 zdań; „cv2h” = douczanie na 2 h, krok 6000; „cv8h” = 8,3 h,
krok 5000 w trakcie treningu, ze świeżymi krytykami):

| System | Słabe głoski | CER Whisper | PESQ* | STOI* | Słowa słabe tylko u siebie |
|---|---:|---:|---:|---:|---:|
| V2 lektor | 14,7% | 1,16% | 1,69 | 0,843 | 8 |
| cv2h c666546bae | 17,7% | 3,73% | 1,85 | 0,882 | 12 |
| cv2h a66ecee2c5 | 21,8% | 1,17% | 2,02 | 0,890 | 29 |
| cv8h c666546bae | 25,3% | 4,91% | 1,67 | 0,874 | 36 |
| cv8h a66ecee2c5 | 24,9% | 0,97% | 2,72 | 0,954 | 32 |
| nagrania c666546bae | 17,0% | 7,81% | 2,53 | 0,977 | – |
| nagrania a66ecee2c5 | 23,7% | 0,73% | 2,64 | 0,956 | – |

\* SQUIM, szacunek bez nagrania wzorcowego. Whisper źle rozpoznaje nawet
prawdziwe nagrania c666546bae (CER 7,8%), więc dla tego głosu CER mało mówi.
