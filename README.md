# PhotoSplitter

Narzędzie do automatycznego wycinania pojedynczych zdjęć ze skanów — np. gdy na jednym pliku leży kilka odbitek na białym skanie.

## Jak to działa

1. **Detekcja** — program analizuje skan, wykrywa obszary z treścią (nie-białe piksele) i znajduje prostokąty poszczególnych zdjęć, także lekko obrócone.
2. **Podgląd i korekta** — przed zapisem otwiera się edytor, w którym można dopasować ramki wykrytych zdjęć.
3. **Wycinanie** — każde zdjęcie jest prostowane, opcjonalnie przycinane i zapisywane jako osobny plik JPG.

<img width="950" height="500" alt="image" src="https://github.com/user-attachments/assets/d1876344-67e3-4ffd-a200-1bdc26da0075" />


## Funkcje

- automatyczne wykrywanie wielu zdjęć na jednym skanie
- obsługa obrotu i perspektywy (prostowanie wycięcia)
- interaktywny edytor podglądu: przesuwanie obszaru, zmiana rozmiaru, obrót, marginesy X/Y, zoom
- tryb wsadowy — jeden plik lub cały folder
- opcjonalne białe obwódki i delikatne przycięcie tła skanera
- tryb `--auto` do pominięcia edytora przy serii skanów

## Wymagania

- Python 3.10+
- OpenCV, NumPy (patrz `requirements.txt`)
- Tkinter (zwykle dołączony do Pythona na Windows)

## Instalacja

```bash
pip install -r requirements.txt
```

## Użycie

```bash
# domyślnie: wszystkie obrazy z folderu assets/ → output/
python main.py

# jeden skan
python main.py path/to/scan.jpg

# folder ze skanami, bez edytora
python main.py scans/ --auto

# z opcjami
python main.py scans/ -o output/ --margin 20 --crop-margin 50 --trim
```

### Przydatne opcje

- `-o`, `--output` — folder wyjściowy (domyślnie `output/`)
- `--white-threshold` — próg jasności tła skanera (0–255, domyślnie 235)
- `--min-area` — minimalny udział powierzchni zdjęcia w skanie (domyślnie 0.015)
- `--margin` — biała obwódka wokół wyniku w pikselach
- `--crop-margin` — zapas od wykrytej krawędzi przed wycięciem
- `--trim` — delikatne przycięcie białej obwódki po prostowaniu
- `--auto` — pomiń edytor i zapisz od razu
- `--debug` — pokaż kroki detekcji i podgląd ramek

Pliki wynikowe są nazywane `{nazwa_skanu}_01.jpg`, `{nazwa_skanu}_02.jpg`, itd.

## Struktura projektu

- `main.py` — punkt wejścia, CLI
- `detector.py` — wykrywanie zdjęć na skanie
- `extractor.py` — wycinanie i zapis
- `geometry.py` — prostowanie perspektywy
- `review_editor.py` — edytor podglądu (Tkinter)
- `io_utils.py` — wczytywanie i zapis obrazów
