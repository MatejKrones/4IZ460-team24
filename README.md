# 4IZ460 – team24: semestrální projekt, Blok 2 (analýzy s pomocí AI)

Dataset **US Flight Delays 2025-01** (BTS On-Time Performance, leden 2025). Repozitář obsahuje skripty
pro Blok 2 od dvou členů týmu:

- **Matěj Krones** (`*_matej.py`) – SHAP, surrogate pravidla, anomálie, slice discovery. Čtou originální
  `flight_delays_2025_01.csv.gz` a výsledky ukládají do `outputs/<úloha>/` (složka je v `.gitignore`).
- **Martin** (`*_martin.py`) – SDCF-like, Action-rule-like, KL-like, SDKL-like. Viz [níže](#skripty-martin).

## Úlohy Matěje

| Skript | Úloha | Výstupy |
|---|---|---|
| [scripts/task1_shap_matej.py](scripts/task1_shap_matej.py) | **XAI: SHAP** – LightGBM predikce `ArrDel15` (jen features známé před odletem), globální a lokální vysvětlení | `outputs/task1/` – beeswarm, bar, dependence ploty, waterfally, `metrics.csv`, `global_importance.csv`, `shap_by_Airline.*` |
| [scripts/task2_surrogate_matej.py](scripts/task2_surrogate_matej.py) | **Surrogate pravidla** – rozhodovací strom nad predikcemi LightGBM, fidelita, srovnání s GUHA pravidly | `outputs/task2/` – `surrogate_tree.png`, `surrogate_rules.csv`, `tree_text.txt`, `fidelity_*`, `guha_vs_model.*`, `guha_vs_surrogate_summary.csv` |
| [scripts/task3_anomaly_matej.py](scripts/task3_anomaly_matej.py) | **Detekce anomálií** – Isolation Forest na profilech letiště × den | `outputs/task3/` – `anomalies.csv`, `anomalies_by_day/airport.csv`, `profiles_scored.csv`, heatmapa, scatter, top anomálie |
| [scripts/task4_slice_matej.py](scripts/task4_slice_matej.py) | **Slice discovery** – beam search podskupin s chybami modelu + kalibrace | `outputs/task4/` – `subgroups.csv`, `univariate_slices_B.csv`, `calibration_global.*`, `calibration_subgroups.png`, `top_subgroups.png` |

Další soubory: [CHATGPT.md](CHATGPT.md) – dokumentace použití ChatGPT (Martinova část),
[guha/run16_matej.json](guha/run16_matej.json) – export běhu 4ft-Mineru z Bloku 1 (vstup pro srovnání v úloze 2),
[requirements.txt](requirements.txt) – závislosti, [CLAUDE.md](CLAUDE.md) – kontext projektu pro Claude Code.

## Reprodukce z čistého klonu

Požadavky: Python 3.11+ (ověřeno na 3.11.5, macOS), cca 2 GB RAM, ~1 minuta výpočtu celkem pro skripty Matěje.
Data jsou součástí repozitáře (`flight_delays_2025_01.csv.gz`, 18 MB), nic se nestahuje.

```bash
git clone git@github.com:MatejKrones/4IZ460-team24.git 4IZ460-team24
cd 4IZ460-team24

python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt

python scripts/task1_shap_matej.py
python scripts/task2_surrogate_matej.py
python scripts/task3_anomaly_matej.py
python scripts/task4_slice_matej.py
```

Skripty Matěje jsou na sobě nezávislé (každý si data načte a model natrénuje sám, úlohy 2 a 4 používají
stejný split, seed a LightGBM jako úloha 1), takže je lze pouštět v libovolném pořadí i samostatně.
Spouštět je lze z libovolného adresáře – cesty se odvozují od umístění skriptu.

Orientační doba běhu (Apple Silicon): úloha 1 ≈ 25 s, úloha 2 ≈ 13 s, úloha 3 ≈ 2 s, úloha 4 ≈ 14 s.

### Skripty Martin

| Skript | Úloha |
|---|---|
| [scripts/task1_sdcf_martin.py](scripts/task1_sdcf_martin.py) | SDCF-like – rozložení času odletu zpožděných letů, krátké vs. dlouhé |
| [scripts/task2_action_rules_martin.py](scripts/task2_action_rules_martin.py) | Action-rule-like – změna časového bloku odletu |
| [scripts/task3_kl_martin.py](scripts/task3_kl_martin.py) | KL-like – závislost Airline / OriginRegion a `ArrDel15` |
| [scripts/task4_sdkl_martin.py](scripts/task4_sdkl_martin.py) | SDKL-like – Airline × `ArrDel15`, krátké vs. dlouhé lety |

Čtou diskretizovaný dataset z Bloku 1 [flights_4ft.csv.gz](flights_4ft.csv.gz) (522 269 platných letů, 15 kategoriálních
sloupců; stejné lety ve stejném pořadí jako v originálu po filtru `Cancelled == 0 & Diverted == 0`). Cesta k souboru je
relativní, proto je nutné **spouštět z kořene repozitáře**. Výsledky vypisují do konzole a zobrazují přes
`plt.show()` (neukládají se do `outputs/`; bez displeje použijte `MPLBACKEND=Agg`).

```bash
python scripts/task1_sdcf_martin.py
python scripts/task2_action_rules_martin.py
python scripts/task3_kl_martin.py
python scripts/task4_sdkl_martin.py
```

### Poznámky

- **Determinismus:** všude `SEED = 42`. Přesné hodnoty se mohou nepatrně lišit s verzemi knihoven
  (`requirements.txt` udává jen minimální verze; ověřeno s pandas 3.1, numpy 2.4, scikit-learn 1.9,
  lightgbm 4.7, shap 0.51, matplotlib 3.11).
- **macOS a LightGBM:** LightGBM potřebuje `libomp`. Matějovy skripty 1, 2 a 4 se na macOS jednou znovu spustí
  s `DYLD_FALLBACK_LIBRARY_PATH` ukazujícím na kopii `libomp.dylib` přibalenou v scikit-learn,
  takže `brew install libomp` není nutné. Na Linuxu/Windows se nic takového neděje.
- **Použitá data:** Matějovy skripty čtou originální CSV, Martinovy diskretizovaný `flights_4ft.csv.gz` (odvozený z téhož originálu). Platné lety jsou
  `Cancelled == 0 & Diverted == 0` (522 269 řádků, podíl `ArrDel15 = 1` je 18,8 %).
- **Výstupy nejsou v gitu** – vygenerují se spuštěním skriptů.

## Poznámka k datovým sadám

Matějovy a Martinovy skripty pracují každý s jinou verzí téhož datasetu:

| | Soubor | Obsah |
|---|---|---|
| Matěj | `flight_delays_2025_01.csv.gz` | originální data BTS, 539 747 řádků, 40 sloupců s původními hodnotami |
| Martin | `flights_4ft.csv.gz` | diskretizovaná verze z Bloku 1, 522 269 řádků, 15 kategoriálních sloupců |

Vzniklo to nedorozuměním v komunikaci v týmu, ne záměrem. **Na výsledky analýz to nemá vliv**:

- Diskretizovaný soubor je odvozen z originálu a obsahuje přesně platné lety (`Cancelled == 0 & Diverted == 0`)
  ve stejném pořadí. Ověřeno shodou řádek po řádku u `Airline`, `ArrDel15`, `DayOfWeek`, části měsíce
  a pásma vzdálenosti; podíl `ArrDel15 = Yes` je v obou 18,79 %.
- Martinovy metody (SDCF, Action rules, KL, SDKL) pracují s počty v kategoriích, takže je diskretizace neovlivňuje.
  Matějovy modely potřebují původní hodnoty (přesné časy, vzdálenost, statistiky letišť).
- Úlohy 1, 2 a 4 Matěje používají po filtru stejné lety jako Martin. Úloha 3 navíc počítá míru zrušení
  a přesměrování z původních dat.
- Čísla z obou částí je ale lepší nesrovnávat přímo: diskretizace ztrácí přesné hodnoty.

## Blok 2 a AI

Blok 2 je zpracován s pomocí AI (Claude Code ve VS Code); skripty vznikaly postupně, jeden po druhém,
vždy se spuštěním a kontrolou výstupů. Matějovy prompty dokumentuje autor odděleně v odevzdané zprávě, Martinovo použití ChatGPT je v [CHATGPT.md](CHATGPT.md).
