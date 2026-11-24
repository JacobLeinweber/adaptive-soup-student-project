# Hyperparameter-Suche Cross-Dataset, Seed 52 (T10)

Vorversuch nach Meeting 3: AdaTimes Zufallssuche über Lernrate, Source-Gewicht und Angleichungsgewicht für
Deep CORAL, DANN und DSAN auf den sechs Cross-Dataset-Transfers. 100 Kombinationen je Methode
(0 = Stufe-2-Einstellung, 1 = AdaTime `hparams.py`, 2–99 Zufall), jede auf allen sechs Transfers, jeder Lauf vom
mitgelieferten Seed-52-Source-only-Checkpoint, 30 Epochen wie Stufe 2. Protokoll und Suchraum:
`project_docs/hp_search_protocol.md`, Konfiguration: `configs/hp_search_cross_dataset.json`.

## Herkunft

Gerechnet mit `python run_hp_search.py --device cuda` auf einer CUDA-GPU (NVIDIA GeForce RTX 5070 Ti Laptop,
Windows 11, PyTorch 2.14.1+cu130) vom 22.11.2026, 21:47 bis 23.11.2026, 06:37 (MEZ), Code-Stand Tag `hp-search-v1`
(`06d1fd6`). Zurück als `hp_search_results_20261123_0639.zip` (1,63 GB), am 24.11.2026 hierher entpackt.
Vollständig: 1800 von 1800 Läufen, k = 100 Kombinationen, kein Fehlschlag. Geprüft mit `make_hp_search_check.py`
(`results/tables/T10_import_checks.csv`, `T10_import_flags.csv`, Gerätecheck `T10_device_check*.csv`).

## Inhalt von `cross_dataset_seed52/`

| Datei oder Ordner | Inhalt |
|---|---|
| `runs/c<Kombination>/<Methode>/<Transfer>/` | ein Lauf: `model_last.pt` und bei DANN `discriminator_last.pt` (nicht in Git), `train_log.csv`, `outputs.npz` (Vorhersagen auf fünf Splits, Source-Val-CE und DEV-Gewicht je Fenster), `report_only.json`, `result.json` |
| `criteria.csv` | eine Zeile je Lauf: Einstellung, Trainingsverlauf, SRC, Source-Test, DEV, FST, Oracle, Gerät, Commit, Laufzeit |
| `report_only_target.csv` | Target-Train und Target-Test je Lauf, **nur für den Bericht**, nie für eine Auswahl |
| `progress.json`, `search_log.txt`, `search_config.json` | Fortschritt, Protokoll mit Epochenzeilen, Konfigurations-Digest und Commit |

Ausgewertet von `make_hp_search_tables.py` (Tabellen `results/tables/T10_*.csv`) und `make_hp_search_figures.py`
(Abschnitt „Hyperparameter search, cross-dataset“ in `project_docs/results.md`, Abbildungen 16–19). Die DEV-Werte in
`criteria.csv` sind die der Suche (AdaTime-Fassung, Klassifikator-Seed 52); die Auswertung nutzt die nach der
DEV-Prüfung (T12) korrigierte Fassung, berechnet aus den gespeicherten Gewichten in `outputs.npz`.

Die Läufe wurden auf CUDA gerechnet, Stufe 2 auf Apple MPS. Kombination 0 ist deshalb nicht bitgleich mit den
Stufe-2-Läufen von Seed 52; der Unterschied liegt in der Größenordnung der Seed-Streuung (`T10_device_check_summary.csv`).
