# Deep Learning Project – Bull-flag detector

## Projekt információk

- **Választott téma:** Bull-flag detector  
- **Hallgató neve:** Bekési Ádám  
- **Célzott extra pont (+1):** Nem  

---

## Megoldás rövid leírása

A projekt célja egy egyszerű, reprodukálható gépi tanulási pipeline megvalósítása pénzügyi idősoros adatokon, bull- és bear-flag jellegű mintázatok automatikus felismerésére.

A megoldás Docker konténerbe csomagolt, és egységes pipeline-ként futtatja az alábbi lépéseket:
1. adatelőkészítés (Label Studio annotációk feldolgozása),
2. modell tanítás (baseline és logisztikus regresszió),
3. kiértékelés (accuracy és confusion matrix).

A hangsúly nem a magas predikciós teljesítményen, hanem a **helyes módszertanon**, a **baseline modellhez viszonyításon**, valamint a **reprodukálhatóságon** van.

---

## Adatforrás és adat-előkészítés

Az adatok a tantárgyhoz biztosított `bullflagdetector` adatcsomagból származnak, amely tartalmazza:

- órás felbontású EUR/USD árfolyam idősorokat (`EURUSD_1H_001.csv`),
- Label Studio által készített időintervallum-alapú annotációkat (`YH6M5S_labels.json`).

### Adat-előkészítés menete

Az `01_data_processing.py` script:
- betölti az annotált CSV fájlt,
- a Label Studio által megadott időintervallumok alapján kivágja az egyes szegmenseket,
- minden szegmenst külön CSV fájlba ment,
- létrehoz egy `meta.json` fájlt, amely tartalmazza:
  - a szegmensek számát,
  - azok címkéit,
  - a szegmensekhez tartozó fájlneveket.

Az adatok **nem kerülnek kézzel módosításra**, minden feldolgozás automatikusan történik.

---

## Modellek

A projektben két modell került megvalósításra.

### 1. Baseline modell – Többségi osztályozó

A baseline modell minden mintára a **tanító halmazban leggyakrabban előforduló címkét** prediktálja.

Ez a modell referenciaként szolgál, és lehetővé teszi annak ellenőrzését, hogy egy összetettebb modell valóban ad-e többletteljesítményt.

### 2. Logisztikus regresszió

Egy egyszerű, klasszikus gépi tanulási modell, amely a szegmensekből kinyert statisztikai jellemzők alapján próbálja megkülönböztetni a különböző flag típusokat.

Felhasznált jellemzők:
- záróár átlaga,
- záróár szórása,
- minimum és maximum záróár,
- szegmens hossza.

A modell `scikit-learn` alapú, standardizálással és kiegyensúlyozott osztálysúlyozással.

---

## Tanítás és kiértékelés

Az adatok véletlenszerűen kerülnek felosztásra **train / test** halmazokra (alapértelmezetten 80–20 arányban, rögzített seed mellett).

### Kiértékelési metrikák

- pontosság (accuracy),
- osztályonkénti confusion matrix.

A kiértékelés külön scriptben (`03_evaluation.py`) történik, a tanítás eredményeire támaszkodva.

Megfigyelhető, hogy a kis elemszám és az osztályok kiegyensúlyozatlansága miatt a teljesítmény alacsony, ami összhangban van az elvárásokkal.

---

## Docker használat

A projekt teljes egészében Docker konténerben fut.

### Build

A repository gyökérkönyvtárában:

```bash
docker build -t bullflag .
