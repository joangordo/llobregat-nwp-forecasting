# Predicció del Llobregat amb previsió de pluja

[English](README.md) · **Català**

**Una previsió de pluja millora la predicció del cabal del Llobregat?** Aquest repositori
afegeix la pluja prevista per l'ECMWF al sistema de
[llobregat-flood-forecasting](https://github.com/joangordo/llobregat-flood-forecasting)
(Sant Joan Despí, d'1 a 24 hores vista) i compara el mateix model **amb pluja i sense
pluja**, sobre les mateixes files, els mateixos folds i el mateix hold-out.

**Resposta curta (validació creuada 2020–2024):** sí, però només a partir de +6 h i poc amb
previsions reals. El límit més gran és el mateix model: fins i tot amb la pluja futura
*observada* arriba a més o menys la meitat dels pics més grans.

> **Estat: tancat.** Disseny fixat el desembre del 2026 amb la validació creuada. El hold-out
> (octubre 2024 – setembre 2026) s'avalua una sola vegada, quan l'arxiu de previsions tal com
> es van emetre estigui complet; les taules finals són a [docs/results.md](docs/results.md).

## Resultats

Execucions de desenvolupament de la validació creuada (5 anys hidrològics, 2020–2024; la
configuració final només canvia el que s'explica a [Com es va decidir el disseny](#com-es-va-decidir-el-disseny)):

| NSE | +6 h | +12 h | +24 h |
|---|---|---|---|
| Sense pluja (el model publicat) | 0,821 | 0,663 | 0,424 |
| **Amb pluja prevista** | **0,838** | **0,727** | **0,580** |
| Oracle (pluja futura observada) | 0,857 | 0,751 | 0,583 |

- **Amb pluja prevista − sense pluja:** ΔNSE +0,018, +0,064 i +0,156 a +6, +12 i +24 h; error
  en cabals alts −4, −12 i −22 m³/s (els intervals bootstrap per blocs del 95 % no inclouen
  el zero).
- **Compte:** abans del març del 2024 no hi ha previsions tal com es van emetre, i la
  majoria d'aquestes files fan servir la sèrie enganxada, gairebé una anàlisi. Això afavoreix
  la previsió. A les úniques files amb previsió real (març–setembre 2024) el guany a +6 i
  +12 h és semblant (NSE 0,30 → 0,41 i 0,04 → 0,27), però en aquells mesos només hi ha, a la
  pràctica, una crescuda gran (abril del 2024) i els intervals són amplis.
- **Avisos:** dels 19 episodis per sobre del llindar d'avís, la pluja prevista n'avisa el
  32 % amb almenys 3 h d'antelació, contra l'11 % sense pluja (oracle: 63 %).
- **A +1 i +3 h la pluja no ajuda:** ni tan sols l'oracle millora, i la previsió empitjorava
  una mica +3 h. El model final no fa servir pluja futura per sota de +6 h.
- **El coll d'ampolla real:** amb pluja futura perfecta, el model encara es queda a la meitat
  dels pics més grans i puja tard (figura de sota). Els arbres no poden predir per sobre dels
  cabals vistos en l'entrenament, i 9 pluviòmetres no capten les tempestes convectives. Una
  previsió de pluja millor no ho pot arreglar sola.

![Validació creuada: qualitat per horitzó](docs/figures/dev/skill_by_horizon_cv.png)

![Crescuda de l'abril del 2024, previsions emeses 6 h abans](docs/figures/dev/episode_cv_20240429.png)

*Execució de desenvolupament. «Clean-trained, forecast input» d'aquestes figures és el model
final «Amb pluja prevista».*

## L'experiment

Mateixos anys d'entrenament (com a màxim 2001–2023), mateixes variables de referència i
mateix procediment (LightGBM + Ridge amb selecció de fonts, igual que la referència). Només
canvien les entrades:

| Model | Pluja futura en l'entrenament | Pluja futura en el test | Què mesura |
|---|---|---|---|
| **Sense pluja** | – | – | el model publicat |
| **Amb pluja prevista** | pluja observada | la **previsió real tal com es va emetre** | què aporta una previsió real (**resultat principal**) |
| Oracle | el mateix model | pluja observada | el màxim que podria aportar una previsió |
| Entrenat amb error simulat | pluja observada + error de tipus previsió | la previsió real | l'altra manera d'entrenar |

Per a cada horitzó: la diferència amb pluja − sense pluja amb interval bootstrap per blocs
del 95 % i test de Diebold–Mariano, la part del guany de l'oracle que recupera la previsió
real, i l'anticipació de l'avís a cada episodi.

## Previsions de pluja

D'[Open-Meteo](https://open-meteo.com) (gratuït per a ús no comercial, sense clau, dades
CC BY 4.0), llegides en 4 punts per subconca i fent-ne la mitjana:

| Model | Resolució | Execucions | Arxiu tal com es va emetre | Arxiu enganxat | Paper |
|---|---|---|---|---|---|
| ECMWF IFS HRES | 9 km | 00 i 12 UTC (les úniques arxivades) | des del març del 2024 | des del 2018 | **principal**: cobreix tot el hold-out |
| Météo-France AROME France HD | 1,5 km | cada 3 h | des de l'abril del 2026 | des del novembre del 2022 | configurat, no utilitzat (arxiu massa curt) |

## Disseny

**Sense mirar el futur.** En el moment d'emissió *t*, el model només veu l'última execució
disponible a *t*: hora d'inicialització + latència ≤ *t* (7 h per a l'IFS). Amb execucions
de les 00 i les 12 UTC, la previsió en ús té entre 7 i 19 h. Els tests comproven que una
execució posterior no pot canviar mai les variables d'un moment anterior.

**Execucions tal com es van emetre vs sèrie enganxada.** L'API Historical Forecast
d'Open-Meteo enganxa les primeres hores de cada execució en una sèrie: gairebé una anàlisi,
no una previsió a 12–24 h. Per això el hold-out només fa servir execucions tal com es van
emetre (les files sense previsió es treuen de tots els models). En els anys de validació
creuada anteriors al març del 2024, la sèrie enganxada omple el buit i queda marcada, i totes
les taules es donen també només per a les files amb previsió real. La sèrie enganxada serveix
també per corregir el biaix (un factor per subconca, total previst → total dels pluviòmetres,
amb els anys d'entrenament de cada fold; els pluviòmetres van mesurar el 70–88 % de la
pluja de l'IFS, que la sobreestima).

**Variables.** Per a cada subconca amb pluviòmetres (alt Llobregat, Cardener, Anoia, baix
Llobregat), la pluja prevista a (t, t + w] per a w = 1, 3, 6, 12 i 24 h, el mateix per a tota
la conca, i la pluja màxima de 30 min de la conca. Un model per a l'horitzó h fa servir
finestres fins a h (la pluja posterior a t + h no pot canviar el cabal a t + h), i només a
partir de +6 h.

**Avaluació.** Tots els models es puntuen sobre exactament les mateixes files. Un episodi
d'avís comença quan el cabal supera el llindar després d'estar-hi almenys 24 h per sota. El
bootstrap fa servir blocs mensuals per a tot el registre i setmanals per al subconjunt curt
amb previsions reals.

### Com es va decidir el disseny

Totes aquestes decisions es van prendre amb la validació creuada i les estadístiques del
calibratge, abans d'obrir el hold-out:

1. **Encert de l'IFS per finestra.** Execucions reals de l'IFS contra els pluviòmetres
   (març–setembre 2024): correlació de rangs de la pluja de la conca −0,13 per a les 3 h
   següents, 0,09 per a 6 h, 0,30 per a 12 h i 0,43 per a 24 h. Per això **no hi ha pluja
   futura per sota de +6 h** (a +3 h empitjorava la predicció i ni l'oracle hi ajudava).
2. **Entrenar amb la pluja observada neta.** El primer disseny entrenava el model amb la
   pluja observada més un error calibrat de tipus previsió (error de temps σ = 6 h), perquè no
   es refiés massa de la previsió. Va aprendre a gairebé ignorar-la: a +24 h arribava a NSE
   0,49, contra 0,58 del mateix model entrenat amb pluja neta i amb la mateixa previsió real.
   Es manté com a alternativa.
3. **Pluja futura sempre inclosa a partir de +6 h.** Deixar-ho a la selecció de fonts era
   inestable (mantenia pluja inútil a 1–3 h i la descartava a 24 h en un fold).

## Inici ràpid

```bash
uv sync
uv run pytest
uv run llobregat-nwp demo            # tot el procés sobre una conca sintètica (~3 min)
```

Amb el projecte de referència al costat d'aquest i el seu dataset construït
(`uv run llobregat build-dataset --variant long` i `analyse-features` allà):

```bash
uv run llobregat-nwp check-sources
uv run llobregat-nwp download-stitched --models ecmwf_ifs
uv run llobregat-nwp download-runs --models ecmwf_ifs         # es pot reprendre
uv run llobregat-nwp calibrate-error                          # per al model alternatiu
uv run llobregat-nwp run --set cv
uv run llobregat-nwp evaluate --set cv
uv run llobregat-nwp figures --set cv
uv run llobregat-nwp run --set holdout                        # una vegada; després queda bloquejat
uv run llobregat-nwp evaluate --set holdout
uv run llobregat-nwp figures --set holdout
uv run llobregat-nwp report                                   # docs/results.md
```

O bé `scripts/run_all.sh` (`scripts\run_all.bat` a Windows). Open-Meteo compta una petició de
n punts com unes n crides; la versió gratuïta en permet 10.000 al dia. Amb 16 punts per
execució són unes 600 execucions al dia, així que les ~2.000 execucions de l'IFS des del
març del 2024 triguen 3–4 dies. La descàrrega s'espaia sola, s'atura neta en arribar al
límit diari i continua on era.

## Propers passos

La validació creuada apunta cap al model, no cap a la previsió de pluja:

1. **Model híbrid.** Un model hidrològic conceptual horari (GR4H o HBV) alimentat amb pluja
   observada i prevista, amb el LightGBM corregint-ne l'error. La física permet que
   l'hidrograma simulat superi el rang d'entrenament, cosa que els arbres no poden fer.
2. **Més densitat de pluja.** Una variant des del 2009 amb les 32 estacions XEMA del
   Meteocat: comprovar primer si l'oracle arriba als pics amb elles.
3. **Avisos probabilístics** a 6–24 h (probabilitat de superar el llindar) a partir del
   conjunt de previsions de l'ECMWF, en lloc d'una predicció puntual que aplana els pics.

## Diferències respecte del TFG i de la referència

- El TFG ja tenia un experiment oracle (pluja futura perfecta a +1…+6 h). Aquí l'oracle és
  la cota superior, i el resultat principal és amb **previsions reals**, fins a +24 h.
- Respecte de llobregat-flood-forecasting: mateix dataset, mateixos folds, mateix hold-out i
  mateix model; només s'hi afegeix la pluja prevista.

## Limitacions

- Només hi ha uns 2,5 anys de previsions tal com es van emetre; el hold-out és l'única prova
  del tot honesta, i dos anys contenen poques crescudes.
- L'IFS a 9 km i cada 12 h no resol les cèl·lules convectives ni el seu moment.
- Només predicció puntual: els intervals i el preavís de la referència no es recalculen amb
  pluja.

## Dades i crèdits

Codi: MIT. Previsions: [Open-Meteo](https://open-meteo.com) (CC BY 4.0), a partir de l'ECMWF
i Météo-France. Cabals i pluviòmetres: [Agència Catalana de l'Aigua](https://aca.gencat.cat),
llegits a través del projecte de referència (no es redistribueixen aquí).

No és un sistema oficial d'avisos. Per a informació oficial, consulteu l'ACA i Protecció
Civil de Catalunya.
