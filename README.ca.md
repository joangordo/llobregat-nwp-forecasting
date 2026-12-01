# Predicció del Llobregat amb previsió de pluja

[English](README.md) · **Català**

**Una previsió de pluja millora la predicció del cabal del Llobregat?** Aquest repositori
afegeix la pluja prevista pels models meteorològics (NWP) al sistema de
[llobregat-flood-forecasting](https://github.com/joangordo/llobregat-flood-forecasting)
(Sant Joan Despí, d'1 a 24 hores vista) i compara el mateix model **amb pluja i sense
pluja**, sobre les mateixes files, els mateixos folds i el mateix hold-out.

> **Estat: disseny tancat, resultats pendents.** El codi funciona de cap a cap (les figures
> d'aquí sota són d'una conca sintètica, no del riu). Els resultats reals s'afegiran després
> de la validació creuada, i el hold-out (octubre 2024 – setembre 2026) s'avaluarà una sola
> vegada.

## Per què

El sistema de referència té una limitació documentada: més enllà d'unes hores, els pics
arriben tard i curts, perquè moltes crescudes a Sant Joan Despí les provoca la pluja de la
conca baixa, a només 1,5–4 h aigües amunt. Quan la pluja ja ha caigut és massa tard per
anticipar-les; l'únic senyal anterior és una previsió de pluja.

## L'experiment

Tres models, els mateixos anys d'entrenament (des del 2001), les mateixes variables i el
mateix procediment (LightGBM + Ridge amb selecció de fonts, igual que la referència). Només
canvien les entrades:

| Model | Pluja futura en l'entrenament | Pluja futura en el test | Què mesura |
|---|---|---|---|
| **Sense pluja** | – | – | el model publicat |
| **Amb pluja** | pluja observada amb un error de tipus previsió | la **previsió real tal com es va emetre** | què aporta una previsió real (**el resultat principal**) |
| Amb pluja, entrada observada | el mateix model | pluja observada | quant es perd per l'error de la previsió |
| Oracle | pluja observada | pluja observada | el màxim que podria aportar una previsió (cota superior) |
| Entrenat net, entrada prevista | pluja observada | la previsió real | l'altra manera d'entrenar el model amb pluja |

Els números clau són la **diferència amb pluja − sense pluja** a cada horitzó, amb un
interval bootstrap per blocs del 95 % (blocs = mesos) i el test de Diebold–Mariano, la
**part del guany de l'oracle** que recupera la previsió real, i l'**anticipació de l'avís**
a cada episodi de crescuda.

![Demostració sintètica: qualitat per horitzó](docs/figures/demo_skill_by_horizon.png)

*Conca sintètica (`llobregat-nwp demo`), només com a il·lustració: les crescudes s'hi
construeixen a partir de la pluja futura, de manera que el guany és més gran del que serà
al riu.*

## Previsions de pluja

D'[Open-Meteo](https://open-meteo.com) (gratuït per a ús no comercial, sense clau, dades
CC BY 4.0), llegides en 3–4 punts per subconca i fent-ne la mitjana:

| Model | Resolució | Execucions | Arxiu tal com es va emetre | Arxiu enganxat | Paper |
|---|---|---|---|---|---|
| ECMWF IFS HRES | 9 km | 00 i 12 UTC (les úniques arxivades tal com es van emetre) | des del març del 2024 | des del 2018 | **principal**: cobreix tot el hold-out amb previsions reals |
| Météo-France AROME France HD | 1,5 km | cada 3 h | des de l'abril del 2026 | des del novembre del 2022 | segon experiment: tempestes convectives |

Dates segons la documentació d'Open-Meteo; `llobregat-nwp check-sources` les comprova i
verifica que cada subconca és dins del domini de cada model.

## Disseny

**Sense mirar el futur.** En el moment d'emissió *t*, el model només veu l'última execució
disponible a *t*: hora d'inicialització + latència ≤ *t* (7 h per a l'IFS, 3 h per a
l'AROME). No s'utilitza cap execució més antiga que la latència més dos cicles. De l'IFS
només hi ha arxivades tal com es van emetre les execucions de les 00 i les 12 UTC, així que
l'experiment (i el sistema en temps real, per coherència) fa servir només aquestes dues. Els tests
comproven que una execució posterior no pot canviar mai les variables d'un moment anterior.

**Execucions tal com es van emetre vs sèrie enganxada.** L'API Historical Forecast
d'Open-Meteo enganxa les primeres hores de cada execució en una sèrie contínua: és gairebé
una anàlisi, no una previsió a 12–24 h. Per tant:

- el **hold-out** només fa servir execucions tal com es van emetre; les files que no en
  tenen es treuen de tots els models;
- en els anys de validació creuada anteriors al març del 2024, la sèrie enganxada omple el
  buit i queda marcada (`quality = stitched`); totes les taules es donen també només per a
  les files amb previsió real;
- la sèrie enganxada serveix per ajustar la **correcció del biaix** (un factor per subconca,
  total previst → total dels pluviòmetres, amb els anys d'entrenament de cada fold).

**Entrenar amb una previsió que encara no existia.** Les previsions tal com es van emetre
només comencen el 2024, però el model sense pluja aprèn del 2001–2023. Per mantenir
idèntics els anys d'entrenament (i que l'única diferència entre models sigui la pluja
futura), el model amb pluja aprèn de la **pluja observada amb un error de tipus previsió**:
els pluviòmetres se suavitzen, tot el futur de cada moment d'emissió es desplaça amb un
error de temps aleatori i cada subconca es multiplica per un factor d'amplitud aleatori.
Els tres paràmetres de l'error s'estimen amb `calibrate-error`, fent que s'equivoquin com
les execucions reals de l'IFS respecte dels pluviòmetres de març a setembre del 2024, abans
del hold-out (el codi rebutja una finestra que hi arribi). A `configs/nwp.yaml` es poden
triar dues alternatives: `obs` (sense error) i `nwp` (les previsions enganxades, només des
del 2018).

**Variables.** Per a cada subconca amb pluviòmetres (alt Llobregat, Cardener, Anoia, baix
Llobregat), la pluja prevista a (t, t + w] per a w = 1, 3, 6, 12 i 24 h, el mateix per a
tota la conca, i la pluja màxima de 30 min de la conca. Un model per a l'horitzó h fa servir
finestres fins a h: la pluja posterior a t + h no pot canviar el cabal a t + h. La pluja
futura passa per la mateixa selecció de fonts que la resta (amb els anys de validació
interna): on no ajuda, es treu del LightGBM i del Ridge i el model torna a ser el de sense
pluja. El resum diu en quants folds s'ha mantingut a cada horitzó.

**Detalls de l'avaluació.** Un episodi d'avís comença quan el cabal supera el llindar
després d'estar-hi almenys 24 h per sota (si torna a pujar després d'una baixada curta, és
el mateix episodi). El bootstrap fa servir blocs mensuals per a tot el registre i setmanals
per al subconjunt amb previsions reals, que només abasta uns mesos. A la validació creuada,
les files amb previsió real (març–setembre 2024) són també la finestra on es calibra
l'error, i per tant no són independents; el resum ho indica.

**Validació creuada, primera execució (desembre 2026).** Amb la pluja futura sempre
inclosa, el model amb pluja millorava a +12 h i +24 h (ΔNSE +0,04 i +0,09; error en cabals
alts −7 i −12 m³/s), però empitjorava a +3 h. L'error calibrat va quedar al límit de la
graella (error de temps de 6 h): les execucions de l'IFS de les 00/12 UTC, usades 7–19 h
després d'iniciar-se, gairebé no encerten la pluja de les 3–6 h següents a la conca. D'aquí
la selecció de la pluja futura i la graella de calibratge més àmplia (temps i suavitzat
fins a 12 h).

## Diferències respecte del TFG i de la referència

- El TFG ja tenia un experiment oracle (pluja futura perfecta a +1…+6 h), que indicava que
  la pluja futura millorava l'error en els pics. Aquí es repeteix l'oracle com a cota
  superior, però el resultat principal és amb **previsions reals**, fins a +24 h.
- Respecte de llobregat-flood-forecasting: mateix dataset, mateixos folds, mateix hold-out
  i mateix model; només s'hi afegeix la pluja prevista.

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
uv run llobregat-nwp calibrate-error
uv run llobregat-nwp run --set cv
uv run llobregat-nwp evaluate --set cv
uv run llobregat-nwp figures --set cv
uv run llobregat-nwp run --set holdout                        # una vegada; després queda bloquejat
uv run llobregat-nwp evaluate --set holdout
```

O bé `scripts/run_all.sh` (`scripts\run_all.bat` a Windows). Open-Meteo compta una petició
de n punts com unes n crides, i la versió gratuïta en permet 10.000 al dia i 5.000 per hora.
Amb 16 punts per execució (4 subconques) són unes 600 execucions al dia, així que les ~2.000
execucions de l'IFS des del març del 2024 triguen 3–4 dies. La descàrrega s'espaia per no
passar el límit horari, s'atura neta en arribar al diari i continua on era quan es torna a
llançar; les execucions que Open-Meteo diu que no existeixen es recorden i no es tornen a
demanar.

## Limitacions (conegudes abans dels resultats)

- Només hi ha uns 2,5 anys de previsions tal com es van emetre; el hold-out (2 anys) és
  l'única prova del tot honesta, i és curt per a crescudes rares.
- L'IFS a 9 km no resol les cèl·lules convectives; l'AROME HD (1,5 km) només està arxivat
  tal com es va emetre des de l'abril del 2026, així que només es pot avaluar en una part
  del hold-out.
- L'error de tipus previsió és un model simple (un error de temps i un d'amplitud per
  moment d'emissió). Si la previsió real s'equivoca d'una altra manera, el model amb pluja
  s'hi pot refiar massa o massa poc; la fila «entrada observada» mostra la mida d'aquest
  efecte.
- Només predicció puntual: els intervals i el preavís de la referència encara no es
  recalculen amb pluja.

## Dades i crèdits

Codi: MIT. Previsions: [Open-Meteo](https://open-meteo.com) (CC BY 4.0), a partir de
l'ECMWF i Météo-France. Cabals i pluviòmetres: [Agència Catalana de l'Aigua](https://aca.gencat.cat),
llegits a través del projecte de referència (no es redistribueixen aquí).

No és un sistema oficial d'avisos. Per a informació oficial, consulteu l'ACA i Protecció
Civil de Catalunya.
