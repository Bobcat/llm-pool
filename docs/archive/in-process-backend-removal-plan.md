# llm-pool zonder in-process backends

Verwijder per fase één adapter, de bijbehorende profielen en de specifieke tests. Bewaar alle modelbestanden tot de nieuwe pool in gebruik is en de controles zijn geslaagd. De verwachte besparing is **2.320–2.380 regels servicecode (21,0–21,5%)** en daarna maximaal **114,6 GB aan modelbestanden**.

De vier beheerde backends blijven beschikbaar (`llama_server`, `vllm_serve`, `trtllm_serve` en `sglang_serve`), evenals `openai_remote` en `anthropic_remote`. De `stub` blijft voor tests. Nieuwe backends voor CT2 of EXL3 en een bredere herbouw van de router vallen buiten dit plan.

## Fasen en controles

### 0. Leg de uitgangssituatie vast

Werk voor fase 1 t/m 4 in een aparte worktree. De productie-unit draait vanuit de primaire checkout en heeft `Restart=always`. Bij een storing zou systemd daar ook onvoltooide wijzigingen starten. Laat de productiecode, de actieve `config/local.json` en de modelbestanden tijdens de ontwikkeling ongemoeid.

Leg de revisie, beide configuraties, de actieve profielen en de testresultaten lokaal vast. Bewaar lokale instellingen afgeschermd buiten Git. Noteer welke modellen al vóór de migratie niet konden laden. Tijdens de eerste review ontbrak ExLlamaV3 in de projectomgeving.

Vergelijk na elke fase de basiscatalogus (`config/settings.json`) en de catalogus met lokale overrides. Gebruik voor de tweede controle een eigen kopie van `config/local.json`. Git neemt dit bestand niet mee naar de worktree. Verwijder bij elk vervallen profiel ook de lokale definitie of gedeeltelijke override. Zonder die stap blijven JoyCaption en Gemma EXL3 als onbruikbare profielen in de catalogus staan. Vergelijk voor de blijvende profielen de backend, modelpaden en alle velden die na die fase nog bestaan.

| Na fase | Basis | Met lokale overrides |
| --- | ---: | ---: |
| 0 · Nulmeting | 30 | 35 |
| 1 · CT2 | 29 | 34 |
| 2 · ExLlamaV3 | 29 | 33 |
| 3 · llama_cpp | 21 | 25 |
| 4 · vLLM | 19 | 22 |

Maak elke fase afzonderlijk testbaar. Werk de imports in `app/engine/__init__.py`, de registratie in `router.py`, de velden in `app/config.py` en `app/schemas.py`, de relevante delen van `common.py` en de documentatie bij. Draai na elke fase de tests. Noteer hoeveel tests zijn uitgevoerd, toegevoegd, verwijderd of overgeslagen. Gebruik voor alle proeven met echte modellen de isolatie uit fase 5.

### 1. Verwijder CT2 en de impliciete standaard

Verwijder `phi-4-ct2-int8` samen met `engine.backend: ct2` uit `config/settings.json`. Alleen Phi-4 erft die standaard. Verwijder `app/engine/ct2.py`, de CT2-instellingen en `tests/test_engine_ct2.py`. Behoud `device` zolang ExLlamaV3 het gebruikt.

Alleen CT2 gebruikt `beam_size` voor inferentie. Verwijder `decoding.beam_size` uit het aanvraagschema, `engine.decoding.beam_size` uit de configuratie en `beam_size` uit de interne parameters. Controleer bestaande clients en werk voorbeelden en tests bij. Test dat de API `decoding.beam_size` vóór het verwerken van de velden afwijst met HTTP 422. Anders zou Pydantic het na verwijdering stilzwijgend negeren. Laat overige aanvraagvelden ongemoeid.

Vervang CT2 in algemene routertests door de teststub of een gesimuleerde beheerde backend. Gebruik de stub voor de test waarin `target_inflight=4` effectief 1 blijft. Behoud dekking voor wachtrijen, replica’s, fouten en ontladen.

**Controle** — voeg een blijvende test toe die voor elk profiel in de basiscatalogus een expliciete backend anders dan `stub` eist. Controleer dit ook op de samengevoegde catalogus. Zonder expliciete backend kan een model met een pad anders de invoer als antwoord teruggeven.

### 2. Verwijder ExLlamaV3

Verwijder het lokale profiel voor Gemma 4 12B EXL3, `app/engine/exllamav3.py` en `tests/test_engine_exllamav3.py`. Schrap cachebits, GPU-verdeling, hun validatie en de code die ExLlama-geheugen vrijgeeft. Verwijder ook `device` uit het model en uit de overgebleven profielen en overrides, waaronder Inkling en Qwen4.

Stel vóór het verwijderen van de eerste laadoptie `extra="forbid"` in op `AdminLoadRequest`. Zo wijst de beheer-API ook onbekende opties van scripts en opgeslagen aanvragen af. Documenteer het verschil tussen een onbekend veld (HTTP 422) en een bekende optie voor een verkeerde backend (HTTP 400).

Valideer in `load_model` de laadopties met `_apply_load_override` binnen `_state_lock` vóór je de modelstatus wijzigt. Zet pas daarna de status op `loading`, wis `last_error` en sla `load_override` op. Vóór deze wijziging kon een model na HTTP 400 op `loading` blijven staan.

**Controle** — de beheer-API toont geen ExLlama-opties meer. Test dat `exllama_cache_size` op een ongeladen model HTTP 422 geeft en de laadfunctie niet aanroept. Herhaal dit met een geldige optie erbij en controleer dat het model ongeladen blijft. Controleer ook een geldige aanvraag en laden en ontladen zonder ExLlama-import.

Stuur via de beheer-API `llama_server_n_ctx` naar een ongeladen `vllm_serve`-testmodel. Verwacht HTTP 400 (`invalid_load_request`), de status `unloaded` en geen gestarte engine. Laad daarna hetzelfde model zonder opties. Controleer dat de testengine precies één keer start en de status `loaded` wordt.

### 3. Verwijder de ingebouwde llama.cpp-adapter

Verwijder de acht `llama_cpp`-profielen en hun lokale overrides, `app/engine/llama_cpp.py` en `tests/test_engine_llama_cpp.py`. Verwijder de GGUF-cacheopties en aanbevelingen van deze adapter. Behoud de gedeelde validatie voor flash attention van `llama_server`. Zet algemene API-tests over op een blijvende backend.

**Gevolg voor vertalen** — met de twee TranslateGemma-profielen verdwijnt de enige implementatie van `translategemma_template`. Dit plan faseert deze modus uit zonder vervanger. Verwijder `source_lang_code` en `target_lang_code` uit het llm-pool-aanvraagmodel. Test dat elk van beide velden afzonderlijk HTTP 422 oplevert voordat de pool een model aanroept. Een kale brontekst mag nooit ongemerkt als gewone chatvraag worden verwerkt.

Controleer vóór uitrol of Translation Services of LLM Workbench nog `translategemma` kiest. Test de standaardroute `generic` met vertaalinstructies. Zet actieve koppelingen eerst in overleg met de gebruikers over op een werkende vertaalroute. De uitgeschakelde tweede vertaalpassage in Workbench verwijst nog naar `google_gemma-4-E4B-it-Q5_K_M-gguf`. Kies een bestaand profiel voordat die functie weer aangaat.

**Controle** — test dat `gguf_n_ctx` nu HTTP 422 geeft zonder het model te laden. Test het beheerde GGUF-profiel met `llama_server`, inclusief contextinstelling, beeldinvoer en draftmodel. Bewaar alle bestanden van dat profiel.

### 4. Verwijder de ingebouwde vLLM-adapter en de laatste gedeelde code

Verwijder de twee ingebouwde Gemma-profielen en het lokale JoyCaption-profiel. Verwijder `app/engine/vllm.py`, `tests/test_engine_vllm.py` en `tests/smoke_vllm_qwen.py`. Behoud de `vllm_*`-opties voor `vllm_serve` en zet relevante tests in `tests/test_vllm_load_override.py` daarop over.

Verwijder `_native_stop_strings`, `_merge_stop_strings` en `_empty_cuda_allocator_cache`. Schrap in `_cleanup_runtime` de resterende opruimcode voor `tokenizer`. Behoud `runtime.close()` voor beheerde subprocessen. Werk `README.md` en `docs/runtime-admin-api.md` bij.

**Controle** — test laden, streaming, annuleren, tool calling, reasoning en ontladen via `vllm_serve`. Test beeldinvoer met een synthetische pagina voor MinerU en PaddleOCR. Controleer dat de pool zelf geen lokaal inferentiepakket meer hoeft te importeren.

### 5. Test de nieuwe pool en neem hem in gebruik

#### Afzonderlijke testinstantie

Gebruik de worktree en een vrije poort op `127.0.0.1`. Een ander poortnummer is op zichzelf onvoldoende. **Gebruik voor de testinstantie nooit `restart-llm-pool.sh` of `stop-llm-pool.sh`.** Het eerste script kan de productie-unit herstarten. Het tweede kan alle `VLLM::EngineCore`-processen op de host stoppen.

1. Zet `LLM_POOL_SETTINGS_PATH` expliciet op de kandidaatversie van `settings.json` en `LLM_POOL_LOCAL_SETTINGS_PATH` op een afgeschermde testkopie van de bijgewerkte lokale overrides. Controleer of beide bestanden bestaan.
2. Voer de controles vanuit de worktree uit met `python -c` of `python -m`. Gebruik dezelfde interpreter en omgevingsvariabelen als voor Uvicorn. Controleer met `Path.resolve()` of `app.__file__` en `app.config.__file__` naar `app/__init__.py` en `app/config.py` in deze worktree wijzen. Een editable install kan naar de productiecode verwijzen.
3. Controleer met `load_settings()` de verwachte profielen en opstartkeuzes. Geef daarna in de testkopie **elk** samengevoegd profiel `enabled: false`, ook profielen die alleen in het basisbestand staan. Lees de instellingen opnieuw in vóór je `app.main` importeert. Ga alleen door als alle verwachte profielen aanwezig zijn en er nul zijn ingeschakeld. Bij een ontbrekend lokaal bestand kan de lader ongemerkt alleen de basisprofielen teruggeven.
4. Start Uvicorn rechtstreeks vanuit de worktree met de gekozen interpreter, één worker en de vrije lokale poort. Bewaar de PID van dit proces. Controleer via de eigen `GET /v1/admin/models` dat alle 22 profielen na fase 4 aanwezig en ongeladen zijn. Gebruik voor eerdere fasen de aantallen uit fase 0.
5. Gebruik simulaties voor externe providers. Test lokale modellen één voor één en alleen bij voldoende vrije VRAM. Gebruik ook voor de modelservers vrije poorten op loopback. Ontlaad elk testmodel via de testinstantie voordat het volgende start. Laat productiemodellen ongemoeid.
6. Stop de testinstantie met `SIGTERM` op de eigen PID nadat je proces en werkmap hebt gecontroleerd. Wacht tot de bijbehorende subprocessen afsluiten. Controleer dat de productie-unit en de eerder geladen modellen ongewijzigd zijn.

#### Ingebruikname en herstel

Wacht op goedkeuring voor de uitrol en op een vrije pool. Bewaar vlak vóór de wissel de actuele productierevisie, de systemd-unit en beide configuraties opnieuw. Controleer de primaire checkout met `git status --short`. Bewaar lokale wijzigingen, inclusief nieuwe bronbestanden, afgeschermd buiten de checkout. Los overlap met de uitrol op vóór de wissel. Verwerk tussentijdse lokale wijzigingen in de kandidaatconfiguratie. Herhaal de cataloguscontrole met de bedoelde productie-instellingen. Zet de testkopie met uitgeschakelde profielen nooit in productie.

Stop de productie-unit via systemd voordat je code en configuraties samen vervangt. Voer bij een gewijzigde unit, ook bij alleen een andere omschrijving, `systemctl --user daemon-reload` uit en start de unit weer. Een settings-reload leest gewijzigde Python-code niet in.

**Controle** — vergelijk de 22 profielen en hun laadstatus met de verwachte productieconfiguratie. Test een volledige toollus vanuit OmniChat en een generieke vertaling. Herstel bij fouten de zojuist bewaarde code, unit en beide configuraties. Herlaad systemd bij een unitwijziging en controleer de herstart. Bewaar na acceptatie de werkende versie met 22 profielen als herstelpunt voor fase 7.

### 6. Geef schijfruimte vrij na afzonderlijk akkoord

Controleer per pad of een ander profiel, een andere worktree, een project of een actief proces het bestand nog gebruikt. Leg voor elk checkpoint het oorspronkelijke pad, de bron en een vaste revisie of een checksum vast. Controleer of de bron nog toegankelijk is of een bruikbare reservekopie bestaat. Bewaar bestanden bij twijfel over gebruik of herstelbaarheid.

De elf kandidaten zijn acht GGUF-modellen (80,1 GB), Phi-4 CT2 (9,1 GB), Gemma EXL3 (8,4 GB) en JoyCaption (17,0 GB). JoyCaption staat buiten de gewone modelmap. Zonder JoyCaption is de besparing **97,6 GB**. De twee gedeelde Gemma NVFP4-checkpoints van NVIDIA en Red Hat blijven staan (35,3 GB samen).

Verwijder na akkoord alleen de bevestigde bestanden en meet de vrije ruimte opnieuw. **Volledig herstel na verwijdering** vereist dat je eerst de ontbrekende gewichten terugzet en verifieert. Is de oude `.venv` in fase 7 verwijderd, herstel die dan op het oorspronkelijke pad met de vastgelegde pakketversies en de gearchiveerde lokale builds. Herstel daarna de oude code, unit en configuraties met de oorspronkelijke profielen. Voer bij herstel van de unit `systemctl --user daemon-reload` uit vóór de herstart. Controleer daarna de interpreter en de profielen.

### 7. Verklein de Python-omgeving van llm-pool

Controleer de basiscatalogus afzonderlijk en daarna de samengevoegde instellingen. Maak de volgende vijf profielen onafhankelijk van de projectomgeving.

- Geef zowel Red Hat Gemma als NVIDIA Gemma 26B een geteste vLLM-runtime buiten `.venv`. Pas `vllm_serve_binary` en `vllm_serve_library_path` samen aan. De lokale override van `gemma-4-26b-a4b-it-nvidia-nvfp4-vllm-serve` maskeert de verwijzing in het basisbestand.
- Geef `llama_server` via `llama_server_library_path` toegang tot de juiste CUDA-bibliotheken buiten de projectomgeving.
- Verwijder `.venv/bin` uit de `PATH` van MinerU en PaddleOCR zodra hun eigen runtime alle benodigde programma’s levert.

Bouw naast de bestaande `.venv` een schone serviceomgeving met de afhankelijkheden uit `pyproject.toml`. Test het opstarten zonder PyTorch, vLLM, CTranslate2, `llama-cpp-python`, ExLlamaV3 en Transformers. Gebruik voor de tests een aparte omgeving met dezelfde servicepakketten plus de HTTP-client die de geïnstalleerde Starlette-versie voor `TestClient` vereist (`httpx2` of `httpx`). Vergelijk de aantallen met de geaccepteerde tests na fase 4. De eerste review telde vóór de migratie 349 tests, waarvan 42 API-tests. Noteer na fase 4 de dan verwachte aantallen voor de hele suite en de API-tests afzonderlijk. Onderzoek onverklaarde verschillen en los importfouten op voordat je doorgaat.

**Controle** — test de vijf profielen volgens de isolatieregels van fase 5. Test beide Gemma-profielen ook met de basisconfiguratie en een testbestand dat uitsluitend `enabled: false` voor alle basisprofielen instelt. Verwacht in die proef 19 profielen. Controleer per profiel laden, een representatieve aanvraag en ontladen.

Stel de nieuwe interpreter in voor `ExecStart` in `deploy/systemd/llm-pool.service`. Exporteer bij een handmatige productiestart `LLM_POOL_PYTHON` in de shell vóór je `restart-llm-pool.sh` aanroept. Het script kiest de interpreter (standaard `.venv/bin/python`) en leest pas daarna het omgevingsbestand van de service. Voer bij een gewijzigde unit vóór de herstart `systemctl --user daemon-reload` uit. Controleer na de herstart de werkelijk gebruikte interpreter en de 22 profielen.

**Herstel** — bewaar de vorige omgeving en het geaccepteerde herstelpunt uit fase 5. Herstel bij fouten die omgeving, code, unit en configuraties met 22 profielen. Behoud latere, onafhankelijke lokale wijzigingen. Voer opnieuw `systemctl --user daemon-reload` uit bij herstel van de unit en controleer de herstart.

Leg vóór verwijdering van de oude `.venv` de Python-versie, alle geïnstalleerde pakketversies en de bronnen van de gebruikte wheels vast. Bewaar dit overzicht afgeschermd buiten Git, zonder inloggegevens. `pyproject.toml` vermeldt niet alle afhankelijkheden van de oude adapters.

Archiveer ook lokaal gebouwde pakketten, inclusief de native bibliotheken en de bijbehorende `.dist-info`-mappen. De bronmap van `llama-cpp-python` 0.3.20 is verdwenen. Het versienummer alleen identificeert de geïnstalleerde CUDA-build niet. Bewaar het archief afgeschermd buiten Git. Test het herstel in een aparte omgeving en controleer of `llama_cpp` daar de gearchiveerde CUDA-bibliotheken laadt. Verwijder de oude omgeving pas na geslaagd herstel en akkoord.

De huidige `.venv` beslaat 9,5 GB. Trek de ruimte voor de nieuwe omgeving, extra runtimes en het herstelarchief af van de vrijgekomen ruimte. Deze nettowinst valt buiten de 114,6 GB aan modelbestanden.

## LOC per fase

Volg de [telregels van OmniChat](https://github.com/Bobcat/omni-chat/blob/24eb44e252768ad6f69d624e258734be299299d0/docs/chat-inspector.md#lines-of-code-by-phase). Het productietotaal omvat de door Git gevolgde Python-code in `app/`. Sla lege regels, regels met alleen commentaar, gegenereerde code en meegeleverde code van derden over. Een regel met code en commentaar telt één keer. Tel `tests/` op dezelfde manier en rapporteer die regels apart.

### Geschatte verandering

Elke kolom geeft de nettoverandering ten opzichte van de vorige fase. Houd de schattingen vast zodra de uitvoering begint.

| Fase | Service Δ | Tests Δ |
| --- | ---: | ---: |
| 0 · Nulmeting | 0 | 0 |
| 1 · CT2 | −360 tot −345 | −325 tot −265 |
| 2 · ExLlamaV3 | −510 tot −495 | −365 tot −310 |
| 3 · llama_cpp | −760 tot −745 | −1.025 tot −925 |
| 4 · vLLM en gedeelde code | −750 tot −735 | −455 tot −410 |
| 5 · Ingebruikname | 0 | 0 |
| 6 · Modelbestanden | 0 | 0 |
| 7 · Python-omgeving | 0 | 0 |
| **Totaal** | **−2.380 tot −2.320** | **−2.170 tot −1.910** |

De vier adapters beslaan 1.800 regels servicecode. Hun eigen tests en de vLLM-smoketest beslaan 1.486 regels testcode. Voor de rest zijn de vervallende blokken in gedeelde bestanden geteld, inclusief `beam_size` en de twee taalvelden. De raming houdt rekening met de nieuwe validatie en regressietests. Gedeelde functies tellen pas mee zodra de laatste gebruiker verdwijnt. De geschatte afname van de testcode (16,1–18,3%) hangt vooral af van het hergebruik van router- en API-tests.

In een simulatie met de bestaande configuratielader bleven de instellingen van de resterende profielen per fase gelijk op de behouden velden. De samengevoegde testcatalogus na fase 4 bevatte 22 profielen met nul automatische starts. De controles met draaiende modellen volgen tijdens de uitvoering.

### Gemeten totalen

Houd de uitgangsmeting vast. Voer vanuit de hoofdmap van de repository beide tellingen uit op de beoordeelde commit. Vervang `rev` per fase door de hash van die commit. De uitgangsversie bevat in deze mappen geen gegenereerde Python-code of code van derden. Sluit zulke bestanden uit als ze er later bij komen.

```sh
rev=6fdf6b50027058ba7e8576867817179e1bde577f
patroon='^[[:space:]]*[^#[:space:]]'
git grep -hE "$patroon" "$rev" -- 'app/*.py' | wc -l
git grep -hE "$patroon" "$rev" -- 'tests/*.py' | wc -l
```

Vul na goedkeuring van een fase de nieuwe totalen in met de nettoverandering sinds de vorige meting tussen haakjes. Gebruik een minteken voor afname, een plusteken voor groei en `(0)` bij een ongewijzigd aantal. Laat open fasen leeg. Link de beoordeelde commits, inclusief reviewcorrecties. Noteer wijzigingen buiten de migratie apart zodat ze de vergelijking met de schatting niet vertekenen.

| Fase | Service LOC (Δ) | Tests LOC (Δ) | Commits |
| --- | ---: | ---: | --- |
| Uitgangsmeting | 11.063 | 11.889 | [`6fdf6b5`](https://github.com/Bobcat/llm-pool/commit/6fdf6b50027058ba7e8576867817179e1bde577f) |
| 0 · Nulmeting | 11.063 (0) | 11.889 (0) | [`579b9d0`](https://github.com/Bobcat/llm-pool/commit/579b9d0b9ab88659e32c83cf83f119816a7786ee) |
| 1 · CT2 | 10.691 (−372) | 11.484 (−405) | [`1775611`](https://github.com/Bobcat/llm-pool/commit/177561106f4715c8b07ae85834e6a3a8bbb691b2) |
| 2 · ExLlamaV3 | 10.178 (−513) | 11.114 (−370) | [`b10361d`](https://github.com/Bobcat/llm-pool/commit/b10361d836da76d4c997dd09a08e75a183d5ead2) |
| 3 · llama_cpp | 9.410 (−768) | 10.033 (−1.081) | [`0ebb211`](https://github.com/Bobcat/llm-pool/commit/0ebb211dcc3091def11d1bbbd961a06b96285fa6) |
| 4 · vLLM en gedeelde code | 8.684 (−726) | 9.581 (−452) | [`419894a`](https://github.com/Bobcat/llm-pool/commit/419894aa5f19d5f2cbb0ec99fd44f41224907ad1) |
| 5 · Ingebruikname | 8.688 (+4) | 9.617 (+36) | [`310e4aa`](https://github.com/Bobcat/llm-pool/commit/310e4aa954aabc25dfddd1623b6e76dbc57e1e12) met de wijziging uit [`05370cd`](https://github.com/Bobcat/llm-pool/commit/05370cd1d4ad629b9350ad4591ab7ea9869a69cd) |
| 6 · Modelbestanden | 8.688 (0) | 9.617 (0) | Dezelfde code als fase 5 |
| 7 · Python-omgeving | 8.688 (0) | 9.617 (0) | Dezelfde code als fase 5 |

**Fase 0.** Op `958b2bd` slaagden alle 349 tests, waaronder 42 API-tests. Er zijn geen tests overgeslagen. De basiscatalogus bevatte 30 profielen en de samengevoegde catalogus 35. Alleen `phi-4-ct2-int8` erfde de standaardbackend. De lokale configuratie bevatte geen override voor dat profiel. De meting omvat geen laadproeven met echte modellen.

**Fase 1.** Alle 343 tests slaagden, waaronder 44 API-tests. Negen CT2-tests vervielen en er kwamen drie regressietests bij. Geen enkele test is overgeslagen. Ook met CT2-imports geblokkeerd slaagde de suite zonder importpogingen. De catalogi bevatten nu 29 en 34 profielen. Alle behouden velden van de overige profielen zijn ongewijzigd.

De service kromp 12 regels meer dan de bovengrens van de raming. Naast de adapter (288 regels) verdwenen netto 84 regels uit de overige servicecode, waaronder de verwerking van `beam_size`. De routertests krompen met 103 regels doordat ze de bestaande stub konden gebruiken. Dat verklaart het grootste deel van de extra besparing op testcode.

**Fase 2.** Alle 336 tests slaagden, waaronder 45 API-tests. Acht ExLlamaV3-tests vervielen en er kwam één API-test bij. Geen enkele test is overgeslagen. Ook met CT2 en ExLlamaV3 geblokkeerd slaagde de suite zonder importpogingen. De regressietest reproduceerde de vastgelopen laadstatus op `1775611`. Na de correctie blijft het model na HTTP 400 ongeladen en start de volgende geldige aanvraag precies één runtime.

De basiscatalogus telt nog steeds 29 profielen. In de afgeschermde testkopie van de lokale overrides verviel alleen het EXL3-profiel. De overige 33 profielen behielden hun volgorde en alle resterende instellingen. Pas bij de uitrol in fase 5 dezelfde verwijderingen toe op de dan actuele lokale configuratie.

De service kromp 3 regels meer dan de bovengrens van de raming en de tests 5 regels meer. De opruimcode voor `generator`, `cache`, `model`, `job_class` en `sampler_class` verviel al in fase 2 omdat alleen ExLlamaV3 deze attributen gebruikte.

**Fase 3.** Alle 310 tests slaagden, waaronder 46 API-tests. Er vervielen 28 tests en er kwamen twee bij. Eén test voor gesprekken met meerdere beurten verhuisde naar `llama_server`. Geen enkele test is overgeslagen. Ook met CT2, ExLlamaV3 en `llama_cpp` geblokkeerd slaagde de suite zonder importpogingen.

De basiscatalogus telt 21 profielen en de samengevoegde testcatalogus 25. Alle resterende instellingen en de volgorde bleven gelijk. Verwijder bij de uitrol ook de lokale overrides voor `google_gemma-4-E4B-it-Q8_0-gguf` en `translategemma-12b-it-q5-k-m-gguf`. De eerste schakelde automatisch laden in. In de testkopie bleven drie profielen ingeschakeld. Voor de API-proef zijn alle 25 profielen in een aparte kopie uitgeschakeld.

TranslateGemma is buiten gebruik. De API wees elk oud taalveld af met HTTP 422 en gaf gewone vertaalinstructies door aan de stub. Het beheerde GGUF-profiel behield het beeldprojectie- en draftmodel bij een gesimuleerde laadproef met 8.192 tokens. De proef met echte modellen volgt in fase 5.

De service kromp 8 regels meer dan de bovengrens van de raming. De opruimcode voor `llm` verviel al in deze fase. De tests krompen 56 regels meer dan geraamd. De API-test voor laadopties gebruikt nu de router met twee gesimuleerde runtimes. Daardoor kon de handgeschreven beheerrespons vervallen.

**Fase 4.** Alle 289 tests slaagden, waaronder 46 API-tests. Er vervielen 19 adaptertests. Twee tests voor laadopties zijn samengevoegd met de bestaande tests voor `vllm_serve`. De test voor de denkmodi van Gemma 4 gebruikt nu ook die backend. Er zijn geen tests toegevoegd of overgeslagen. De losse Qwen-smoketest viel buiten de unittest-telling.

Ook met de vier verwijderde adapters en lokale inferentiepakketten zoals vLLM, PyTorch en Transformers geblokkeerd slaagde de suite zonder importpogingen. De tests dekken laden, streaming, annuleren, toolaanroepen, reasoning en ontladen. Bij een aparte API-proef gaven de MinerU- en PaddleOCR-profielen een synthetische pagina, tekst en een stopwaarde door aan een gesimuleerde server. De proef meet geen OCR-kwaliteit.

De basiscatalogus telt 19 profielen. De samengevoegde testcatalogus telt 22, waarvan drie ingeschakeld vóór de geïsoleerde API-proef. De volgorde, instellingen en beheergegevens van alle behouden profielen bleven gelijk. Verwijder bij de uitrol ook de lokale override voor `gemma-4-26b-a4b-it-nvidia-nvfp4-vllm` en het lokale profiel `llama-joycaption-beta-one-hf-llava`.

De service kromp in deze fase 9 regels minder dan de kleinste geraamde afname. Een deel van de gedeelde opruimcode verviel al in fase 2 en 3. De afname van de testcode valt binnen de raming.

**Totaal na fase 4.** De service kromp met 2.379 regels (21,5%) en de tests met 2.308 regels (19,4%). De afname van de servicecode valt binnen de oorspronkelijke raming. De tests krompen 138 regels meer dan de grootste geraamde afname, vooral door hergebruik van de stub en de beheerde adapters in router- en API-tests.

**Fase 5 · 28 december 2026.** De productieversie combineert de goedgekeurde versie van [PR #22](https://github.com/Bobcat/llm-pool/pull/22) met de wijziging voor `tool_choice` uit [PR #18](https://github.com/Bobcat/llm-pool/pull/18). De tabel telt de code die daadwerkelijk draait. De vier extra serviceregels en 36 extra testregels komen volledig uit #18. De ingebruikname zelf voegde geen Python-code toe. Ten opzichte van de vorige productieversie scheelt de migratie nog steeds 2.379 serviceregels en 2.308 testregels.

De combinatie doorstond alle 290 tests, waarvan 46 API-tests. Er zijn geen tests overgeslagen en er waren geen importpogingen voor lokale inferentiepakketten. De praktijktests draaiden na de wissel op de productiepoort. Van de 22 profielen startten er drie automatisch. Na het laden van Glimmer 1.5 en MinerU waren dezelfde vijf modellen beschikbaar als vóór de wissel, met dezelfde replica’s en laadopties.

OmniChat voltooide met lokale Gemma een toollus en sloot de tools voor het eindantwoord. Translation Services vertaalde een Engelse zin naar het Nederlands via `generic`. Na het afbreken van een stream kwam de capaciteit vrij en slaagde de volgende aanvraag. Het beheerde GGUF-profiel met 8.192 contexttokens en draftmodel, PaddleOCR en MinerU lazen alle drie de regels van een synthetische pagina correct. Er is geen externe provider aangeroepen.

**Fase 6 · 28 december 2026.** De vrije ruimte steeg van 591,12 naar 705,69 GB. De gemeten toename was 114.577.702.912 bytes (114,58 GB of 106,71 GiB). De elf verwijderde checkpoints waren de acht GGUF-modellen, Phi-4 CT2, Gemma EXL3 en JoyCaption. Voor de 47 bijbehorende bestanden zijn het oorspronkelijke pad, de bereikbare bronrevisie en de SHA-256-checksum lokaal vastgelegd en gecontroleerd.

De gedeelde NVIDIA- en Red Hat-checkpoints en het beheerde GGUF-profiel zijn behouden. De pool bleef draaien met 22 profielen en dezelfde vijf geladen modellen. Alle 43 gecontroleerde absolute paden bestonden nog. Gemma, MinerU en Glimmer 1.5 beantwoordden na afloop lokale testaanvragen.

De gedeelde caches zijn alleen onderzocht. Volgens de proefcontrole van Hugging Face zou het opruimen van ongebruikte revisies slechts 15,7 kB vrijmaken. Er waren geen onvolledige downloads. De map `~/.cache/llm-pool` bevat runtimes waar de productieconfiguratie naar verwijst. De Python-omgeving bleef ongewijzigd.

**Fase 7 · 28 december 2026.** De productiepool draait met Python 3.12.3 uit `~/.local/share/llm-pool/service-venv`. De 14 servicepakketten besloegen na installatie 14,18 MB. Na de eerste start nam de omgeving inclusief Python-bytecode 18,93 MB in. De modelservers gebruiken hun eigen bestaande runtimes. Er is geen extra GPU-runtime geïnstalleerd.

Beide Gemma 26B-basisprofielen gebruiken vLLM 0.35.0 met CUDA 13.2 en Marlin. Het GGUF-profiel gebruikt de CUDA 13-bibliotheken uit de bestaande vLLM 0.25-omgeving. MinerU en PaddleOCR hebben de oude projectomgeving niet meer in hun zoekpad. In beide testcatalogi stond automatisch laden uit. Red Hat en NVIDIA Gemma laadden, lazen de testpagina en ontlaadden met zowel de 19 basisprofielen als de 22 samengevoegde profielen. In de tweede catalogus slaagden ook GGUF met draftmodel en 8.192 contexttokens, MinerU en PaddleOCR.

De eerste proef met Red Hat Gemma op vLLM 0.25.1 startte 16 CUDA-compilers tegelijk. Die gebruikten samen tot 49,9 GiB RAM. Tussen 12.59 en 13.02 uur raakte ook de swap vol en beëindigde de kernel processen van Chromium, ASR, TTS, beide vertaaldiensten en PipeWire. De getroffen diensten startten automatisch opnieuw. De netwerklog bevatte geen wifi-onderbreking.

De unit en beide Gemma-basisprofielen geven Ninja nu standaard drie gelijktijdige bouwtaken, NVCC één thread per taak en TorchInductor twee compilatiethreads. Expliciete profielinstellingen gaan voor. De herproeven draaiden per model met een gezamenlijke grens van 16 GiB RAM, nul swap en drie CPU-kernen. De hoogste gemeten piek was 13,0 GiB inclusief bestandscache. Er trad geen nieuw geheugentekort op. De RAM- en CPU-grenzen golden alleen voor de proef.

De aparte testomgeving met `httpx` doorstond alle 289 tests van fase 4 en alle 290 tests van de productieversie, telkens met 46 API-tests. Er waren geen overgeslagen tests en geen importpogingen voor lokale inferentiepakketten. De nieuwe unit startte met de verwachte drie profielen. Na het laden van Glimmer 1.5 en MinerU waren dezelfde vijf profielen actief met dezelfde replica’s en laadopties. De productie-unit piekte bij deze start op 42,75 GiB inclusief bestandscache. Bij de controle na het laden bestond circa 14,8 GiB uit anoniem geheugen en 27,0 GiB uit bestandsgeheugen. Het swapgebruik van de unit bleef nul.

Bij NVIDIA Gemma met ingeschakelde denkmodus leidde een limiet van 160 uitvoertokens tot HTTP 502 omdat de modelserver geen antwoordtekst leverde. Met een ruimere limiet gebruikte dezelfde proef 180 tokens, waarvan 156 voor reasoning. Zonder denkmodus volstonden 22 tokens. De foutafhandeling van de pool is in deze fase niet gewijzigd.

Van alle 193 oude Python-distributies zijn de versies vastgelegd. Voor 182 zijn de wheel-URL en SHA-256 bewaard. Van de overige elf zijn de geïnstalleerde bestanden en metadata gearchiveerd, inclusief de eigen CUDA-build van `llama-cpp-python` 0.3.20. Alle bestanden in het archief zijn op inhoud gecontroleerd. De herstelproef laadde de gearchiveerde `libllama` en `libggml-cuda` in een aparte omgeving en bevestigde GPU-ondersteuning. De overige 182 wheels zijn niet allemaal opnieuw geïnstalleerd.

Na akkoord is de oude omgeving van 9.499.787.264 bytes verwijderd. De vrije ruimte steeg tijdens het verwijderen met 9.499.779.072 bytes. Na aftrek van de nieuwe serviceomgeving en 432,76 MB aan bewaarde herstel- en meetgegevens, waaronder het archief van 430,12 MB, bedraagt de **netto besparing 9,05 GB**. Deze berekening telt gedeelde compilatiecaches niet mee. De tijdelijke test- en herstelomgevingen zijn verwijderd. Na verwijdering slaagden de modelaanvragen, de OmniChat-toollus en de vertaling via Translation Services opnieuw.

Tijdens de migratie draaide de pool vanuit de worktree `llm-pool-managed`. De unit in `main` start de pool vanuit de primaire checkout. Laat beide systemd-koppelingen, inclusief die in `default.target.wants`, verwijzen naar `deploy/systemd/llm-pool.service` in die checkout. Verwijder alleen de tijdelijke override `80-managed-backends.conf`. Behoud de geheugeninstellingen en `config/local.json`. Voer `systemctl --user daemon-reload` uit en controleer na de herstart de werkmap, de interpreter, alle 22 profielen en de vijf geladen modellen.
