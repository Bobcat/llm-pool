# llm-pool zonder in-process backends

Verwijder per fase één adapter, de bijbehorende profielen en de specifieke tests. Bewaar alle modelbestanden tot de nieuwe pool in gebruik is en de controles zijn geslaagd. De verwachte besparing is **4.960–5.120 Python-regels** en daarna maximaal **114,6 GB aan modelbestanden**.

De vier beheerde backends blijven beschikbaar (`llama_server`, `vllm_serve`, `trtllm_serve` en `sglang_serve`), evenals `openai_remote` en `anthropic_remote`. De `stub` blijft voor tests. Nieuwe backends voor CT2 of EXL3 en een bredere herbouw van de router vallen buiten dit plan.

## Fasen en controles

### 0. Leg de uitgangssituatie vast

Bewaar de huidige codeversie en de lokale configuratie op de eigen machine. Leg de 35 profielen uit `config/settings.json` en `config/local.json` vast met hun effectieve backend, modelpad en laadopties. Draai de bestaande tests als nulmeting en noteer eventuele bestaande fouten of overgeslagen tests.

Voer fase 1 t/m 4 uit in afzonderlijk testbare wijzigingen. Pas per adapter ook de imports in `app/engine/__init__.py`, de registratie in `router.py`, de velden in `app/config.py` en `app/schemas.py`, de relevante delen van `common.py` en de bijbehorende documentatie aan. Controleer na iedere fase de basisconfiguratie én de samengevoegde catalogus. Vergelijk alle overgebleven profielen met de nulmeting en draai de tests opnieuw.

### 1. Verwijder CT2 en de impliciete standaard

Verwijder het profiel `phi-4-ct2-int8` samen met `engine.backend: ct2` uit `config/settings.json`. Phi-4 is het enige model dat die standaard erft. Verwijder `app/engine/ct2.py`, de CT2-specifieke instellingen en `tests/test_engine_ct2.py`. Behoud `device` zolang ExLlamaV3 het gebruikt.

Vervang CT2 in algemene routertests door de bestaande teststub of een gesimuleerde beheerde backend. Behoud dekking voor wachtrijen, replica’s, fouten en ontladen. **Controle** — alle 34 resterende profielen hebben een expliciete backend. Geen productieprofiel valt terug op `stub`.

### 2. Verwijder ExLlamaV3

Verwijder het lokale profiel voor Gemma 4 12B EXL3, `app/engine/exllamav3.py` en `tests/test_engine_exllamav3.py`. Schrap de opties voor cachebits en GPU-verdeling, hun validatie en de code die ExLlama-geheugen vrijgeeft. `device` kan nu ook weg.

**Controle** — er blijven 33 profielen over. De beheer-API toont geen ExLlama-opties meer. Controleer dat laden en ontladen van de resterende backends zonder ExLlama-import werkt.

### 3. Verwijder de ingebouwde llama.cpp-adapter

Verwijder de acht `llama_cpp`-profielen en hun lokale overrides, `app/engine/llama_cpp.py` en `tests/test_engine_llama_cpp.py`. Verwijder de specifieke GGUF-cacheopties en aanbevelingen. Behoud de validatie die `llama_server` gebruikt. Zet algemene tests voor de beheer-API over op een blijvende backend.

Controleer in LLM Workbench de uitgeschakelde tweede vertaalpassage. Die verwijst nog naar `google_gemma-4-E4B-it-Q5_K_M-gguf`. Leg de vervanging apart vast als die functie weer gebruikt gaat worden.

**Controle** — er blijven 25 profielen over. Test het beheerde GGUF-profiel met `llama_server`, inclusief contextinstelling, beeldinvoer en draftmodel. Bewaar alle bestanden van dat profiel.

### 4. Verwijder de ingebouwde vLLM-adapter en de laatste gedeelde code

Verwijder de twee ingebouwde Gemma-profielen en het lokale JoyCaption-profiel. Verwijder `app/engine/vllm.py`, `tests/test_engine_vllm.py` en `tests/smoke_vllm_qwen.py`. Behoud de `vllm_*`-opties voor `vllm_serve` en zet relevante tests in `tests/test_vllm_load_override.py` daarop over.

Verwijder de ongebruikte helpers `_native_stop_strings`, `_merge_stop_strings` en `_empty_cuda_allocator_cache` uit het poolproces. Behoud het afsluiten van beheerde subprocessen. Werk `README.md`, `docs/runtime-admin-api.md` en de serviceomschrijving bij.

**Controle** — de basisconfiguratie bevat 19 profielen en de lokale combinatie 22. Test laden, streaming, annuleren, tool calling, reasoning en ontladen via `vllm_serve`. Controleer dat de pool zelf geen lokaal inferentiepakket meer hoeft te importeren.

### 5. Neem de nieuwe pool in gebruik

Test eerst in een aparte instantie. Controleer de zes resterende productiebackends met bestaande tests en voer lokale proefaanvragen uit op de gebruikte hardware. Plan daarna een herstart wanneer de pool vrij is. Een settings-reload leest gewijzigde Python-code niet in.

Vergelijk `GET /v1/admin/models` met de verwachte 22 profielen. Test een volledige toollus vanuit OmniChat en een vertaalopdracht vanuit de gebruikte client. Bij een regressie kunnen de vorige code en beide configuraties samen teruggezet worden. Alle modelbestanden staan dan nog op schijf.

### 6. Geef schijfruimte vrij na afzonderlijk akkoord

Controleer vlak voor verwijdering per pad of een ander profiel, project of actief proces het bestand nog gebruikt. Controleer ook of de gewichten herstelbaar zijn. Verwijder uitsluitend de bevestigde bestanden en meet de vrije ruimte opnieuw.

De elf kandidaten zijn acht GGUF-modellen (80,1 GB), Phi-4 CT2 (9,1 GB), Gemma EXL3 (8,4 GB) en JoyCaption (17,0 GB). JoyCaption staat buiten de gewone modelmap. Zonder JoyCaption is de besparing **97,6 GB**. De twee gedeelde Gemma NVFP4-checkpoints van NVIDIA en Red Hat blijven staan (35,3 GB samen).

### 7. Verklein de Python-omgeving van llm-pool

Maak de beheerde servers eerst onafhankelijk van de `.venv` van llm-pool. Controleer de paden in `config/settings.json` en `config/local.json`, ook na het samenvoegen van beide bestanden.

- Kies voor het beheerde Red Hat Gemma-profiel een aparte, geteste vLLM-runtime. Pas `vllm_serve_binary` en `vllm_serve_library_path` samen aan.
- Geef `llama_server` via `llama_server_library_path` toegang tot de juiste CUDA-bibliotheken buiten de projectomgeving.
- Verwijder `.venv/bin` uit de `PATH` van MinerU en PaddleOCR zodra hun eigen runtime alle benodigde programma’s levert.

Bouw naast de bestaande `.venv` een schone omgeving met de serviceafhankelijkheden uit `pyproject.toml`. Test daarin de API en de scheduler. Start de vier betrokken profielen afzonderlijk en controleer per profiel laden, een representatieve aanvraag en ontladen. Test ook of de pool opstart zonder PyTorch, vLLM, CTranslate2, ExLlamaV3 en `llama-cpp-python` in de nieuwe serviceomgeving.

**Controle** — controleer bij een herstart via systemd welke Python-interpreter `deploy/systemd/llm-pool.service` gebruikt. Bewaar de oude omgeving en configuratie totdat alle controles via de nieuwe omgeving slagen. Verwijder de oude omgeving pas na akkoord. Meet de nettowinst door ook de ruimte voor de nieuwe omgeving en eventuele extra runtimes mee te tellen.

De huidige `.venv` beslaat 9,5 GB. De nettobesparing is nog onbekend en valt buiten de 114,6 GB aan modelbestanden. Voor deze fase is geen verdere besparing op de Python-code van llm-pool ingerekend.

## Geschatte LOC-besparing per fase

| Fase | Service | Tests | Totaal |
| --- | ---: | ---: | ---: |
| 0 · Nulmeting | 0 | 0 | 0 |
| 1 · CT2 | 320 | 375–415 | 695–735 |
| 2 · ExLlamaV3 | 545 | 460 | 1.005 |
| 3 · llama_cpp | 815 | 1.090–1.200 | 1.905–2.015 |
| 4 · vLLM en gedeelde code | 810 | 545–555 | 1.355–1.365 |
| 5 · Ingebruikname | 0 | 0 | 0 |
| 6 · Modelbestanden | 0 | 0 | 0 |
| 7 · Python-omgeving | 0 | 0 | 0 |
| **Totaal** | **2.490** | **2.470–2.630** | **4.960–5.120** |

De telling op `main` bij `6fdf6b5` omvat 12.019 fysieke Python-regels in `app/` en 13.389 in `tests/`, inclusief witregels en commentaar. De schatting komt uit op **20,7% van de servicecode**, **18,4–19,6% van de tests** en **19,5–20,2% van alle Python-regels**. JSON, documentatie en deploymentbestanden vallen buiten de telling.

De vier adapters beslaan 1.949 regels. Hun eigen tests en de vLLM-smoketest beslaan 1.758 regels. De rest is geschat op basis van blokken in gedeelde bestanden. Gedeelde functies tellen pas mee zodra de laatste gebruiker ervan verdwijnt. De bandbreedte hangt vooral af van hoeveel bestaande tests voor de router en de beheer-API kunnen worden hergebruikt.

Een simulatie met de bestaande configuratielader heeft de profielen alleen in het geheugen verwijderd. De overgebleven modelinstellingen bleven in alle vier de stappen gelijk. De controles op draaiende backends horen bij de latere uitvoering.
