# Temporal Quadtree + Batch Delta-Kanonisk Huffman Video Studio (8 / 16 / 32 / 64 bit)

Frittstående Python-program, TCP-strømmekodek og eksperimentpakke som kombinerer **temporal quadtree-partisjonering** med **byte-lane bilde-batching** ($`W \in \{8, 16, 32, 64\}`$ bit, dvs. $`k = W/8 \in \{1, 2, 4, 8\}`$ bilder per batch) og **adaptiv Delta-Kanonisk Huffman-koding (DCH)**.

Programmet har et to-fase **Tkinter GUI** med ekte lokal TCP-strømming (`127.0.0.1`) og en interaktiv **quadtree-spoler (scrubber)** etter fullført kjøring — inkludert **synkronisert 4-bilders spoling (`8 / 16 / 32 / 64` bit samtidig)** og live **`QT vs Flat`** TCP-sammenligning.

## bilder

<img width="959" height="561" alt="image" src="https://github.com/user-attachments/assets/bc9e6e74-5d0c-4176-9392-751a105410a3" />
<img width="959" height="554" alt="image" src="https://github.com/user-attachments/assets/d8022526-8d0f-4de8-9269-d0bfe2475b9a" />

---

## Hovedfunn (236 live TCP-kjøringer, 0 CRC32-feil)

Alle eksperimenter ble kjørt over lokal loopback-TCP (`128×96` RGB, $`36\,864`$ B/bilde, $`88`$ bilder per video = $`3{,}094`$ MiB rå, totalt $`528`$ bilder = $`19\,464\,192`$ B = $`18{,}5625`$ MiB rå korpus, `stability` $`\alpha = 0{,}35`$, `calm_thresh` $`= 2`$, standard `min_block` $`= 4\times 4`$). Samlet kjøretid: **634,2 s**, **0 CRC32-feil**, og **100 % bit-eksakt tapsfri rekonstruksjon** på samtlige kjøringer med $`\mathrm{tol} = 0`$.

1. **Quadtree snur optimalt batch-vindu på rolige scener (`rolig`):**
   - Uten quadtree (`flat_pure`) trengte DCH **64-bit ($`k=8`$)** for å bryte Huffmans $`1{,}0`$ bit/symbol-gulv og nådde **16,58×** (mot **6,65×** på 8-bit).
   - Med tapsfri quadtree (`qt_skip_pure`, `min_block=4`) elimineres statisk bakgrunn **romlig** (`81,8 %` `SKIP` ved $`k=1`$). Da **vinner 8-bit ($`k=1`$)** med **20,05×** (`0,399` b/B, **−17,3 %** færre bytes enn beste flate 64-bit, og **3,02×** høyere rate enn flat 8-bit!), mens raten faller monotont når $`k`$ øker ($`20{,}05 \to 19{,}49 \to 18{,}46 \to 17{,}69\times`$) fordi bevegelsesspor krymper `SKIP`-andelen ($`81{,}8\,\% \to 68{,}9\,\% \to 46{,}4\,\% \to 25{,}1\,\%`$).
2. **Tapsfri 3-klasses `qt_dual_esc` vinner hele korpuset på 16-bit ($`k=2`$):**
   - Ved å skille rolige flimmerblokker (`CALM`, $`|\Delta F| \le 2`$) fra aktive blokker (`ACTIVE`, $`|\Delta F| > 2`$) i to separate kanoniske Huffman-kodebøker oppnår **100 % tapsfri `qt_dual_esc` (16-bit)** **3,788×** (**4,900 MiB** vs. `5,509 MiB` for beste `flat_esc` 16-bit = **−11,0 %**, og `5,646 MiB` for beste `flat_pure` 32-bit = **−13,2 %**).
   - På de 3 ekte AI-naturvideoene slår **100 % tapsfri `qt_dual_esc` (16-bit)** alle flate varianter på **hver eneste video** (`nordlys` `2,58×`, `fossefall` `2,90×`, `solnedgang` `2,61×`, **−5,9 % til −7,4 %** wire-bytes), og ligger nesten helt jevnt med nær-tapsfri `qt_tol2_esc` (`4,874 MiB` = `3,809×`, PSNR `52,5–68,1 dB`).
3. **`qt_hybrid_pure` knuser 64-bits tabell-eksplosjon:**
   - Ved å kode `CALM`-blader som $`W`$-bits batch-ord og `ACTIVE`-blader som 8-bits sekvensielle residualer faller 64-bits kodebok-overhead på hele korpuset fra **3,96 MiB** (`flat_pure` 64b) til **0,09 MiB** (`qt_hybrid_pure` 64b, **−97,8 %**). Det gjør `qt_hybrid_pure` til den **klart beste 64-bits varianten** (**3,075×** totalt, **2,392×** på naturvideo mot `2,022×` / `1,834×` flat) med **35–57 FPS** over live TCP på naturvideo!
4. **Skarp `min_block`-krysning (`2×2` vs `8×8`/`16×16`):**
   - På `rolig` (tapsfri `skip`) når **`2×2` ved 8-bit hele 23,80×** (`0,336` b/B, `89,8 %` `SKIP`), men mellom `4×4` og `8×8` **krysser kurvene**: ved `8×8` og `16×16` tar **64-bit** tilbake ledelsen (`17,36×` vs `15,20×`, og `17,04×` vs `11,31×`) fordi grove blokker fanger statiske piksler inne i `ACTIVE`-blader.
   - På `natur_fossefall` (`tol = ±2`) når **`2×2` ved 8-bit 3,25×** (`2,463` b/B, `45,3 %` `SKIP`).

---

## Hurtigstart (GUI og CLI)

Krav: Python 3.10+ (verifisert på Python 3.13.14), `numpy`, `matplotlib`, `Pillow` (valgfri for egne bilde-/GIF-filer; `.dhclip` naturklipp følger med ferdig pakket i `videos/`).

```powershell
Set-Location C:\dev\delta_huffman_video_quadtree

# Start det interaktive to-fase Tkinter GUI-et (standard: 16-bit QT-Dual)
python main.py

# Start med spesifikk scene, bitbredde og quadtree-modus
python main.py --preset rolig --bits 8 --qt-mode skip --min-block 4
python main.py --preset natur_solnedgang --bits 16 --qt-mode dual --escape
python main.py --preset natur_fossefall --bits 64 --qt-mode hybrid --no-escape
python main.py --preset natur_fossefall --bits 8 --qt-mode skip --tol 2 --min-block 2

# Egen video (.dhclip / .mp4 / .gif) eller bildemappe
python main.py --video "C:\sti\til\video.mp4" --bits 16 --qt-mode dual

# CLI uten GUI: live TCP-sammenligning QT vs Flat på 8, 16, 32 og 64 bit
python main.py --no-gui --preset dynamisk --qt-mode skip --compare
python main.py --no-gui --preset natur_fossefall --qt-mode dual --escape --compare

# Kjør enhetstester, hele eksperimentpakken og generer diagrammer
python test_quadtree_codec.py
python run_experiments.py --frames 88
python plot_results.py
```

### Interaktivt GUI og Quadtree-spoling

- **Fase 1 — Live TCP-video:** Sender videoen i batches på $`k = W/8`$ bilder over ekte lokal TCP (`127.0.0.1`, `TCP_NODELAY`) med valgfri live quadtree-rutenett-overlay under avspilling.
- **Fase 2 — Slutt-oppsummering og tidslinje-spoling:** Åpnes automatisk når strømmen er ferdig:
  - **Spoling:** Tidslinje-slider, **`▶ Spill / ⏸ Pause`** (`Space`), piltaster (`Left` / `Right`), hastighet (`0.25×`–`2×`), hopp mellom endrings-spikes (`Topp:`-meny), samt direkte klikk i alle **3 bunngrafer**.
  - **Venstre visning:** Original/dekodet bilde med fargekodet quadtree-rutenett (kan slås av/på).
  - **Høyre visning (4 moduser):** `ΔQuadtree` (splitt / merge / eskalering / roet), `Dybdekart` (`32 → 16 → 8 → 4 → 2`), `Piksel-diff (ΔF)` og `Klient dekodet (CRC32)`.
  - **Byte-lanes & histogram:** Klikkbare lane-knapper (`F0..Fk-1`, inkl. `0x00`-padding på delvise slutt-batches) og live blokkstørrelses-histogram (`32 / 16 / 8 / 4 / 2`) som oppdateres mens du spoler.
  - **`🔍 Spol 8/16/32/64`:** Synkronisert 4-bilders spolevindu med **én felles slider** som flytter 8-, 16-, 32- og 64-bits quadtree side om side i sanntid.
  - **`⚡ QT vs Flat`:** Kjører 8 live TCP-strømmer (Flat + valgt QT-modus for `8, 16, 32, 64` bit) og viser direkte wire-besparelse, `SKIP %`, tre-andel og vinnende bitbredde.

### CLI-flagg (`main.py`)

| Flagg | Standard | Beskrivelse |
| --- | --- | --- |
| `--preset` | `natur_nordlys` | `natur_nordlys`, `natur_fossefall`, `natur_solnedgang`, `dynamisk`, `rolig`, `stress` |
| `--video` | `None` | Egen `.dhclip` / `.mp4` / `.gif` eller bildemappe |
| `--bits` | `16` | Batch-bredde $`W \in \{8, 16, 32, 64\}`$ ($`k = W/8`$ bilder/batch) |
| `--qt-mode` | `dual` | `flat`, `skip`, `dual`, `hybrid` |
| `--min-block` | `4` | Minste bladstørrelse $`b_{\min} \in \{2, 4, 8, 16\}`$ |
| `--calm-thresh` | `2` | Terskel $`\tau_{\mathrm{calm}}`$ for `CALM`-blader i `dual` / `hybrid` |
| `--tol` | `0` | $`0`$ = 100 % tapsfri; $`>0`$ = lukket-sløyfe støyterskel $`|\hat{F}_t - F_t| \le \mathrm{tol}`$ |
| `--frames` | `88` | Antall bilder (88 er delelig med 1, 2, 4 og 8; delvise haler støttes også) |
| `--width`, `--height`, `--fps` | `128`, `96`, `15.0` | Oppløsning og mål-FPS i live-visning |
| `--gray` | av | 1-kanals gråtone i stedet for 3-kanals RGB |
| `--no-temporal` | av | Deaktiver temporal delta mellom bilder |
| `--escape` / `--no-escape` | GUI: på / CLI: av | Hybrid singleton-escape (symboler med frekvens $`< 2`$) |
| `--stability` | `0.35` | EMA-stabilitetsfaktor $`\alpha`$ for adaptiv Huffman-kodebok |
| `--no-gui` / `--compare` | av | Kjør i terminal (med `--compare`: 8-kjøringers QT vs Flat-tabell) |

---

## Matematisk modell og protokoll

### 1. Byte-lane bilde-batching og temporal delta

For en batch $`B_n`$ med $`m \le k = W/8`$ bilder $`F_{t}, F_{t+1}, \dots, F_{t+m-1} \in \{0,\dots,255\}^{H \times W_{\mathrm{px}} \times C}`$ (der siste batch zero-paddes i banene $`j \ge m`$ når $`N \bmod k \ne 0`$) beregnes modulær temporal delta:

```math
\Delta F_{t+j}(i) = \bigl(F_{t+j}(i) - \hat{F}_{t+j-1}(i)\bigr) \bmod 256, \qquad
|\Delta F_{t+j}(i)|_{\mathrm{s}} = \min\bigl(\Delta F_{t+j}(i),\, 256 - \Delta F_{t+j}(i)\bigr)
```

For hvert aktivt (eller rolig) subpikselindeks $`i`$ inne i de valgte quadtree-bladene pakkes $`k`$ påfølgende 8-bits delta-verdier inn i ett $`W`$-bits little-endian ord:

```math
w_n[i] = \sum_{j=0}^{m-1} \Delta F_{t+j}(i) \cdot 2^{8j} \in \{0, \dots, 2^{W}-1\}
```

### 2. Lukket-sløyfe støyterskel (garantert null drift)

For hver pikselposisjon $`(x,y)`$ i batch $`B_n`$ beregnes maksimal avviksmagnitude mot forrige **rekonstruerte** bilde $`\hat{F}_{t-1}`$ over alle $`m`$ bilder og alle $`C`$ fargekanaler:

```math
M_n(x,y) = \max_{0 \le j < m}\;\max_{0 \le c < C} \bigl| F_{t+j}(x,y,c) - \hat{F}_{t-1}(x,y,c) \bigr|
```

Når en blokk $`R`$ oppfyller $`\max_{(x,y)\in R} M_n(x,y) \le \mathrm{tol}`$, merkes hele blokken som **`SKIP`** (0 bit bildedata), og dekoderen kopierer $`\hat{F}_{t-1}`$ til alle $`m`$ bilder i batchen: $`\hat{F}_{t+j}(x,y,c) = \hat{F}_{t-1}(x,y,c)`$. Fordi testen alltid sammenligner mot den faktiske rekonstruksjonen $`\hat{F}_{t-1}`$ (lukket sløyfe), gjelder den strenge feilgrensen globalt uten temporal drift:

```math
\forall t, x, y, c:\qquad \bigl|F_t(x,y,c) - \hat{F}_t(x,y,c)\bigr| \le \mathrm{tol}
```

Ved $`\mathrm{tol} = 0`$ er $`\hat{F}_t \equiv F_t`$ bit-for-bit (100 % tapsfri).

### 3. Temporal Quadtree, prefikskoder og bunn-opp kollaps

Rotstørrelse $`r = 32`$ deler `128×96` eksakt i $`4 \times 3 = 12`$ rotkvadranter uten padding (dybde $`0 \to 4`$ tilsvarer $`32 \to 16 \to 8 \to 4 \to 2`$). Vilkårlige egne oppløsninger støttes via randklipping mot $`(W_{\mathrm{px}}, H)`$.

Etter rekursiv deling i rekkefølge `NW, NE, SW, SE` kjøres **bunn-opp kollaps**: dersom alle barn av en intern node er blader med identisk klasse, slås de sammen til ett enkelt blad (null bortkastede splitter).

| Modus | Klasser | Kodebok-oppsett | Prefikskode (splittbar node) | Prefikskode (minste blad) |
| --- | --- | --- | --- | --- |
| `flat` (`0`) | 1 (hele bildet) | 1 × $`W`$-bit kanonisk Huffman | *(intet tre)* | *(intet tre)* |
| `skip` (`1`) | `SKIP`, `ACTIVE` | 1 × $`W`$-bit (`ACTIVE` only) | `0`=SKIP, `10`=SPLIT, `11`=ACTIVE | `0`=SKIP, `1`=ACTIVE |
| `dual` (`2`) | `SKIP`, `CALM`, `ACTIVE` | 2 × $`W`$-bit (separat `CALM` & `ACTIVE`) | `0`=SKIP, `10`=SPLIT, `110`=CALM, `111`=ACTIVE | `0`=SKIP, `10`=CALM, `11`=ACTIVE |
| `hybrid` (`3`) | `SKIP`, `CALM`, `ACTIVE` | `CALM`: $`W`$-bit batch, `ACTIVE`: 8-bit seq. | `0`=SKIP, `10`=SPLIT, `110`=CALM, `111`=ACTIVE | `0`=SKIP, `10`=CALM, `11`=ACTIVE |

For hvert batch-tre velges automatisk den minste av 3 serialiseringsmoduser mot forrige batch:
- `TREE_SER_KEEP` (`0`): identisk tre (**0 bytes**).
- `TREE_SER_RAW` (`1`): rå preorder-bitstrøm.
- `TREE_SER_XOR_RLE` (`2`): null-run RLE over $`T_n \oplus T_{n-1}`$.

På tvers av alle 990 batches per variant i hovedeksperimentet ble følgende fordeling valgt:
- `qt_skip_pure`: `173` KEEP (**17,5 %**), `17` XOR_RLE (**1,7 %**), `800` RAW (**80,8 %**)
- `qt_dual_esc`: `52` KEEP (**5,3 %**), `14` XOR_RLE (**1,4 %**), `924` RAW (**93,3 %**)
- `qt_tol2_esc`: `60` KEEP (**6,1 %**), `1` XOR_RLE (**0,1 %**), `929` RAW (**93,8 %**)

### 4. Bevegelsesspor-loven (hvorfor `SKIP %` faller med $`k`$)

Ettersom en blokk kun kan hoppes over dersom den er rolig i **alle** $`k`$ bilder i batchen samtidig, vokser det aktive arealet med unionen av objektets posisjoner over vinduet:

```math
A_{\mathrm{active}}^{(k)} = \left|\bigcup_{j=0}^{k-1} \Omega_{t+j}\right| \ge |\Omega_t|, \qquad
p_{\mathrm{skip}}(k) \approx 1 - \frac{A_{\mathrm{active}}^{(k)}}{H \cdot W_{\mathrm{px}}}
```

For `flat` DCH reduserer større $`k`$ Huffman-gulvet fra $`1{,}0`$ til $`1/k`$ bit/byte over *hele* bildet. Med quadtree er statiske blokker allerede kodet med $`\approx 0`$ bit/byte (kun ~1–3 % tre-overhead), så større $`k`$ hjelper bare på de gjenværende `ACTIVE`-blokkene — mens $`p_{\mathrm{skip}}(k)`$ krymper og tabellstørrelsen eksploderer!

### 5. `ΔQuadtree` overgangskart (7 klasser ved spoling)

Når brukeren spoler mellom batch $`n-1`$ og $`n`$ klassifiseres hver piksel i 7 eksakte strukturelle tilstander (`compare_quadtree_grids`):
`STAY_SKIP` (`0`), `STAY_CALM` (`1`), `STAY_ACTIVE` (`2`), `NEW_SPLIT` (`3`, økt dybde), `MERGED` (`4`, redusert dybde), `ESCALATED` (`5`, samme dybde, høyere aktivitetsklasse) og `CALMED` (`6`, samme dybde, lavere aktivitetsklasse).

### 6. Binær TCP-protokoll (`DHVQ`, fast 52-byte header)

Big-endian struct `>4sIHHBBBBBBBBIIIIIIII` (`52` bytes):

| Offset | Størrelse | Felt | Beskrivelse |
| --- | --- | --- | --- |
| `0` | 4 B | `magic` | `b"DHVQ"` |
| `4` | 4 B | `batch_id` | Løpenummer (`uint32`) |
| `8` | 4 B | `width`, `height` | Oppløsning (`uint16`, `uint16`) |
| `12` | 7 B | `channels`, `bit_width`, `actual_frames`, `qt_mode`, `min_block`, `root_size`, `tol` | Batch- og quadtree-parametere (`uint8` × 7) |
| `19` | 1 B | `flags` | Bit `0..1`: `act_upd`, `2..3`: `calm_upd`, `4..5`: `tree_ser`, `6`: `temporal_diff`, `7`: `escape_singletons` |
| `20` | 4 B | `recon_crc32` | CRC32 over eksakte rekonstruerte bilder (identisk med original ved `tol=0`) |
| `24` | 28 B | `tree_len`, `calm_tbl_len`, `calm_bit_count`, `calm_data_len`, `act_tbl_len`, `act_bit_count`, `act_data_len` | Lengder (`uint32` × 7) |

---

## Analysediagrammer

### 1. Quadtree vs. Flat kompresjonsrate (8 / 16 / 32 / 64 bit)

![Quadtree vs. Flat kompresjonsrate](results/charts/01_qt_vs_flat_compression.png)

### 2. Bevegelsesspor-effekten (`SKIP %`-fall), skift i optimalt $`k`$ og naturvideo-varianter

![SKIP-fall og skift i optimalt batch-vindu](results/charts/02_skip_decay_and_best_batch.png)

### 3. `min_block`-sveip (`2×2`–`16×16`) og samlet wire-fordeling på korpuset

![min_block-sveip og wire-fordeling](results/charts/03_min_block_and_wire_breakdown.png)

### 4. Live TCP-gjennomstrømming (FPS) og `ΔQuadtree`-tidsserier ved spoling

![TCP FPS og quadtree-tidsserier](results/charts/04_qt_scrubber_traces_and_fps.png)

---

## Eksperimentelle resultater (88 bilder per video, `min_block = 4`)

### Beste vinner per video (Flat vs. 100 % tapsfri QT vs. nær-tapsfri `tol = ±2`)

| Video (`3 244 032 B` rå) | Beste Flat (tapsfri) | Beste QT (100 % tapsfri) | Spart mot Flat | Beste `qt_tol2_esc` (PSNR / MAE) | Spart mot Flat |
| --- | --- | --- | ---: | --- | ---: |
| `natur_nordlys` | `flat_esc` 16b — **2,43×** (`1 336 402 B`) | `qt_dual_esc` 16b — **2,58×** (`1 257 309 B`) | **−5,9 %** | 16b — **2,58×** (`61,90 dB`, `0,036`) | −6,1 % |
| `natur_fossefall` | `flat_esc` 32b — **2,69×** (`1 203 850 B`) | `qt_dual_esc` 16b — **2,90×** (`1 117 860 B`) | **−7,1 %** | 8b — **2,98×** (`52,47 dB`, `0,291`) | −9,5 % |
| `natur_solnedgang` | `flat_esc` 16b — **2,42×** (`1 340 178 B`) | `qt_dual_esc` 16b — **2,61×** (`1 240 756 B`) | **−7,4 %** | 16b — **2,65×** (`55,34 dB`, `0,152`) | −8,6 % |
| `dynamisk` | `flat_esc` 64b — **12,18×** (`266 269 B`) | `qt_skip_esc` 64b — **13,12×** (`247 179 B`) | **−7,2 %** | 64b — **13,12×** (`INF`, `0,000`) | −7,2 % |
| `rolig` | `flat_pure` 64b — **16,58×** (`195 670 B`) | `qt_skip_pure` 8b — **20,05×** (`161 767 B`) | **−17,3 %** | 8b — **20,05×** (`INF`, `0,000`) | −17,3 % |
| `stress` | `flat_esc` 16b — **2,75×** (`1 179 224 B`) | `qt_skip_esc` 16b — **2,99×** (`1 085 067 B`) | **−8,0 %** | 16b — **2,99×** (`INF`, `0,000`) | −8,0 % |

*(På de 3 syntetiske videoene `dynamisk`, `rolig` og `stress` finnes ingen `±1..2` bakgrunnsstøy, så `qt_tol2_esc` er faktisk 100 % tapsfri med `PSNR = INF` og `MAE = 0,000`.)*

### Samlet korpus (alle 6 videoer = 528 bilder = `19 464 192 B` = `18,5625 MiB` rå)

| Variant | 8-bit (`k=1`) | 16-bit (`k=2`) | 32-bit (`k=4`) | 64-bit (`k=8`) | Wire-fordeling ved beste bitbredde (data / tabell / tre / hdr) |
| --- | ---: | ---: | ---: | ---: | --- |
| `flat_pure` | `6,479 MiB` (`2,865×`) | `5,673 MiB` (`3,272×`) | **`5,646 MiB` (`3,288×`)** | `6,431 MiB` (`2,886×`) | 32b: `3,79` / `1,85` / `0,000` / `0,007` MiB |
| `flat_esc` | `6,471 MiB` (`2,869×`) | **`5,509 MiB` (`3,369×`)** | `5,528 MiB` (`3,358×`) | `6,816 MiB` (`2,723×`) | 16b: `5,42` / `0,08` / `0,000` / `0,013` MiB |
| `qt_skip_pure` | `5,584 MiB` (`3,324×`) | **`5,291 MiB` (`3,508×`)** | `5,500 MiB` (`3,375×`) | `6,386 MiB` (`2,907×`) | 16b: `4,80` / `0,47` / `0,008` / `0,013` MiB |
| `qt_skip_esc` | `5,576 MiB` (`3,329×`) | **`5,122 MiB` (`3,624×`)** | `5,382 MiB` (`3,449×`) | `6,772 MiB` (`2,741×`) | 16b: `5,02` / `0,08` / `0,008` / `0,013` MiB |
| `qt_dual_esc` *(tapsfri)* | `5,298 MiB` (`3,504×`) | **`4,900 MiB` (`3,788×`)** | `5,278 MiB` (`3,517×`) | `6,801 MiB` (`2,730×`) | 16b: `4,80` / `0,06` / `0,021` / `0,013` MiB |
| `qt_hybrid_pure` | **`5,307 MiB` (`3,498×`)** | `5,408 MiB` (`3,433×`) | `5,655 MiB` (`3,283×`) | **`6,037 MiB` (`3,075×`)** | 8b: `5,21` / `0,03` / `0,040` / `0,026` MiB *(64b tbl: `0,09` MiB!)* |
| `qt_tol2_esc` *(nær-tapsfri)* | `5,025 MiB` (`3,694×`) | **`4,874 MiB` (`3,809×`)** | `5,287 MiB` (`3,511×`) | `6,742 MiB` (`2,753×`) | 16b: `4,77` / `0,08` / `0,014` / `0,013` MiB |

- **3 ekte naturvideoer alene** (264 bilder = `9,281 MiB` rå): `flat_esc` 16b `3,710 MiB` (`2,502×`) → **`qt_dual_esc` 16b `3,448 MiB` (`2,691×`, tapsfri)** → `qt_tol2_esc` 16b `3,423 MiB` (`2,711×`). På 64-bit oppnår `qt_hybrid_pure` **`3,881 MiB` (`2,392×`)** mot `4,590 MiB` (`2,022×`) for `flat_pure` og `5,062 MiB` (`1,834×`) for `flat_esc`.
- **Orakel adaptiv bitbredde per video:** Beste Flat `5,266 MiB` (`3,525×`) → Beste tapsfrie QT **`4,873 MiB` (`3,809×`, −7,5 %)** (`qt_dual_esc` alene: `4,875 MiB` = `3,808×`) → `qt_tol2_esc` **`4,830 MiB` (`3,844×`, −8,3 %)**.

### Detaljert per-video kompresjonsrate (alle 7 varianter × 4 bitbredder)

Alle rader har `0` CRC32-feil. Fullstendige tall (inkl. `wire_bpb`, `table_share_pct`, `tree_share_pct`, `avg_leaves`, `avg_struct_chg_pct`, `effective_fps`, `entropy_bpb`) finnes i [results/summary.csv](results/summary.csv) og [results/experiment_results.json](results/experiment_results.json).

| Variant | `natur_nordlys` (8/16/32/64b) | `natur_fossefall` (8/16/32/64b) | `natur_solnedgang` (8/16/32/64b) | `dynamisk` (8/16/32/64b) | `rolig` (8/16/32/64b) | `stress` (8/16/32/64b) |
| --- | --- | --- | --- | --- | --- | --- |
| `flat_pure` | 2,13 / 2,38 / 2,24 / 1,83× | 2,40 / 2,61 / 2,67 / 2,45× | 2,19 / 2,30 / 2,27 / 1,89× | 5,44 / 7,99 / 10,47 / 12,07× | 6,65 / 10,74 / 14,67 / 16,58× | 2,40 / 2,65 / 2,50 / 2,21× |
| `flat_esc` | 2,13 / 2,43 / 2,21 / 1,63× | 2,40 / 2,67 / 2,69 / 2,25× | 2,19 / 2,42 / 2,35 / 1,73× | 5,44 / 8,00 / 10,53 / 12,18× | 6,65 / 10,75 / 14,70 / 16,34× | 2,40 / 2,75 / 2,67 / 2,36× |
| `qt_skip_pure` | 2,22 / 2,43 / 2,26 / 1,84× | 2,45 / 2,62 / 2,68 / 2,45× | 2,19 / 2,30 / 2,27 / 1,89× | 11,25 / 12,01 / 12,73 / 13,00× | **20,05** / 19,49 / 18,46 / 17,69× | 2,85 / 2,87 / 2,57 / 2,22× |
| `qt_skip_esc` | 2,22 / 2,49 / 2,23 / 1,64× | 2,45 / 2,69 / 2,70 / 2,25× | 2,20 / 2,42 / 2,35 / 1,73× | 11,25 / 12,04 / 12,82 / **13,12×** | **20,05** / 19,52 / 18,50 / 17,43× | 2,85 / **2,99** / 2,75 / 2,37× |
| `qt_dual_esc` | 2,33 / **2,58** / 2,27 / 1,62× | 2,69 / **2,90** / 2,79 / 2,24× | 2,38 / **2,61** / 2,43 / 1,72× | 11,21 / 12,02 / 12,80 / **13,12×** | 19,90 / 19,40 / 18,45 / 17,41× | 2,85 / **2,99** / 2,75 / 2,37× |
| `qt_hybrid_pure` | 2,32 / 2,34 / 2,33 / **2,27×** | 2,68 / 2,73 / 2,70 / **2,60×** | 2,37 / 2,45 / 2,42 / **2,33×** | 11,21 / 9,46 / 8,07 / 6,76× | 19,90 / 15,02 / 10,63 / 8,29× | 2,85 / 2,68 / 2,52 / 2,33× |
| `qt_tol2_esc` | 2,42 / **2,58** / 2,26 / 1,64× | **2,98** / 2,92 / 2,77 / 2,27× | 2,59 / **2,65** / 2,44 / 1,74× | 11,25 / 12,04 / 12,82 / **13,12×** | **20,05** / 19,52 / 18,50 / 17,43× | 2,85 / **2,99** / 2,75 / 2,37× |

### `SKIP %` og `CALM %` etter bitbredde (`min_block = 4`)

- **`qt_skip_pure` (`tol = 0`, `SKIP %` for 8 / 16 / 32 / 64b):**
  - `rolig`: `81,8 / 68,9 / 46,4 / 25,1 %`
  - `dynamisk`: `75,9 / 65,5 / 51,3 / 33,1 %`
  - `stress`: `50,9 / 40,5 / 25,9 / 10,6 %`
  - `natur_nordlys`: `8,8 / 7,9 / 7,1 / 6,0 %`
  - `natur_fossefall`: `5,8 / 2,9 / 1,3 / 0,0 %`
  - `natur_solnedgang`: `0,5 / 0,1 / 0,0 / 0,0 %`
- **`qt_dual_esc` (`tol = 0`, `CALM %` med $`|\Delta F| \le 2`$ på naturvideo, 8 / 16 / 32 / 64b):**
  - `natur_nordlys`: `20,6 / 19,1 / 17,1 / 14,1 %`
  - `natur_fossefall`: `43,4 / 42,0 / 37,8 / 31,4 %`
  - `natur_solnedgang`: `43,8 / 42,5 / 39,5 / 34,3 %`
- **`qt_tol2_esc` (`tol = ±2`, `SKIP %` og `PSNR [dB]` på naturvideo, 8 / 16 / 32 / 64b):**
  - `natur_nordlys`: `23,4 / 16,7 / 12,7 / 9,7 %` (`58,78 / 61,90 / 64,05 / 68,09 dB`)
  - `natur_fossefall`: `36,3 / 22,2 / 10,6 / 5,9 %` (`52,47 / 57,91 / 62,20 / 61,33 dB`)
  - `natur_solnedgang`: `35,0 / 26,1 / 16,8 / 8,3 %` (`54,00 / 55,34 / 57,25 / 60,00 dB`)

### `min_block`-sveip (`2×2`, `4×4`, `8×8`, `16×16` — 64 kjøringer, 0 CRC-feil)

| Video / oppsett | `min_block` | 8-bit (`k=1`) | 16-bit (`k=2`) | 32-bit (`k=4`) | 64-bit (`k=8`) | Beste $`W`$ |
| --- | :---: | ---: | ---: | ---: | ---: | :---: |
| `rolig` (`skip`, `tol=0`) | `2×2` | **23,80×** (`89,8 %` skip) | 22,12× (`81,5 %`) | 20,23× (`66,9 %`) | 18,48× (`48,3 %`) | **8b** |
| `rolig` (`skip`, `tol=0`) | `4×4` | **20,05×** (`81,8 %` skip) | 19,49× (`68,9 %`) | 18,46× (`46,4 %`) | 17,69× (`25,1 %`) | **8b** |
| `rolig` (`skip`, `tol=0`) | `8×8` | 15,20× (`68,1 %` skip) | 15,85× (`48,5 %`) | 16,83× (`28,3 %`) | **17,36×** (`17,7 %`) | **64b** |
| `rolig` (`skip`, `tol=0`) | `16×16` | 11,31× (`49,6 %` skip) | 13,70× (`32,3 %`) | 15,86× (`16,4 %`) | **17,04×** (`10,6 %`) | **64b** |
| `dynamisk` (`skip`, `tol=0`) | `2×2` | 12,08× (`81,5 %` skip) | 12,62× (`72,4 %`) | 13,13× (`59,0 %`) | **13,25×** (`40,2 %`) | **64b** |
| `dynamisk` (`skip`, `tol=0`) | `4×4` | 11,25× (`75,9 %` skip) | 12,01× (`65,5 %`) | 12,73× (`51,3 %`) | **13,00×** (`33,1 %`) | **64b** |
| `dynamisk` (`skip`, `tol=0`) | `8×8` | 10,04× (`66,9 %` skip) | 11,14× (`55,4 %`) | 12,27× (`43,4 %`) | **12,85×** (`29,4 %`) | **64b** |
| `dynamisk` (`skip`, `tol=0`) | `16×16` | 8,35× (`50,7 %` skip) | 10,13× (`41,0 %`) | 11,71× (`31,8 %`) | **12,52×** (`18,8 %`) | **64b** |
| `natur_fossefall` (`hybrid`, `tol=0`) | `2×2` | 2,80× (`1118` blader) | **2,85×** (`999`) | 2,84× (`947`) | 2,71× (`924`) | **16b** |
| `natur_fossefall` (`hybrid`, `tol=0`) | `4×4` | 2,68× (`372` blader) | **2,73×** (`351`) | 2,70× (`341`) | 2,60× (`326`) | **16b** |
| `natur_fossefall` (`hybrid`, `tol=0`) | `8×8` | 2,53× (`100` blader) | **2,56×** (`95`) | 2,54× (`87`) | 2,46× (`76`) | **16b** |
| `natur_fossefall` (`hybrid`, `tol=0`) | `16×16` | 2,44× (`24` blader) | **2,45×** (`22`) | 2,42× (`20`) | 2,36× (`17`) | **16b** |
| `natur_fossefall` (`skip`, `tol=2`) | `2×2` | **3,25×** (`45,3 %` skip) | 3,06× (`29,3 %`) | 2,82× (`15,1 %`) | 2,28× (`8,7 %`) | **8b** |
| `natur_fossefall` (`skip`, `tol=2`) | `4×4` | **2,98×** (`36,3 %` skip) | 2,92× (`22,2 %`) | 2,77× (`10,6 %`) | 2,27× (`5,9 %`) | **8b** |
| `natur_fossefall` (`skip`, `tol=2`) | `8×8` | 2,69× (`23,1 %` skip) | **2,78×** (`12,4 %`) | 2,72× (`5,4 %`) | 2,26× (`2,6 %`) | **16b** |
| `natur_fossefall` (`skip`, `tol=2`) | `16×16` | 2,50× (`10,0 %` skip) | **2,71×** (`4,6 %`) | 2,70× (`1,9 %`) | 2,25× (`0,8 %`) | **16b** |

### Delvis slutt-batch-verifisering (90 bilder, `natur_solnedgang`, `qt_hybrid_pure`, `min_block=4`, `tol=0`)

| Bitbredde | Batches | Bilder i siste batch ($`m`$) | Kompresjonsrate | CRC32-feil | Tapsfri |
| :---: | :---: | :---: | ---: | :---: | :---: |
| 8-bit (`k=1`) | 90 | 1 | `2,378×` | 0 | Ja |
| 16-bit (`k=2`) | 45 | 2 | `2,456×` | 0 | Ja |
| 32-bit (`k=4`) | 23 | 2 *(2 paddede baner)* | `2,425×` | 0 | Ja |
| 64-bit (`k=8`) | 12 | 2 *(6 paddede baner)* | `2,333×` | 0 | Ja |

---

## Prosjektstruktur

```text
delta_huffman_video_quadtree/
├── main.py                      # Inngangspunkt (Tkinter GUI + CLI --no-gui / --compare)
├── codec/
│   ├── batch_huffman.py         # 8/16/32/64-bit adaptiv kanonisk Huffman + escape + delta-tabell
│   ├── quadtree.py              # Temporal quadtree, prefikskoding, XOR-RLE delta, ΔQuadtree, PPM-renderere
│   └── protocol.py              # Binær 52-byte DHVQ TCP-protokoll
├── network/
│   └── stream_nodes.py          # Lokal loopback TCP-server/-klient (QuadBatchStreamSession) & hendelsesdeteksjon
├── gui/
│   └── app.py                   # To-fase Tkinter GUI, tidslinje-spoler, 4-bilders 8/16/32/64-spoler & QT vs Flat
├── video/
│   ├── generator.py             # Syntetiske scener (dynamisk, rolig, stress) + naturvideo-presets
│   └── loader.py                # Leser .dhclip, .mp4, .gif og bildemapper
├── videos/                      # Medfølgende naturklipp (~3 MiB)
│   ├── 01_nordlys_fjord.dhclip
│   ├── 02_fossefall_skog.dhclip
│   └── 03_solnedgang_hav.dhclip
├── test_quadtree_codec.py       # 6 ende-til-ende tester (inkl. alle 32 modus/bit-kombinasjoner + tol-grense)
├── run_experiments.py           # Full 236-kjøringers TCP-benchmark med automatisk checkpointing
├── plot_results.py              # Genererer de 4 mørke analysediagrammene i results/charts/
└── results/
    ├── experiment_results.json  # Komplette målinger, min_block-sveip, hale-sjekk og spoler-tidsserier
    ├── summary.csv              # 168 hovedkjøringer i CSV-format
    └── charts/
        ├── 01_qt_vs_flat_compression.png
        ├── 02_skip_decay_and_best_batch.png
        ├── 03_min_block_and_wire_breakdown.png
        └── 04_qt_scrubber_traces_and_fps.png
```
