# Evolutions-Modus

Schalter **EVOLUTIONS-MODUS** oben links im Startfenster: das Fenster wird hellgruen, zeigt nur noch die Parameter
dieses Modus (plus Welt, Grund-Koerperwerte, Startform der Netze) und startet mit "Evolution starten" eine eigene
Welt (`Model/Evolution.c`, Fenster `View/ViewEvo.c`). Kein Backprop, kein Dashboard, keine Checkpoints. Jeder Agent
hat ein eigenes Netz; gelernt wird nur ueber Geburt, Mutation und Tod.

## Welt ohne Waende

`evo_wrap` (Standard: an, "Welt & Physik"): wer an einer Seite hinauslaeuft, kommt gegenueber wieder herein
(Torus). Es gibt keine Ecken, in denen schwache, fehlmutierte Preys haengen bleiben und Hunter nur warten muessen.
Alles laeuft ueber den Rand: Abstaende (kuerzester Weg), Nachbarsuche, Fressen und Paarung, Gras-Fenster, die
Glaettung der Gras-Wanderung und das Rauschen selbst (kachelbar; die Fleckenzahl je Seite wird dafuer auf eine
ganze Zahl gerundet). Die vier Wand-Inputs stehen dann konstant auf "weit weg". Aus = feste Waende.
An festen Waenden prallen Agenten ab und bewegen sich nach einem Kontakt zunaechst mindestens eine halbe Sichtweite
(hoechstens ein Viertel der Weltbreite) von der Wand weg. So bleiben auch kleine Netze ohne gerichteten Wand-Input
nicht in Ecken haengen. Bei sehr grossen Schritten werden mehrere Wandkontakte innerhalb eines Steps gespiegelt.

## Vier Quadranten

`evo_quadrants` (unter "Gras"): die Welt ist in vier Quadranten geteilt, jeder mit eigener Gras-Physik (Gruppen
"Quadrant 1..4" im Startfenster: Energie je Zelle, Wachstum, Aussaat, Fleckenzahl, Sprenkel, Fruchtbarkeits-Schwelle,
Kontrast, Wanderung). Q1 oben links, Q2 oben rechts, Q3 unten links, Q4 unten rechts. Die allgemeinen Gras-Werte
gelten dann nicht; Oktaven, Normierung und Glaettung bleiben gemeinsam. Normiert wird je Quadrant (die staerkste
Stelle eines Quadranten hat dessen volle Gras-Energie). Die Grenzen sind harte Lebensraum-Grenzen; ohne isolierte
Viertelwelten und ohne Waende grenzt jeder Quadrant ueber den Rand auch an die anderen. Die Gras-Sinne der Agenten sind auf die groesste
Gras-Energie aller Quadranten normiert, damit "viel Gras" ueberall dasselbe bedeutet. Fenster: gestrichelte
Grenzen und die Lebenden je Quadrant; Log: Spalten `prey_q1..q4`, `hunter_q1..q4`.

## Isolierte Viertelwelten

`evo_isolated_quarters` (unter "Welt & Physik", Standard aus, Neustart erforderlich) teilt die Welt in vier
raeumlich und biologisch unabhaengige Viertelwelten. Agenten und ihre biologischen Wechselwirkungen bleiben im
jeweiligen Viertel; bei eingeschaltetem `evo_wrap` gilt der Torus fuer jedes Viertel einzeln, sonst gelten dort
feste Waende. Der Schalter ist unabhaengig von `evo_quadrants` fuer die Gras-Physik.
Die Mindestpopulationen und die harte maximale Gesamtpopulation werden auf die vier Viertel verteilt; Reste
werden in Reihenfolge Q1 bis Q4 verteilt. Uebersteigen die Mindestpopulationen die verfuegbare Hoechstzahl, hat die harte
Hoechstgrenze Vorrang. Migrations-Balance und Welt-Drift wirken lokal je Viertel, die Cluster-Analyse umfasst
weiterhin alle vier Welten gemeinsam. Bei ungeradem `evo_grid` wird das kombinierte Grasraster auf die naechste
gerade Zahl erweitert. Der CSV-Phasenwert steht fuer Q1, Driftfaktoren fuer das Mittel der vier Viertel.
Ist der Schalter aus, bleibt das bisherige Verhalten erhalten.

## Energie: die einzige Waehrung

- **Gras** ist die einzige Energiequelle. Raster `evo_grid` x `evo_grid`. Fruchtbarkeit je Zelle = 3D-Value-Noise
  (fBm, `evo_noise_octaves`, `evo_noise_scale` Flecken je Seite) ueber der Schwelle `evo_fertile_threshold`, plus
  kleine hochfrequente Sprenkel (`evo_speck_amount`). Gras waechst logistisch (`evo_grass_growth`) bis
  Fruchtbarkeit x `evo_grass_max`, plus Aussaat (`evo_grass_seed`), damit kahle Zellen zurueckkommen.
- **Wenige dichte Flecken:** `evo_grass_contrast` nimmt die Fruchtbarkeit hoch diesen Wert (3 bis 5: schwache
  Stellen fallen fast auf 0), `evo_grass_normalize` skaliert so, dass die staerkste Stelle die volle Gras-Energie
  hat. Gemessen (Welt 1000, Raster 100, Schwelle 0.5, 6 Flecken je Seite, Kontrast 5): 0.4 % der Flaeche ueber
  halber Staerke, 91 % praktisch leer (< 5 %).
- **Grasen nur langsam:** `evo_graze_move_penalty`: gefressen wird Grasen-je-Step x (1 - Wert x Tempo/Hoechst-
  tempo bei vollem Speicher). Im leichten Start gilt die Regel nicht (Zufallsnetze rennen immer) und waechst im Uebergang mit.
- **Wandern:** jede abgegraste Energie schiebt die Zelle entlang der dritten Rauschachse (`evo_shift_rate`); eine
  Glaettung (`evo_shift_diffusion`) verteilt das auf die Nachbarn. Abgegraste Flecken verschwinden so und tauchen
  daneben neu auf. Alle 25 Steps wird die Fruchtbarkeit neu berechnet.
- **Preys grasen** aus allen Graszellen, die den physischen Koerperkreis schneiden. Die Zellen bilden eine
  gemeinsame Weide; die insgesamt gefressene Menge ist weiterhin auf `evo_graze_rate` x Masse je Step begrenzt
  und wird proportional zum vorhandenen Gras auf die Zellen verteilt. Wirkungsgrad: `evo_graze_efficiency`.
- **Hunter fressen Preys** in Fressreichweite (`eat_tolerance`, mit der Koerpergroesse skaliert), wenn die Beute
  hoechstens `evo_predation_size_ratio` x eigene Masse hat (0 = jede Groesse). Gewinn = `evo_catch_efficiency` x
  (Energie der Beute + `evo_body_value` x Masse der Beute).
- **Speicher** = `evo_capacity` x Masse. Das individuelle Hoechsttempo beider Arten ist ihr genetisches
  Vollenergie-Tempo mal dem auf 0..1 begrenzten Fuellstand (50 % Energie = 50 % Tempo). Sinkt die Energie,
  wird auch bereits vorhandene Geschwindigkeit begrenzt. Bewegung nutzt die Energie zu Beginn des Steps;
  Kosten, Fressen und Geburt aendern danach die Grenze fuer den naechsten Step. Tod bei Energie <= 0,
  mit `evo_max_age` oder gefressen.

## Kosten je Step (fest, fuer alle gleich)

    Grundumsatz  evo_cost_base   x Masse^0.75             (Kleiber: grosse Tiere sind sparsamer je kg)
    Bewegung     evo_cost_move   x Masse x (v / v_Grund)^2 (Sprinten ist teuer)
    Lenken       evo_cost_turn   x Masse x |dv| / v_Grund  (Beschleunigen, Wenden)
    Sinne        evo_cost_sight  x Sicht-Gen^2
    Gehirn       evo_cost_neuron x (Encoder-Breite x Schichten + GRU)

## Gene

| Gen | Wirkung (feste Abwaegung) |
|---|---|
| Groesse (Masse) | Speicher ~ m, Hoechstgeschwindigkeit ~ m^0.25, Wendigkeit ~ m^-0.25, Radius ~ sqrt(m), Kosten s. o. |
| Muskel 0..1 | Hoechstgeschwindigkeit x (0.5 + Muskel), Wendigkeit x (1.5 - Muskel) |
| Sicht | Sichtweite x Gen, Kosten ~ Gen^2 |
| Schwelle | fruchtbar ab diesem Anteil der Kapazitaet |
| Investition | Anteil der eigenen Energie fuers Kind |
| Fruchtbarkeit | Steps seit Geburt bzw. letzter Fortpflanzung, bis man wieder fruchtbar ist |
| Mutation | eigene Mutationsstaerke, mutiert selbst mit |
| sexuell an/aus | kippt bei jeder Geburt mit Wahrscheinlichkeit = Mutationsstaerke |
| Gras-Praezision | Start: Mittel aller vom Koerper bedeckten Graszellen; Mutation kann auf die einzelne Zelle unter der Mitte umschalten |
| Netzform | Encoder-Breite, Schichten, GRU: je Geburt mit `evo_arch_mutation` +-1 (Net2Net, Verhalten bleibt) |
| Eingabebreite | Startet mit 5 Pflichtsinnen; je Geburt kann die Zahl der Eingabeneuronen um 1 mutieren |

Grundwerte fuer Geschwindigkeit, Wendigkeit und Sicht sind die normalen Parameter (`max_speed_*`, `*_agility`,
`sight_radius`, `hunter_sight_factor`).

Die ersten fuenf Netzeingaenge sind immer vorhanden und auf 0..1 normiert: Abstand zum naechsten Hunter, Abstand
zum naechsten Prey, Abstand zur naechsten Wand (ohne Waende = 1), Abstand zum naechsten Grasfeld und Gras unter
dem eigenen Agenten (Grasmenge normiert auf 0..1). Der Graswert ist standardmaessig das arithmetische Mittel
der vom Koerperkreis geschnittenen Rasterzellen; ein vererbtes, mutierendes Praezisions-Gen waehlt alternativ
die einzelne Zelle unter der Koerpermitte. Der zusaetzliche Eingang "Gras hier" verwendet denselben Wert.
Abstand zum naechsten Grasfeld und Gras-Richtungen im Sichtfenster bleiben unveraendert. Fehlende Nachbarn
bzw. Grasfelder ergeben den Maximalabstand 1. Weitere Eingaben
enthalten wie bisher Nachbar-Slots und lokale Gras-/Koerperwerte. Die Eingabebreite ist ein vererbtes Gen; ihr
Netz wird beim Wachsen oder Schrumpfen so umgebaut, dass gemeinsame Eingangsgewichte erhalten bleiben. Frische
Genome starten mit genau den fuenf Pflichtsinnen; weitere Sensoren koennen durch die Eingabebreiten-Mutation
schrittweise hinzukommen. Bei frischen Zuwanderern ist das Minimalnetz der Ausgangspunkt; die Eingabebreite kann
bereits bei der Zuwanderung normalverteilt mutieren.
Frische Startgenome verwenden gemittelten Grassinn; das Praezisions-Gen wird vererbt und kippt bei Mutation mit
der jeweiligen Mutationsstaerke, auch schon bei Zuwanderung. Die Gehirnansicht zeigt die aktuelle Variante,
Log und Cluster enthalten das Gen.

Aktivierungen: Encoder und GRU-Kandidat verwenden `tanh`, die GRU-Update- und Reset-Gates verwenden `sigmoid`;
die Ausgaenge sind `tanh`-begrenzt. Jeder Ausgang muss mindestens eine echte Verbindung von einem GRU-Neuron
haben; Initialisierung, Mutation und Formveraenderungen reparieren leere Ausgangszeilen.

**Wie die Geschwindigkeiten aus der Konfiguration wirken:** `max_speed_hunter` / `max_speed_prey` sind die
Grundtempi je Art. Das Hoechsttempo bei vollem Speicher ist Grundtempo x (0.5 + (evo_speed_range - 0.5) x Muskel) x Masse^0.25,
also bei Startgenen (Muskel 0.5, Masse 1) genau der eingestellte Wert, und je nach Genen etwa 0.4- bis 2.2-mal so
viel. Die Bewegungskosten sind auf das Grundtempo der eigenen Art normiert: Vollgas mit Startgenen kostet beide
Arten gleich viel, egal wie hoch das Grundtempo eingestellt ist. Entscheidend fuer die Evolution ist deshalb das
**Verhaeltnis** der beiden Grundtempi (wer laeuft wem davon) und wie weit ein Agent je Step kommt (Tempo x `dt`
im Verhaeltnis zu Sichtweite, Fressdistanz und Weltgroesse). Agility ist genauso der Grundwert, den Muskel
(x (1.5 - Muskel)) und Masse (x Masse^-0.25) veraendern.

**Netzform als Erbgut:** Encoder-Breite, Zahl der Schichten und GRU-Breite gehoeren zum geerbten Netz und mutieren
mit `evo_arch_mutation` je Geburt um +-1 (Wachsen und Schrumpfen gleich wahrscheinlich; eine neue Schicht startet
als Identitaet, das Verhalten bleibt). Ob groessere Netze lohnen, entscheiden die Kosten je Neuron und Verbindung.
Mittelwerte stehen im Fenster, im Dashboard (Netzform je Art) und im Log.

**Pumpende Hunter:** `evo_hunter_pumping` (Standard aus, Neustart) gibt jedem Hunter einen zusaetzlichen
vererbten Netzausgang, nach den vorhandenen optionalen Ausgaengen; Prey-Netze bleiben unveraendert. Sein
`tanh`-Wert -1..+1 entspricht 0..1 und damit linear der aktuellen Masse 0.2..5.0. Das Groessen-Gen bleibt
unveraendert und wird weiter vererbt; bei Geburt und Zuwanderung ist es die Anfangsmasse, ab dem ersten
Netzschritt bestimmt der Ausgang die aktuelle Masse. Radius, Tempo, Wendigkeit, Energiekapazitaet, Kosten,
Fressgroesse und sichtbare Groesse verwenden diese Masse. Sinne sehen fuer einen Schritt die Groesse vor
der gemeinsamen Aktualisierung; Bewegung und Fressen verwenden danach die neue Groesse.

Die absolute gespeicherte Energie bleibt beim Pumpen gleich, auch wenn sie nach dem Schrumpfen ueber der
aktuellen Kapazitaet liegt. Ueberschuss geht beim Fressen nicht verloren; solange der Speicher voll ist,
kommt keine weitere Fressenergie hinzu. Der Energie-Sinn ist auf 1 begrenzt. Geburten behalten auch eine
ueber der Anfangskapazitaet liegende Investition; sonstige Kosten und Geburtsverluste gelten weiterhin.
Die optionale Epochen-Zuruecksetzung setzt Energie weiterhin ausdruecklich auf den konfigurierten Startwert.

## Verbindungen und Mutation des Netzes

- Eine **Verbindung** ist ein Gewicht ungleich 0; fehlende Verbindungen sind genau 0 (Biases zaehlen nicht, jedes
  Neuron hat einen). Zufallsnetze haben `evo_connect_start` der moeglichen Verbindungen.
- **Gewichts-Mutation:** je Geburt ~ Poisson(Mutations-Gen x `evo_weight_mutations`) zufaellige *vorhandene*
  Verbindungen bzw. Biases bekommen einen Schritt N(0, `evo_weight_sigma`). Alle anderen bleiben unveraendert
  (frueher: Rauschen auf alle Gewichte).
- **Verbindungs-Mutation:** ~ Poisson(Mutations-Gen x `evo_struct_mutations`) Mal: mit Wahrscheinlichkeit =
  **Verdrahtungs-Gen** eine fehlende Verbindung anlegen (Zufallsgewicht), sonst eine vorhandene entfernen.
  Das Gen bestimmt also die Neigung zu dichter oder duenner Verdrahtung und mutiert selbst mit.
- **Kosten:** `evo_cost_synapse` je Verbindung und Step (zusaetzlich `evo_cost_neuron` je Neuron).
- Formmutationen (+-1 Neuron/Schicht, Net2Net) wie bisher; fehlende Verbindungen bleiben dabei fehlend.

## Hebb-Lernen (Plastizitaet im Leben)

- Gene: **Hebb-Staerke** (rate, Start `evo_hebb_start` = 0, Mutationsschritt `evo_hebb_mut`) und die **Regel**
  A, B, C, D (Start 1, 0, 0, 0 = reine Hebb-Regel).
- Je Step aendert sich jede vorhandene Verbindung um rate x (A x pre x post + B x pre + C x post + D), begrenzt auf
  +-`evo_hebb_clip`. pre/post: Aktivitaet des sendenden/empfangenden Neurons (Input -> Encoder, Encoder ->
  Encoder (Beitrag der residualen Schicht), Encoder/Gedaechtnis -> GRU-Tore, Gedaechtnis -> Ausgang).
- Gelerntes gilt nur fuer dieses Leben: jeder Agent hat `brain` (handelt, lernt) und `born` (geerbt). Kinder
  erben `born` (darwinsch, nicht lamarcksch). Mit rate 0 sind beide gleich.
- Spaeter moeglich: eine eigene Hebb-Staerke je Verbindung (ein zweites Gen-Array neben den Gewichten).

## Fortpflanzung

- **Fruchtbar:** Steps seit der letzten Fortpflanzung >= Fruchtbarkeits-Gen und Energie >= Schwelle x Kapazitaet.
  Mit `evo_mate_output` wird eine Flanke von 0..0.1 auf 0.9..1 als Wunsch vorgemerkt, bis eine Geburt gelingt;
  ein Signal, das schon vor der Fruchtbarkeit hoch ist, geht damit nicht verloren. Nach der Geburt ist eine neue
  Flanke noetig.
- **Ungeschlechtlich** (Gen aus): Teilung, Kind = Kopie mit Mutation (eigene Mutationsstaerke).
- **Sexuell** (Gen an): nur wenn ein zweiter fruchtbarer, sexueller Agent derselben Art in Fressreichweite ist.
  Jedes Gen kommt zufaellig von einem Elternteil; die Netze werden Gewicht fuer Gewicht gemischt, wenn beide
  dieselbe Form haben, sonst erbt das Kind das Netz eines Elternteils. Das Kind erbt zudem zufaellig Werte aus den
  GRU-Zustaenden seiner Eltern; das Mutations-Gen verrauscht diese Werte bei der Geburt. Mutation mit dem Mittel
  beider Mutationsstaerken. Beide Eltern zahlen ihre Investition.
- **Kosten:** `evo_birth_overhead` der Investition geht verloren. Bekommt das Kind weniger als
  `evo_min_birth_energy` seiner Kapazitaet, findet keine Geburt statt (sonst gewinnen winzige Kinder im Sekundentakt).
  Ohne Netz-Investition muss ein einzelner Elternteil bei ungeschlechtlicher Fortpflanzung mindestens
  `evo_min_birth_energy / (1 - evo_birth_overhead)` seiner Kapazitaet anbieten koennen; die Energieschwelle kann
  das Angebot weiter begrenzen. Zuwanderer starten mit `evo_immigrant_energy` Anteil der Kapazitaet; liegt das unter
  der Schwelle, koennen frisch eingewanderte Agenten nicht direkt fortpflanzen. Ist die Kombination unmoeglich, kann
  die Linie ohne Zuwanderung aussterben.
- **Plaetze:** Geburten bis `evo_max_agents`; Preys hoechstens 90 %, Hunter hoechstens `evo_hunter_share`.
  Zuwanderer (unter `evo_min_prey` / `evo_min_hunters`) haben eine eigene Reserve: mutierte Kopie eines
  Lebenden, sonst ein aus den Startwerten mutierter Zufallsagent.

## Aussehen und Partnerwahl

- **Aussehens-Gene** (3 Werte 0..1): Ecken (3..8), Zacken (Vieleck -> Stern), Farbton innerhalb der Artfarbe
  (Hunter orange-rot-magenta, Preys tuerkis-blau-violett). Das Fenster zeichnet jeden Agenten so, gedreht in
  Laufrichtung. Startagenten streuen um `evo_look_spread` um die Mitte.
- **Vorlieben-Gene** (3 Werte): das bevorzugte Aussehen eines Partners; zu Beginn das eigene Aussehen.
- **Toleranz-Gen:** ein sexueller Agent akzeptiert einen Partner nur, wenn |Vorliebe - Aussehen des Partners|
  <= Toleranz. Beide muessen zustimmen. Start `evo_tolerance_start` = 2 (jeder; der groesste moegliche Abstand ist
  1.73). Deterministisch, damit Waehlerischsein nicht durch wiederholte Versuche verwaessert.
- Alle drei vererben sich wie die anderen Gene (bei sexueller Fortpflanzung jedes einzeln von einem Elternteil)
  und mutieren.
- **Gehirne sehen das Aussehen:** jeder Nachbar-Slot hat 3 Werte mehr (8 statt 5); Preys koennen passende
  Partner ansteuern, Hunter koennen sich auf bestimmte Formen spezialisieren.
- Keine Artbestimmung im Programm: Arten erkennt man an Farbe und Form.

Erster Test (Preset Oekosystem, 80 Epochen, 50 % sexuell am Start): die Preys werden fast sofort ungeschlechtlich
(57 % -> 1 % nach 20 Epochen); Teilung braucht keinen Partner, und Rekombination bringt in dieser Welt wenig.
Ohne sexuelle Fortpflanzung wirkt die Partnerwahl nicht, das Aussehen driftet nur (oder wird von den Huntern
geformt). Fuer Artbildung muss Sexualitaet sich lohnen oder fest sein.

## Moegliche Sinne (267 Inputs)

**Neuronengrenze nach Prey-Groesse:** `evo_prey_size_neurons` (Standard aus) begrenzt ausschliesslich Prey-Netze.
`evo_prey_neurons_min` gilt bei Gen-Groesse 0.2, `evo_prey_neurons_max` bei 5.0; dazwischen wird linear interpoliert
und abgerundet, ausserhalb geklemmt. Die Werte duerfen auch abfallen. Gezaehlt werden Eingaben + Encoder-Breite x
Anzahl Schichten + GRU-Zustaende + Ausgaenge; die drei GRU-Gates und Verbindungen sind keine zusaetzlichen Neuronen.
Mindestens 11 erlauben fuenf Pflicht-Sinne, je ein Encoder- und GRU-Neuron sowie bis zu vier Ausgaenge.

Bei Start, Geburten und frischer oder kopierter Zuwanderung wird das Netz auf das individuelle Budget beschraenkt,
auch nach Formmutationen und bei einer Groessenmutation des Kinds. Wenn noetig wird zuerst die Zahl der Eingaben auf
das Budget minus Ausgaenge und zwei Pflichtneuronen gekuerzt; danach werden GRU-Breite, Encoder-Breite und Schichtzahl
so gekuerzt, dass die Grenze eingehalten wird. Das Eingabegen wird entsprechend angepasst. Die Ausgaenge bleiben
verbunden. Hunter und Laeufe mit ausgeschaltetem Schalter bleiben unveraendert. Alle drei Einstellungen erfordern
einen Neustart; sie beeinflussen Netzallokationen und werden daher nicht durch Welt-Drift verstellt.

267 ist die maximale Eingabebreite, nicht die Startgroesse jedes Netzes: neue Standard-Genome haben zunaechst nur
die fuenf Pflichtsinne. Die weiteren Sinne werden erst aktiv, wenn Vererbung und Mutation die Eingabebreite vergroessern.

32 Nachbar-Slots wie im RL-Modus (Hunter: 27 Preys + 5 Hunter, Preys: 5 Hunter + 27 Preys), je 8 Werte:
Naehe-Vektor x/y, Geschwindigkeit x/y, relative Masse (log), Aussehen (Ecken, Zacken, Farbton, je -1..1). Dazu 4 Wand-Abstaende, eigene Geschwindigkeit,
eigene Energie und drei Gras-Sinne (beide Arten, Hunter koennen so an Weideflaechen lauern):

- Gras unter sich (0..1 von `evo_grass_max`)
- mittlere Grasdichte im Sichtfenster: Quadrat um die eigene Zelle mit halber Kantenlaenge = eigene Sichtweite
  (Sicht-Gen), also passend zum Sichtkreis
- Richtung zu mehr Gras: rechte minus linke Haelfte des Fensters, untere minus obere Haelfte

Die Fenster-Mittel kommen aus einer Summen-Tabelle des Grases, die jeden Step neu gebaut wird: jede Abfrage
kostet gleich viel, egal wie weit ein Agent sieht.

## Leichter Start

1. **Basislinie:** die ersten `evo_baseline_steps` laufen mit Zufallsnetzen in der leichten Welt (Kosten x
   `evo_easy_cost_factor`, Graswachstum x `evo_easy_grass_factor`). Gemessen wird die Ueberlebensdauer je Art =
   gelebte Steps / Todesfaelle (zaehlt Lebende mit). Hat eine Art noch keine 10 Todesfaelle, wird verlaengert
   (hoechstens auf das 10-fache).
2. **Leicht:** bleibt, bis die gleitende Ueberlebensdauer (`evo_survival_window`) beider Arten
   >= `evo_easy_target` x Basislinie ist, spaetestens bis `evo_easy_max_steps`.
3. **Uebergang** ueber `evo_easy_ramp_steps` auf normale Kosten, dann **normal**.

## Laufzeit

`evo_epoch_steps` Steps sind eine Epoche (Log-Zeile, Automatisierungen). `evo_reset_epochs` setzt die Welt jede
Epoche neu auf (neues Gras, alle Lebenden an Zufallspositionen mit Startenergie); aus = eine durchlaufende Welt.
Log: `network_persistent/evo_<Zeit>/evo_log.csv` (Populationen, Geburten, Todesarten, Ueberlebensdauer,
Gen-Mittel je Art) und `session_config.cfg`.

Headless: `gcc -O3 -fopenmp evo_check.c Model/Evolution.c Model/NeuralLogic.c Model/Config.c Model/EvoCluster.c -o evo_check.exe -lm`,
Aufruf `evo_check preset=datei.cfg epochs=N seed=N log key=value ...`. `mate_sync_check` startet mit Netz-Paarung
und ausschliesslich sexuellen Agenten; der Lauf scheitert, wenn es in der zweiten Laufhaelfte keine Hunter-Geburt gibt.
`gcc -O2 -fopenmp evo_corner_check.c Model/Evolution.c Model/NeuralLogic.c Model/Config.c -o evo_corner_check.exe -lm`
prueft Start- und Zuwandererpositionen, Wandkontakte und das Migrations-Budget.

## Erste Beobachtungen (Standardwerte, 320 000 Steps, ein Seed)

- Stabil: keine Art stirbt aus, die Populationen schwingen (Lotka-Volterra-artig, Preys 12..400, Hunter 3..290).
- Preys werden klein (Masse ~0.2, das Minimum), schnell (Muskel 0.7), kurzsichtig (Sicht 0.5), bekommen sehr
  frueh Kinder (Fruchtbarkeit ~50 Steps) und investieren viel (0.74): klare r-Strategie unter hohem Fressdruck.
- Fast alle werden ungeschlechtlich (Preys ~5 % sexuell): Partnersuche kostet Zeit.
- Netze schrumpfen bei den Preys (Encoder ~5, GRU ~6): Neuronen kosten Energie.
- Das leichte Ende ueber das Ziel "20 % laenger als Zufall" wurde nicht erreicht: mit wachsender Population
  sinkt die Lebensdauer durch Konkurrenz und Fressdruck, und kurze Leben mit vielen Kindern sind gerade die
  erfolgreiche Strategie. Der Uebergang kam ueber `evo_easy_max_steps`.
- Im normalen Modus finden die Hunter an den kleinen Preys kaum genug Energie und halten sich nahe der
  Mindestpopulation. Stellschrauben: `evo_body_value` (Fleischwert), `evo_catch_efficiency`, `evo_cost_move`.

Mit Verbindungen und Hebb-Genen (Standardwerte, 240 000 Steps, ein Seed): die Preys entwickelten aus Staerke 0 eine
deutliche Plastizitaet (rate ~0.03) mit eigener Regel (A 0.73, C -0.86: Verbindungen zu sehr aktiven Neuronen
werden schwaecher, ein selbststabilisierendes Hebb-Lernen), mehr Verbindungen (Verdrahtungs-Gen ~0.95, Dichte
30 % -> ~40 %) und groessere Netze (11 x 10). Die Hunter blieben nahe an der reinen Hebb-Regel mit kleiner rate.

## Weiche Grenzen statt Deckel

Ist die Population am harten Deckel (`evo_max_agents`, Hunter-Anteil), sind Geburten blockiert: ein besserer Hunter
oder ein klugeres Prey hat dann keine hoehere Fitness mehr, die Evolution steht. Drei Hebel lassen Energie und
Geschick begrenzen, bevor der Deckel greift:

- `evo_crowding`: alle Kosten je Step x (1 + Wert x (Lebende der Art / Platzgrenze der Art)^2). Bei 2 kostet das
  Leben am Deckel dreimal so viel; wer schlecht frisst oder jagt, stirbt zuerst.
- `evo_hunger_aging`: je Step altert ein Agent um 1 + Wert x (1 - Energie/Speicher) Steps. Hungrige leben kuerzer.
- `evo_graze_dwell`: ein Prey frisst erst nach so vielen Steps auf derselben Weide. Die Zeit laeuft weiter, solange
  der Koerperkreis den Kreis beim Beginn des Aufenthalts ueberlappt; erst beim Verlassen beginnt sie von vorn.
  So setzen kleine Bewegungen ueber Zellgrenzen den Zaehler auch bei feinem Grasraster nicht zurueck.

Alle harten Regeln (Grasen nur langsam, Verweilen, Gedraenge, Hunger-Altern) gelten im leichten Start nicht und
wachsen im Uebergang mit den Kosten auf volle Staerke; sonst toeten sie die Zufallsnetze in der ersten Epoche.

## Tempo-Spanne

`evo_speed_range`: Hoechsttempo bei Muskel-Gen 1 als Vielfaches des Grundtempos (Muskel 0 = 0.5, dazwischen linear;
1.5 = bisher). Bei 3 koennen Sprinter mit dreifachem Tempo entstehen; Bewegung kostet ~ Tempo^2, also bis zu 9-mal
so viel. So kann ein Hunter-Typ entstehen, der sich nur lohnt, wenn ueberall Preys sind.

## Warum Netze klein bleiben

Wachsen ist Net2Net: das neue Neuron ist eine exakte Kopie eines bestehenden (Verhalten bleibt). Kopie und Original
bleiben aber Zwillinge, bis eine Mutation eines ihrer Gewichte trifft, und bei ~10 Gewichts-Mutationen auf ~3000
Gewichte je Geburt passiert das selten. Ein groesseres Netz kostet also Energie, rechnet aber nichts Neues: die
Selektion schrumpft es zurueck. Gegenmittel:

- `evo_arch_noise` (Standard 0.3): Rauschen auf die Eingangsgewichte neuer Neuronen bricht die Symmetrie sofort.
- `evo_arch_step`: Neuronen je Formmutation (groessere Schritte).
- kleinere `evo_cost_neuron` / `evo_cost_synapse`, hoehere `evo_arch_mutation`.

Groessere Netze setzen sich nur durch, wenn sie etwas bringen: die Welt muss Strategien belohnen, die mehr als
"renn hin / renn weg" brauchen (Weideflecken, Verweilen, Gedaechtnis fuer Orte).

## Preset "Oekosystem"

`presets/Oekosystem.cfg` ist ein getestetes Startpreset, bei dem sich beide Arten ohne Zuwanderung halten
(je 110 bis 150 Epochen a 2000 Steps, 2 Seeds, normale Phase ab Epoche 40):

| | Seed 7 | Seed 2 |
|---|---|---|
| Hunter (min..max, Mittel) | 9..210, 100 | 32..210, 175 |
| Preys | 29..540, 386 | 100..471, 334 |
| Hunter-Geburten / Zuwanderer | 9596 / 0 | 12656 / 0 |
| Preys gefressen / verhungert | 67737 / 36093 | 73597 / 25461 |
| Hunter-Generationen | 143 | 153 |

Was den Unterschied macht (gegenueber Presets, in denen Hunter nur von Zuwanderung leben):
- **Fortpflanzung muss moeglich sein:** 20 Start-Hunter, alle ungeschlechtlich (`evo_sexual_start=0`), Mutation
  0.03 (das Gen "sexuell" kippt seltener), Fress-/Paarungsreichweite 6. Mit 2-3 sexuellen Huntern in einer grossen
  Welt finden sie nie einen Partner; sterile Hunter leben laenger, weil sie keine Energie in Kinder stecken, und
  die Zuwanderung kopiert genau diese Lebenden. Ergebnis: eine Population aus sterilen Huntern am Minimum.
- **Bewegung je Step < Fressreichweite:** `dt=0.002` (1.2 Einheiten je Step bei Tempo 600) statt 0.005 (3 Einheiten).
- **Genug Gras:** Schwelle 0.4, Gras-Energie 5, Wachstum 0.005; Raster 40 bei Kantenlaenge 400.
- **Beute lohnt sich:** `evo_body_value=3`, `evo_catch_efficiency=1`, Hunter fressen Beute bis 2x eigene Masse.
- **Platz:** 600 Agenten, Hunter hoechstens 35 % (210, die Grenze wird zeitweise erreicht).

Ohne Waende (Preset-Standard, 110 Epochen, Seed 7): Hunter 2..210 (Mittel 89) mit 10424 Geburten und 1
Zuwanderer, Preys 26..531, 107324 gefressen gegen 18967 verhungert. Preys werden zu Sprintern (Muskel-Gen 0.94
statt ~0.4 mit Waenden): ohne Ecken zaehlt Weglaufen.

Rechenzeit: etwa 2.5 bis 3.5 s je Epoche (2000 Steps) bei 400-600 Agenten.
Headless: `evo_check preset=presets/Oekosystem.cfg epochs=150 log`.

## Preset "Weideflecken" (Zwischenstand)

`presets/Weideflecken.cfg`: wenige dichte Grasflecken (Raster 100 auf Welt 1000, Kontrast 3, normiert), Grasen nur
langsam (0.8), 10 Steps Verweilen, Gedraenge 2, Hunger-Altern 3, Tempo-Spanne 3, Formmutation 10 % mit 2 Neuronen,
Verbindungskosten 1e-8.

Letzter Lauf (77 Epochen, Seed 7):
- Leichter Start und Uebergang gesund: beide Arten ohne Zuwanderung, Hunter vermehren sich (2500 Geburten),
  Prey-Netze wachsen von 12 auf ~17 Encoder-Neuronen.
- Sobald alle Regeln voll gelten: Hunter fallen auf 3-5, Preys hungern (16-30 % Energie), ihre Netze schrumpfen auf
  2-5 Neuronen. Die normale Welt ist zu energiearm; wer staendig am Verhungern ist, kann sich kein Gehirn leisten.
- Naechste Stellschrauben: Gras-Energie (3 -> 5-6), Gedraenge (2 -> 1), Hunger-Altern (3 -> 1), Bewegungskosten.

Gelernt beim Abstimmen:
- "Kind braucht mind." 0.5-0.7 mit Verlust 0.3 und Investition 0.4 macht Geburten unmoeglich (0.4 x 0.7 = 0.28
  < 0.5); nur Mutationen mit sehr hoher Investition kaemen durch.
- Sind die Hunter in allem ueberlegen (schneller, wendiger, weitsichtiger), begrenzt nur die Platzgrenze sie;
  dann zaehlt Ueberleben statt Fortpflanzung.
- Ist Gras reichlich, begrenzt die Platzgrenze die Preys statt das Futter, und Herumlaufen bleibt billig.
- Gehirnkosten skalieren nicht mit der Koerpergroesse: bei 267 Inputs kosteten die Verbindungen kleiner Preys
  (2e-7 je Verbindung) ein Drittel ihres Energiebudgets, die Netze schrumpften auf 2 Neuronen.
- Harte Regeln muessen im leichten Start aus sein (Zufallsnetze rennen immer), sonst stirbt fast alles in der
  ersten Epoche.

## Preset "VierWelten"

`presets/VierWelten.cfg`: vier alte 1000er-Arenen aneinandergesetzt (Kantenlaenge 2000, Raster 200, gleiche
Zellgroesse). Jeder Quadrant rechnet sein Gras wie eine eigenstaendige 1000er-Arena: Fleckenzahl je
Quadrantenseite, eigenes Rauschen. Mit Weideland-Werten ist Q1 Zelle fuer Zelle identisch mit der alten Arena.
Agenten haben die gewohnte Groesse; der Massstab stimmt (siehe Fenster: Zoom). Bestand = Weideland x 4:
1600 Preys, 80 Hunter, hoechstens 2400 Agenten, Mindestbestand 40 / 12.

| Quadrant | Charakter | Flecken | Kapazitaet | max. Nachwuchs/Step | bewachsen |
|---|---|---|---|---|---|
| Q1 oben links | Weideland (exakt die Grundeinstellung) | 8 | 15 000 | 15.3 | 44 % |
| Q2 oben rechts | Steppe: duenn, ueberall | 8 | 7 900 | 12.3 | 96 % |
| Q3 unten links | Oasen: selten, sehr dicht, ortsfest | 6 | 13 400 | 13.7 | 11 % |
| Q4 unten rechts | Wandernde Weiden: schnell wachsend und wandernd | 12 | 5 300 | 10.8 | 26 % |

Kurzlauf (4 Epochen, Seed 5): Einbruch und Erholung im leichten Start, danach 1351 Preys und 72 Hunter.
Rechenzeit hier etwa 11 s je 2000 Steps (2 Kerne).

### Fenster: Zoom
Der angezeigte Koerperradius ist der physische Radius plus 10 %, unabhaengig von Zoom und Weltgroesse.
Unter einem Pixel grosse Koerper erscheinen mindestens als einzelner Pixel. Mausrad = Zoom um den Mauszeiger
(1x bis 32x), Ziehen = Ausschnitt verschieben, Pos1 = ganze Welt. Die markierte Ecke rechts unten zieht die
quadratische Arena groesser oder kleiner; die Seitentafel rueckt mit. Die Arena passt sich auch ans Fenster an.
Bei wenig Fensterhoehe scrollt das Mausrad ueber der Seitentafel deren Inhalt.
Das Bild wird in der aktuellen Anzeigegroesse gerastert (hoechstens 4096 x 4096 Pixel); die Grasfarbe wird je Quadrant skaliert.

`presets/VierWeideland.cfg`: Kontroll-Preset, alle vier Quadranten = Weideland.

## Gehirn-Ansicht

Pause (Leertaste) und Klick auf einen Agenten oeffnet ein eigenes Fenster mit seinem Netz (bis zu 8 gleichzeitig,
der Agent bekommt in der Welt einen gelben Ring). Spalten: Inputs (32 Nachbarn zu je 8 Werten, beschriftet nach
Hunter/Prey, dann die 11 Eigenwerte) | Encoder-Schichten | GRU | Ausgaenge.

- Kreis = Neuron, Quadrat = GRU-Neuron; Fuellung = aktueller Wert (blau positiv, rot negativ). Encoder-Werte werden
  aus den letzten Inputs neu gerechnet, GRU = Gedaechtnis h, Ausgaenge aus h (ohne Handlungsrauschen).
- Linie = vorhandene Verbindung (Gewicht != 0), Farbe = Vorzeichen, Dicke und Kraeftigkeit = |Gewicht| relativ zum
  95 %-Quantil dieses Netzes (Wert unten rechts). GRU-Verbindungen zeigen das staerkste der drei Gates, Boegen rechts
  vom GRU sind die Rueckkopplung. Grau gestrichelt: die Weitergabe zwischen Encoder-Schichten (Restverbindung);
  frisch gewachsene Schichten haben anfangs nur diese.
- Maus ueber einem Knoten: nur seine Verbindungen, mit Name und Wert. Esc schliesst.
- Laeuft die Simulation weiter, frischt sich das Fenster zehnmal pro Sekunde auf (Hebb-Lernen veraendert die
  Gewichte sichtbar). Stirbt der Agent, bleibt der letzte Stand stehen.

## Genetische Cluster

Bei jeder Pause (oder mit G) oeffnet sich das Fenster "Genetische Cluster" und rechnet beide Arten neu. Der Fokus
bleibt beim Weltfenster; Tasten im Cluster-Fenster gehen an die Welt (Leertaste = weiter), Esc schliesst.
Rechnung in `Model/EvoCluster.c` (auch headless: `evo_check ... cluster`), Vorgehen wie in der Populationsgenetik:

1. **Merkmale**: die 21 Gene plus Netz-Form (Neuronen, Schichten, GRU). **Marker**: die geerbten Netz-Gewichte als
   viele weitgehend neutrale Loci (wie SNPs), per fester Zufallsprojektion auf 24 Werte verdichtet. Verwandte
   teilen die meisten Gewichte, getrennte Linien oder andere Netz-Formen liegen weit auseinander.
2. Alles standardisiert, Marker-Block gleich stark gewichtet wie die Merkmale, dann **PCA** (Bild links: PC1 gegen
   PC2, wie die PCA-Plots der Humangenetik).
3. **k-means** auf den Hauptkomponenten (bis 90 % der Varianz, hoechstens 10), K = 1..8 nach der
   **Silhouette** (Rousseeuw 1987, auf Stichprobe <= 1200; K=1 gilt als Wert 0.15 = keine Struktur; kleinstes K innerhalb gap_mult x 0.02 des besten; die Gap-Statistik mit Referenzquader wurde ersetzt, weil Ausreisser und Rausch-Hauptkomponenten den Quader aufblaehten und kleine dichte Gruppen verschmolzen; Test: evo_cluster_check.c): nur so viele Cluster, wie sich deutlich besser trennen
   als in strukturlosen Referenzdaten. K = 1 heisst: keine klare Gliederung. Steigt die Kurve bis K = 8, steht
   "Obergrenze, vermutlich mehr Familien" dabei.
4. Je Cluster: Anzahl, mittlere Generation, Anteil sexuell, Verteilung auf die Quadranten und die
   kennzeichnenden Merkmale (Mittelwert und Abweichung vom Artmittel in Standardabweichungen).
5. **F_ST-Analogon**: Varianzanteil zwischen den Clustern, getrennt fuer Merkmale und Marker (0 = eine
   Population, 1 = voellig getrennte Gruppen). **UPGMA-Baum** der Cluster-Zentren. **Paarungs-Matrix**: Anteil
   zufaelliger Paare, die sich nach Aussehen, Vorliebe und Toleranz akzeptieren wuerden (biologischer Artbegriff;
   niedrige Werte zwischen zwei Clustern = beginnende Paarungsschranke).
6. Karte: wo die Cluster leben. Maus ueber einer Tabellenzeile hebt den Cluster in PCA und Karte hervor.
   Rechtsklick auf die Zeile oeffnet in der Pause "Show genetic distributions" fuer genau diesen Cluster.

**Genetic Distribution** im Dashboard oeffnet in der Pause eine Momentaufnahme der lebenden Preys und Hunter;
die Cluster-Aktion zeigt nur die jeweilige Art und deren ausgewaehlten Cluster. Die linke Uebersicht zeigt
fuer jedes Gen und jede Netzform die Haeufigkeitsverteilung; jede Zeile nutzt ihren eigenen Wertebereich, damit
verschieden skalierte Gene vergleichbar bleiben. Klick auf eine Zeile bzw. die Auswahlliste zeigt rechts das
Histogramm mit den Originalwerten; die rechte Liste enthaelt alle Mittelwerte und Anteile. Das Mausrad scrollt
durch beide Listen. Die Fenster behalten ihre Momentaufnahme auch nach dem Fortsetzen der Simulation.

**Live-Cluster**: Knopf "Live-Cluster" oben im Dashboard (neben dem Titel). Eingeschaltet rechnet die Analyse
nach jeder Epoche neu (auch im Fast Training ohne Weltfenster), frischt das Cluster-Fenster auf und traegt K und
F_ST beider Arten in zwei Dashboard-Diagramme ein ("Genetische Cluster K (live)", "F_ST zwischen Clustern (live)");
ausgeschaltet bleiben dort Luecken. Kostet etwa 0.25 s je Epoche bei 1350 Preys. Nur zur Laufzeit, nicht im Preset.

Gepruefter Testfall (Preys, 500 Agenten): ohne Struktur K = 1; drei eingepflanzte Linien (nur Netze verschieden)
K = 3, alle Agenten richtig zugeordnet, F_ST Marker 0.99; zwei Merkmalsgruppen (nur Gene verschieden) K = 2.
Rechenzeit fuer 1350 Preys etwa 0.25 s.

## Paarungsbereitschaft aus dem Netz

`evo_mate_output` (Gruppe "Fortpflanzung", Neustart noetig; standardmaessig an): jedes Netz bekommt einen dritten
Ausgang. Sein tanh-Wert wird mit Faktor 64 vor der Abbildung auf 0..1 verstaerkt, damit auch die kleinen Startnetze
die geforderten Schwellenbereiche erreichen koennen. Ein Agent versucht eine Fortpflanzung nur bei einer Flanke vom
niedrigen Bereich (0..0.1) in den hohen Bereich (0.9..1) - ein anhaltend hohes Signal loest keine zweite Geburt aus.
Zusaetzlich gelten die
Gen-Bedingungen (Fruchtbarkeits-Zeit `fertility`, Energie-Schwelle `threshold`, bei sexuellen ein passender
Partner in Reichweite). Ohne den Schalter entscheiden die Gene allein (Netze mit 2 Ausgaengen).

- Der Ausgang startet zufaellig verdrahtet wie die Bewegung (anfangs ist etwa die Haelfte bereit) und wird von
  Mutation, Verbindungs-Mutation und Hebb-Lernen genauso veraendert.
- Das Netz sieht dafuer seine Energie, die Nachbarn (Hunter-Naehe, Aussehen moeglicher Partner) und das Gras,
  nicht aber, wie lange die letzte Geburt her ist.
- Dashboard: "Paarungsbereit (% mit 3. Ausgang >= 0.9)"; Log: Spalte `<art>_mate_ready`; Gehirn-Ansicht: Ausgang
  "Paarung".
- Erster Lauf (Weideflecken, 8 Epochen): Preys steigen schnell auf 80-100 % Bereitschaft, Hunter pendeln um 55 %.

## Investition aus dem Netz

`evo_invest_output` (Gruppe "Fortpflanzung", Neustart noetig, frei kombinierbar mit `evo_mate_output`): ein
weiterer Netz-Ausgang bestimmt, welchen Anteil seiner Energie ein Agent bei einer Geburt ans Kind gibt
(tanh -1..+1 -> 2 %..95 %, der Bereich des Gens). Das Gen "Investition" wird dann nicht benutzt (es driftet frei).
Ausgaenge: 0/1 Bewegung, dann Paarung (falls an), dann Investition (falls an); `evo_mate_index()` /
`evo_invest_index()`.

- Der Ausgang bestimmt, wie viel UEBER dem Minimum gegeben wird: liegt der Wunsch unter dem, was ein
  lebensfaehiges Kind braucht (`evo_min_birth_energy`), wird er auf dieses Minimum angehoben (hoechstens 95 % je
  Elternteil). "Jetzt nicht" sagt der Paarungs-Ausgang. Ohne diese Regel gab es gesunde Hunter, die nie Kinder
  bekommen konnten und erst nach `evo_max_age` Steps verschwanden.
- Dashboard: das Diagramm "Investition ins Kind" zeigt, was gilt (Netz-Wunsch bzw. Gen); Log: `<art>_invest_net`;
  Gehirn-Ansicht: Ausgang "Investition" mit aktuellem Prozentwert.
- Die eigene Energie in Prozent der Kapazitaet ist schon immer ein Input ("Energie", 0..1).

Zuwanderung: `evo_min_hunters` und `evo_min_prey` sind Populations-Untergrenzen; faellt eine Art darunter, wandern
Agenten zu. Ein Minimum von 0 schaltet die jeweilige Zuwanderung aus, sodass eine ausgestorbene Art nicht spontan
wiederkehrt. Hatte eine Art eine ganze Epoche lang keine Geburt, kommen Zuwanderer als frische Zufalls-Agenten
statt als Kopien der (offenbar unfruchtbaren) Lebenden. Sonst wird ein lebender Agent derselben Art gleichverteilt
ausgewaehlt; in isolierten Vierteln nur aus dem eigenen Viertel.

Jeder Zuwanderer erhaelt unabhaengige Normalziehungen fuer seine stetigen Gene, zentriert auf den gewaehlten
Agenten bzw. auf ein frisches Startgenom. Mit dessen Mutationsstaerke `s` ist die Standardabweichung:

- fuer Muskel, Schwelle, Investition, Verdrahtung, Hebb-Regel, Aussehen, Vorliebe und Toleranz jeweils `s`;
- fuer Groesse, Sicht, Fruchtbarkeit und Mutationsstaerke `s` mal den Betrag des jeweiligen Ausgangswerts,
  mindestens mal 0.2, 0.1, 10 bzw. 0.0001;
- fuer die Hebb-Staerke `s * max(evo_hebb_mut, 0.00001) / 0.05` (bei genetischer Mutation wird der Ausgangswert
  des Hebb-Mutationsschritts genommen);
- fuer die acht Mutation/Lernen-Gene, nur wenn `evo_genetic_mutation` an ist, `s` mal den Betrag des jeweiligen
  Ausgangswerts, mindestens mal dessen genetische Untergrenze.

Vor der Begrenzung liegen rund 5 % jeder einzelnen Normalziehung ausserhalb von +/-1.96 Standardabweichungen;
das ist keine separate 5-%-Chance pro Agent. Die bestehenden Gengrenzen schneiden die Verteilung ab und koennen
Mittelwert und beobachteten Anteil stark verschieben, besonders an einer Grenze. `s = 0` ergibt vor der Begrenzung keine Streuung;
ein frischer Startwert oberhalb der Gen-Obergrenze wird erst nach der Ziehung begrenzt. Eingabebreite,
Encoder-Breite, Schichtzahl und GRU-Breite erhalten je eine eigene Normalziehung um die geerbte bzw. konfigurierte
Anzahl. Ihre Standardabweichung ist `2 * sqrt(s) * sqrt(Ausgangsanzahl)`; danach wird auf ganze Zahlen gerundet.
Jede Anzahl bleibt mindestens 1, die Eingabebreite mindestens 5 und hoechstens `EVO_INPUT`. Je Zuwanderung ist
die Aenderung jeder Anzahl auf das groessere von 4 und aufgerundeten 25 % des Ausgangswerts begrenzt; das neue Netz ist
auf hoechstens das Doppelte seiner bisherigen Parameterzahl begrenzt, bei kleinen Netzen auf 4096 Parameter.
Dadurch, durch Rundung und die Untergrenzen ist die resultierende Verteilung nicht mehr exakt normalverteilt.
Das binaere Fortpflanzungs-Gen kippt bei jedem Zuwanderer unabhaengig mit Wahrscheinlichkeit 0 bei `s = 0`,
sonst mit `max(0.01, min(s, 0.5))` (1 bis 50 %). Das ist eine diskrete Ja/Nein-Ziehung, keine Normalverteilung;
einzelne endliche Stichproben muessen nicht beide Fortpflanzungsarten enthalten. Das Praezisions-Gen fuer Gras
kippt weiterhin separat mit Wahrscheinlichkeit `min(s, 1)`. Ungeschlechtliche Zuwanderer koennen sich nur
fortpflanzen, wenn Fruchtbarkeitszeit, Energie, Platz und gegebenenfalls das Paarungssignal erfuellt sind.

Die Formmutationen der Zuwanderer gelten unabhaengig von `evo_arch_mutation`; bestehende Netzgewichte werden beim
Umbau soweit moeglich erhalten, und neue Kopien erhalten das konfigurierte Architektur-Rauschen. Das Netz einer
Kopie erhaelt weiterhin Gewichts- und Verbindungsmutationen; ein frischer Zuwanderer bekommt ein neues Zufallsnetz.
Die Mutationen bei normalen Geburten aendern sich nicht.

Der Schalter `evo_migration_balance` in der Gruppe
"Population" aktiviert eine adaptive Balance: je Zuwanderer werden insgesamt 1 % normierte Aenderung zufaellig
auf acht Kernwerte verteilt (Gras-zu-Energie, Beute-zu-Energie, Tempo und Wendigkeit beider Arten,
Beutegroessen-Grenze und Startenergie der unterlegenen Art). Die aktuell kleinere Population profitiert; die
Verschiebungen gelten fuer den Rest des Laufs und wachsen proportional zur Zahl der Zuwanderer. Fuer Tempo und
Energie-Umwandlung beziehen sich die additiven Schritte auf die Werte beim Einschalten der Balance, nicht auf den
bereits verschobenen Wert; so waechst das Aenderungsbudget nicht exponentiell. An Parametergrenzen kann ein Teil
des Budgets entfallen. Automatisierungen dieser acht Werte pausieren, solange die Balance eingeschaltet ist;
andere Automatisierungen laufen weiter. Das
betrifft insbesondere die Zuwanderer-Startenergie (`evo_immigrant_energy`), deren Automation ohne Balance aktiv
bleibt. Die beiden Welt-Drift-Schalter (`evo_world_drift` und `evo_world_drift_all`) bleiben fuer alle
nicht-ueberlappenden Werte aktiv; fuer Gras-/Beute-Energie, Tempo/Wendigkeit, Beutegroessengrenze und
Zuwandererenergie hat die Balance Vorrang. Graswanderung und Glaettung sind nicht Teil dieser Balance und koennen
weiterhin durch Welt-Drift veraendert werden. Der Schalter kann im Konfigurationsfenster an- oder ausgeschaltet
werden.

## Zuwanderung veraendert die Welt

Schalter `evo_world_drift` (Gruppe "Population", sofort wirksam, Standard aus). Ist er an, macht jeder Zuwanderer
fuer jeden Welt-Wert, den kein Gen beruehrt, einen Zufallsschritt: log-Faktor += `evo_drift_strength` x
Normalverteilung, begrenzt auf +-ln(`evo_drift_limit`). Viel Zuwanderung (eine Art haelt sich nicht) = die Welt
aendert sich schnell, bis sie zu den Agenten passt; keine Zuwanderung = sie bleibt stehen. n Zuwanderer ergeben
im Mittel eine Aenderung um `evo_drift_strength` x Wurzel(n).

- Betroffen (die ersten `EVO_DRIFT_BASIC` = 17 Eintraege von `drift_table` in Evolution.c): Gras-Energie,
  -Wachstum, -Aussaat und Wandern (mit Quadranten derselbe Faktor fuer alle vier), die sechs Kosten, Grasen je Step,
  Gras -> Energie, Beute -> Energie, Koerperwert, Hoechstalter, Geburtsverlust, Beute-Groessengrenze.
- Zweiter Schalter `evo_world_drift_all` ("Zuwanderung veraendert jeden Wert einzeln", gilt auch allein): alle
  `EVO_DRIFT_COUNT` = 81 nicht genetisch bestimmten Werte driften, jeder mit eigenem Faktor. Dazu kommen: jeder
  Quadrant einzeln, Form des Gras-Rauschens (Flecken, Sprenkel, Schwelle, Kontrast, Glaettung; auch je Quadrant),
  Grundtempo und Wendigkeit beider Arten, Sichtweite, Hunter-Sichtfaktor, Koerperradius, Fressreichweite,
  Tempo-Bereich, Energiespeicher, Start- und Zuwanderer-Energie, Mindestenergie des Kinds, Hunter-Anteil,
  Grasen-Regeln (Tempo-Abzug, Verweilen), Gedraenge, Hunger-Altern, Bewegungsrauschen und - nur ohne
  `evo_genetic_mutation` - die acht Mutations- und Lernwerte.
- Ist `evo_migration_balance` zugleich an, hat es fuer die acht ueberlappenden Werte Vorrang: Gras-/Beute-Energie,
  Tempo und Wendigkeit beider Arten, Beutegroessengrenze und Zuwandererenergie werden nur durch die Balance
  angepasst. Beide Welt-Drift-Schalter bleiben fuer alle anderen Werte aktiv; auch die Drift durch Stagnation
  setzt dort weiter an.
- Nie betroffen: Gene und ihre Startwerte, Populationsgrenzen und Weltgroesse (`border_length`, `dt`, Raster,
  Agentenzahlen: daran haengen Puffergroessen), Rausch-Oktaven, der leichte Start, Schalter. Werte mit 0 bleiben 0.
- Die Welt-Drift veraendert die Config nicht: `w->cfg` bleibt die Einstellung (Eingaben und Automatisierung wirken
  weiter); `w->eff` ist `w->cfg` mit jedem Drift-Wert x `w->drift_f[k]`, auf den Registry-Bereich begrenzt und jeden
  Step neu gebildet (`refresh_drift()`). Evolution.c rechnet mit `w->eff`. Schalter aus = Faktoren 1 (der Stand
  `drift_log` bleibt erhalten). Ohne Drift-Schalter werden keine Zufallszahlen dafuer gezogen. Die separate
  Migrations-Balance aendert ihre kontrollierten Werte absichtlich in `w->cfg`.
- Grenzen: die Fress-/Paarungssuche schaut nur in die Nachbarzellen des Raumgitters; waechst `eat_tolerance` ueber
  eine Gitterzelle (Zelle = Grund-Sichtweite beim Start), wirkt nur noch die Zellgroesse. Groessere Sichtweite
  macht die Nachbarsuche langsamer.
- Anzeige: Evo-Fenster ("Welt-Drift durch Zuwanderung": die 17 Grundwerte, mit dem zweiten Schalter dazu die
  staerkste Abweichung nach unten und oben), Log: Spalten `drift_<Schluessel>` fuer alle 81 am Zeilenende,
  `evo_check` druckt alle Faktoren ungleich 1.
- Im leichten Start wandern meist viele zu (Zufallsnetze); die Welt driftet dort also schon, auch waehrend die
  Basislinie gemessen wird.

## Gras gesamt begrenzen

Schalter `evo_grass_cap` (Gruppe "Gras", sofort wirksam): die Gras-Energie der ganzen Karte bleibt unter
`evo_grass_cap_share` x Bedarf, Bedarf = `evo_max_agents` x `evo_capacity` / `evo_graze_efficiency` (so viel Gras
fuellt die Hoechstzahl Agenten der Groesse 1 ganz). Ist die Summe der natuerlichen Zellkapazitaeten groesser als
die Grenze, werden die Kapazitaeten fuer logistisches Wachstum und Aussaat im gleichen Verhaeltnis reduziert.
`cap_grass()` kuerzt zusaetzlich den Vorrat ueber der Grenze proportional; eine live abgesenkte Grenze gilt schon
vor dem naechsten Fressen. Ohne Schalter bleibt das Wachstum unveraendert. Bei `evo_graze_efficiency = 0` ist die
Grenze nicht aktiv, weil der Bedarf dann nicht definiert ist. Werte mit Welt-Drift gelten (`w->eff`).
Anzeige: Evo-Fenster "Gras gesamt / Grenze" (rot an der Grenze), `w->grass_total`, `w->grass_limit`.

Dies begrenzt Vorrat und Nachwuchs, nicht die Zahl der Tiere: Gras erneuert sich fortlaufend, Tiere koennen klein
sein oder wenig Energie verbrauchen, und Startpopulation, Zuwanderung und optionaler Epochen-Reset bringen eigene
Energie ein. Daher garantiert auch ein kleiner Anteil keine bestimmte maximale Population.

## Stagnation

Veraendert sich die Population noch? `update_stagnation()` (Evolution.c) bewertet das alle `evo_stagnation_window`
Steps (Standard 1000) und legt `w->stagnation` (0 = lebendig .. 1 = steht) ab. Gemessen wird nur der Umsatz:

- Ereignisse je Art im Fenster = Geburten + gefressen + verhungert + an Alter gestorben + Zuwanderer.
- Steps je Ereignis = Lebens-Steps der Art im Fenster / Ereignisse: so lange lebt ein Agent im Mittel, bis ihn ein
  Ereignis trifft.
- Stagnation der Art = Steps je Ereignis / (`evo_stagnation_scale` x Hoechstalter), hoechstens 1; ohne Ereignis 1.
  Mit dem Standard 0.5 heisst 1: jeder stirbt nur noch an Altersschwaeche und wird genau einmal ersetzt.
- Stagnation der Welt = Mittel beider Arten.

Der Massstab haengt am Hoechstalter, weil der Umsatz nie langsamer sein kann als das Altern: mit `evo_max_age`
3000 liegt eine festgefahrene Art bei 1500 Steps je Ereignis, mit 50000 bei 25000. (Eine erste Fassung mischte
"Population konstant", "alt und kinderlos" und "Hunter stehen" hinein und schlug in lebendigen Welten an.)

Liegt die Stagnation ueber `evo_stagnation_threshold` (0.9) und ist einer der beiden Drift-Schalter an, macht die
Welt am Fensterende einen zusaetzlichen Drift-Schritt der Groesse `evo_stagnation_drift` (0.15) x Ueberschuss
(0 an der Schwelle, 1 bei Stagnation 1) - auch ganz ohne Zuwanderung, und viel groesser als der Schritt eines
Zuwanderers (0.02). Die Grenze `evo_drift_limit` gilt weiter. Ohne Drift-Schalter wird nur gemessen; waehrend der
Basislinie driftet nichts (dort ist noch niemand alt genug zum Sterben).

Gemessen: Standardwelt (seed 3, Hoechstalter 50000) 0.04..0.09; Welt mit 500 Agenten und Hoechstalter 3000 meist
0.04..0.3, einzelne Fenster bis 0.57; Welt ohne Kosten, Geburten und Fressen 1.0, ausser in dem Fenster, in dem
ein ganzer Jahrgang an Alter stirbt.

Anzeige: Evo-Fenster (Zeile "Stagnation", je Art Steps je Ereignis und die Ereignisse des letzten Fensters; rot,
wenn sie gerade Drift ausloest), Dashboard-Diagramm "Stagnation", Log-Spalten `stagnation`, `stagnation_hunter`,
`stagnation_prey`, `stagnation_drift`, `hunter_steps_per_event`, `prey_steps_per_event` am Zeilenende, `evo_check`
(`STAG_DIAG=1` druckt sie je Epoche).

## Mutation & Lernen als Gene

Schon immer Gene: die Mutationsstaerke (`mutation`), die Hebb-Staerke (`hebb_rate`) und die Hebb-Regel (`hebb_a..d`).
Mit `evo_genetic_mutation` (Gruppe "Mutation & Lernen im Leben", Neustart noetig) werden auch die acht festen Werte
dieser Gruppe zu Genen: Gewichts-Mutationen, Mutations-Schritt, Verbindungs-Mutationen, Formmutation, Neuronen je
Formmutation, Rauschen auf neue Neuronen, Hebb-Mutationsschritt und Hebb-Gewichtsgrenze (`mut_weights`,
`mut_sigma`, `mut_struct`, `arch_prob`, `arch_step`, `arch_noise`, `hebb_mut`, `hebb_clip`).

- Die Config-Werte sind die Startwerte. Jedes Kind erbt jedes Gen von einem zufaelligen Elternteil; Mutation mit
  einem Faktor exp(Mutations-Gen x N(0,1)). Untergrenzen > 0, damit ein Start bei 0 sich ueberhaupt aendern kann.
- Ohne den Schalter werden fuer diese Gene keine Zufallszahlen gezogen: Laeufe sind genau wie vorher.
- Erscheinen in der Statistik (Gen-Mittel), im Log und in der Cluster-Analyse.

## Eigene Mutationsrate je Gen

Schalter `evo_gene_rates` (aus = Verhalten wie vorher, keine zusaetzlichen Zufallszahlen) und Faktor
`evo_rate_mutation` (Gruppe "Mutation & Lernen im Leben", beide LIVE). Jeder Agent traegt `rate[34]`: eine Rate je
Gen (Reihenfolge von `evo_genome_values`, inkl. Eingangszahl und Gras-Genauigkeit) plus je eine fuer Breite,
Schichten und GRU-Groesse der Netzform. Start 1.
- Rate = Multiplikator auf die Mutations*staerke* des Gens: stetige Gene Schritt `mutation x Rate`; fuer die
  Wahrscheinlichkeit bei sexuell, Gras-Genauigkeit und Eingangszahl `mutation x Rate`; je Formdimension
  `Formmutation/3 x Rate` (unabhaengig, mind. Breite/GRU/Schichten 1).
- Die Raten selbst mutieren additiv normalverteilt: `Rate' = Rate + evo_rate_mutation x N(0,1)`, begrenzt auf
  0.01..20. Raten haben keine eigene Rate (kein Aufschaukeln). Zum Mutieren dienen die Raten des Elternteils.
- Kreuzung: jede Rate von einem zufaelligen Elternteil; Teilung kopiert. Zuwanderer: Raten der Quelle (frisch: 1),
  dann dieselbe Mutation; Netzform nutzt die Breiten-/Schicht-/GRU-Rate.
- Raten erscheinen in "Genetic Distribution" (Auswahl, Verteilung, Durchschnittsgenom, Cluster-Filter) als Zeilen
  "Rate <Gen>", nur bei eingeschaltetem Schalter; die Cluster-Analyse selbst nutzt sie nicht.
- Live einschalten: Agenten, die vorher geboren wurden, haben Rate 1 (Start/Kopie) und mutieren sie ab ihrer ersten
  Geburt; Ausschalten laesst die Raten unveraendert erhalten, nur wirkungslos.
- Test: `evo_rates_check.c` (`gcc -O2 -fopenmp evo_rates_check.c Model/NeuralLogic.c Model/Config.c -o evo_rates_check.exe -lm`).

Tooltip im Startfenster (Evolutions-Modus): jeder Parameter hat eine Zeile "Genetisch: ..." (`cfg_param_genetics()`
in Config.c): JA = Startwert eines Gens bzw. des vererbten Netzes, "mit Mutation & Lernen als Gene" = nur mit dem
Schalter, "Grundwert fest" = ein Gen skaliert ihn je Agent, sonst "nein - gilt fest fuer alle Agenten".

## Viele Agenten (Geschwindigkeit)

Gemessen auf i7-12700K (20 Threads), Startpreset mit Hoechstzahl 1 000 000 und einem Bevoelkerungs-Hoch von etwa
290 000 Preys: die ersten zwei Epochen dauerten 681 s, jetzt 63 s (4.65 -> 0.62 us je Agent und Step). Synthetische
Welt mit 108 000 Agenten (Standardnetz): 96 -> 64 ms je Step. Was geaendert wurde:

- **Keine Schleife ueber alle Agenten je Geburt:** Lebende je Art werden mitgezaehlt (`alive_n`), freie Plaetze
  liegen in einem Min-Heap (`free_slot` nimmt wie frueher den kleinsten), `room_for` ist O(1). Vorher kostete jede
  Geburt einen Durchlauf durch alle Agenten (quadratisch).
- **`count` schrumpft wieder** (`trim_count`), sonst liefen nach einem Bevoelkerungs-Hoch alle Schleifen fuer
  immer ueber Hunderttausende tote Plaetze.
- **Raumgitter nach Dichte:** im Mittel 4 Agenten je Zelle, jeden Step neu bestimmt; Sicht-, Fress- und
  Partnersuche durchsuchen so viele Zellen, wie ihre Reichweite braucht. Die Zellen sind nach Art getrennt; die
  Sicht sucht Ring um Ring und hoert auf, sobald die Plaetze voll sind; eine seltene Art (z. B. 3 Hunter) wird direkt
  durchsucht statt ueber Hunderte leerer Zellen.
- **Geburten parallel:** seriell wird nur noch entschieden, wer sich fortpflanzt; Gene, Lebensfaehigkeit,
  Kindernetz und Mutationen laufen parallel, jede Geburt mit eigenem Zufallsstrom (Ergebnis unabhaengig von der
  Thread-Zahl). Nur die Formmutation bleibt seriell. Neu: eine nicht lebensfaehige Geburt haelt ihren Platz bis
  zum Ende des Steps (wirkt nur knapp unter `evo_max_agents`).
- **Fressen:** Suche parallel, Aufloesung seriell in Zufallsreihenfolge (gleiches Ergebnis wie vorher).
- **Float-Netze:** das handelnde Netz (`brain`) ist float, das vererbte (`born`) bleibt double. Halbiert den
  Speicherverkehr des Vorwaertsschritts; Abweichung zum double-Netz < 2e-7 (`nn_check`).

Was jetzt begrenzt: der Vorwaertsschritt liest je Agent und Step dessen ganzes Netz (Standardnetz ~10 KB, davon
97 % die erste Schicht: 32 Nachbar-Plaetze x 8 Werte). Bei 100 000 Agenten ist das Speicherbandbreite, nicht
Rechenzeit. Groesster offener Hebel: weniger Nachbar-Plaetze oder ein gemeinsamer Plaetze-Encoder (aendert das Modell).

## Abstammung (Stammbaum der Cluster)

Rechtsklick auf leere Flaeche im Cluster-Fenster -> "Show lineage" oeffnet `View/ViewLineage.c`. Das Protokoll (`Model/EvoLineage.c`) wird nach jeder `evo_lineage_every`-ten Epoche geschrieben (Schalter `evo_lineage`, LIVE): je Art werden die Cluster der Gen-Analyse (`EvoCluster.c`) als kompakte Knoten festgehalten (Groesse, mittlere Gene, Generation, Sexualanteil, 24-Bit-Hexname) und zu Linien verknuepft. Die Analyse laeuft auf dem App-Thread zwischen den Epochen, nicht im Simulationsschritt.

- **Beobachtet**: jeder Agent traegt die Linie seines Clusters (`evo_agent.lin`). Kinder tragen die Linien beider Eltern (`lin` und `lin2`; bei Paarung zaehlt jede zur Haelfte, ungeschlechtlich nur eine), Zuwanderer als Kopie eines Lebenden nur die seines Vorbilds (Kopie, keine Geburt: keine zweite Linie), frische Zufallsagenten keine. Die Kanten eines Knotens sind die Anteile seiner Mitglieder aus frueheren Linien (alle, ohne Mindestanteil und ohne Obergrenze; absteigend nach Anteil). Ein Cluster setzt die staerkste Linie fort (>= 25 %, nicht schon von einem groesseren Cluster belegt), sonst beginnt eine neue: Abspaltung (mit Kante), Verschmelzung (mind. 2 Kanten), Gruender (keine Kante: Zuwanderung/neu). Dadurch bleibt die Identitaet bei genetischer Drift erhalten.
- **Geschaetzt**: die Cluster selbst (k-means, Silhouette) sind Aehnlichkeits-Gruppen, keine Arten; der Baum ist keine Art-Phylogenie.
- **Hex-Name**: FNV-1a ueber die log-gerundeten Mittelgene; nur Beschriftung, nicht eindeutig (gleicher Name in einer Epoche bekommt `.2`). Identitaet ist die Linien-Nummer.
- **Symbole**: Durchschnitt der Aussehens-Gene (Ecken, Zacken, Farbton) des Clusters, keine einzelnen Tiere; Farben und Formregeln wie im Weltfenster, weisser Rand = ueberwiegend sexuell. **Kern +- Sigma**: je Knoten ist die Standardabweichung aller Merkmale der Mitglieder protokolliert (`trait_sd`, auch beim Neuberechnen per Empfindlichkeit); hinter dem Mittelwert-Koerper erscheinen zwei blasse Geister (30 % der Knoten-Deckkraft) bei Mittelwert +1 Sigma und -1 Sigma (Groesse relativ begrenzt auf +-60 %, Ecken/Zacken/Farbton je um Sigma verschoben). Enge Cluster = ein Koerper, vielfaeltige = Buendel. Gilt fuer Einzel-Symbole; die Mini-Koerper-Gruppen kleiner Arten zeigen nur den Mittelwert. Aeltere Knoten ohne Streuung (nur direkte evo_lineage_ingest-Aufrufe) haben Sigma 0.
- **Viertelwelten**: die Marken werden in die jeweiligen Viertelwelten zurueckgeschrieben; die Cluster werden wie im Cluster-Fenster ueber die zusammengesetzte Ansicht gerechnet.
- **Vollstaendig**: jede protokollierte Epoche bleibt erhalten, nichts wird ausgeduennt (je Art hoechstens 8 Knoten je Epoche, rund 1 KB je Knoten; der Speicher waechst dynamisch). Scheitert eine Speicheranforderung, haelt das Protokoll an und das Fenster zeigt einen roten Fehler. Der Verlauf liegt nur im Speicher: ein Neustart beginnt leer, es gibt keine Datei.
- **Grenzen der Aussage**: Alle Vorfahren-Linien bleiben als Kanten gespeichert und gezeichnet (Strichstaerke nach Anteil); Ahnen, die zwischen zwei Protokoll-Epochen geboren wurden und starben, fehlen; ein Zuwanderer-Abbild ohne Linie zaehlt als `unbekannt`; die Cluster-Grenzen sind eine Schaetzung. Eltern-Linien sind Linien der Cluster, nicht einzelner Gene.
- **Analyse** (Rechtsklick im Stammbaum, "Analyze"): Textzusammenfassung je Art, ob aehnliche Cluster wiederkehren. Knoten werden ueber die quantisierten Gen-Stufen (wie beim Hex-Namen, aber als Vektor; Namen allein gelten nie als gleich) zu Spuren verkettet: gleich, wenn jedes Gen hoechstens EVO_LIN_MATCH_TOL (1) Stufe abweicht. Eine Rueckkehr ist eine Luecke von mindestens einer protokollierten Epoche zwischen zwei Auftritten einer Spur (mehrere Rueckkehren moeglich). Das ist eine Aehnlichkeits-SCHAETZUNG, keine Abstammung und kein Beweis fuer Aussterben; Drift wird durch die Verkettung mitgenommen, ausgelassene Epochen sind unsichtbar. Weniger als 3 protokollierte Epochen: "zu wenig Verlauf". Momentaufnahme beim Oeffnen. Test: evo_lineage_check.c.
- **Wichtigkeit** (nur Darstellung, Daten unveraendert): je Knoten die Mitgliederzahl relativ zur groessten Gruppe derselben Art in derselben Epoche, sqrt(Groesse/Max). Der GANZE Knoten (Scheibe, Symbol, Name, Kreuz und die Kanten zu ihm; Kantendeckkraft aus dem kleineren Wert der beiden Enden) wird einheitlich durchscheinender (25 % bis 100 %) und skaliert (0.6 bis 1.2). Das Koerpersymbol wird mit skaliert und behaelt die relative Koerpergroesse (Gen Groesse relativ zum groessten der Art, mind. 0.35). Unter Wichtigkeit 0.4 erscheint eine Gruppe von 2..10 Mini-Koerpern auf etwa dem Platz eines grossen Symbols. Aendert sich je Epoche und gilt nach dem Neuberechnen per Empfindlichkeit.
- **Empfindlichkeit** (Regler oben rechts im Stammbaum, Stufe 0..8, Standard 4): aendert die Klassifikation wirklich. Alle Genome aller protokollierten Agenten liegen in einem temporaeren Puffer im TEMP-Ordner (nur diese Sitzung, wird beim Beenden geloescht, ca. 250 Byte je Agent und Epoche; Fehler werden im Fenster gemeldet, dann sind neuere Epochen nicht neu berechenbar). Beim Loslassen clustert ein Arbeits-Thread jede Epoche neu mit Silhouetten-Toleranz 2^(4-Stufe) (Stufe 8 = 0): hoehere Stufe = enger, mehr Cluster, differenzierterer Baum; niedriger = breiter, kompakter. Stufe 4 stellt die aufgezeichneten Originale sofort wieder her (keine Neuberechnung). Die Verkettung der neuen Cluster uebernimmt die Eltern-Zuordnung ueber eine Mehrheitsabbildung der Original-Linien (Naeherung, keine neue Ahnenrekonstruktion). Waehrend einer Neuberechnung neu protokollierte Epochen fehlen in der Anzeige (Hinweis im Fenster) bis der Regler erneut losgelassen wird. Analyse arbeitet auf den angezeigten Daten. Test: evo_lineage_check.c.
- **Zoom und Arena-Hervorhebung:** Umschalt+Mausrad zoomt um den Mauszeiger, Alt+Mausrad scrollt seitwaerts, Ziehen verschiebt. In der Pause oeffnet Rechtsklick auf einen Knoten der letzten abgeschlossenen und protokollierten Epoche "Mark in arena" oder "Track tribe". Andere Tiere erscheinen durchscheinend. Die Markierung gilt nur in der Pause und bis zur naechsten Aufnahme. Die Verfolgung bleibt beim Weiterlaufen an: Kinder erben sie von beiden Eltern, Zuwanderer-Kopien vom Vorbild; bei jeder spaeteren Aufnahme werden alle Cluster mit mindestens einem verfolgten Mitglied verfolgt (auch Abspaltungen und Verschmelzungen). Dabei wird die aktuell angezeigte Empfindlichkeit verwendet; ausserhalb der Standardstufe wird deshalb je Aufnahme zusaetzlich geclustert. Scheitert dies, erscheint eine Fehlermeldung und nur direkte Nachkommen bleiben verfolgt. Rechtsklick auf leere Flaeche -> "Clear Tracking" loescht in der Pause beides. Bei neu berechneter Empfindlichkeit werden die IDs der gespeicherten Aufnahme verwendet: zwischen Aufnahme und Auswahl geborene Tiere sind darin nicht enthalten; bereits verstorbene fehlen. Bei Standardempfindlichkeit erfolgt die Auswahl anhand der zuletzt aufgezeichneten Original-Linie. Ein veraltetes Neuberechnungsergebnis muss erst mit dem Regler aktualisiert werden. Die Verfolgung ist keine vollstaendige individuelle Ahnenrekonstruktion; die gezeichneten Kanten der Neuberechnung verwenden eine Mehrheitsabbildung und koennen abweichen.
- Test: `evo_lineage_check.c` (`gcc -O2 -fopenmp evo_lineage_check.c Model/EvoLineage.c Model/Evolution.c Model/NeuralLogic.c Model/Config.c Model/EvoCluster.c -o evo_lineage_check.exe -lm`).
