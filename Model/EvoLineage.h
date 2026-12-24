#ifndef EVOLINEAGE_H
#define EVOLINEAGE_H

// Abstammungs-Protokoll des Evolutions-Modus: nach jeder (n-ten) Epoche werden die genetischen Cluster beider Arten
// (EvoCluster.c) als kompakte Knoten festgehalten und zu Linien verknuepft. Kein GUI-Code hier.
//
// Was beobachtet und was geschaetzt ist:
//  - BEOBACHTET: jeder Agent traegt die Linie (evo_agent.lin) seines Clusters aus der letzten Protokoll-Epoche; Kinder
//    erben sie von einem Elternteil, Zuwanderer als Kopie eines Lebenden die seines Vorbilds, frische Zufallsagenten
//    keine. Die Kanten eines Knotens sind die Anteile seiner Mitglieder, die diese Linien trugen: echte Abstammung auf
//    Ebene der Cluster (bei Paarung zaehlt je Kind ein Elternteil).
//  - GESCHAETZT: die Cluster selbst (k-means / Silhouette, also Aehnlichkeit) und damit "Art"-Grenzen. Das ist
//    keine Art-Phylogenie, sondern ein Stammbaum von Aehnlichkeits-Gruppen.
//  - Der Hex-Name ist nur eine grobe, gerundete Beschriftung der mittleren Gene (kein Schluessel): gleiche Namen sind
//    moeglich (key_dup zaehlt sie je Epoche), die Identitaet ist allein die Linien-Nummer (lineage).
//  - Vollstaendig: jede protokollierte Epoche bleibt erhalten (je Art hoechstens EVO_CL_MAX Knoten je Epoche, ca. 1 KB je
//    Knoten, der Speicher waechst dynamisch). Scheitert eine Speicheranforderung, stoppt das Protokoll und `error` nennt
//    den Grund; es wird nichts still verworfen. Der Verlauf liegt nur im Speicher (keine Datei, kein Neustart-Erhalt).
//  - Grenzen der Abstammung: bei Paarung tragen Kinder die Linien BEIDER Eltern (je zur Haelfte gezaehlt); ein Zuwanderer
//    als Kopie eines Lebenden erbt nur dessen Linie (Kopie, keine Geburt), frische Agenten keine. ALLE Vorfahren-Linien
//    eines Knotens bleiben als Kanten gespeichert (dynamisch, ohne Obergrenze und ohne Mindestanteil). Linien sind Cluster-Zuordnungen:
//    wer zwischen zwei Protokoll-Epochen geboren wird und stirbt, ist nicht erfasst.

#include <stdio.h>
#include "EvoCluster.h"

#define EVO_LIN_LOOK    14        // Index von look[0..2] (Ecken, Zacken, Farbton) in trait[]
#define EVO_LIN_MIN_CONTINUE 0.25 // so viel Anteil an Mitgliedern einer Linie, damit ein Cluster sie fortfuehrt

typedef struct evo_lin_edge{
    int   src;        // Knoten der Art (Index in node[]), aus dem die Mitglieder stammen
    float share;      // Anteil der Mitglieder dieses Knotens, die aus src stammen
} evo_lin_edge;

typedef struct evo_lin_node{
    int   epoch, rec;         // Epoche und laufende Nummer des Protokolls
    int   lineage;            // stabile Linien-Nummer (je Art)
    int   size;               // Mitglieder
    int   nedges;
    float gen, sexual;        // mittlere Generation, Anteil sexueller Agenten
    float untagged;           // Anteil ohne bekannte Vorfahren-Linie (Zuwanderung, frisch, aelter als das Protokoll)
    float trait[EVO_CL_TRAITS];
    float trait_sd[EVO_CL_TRAITS]; // Standardabweichung der Mitglieder je Merkmal (0, wenn nicht bekannt)
    unsigned key;             // 24 Bit, gerundete Gene (Beschriftung, nicht eindeutig)
    int   key_dup;            // wievielter Knoten dieser Epoche mit demselben Namen (0 = der erste)
    evo_lin_edge* edge;       // [nedges], absteigend nach Anteil; dynamisch, alle Vorfahren-Linien (kein Mindestanteil, keine Obergrenze)
} evo_lin_node;

typedef struct evo_lin_species{
    evo_lin_node* node;
    int n, cap;
    int* last;                // [lineages] letzter Knoten der Linie (-1 = keiner)
    int lineages, last_cap;
} evo_lin_species;

// Ein Eintrag im temporaeren Genom-Puffer: Genome aller Agenten einer Art zu einer Protokoll-Epoche.
typedef struct evo_lin_snap{
    int rec, epoch, species;
    long long step;     // Welt-Schritt (Startwert des Clusterings)
    int n;              // Agenten
    long long off;      // Byte-Position im Puffer
} evo_lin_snap;

typedef struct evo_lin_member{
    long long id;
    int lineage;
} evo_lin_member;

typedef struct evo_lineage{
    evo_lin_species sp[2];    // ANGEZEIGT: bei Standard-Empfindlichkeit = aufgezeichnet, sonst die Neuberechnung
    evo_lin_species orig[2];  // die aufgezeichneten Originale, solange orig_valid (Neuberechnung aktiv)
    bool orig_valid;
    int level;                // Empfindlichkeit der angezeigten Neuberechnung (EVO_LIN_LEVEL_*)
    int shown_recs, shown_last, view_gen;   // Umfang der Neuberechnung; view_gen zaehlt Wechsel (Cache)
    FILE* buf;                // temporaerer Genom-Puffer (nur diese Sitzung, wird beim Beenden geloescht)
    char buf_path[300];
    int buf_error;            // Puffer konnte nicht geschrieben werden: neuere Epochen sind nicht neu berechenbar
    evo_lin_snap* snap;
    int nsnap, snap_cap;
    int rec_count;            // Protokoll-Epochen im Speicher (alle)
    int error;                // 0 = ok; 1 = Speicher voll/verweigert (Protokoll angehalten), 2 = Zuordnung der Agenten gescheitert
    int next_due;             // naechste Epoche, die protokolliert wird
    int last_epoch;           // letzte protokollierte Epoche (0 = keine)
    evo_lin_member* members[2]; // ID -> angezeigte Linie der letzten neu berechneten Aufnahme
    int member_count[2], member_rec[2];
    bool tracking, marked, tracking_error;
    int mark_rec;
} evo_lineage;

// Neu berechnete Cluster markieren ueber ihre gespeicherten Agenten-IDs nur noch lebende Mitglieder.
// Rueckgabe: Zahl markierter Agenten, -1 bei veraltetem/fehlendem Ergebnis.
int evo_lineage_select(evo_lineage* L, evo_world* w, int species, int node, bool track);
void evo_lineage_selection_clear(evo_lineage* L, evo_world* w);
void evo_lineage_follow_clusters(evo_agent** agents, const int* index, const int* label, int n, int k);
bool evo_lineage_follow_sensitive(const evo_lineage* L, const evo_world* w, evo_agent** agents,
                                  const evo_cluster_result* original, int species);

void evo_lineage_init(evo_lineage* L);
void evo_lineage_free(evo_lineage* L);
void evo_lineage_clear(evo_lineage* L);
bool evo_lineage_due(const evo_lineage* L, int epoch);

// Kern: ein Cluster-Ergebnis einer Art aufnehmen. label[i] 0..k-1, tag[i] / tag2[i] = bisherige Linien der beiden Eltern von Agent i (<0 = keine; tag2 darf NULL sein). Haben beide eine Linie, zaehlt jede 1/2.
// Schreibt die neue Linie je Agent nach new_tag[i]. Mittelwerte je Cluster wie in evo_cluster_result.
void evo_lineage_ingest(evo_lineage* L, int species, int epoch, int rec, int k, const int* size, const double* gen,
                        const double* sexual, const double (*trait)[EVO_CL_TRAITS], int n, const int* label,
                        const int* tag, const int* tag2, int* new_tag);
// Ganze Epoche: Cluster beider Arten rechnen, aufnehmen und die Linien in die Agenten schreiben (auch in die
// isolierten Viertelwelten). Ruft evo_prepare_view auf.
void evo_lineage_record(evo_lineage* L, evo_world* w, int epoch);

unsigned evo_lineage_key(const float* trait);
void evo_lineage_name(const evo_lin_node* n, char* out, size_t cap);   // z. B. "A3F09C" oder "A3F09C.2"
// Was ein Knoten ist: Gruender (keine Vorfahren), Fortsetzung, Abspaltung (neue Linie mit Vorfahr) oder Verschmelzung.
typedef enum { EVO_LIN_FOUNDER, EVO_LIN_CONTINUES, EVO_LIN_SPLIT, EVO_LIN_MERGE } evo_lin_kind;
evo_lin_kind evo_lineage_kind(const evo_lin_species* s, int node);
// Letzte Epoche, in der die Linie lebt (Knoten-Epoche); Linie gilt als ausgestorben, wenn sie vor L->last_epoch endet.
bool evo_lineage_extinct(const evo_lineage* L, int species, int lineage);

// ---- Analyse: Wiederkehr aehnlicher Cluster (GESCHAETZT, keine beobachtete Abstammung) ----
// Jeder Knoten hat eine quantisierte Signatur (Stufe je Gen wie beim Hex-Namen, aber als Vektor: Namen allein gelten nie
// als Gleichheit, Kollisionen bleiben getrennt). Knoten einer Art werden in Protokoll-Reihenfolge zu "Spuren" verkettet:
// ein Knoten gehoert zur Spur, deren letzter Knoten in JEDEM Gen hoechstens EVO_LIN_MATCH_TOL Stufen abweicht (Rundungs-
// Rauschen; bei mehreren die naeheste, dann die juengste), und hoechstens ein Knoten je Spur und Epoche. Sonst beginnt eine
// neue Spur. Eine Rueckkehr ist eine Luecke von mindestens einer protokollierten Epoche zwischen zwei Knoten einer Spur.
// Das ist Aehnlichkeit der Durchschnitts-Gene, kein Beweis fuer Aussterben oder Verwandtschaft; schleichende Drift wird
// durch die Verkettung mitgenommen. Nur protokollierte Epochen werden gesehen (evo_lineage_every > 1 laesst Epochen aus).
#define EVO_LIN_MATCH_TOL 1

typedef struct evo_lin_return{
    int gone_epoch;    // letzte Epoche mit Knoten vor der Luecke
    int back_epoch;    // erste Epoche danach
    int missing;       // fehlende protokollierte Epochen dazwischen
} evo_lin_return;

typedef struct evo_lin_track{
    unsigned key;      // Hex-Name des ersten Knotens
    int key_dup;
    int first_epoch, last_epoch;
    int nodes;         // Knoten (Epochen mit Auftritt)
    int nret;
    evo_lin_return* ret;
} evo_lin_track;

typedef struct evo_lin_analysis{
    int species;
    int recorded;      // protokollierte Epochen
    int tracks;        // Spuren insgesamt
    int single;        // Spuren mit nur einem Auftritt
    int continuous;    // Spuren mit mehreren Auftritten ohne Luecke
    int returning;     // Spuren mit mindestens einer Rueckkehr
    int returns;       // Rueckkehren insgesamt
    int ntrack;        // gespeicherte Spuren (nur die mit Rueckkehr)
    evo_lin_track* track;
    bool ok;           // false: Speicher reichte nicht
} evo_lin_analysis;

// ---- Empfindlichkeit: Neuberechnung der Cluster aus den gepufferten Genomen ----
// Hoehere Empfindlichkeit = engere Klassifikation (mehr Cluster/Arten, differenzierter Baum), niedrigere = groeber
// (weniger Cluster, kompakter). Stufe EVO_LIN_LEVEL_DEFAULT zeigt die aufgezeichneten Originale (exakt wie damals).
// Wirkung: die Toleranz der Silhouetten-Regel (Cluster-Anzahl K) wird mit evo_lineage_gap_mult(level) skaliert; die Linien
// werden aus den gepufferten Eltern-Linien neu verknuepft (Zuordnung alt -> neu nach Mehrheit des Vorgaenger-Clusters).
// Der Puffer enthaelt Epochen nur ab Start des Protokolls dieser Sitzung; Epochen ohne Eintrag (Pufferfehler) fehlen in der
// Neuberechnung.
#define EVO_LIN_LEVEL_MAX 8
#define EVO_LIN_LEVEL_DEFAULT 4
double evo_lineage_gap_mult(int level);
int evo_lineage_shown_recs(const evo_lineage* L);
int evo_lineage_shown_last(const evo_lineage* L);

typedef struct evo_lin_job{
    char path[300];
    evo_lin_snap* snap;
    int nsnap, level;
    int recs, last_epoch;               // Umfang
    volatile int progress, cancel, done;
    bool ok;                            // done und vollstaendig
    evo_lin_species out[2];
    evo_lin_member* members[2];
    int member_count[2], member_rec[2];
} evo_lin_job;

evo_lin_job* evo_lineage_job_create(const evo_lineage* L, int level);   // NULL: kein Puffer / Speicher
void evo_lineage_job_run(evo_lin_job* j);        // rechnet (darf in einem Arbeits-Thread laufen; liest nur den Puffer)
bool evo_lineage_job_apply(evo_lineage* L, evo_lin_job* j);   // im Hauptthread: Ergebnis uebernehmen (gibt j frei)
void evo_lineage_job_discard(evo_lin_job* j);
void evo_lineage_restore(evo_lineage* L);        // zurueck zu den Originalen (Stufe Standard)

void evo_lineage_levels(const float* trait, signed char* q);   // Stufen wie beim Namen
bool evo_lineage_analyze(const evo_lineage* L, int species, evo_lin_analysis* out);
void evo_lineage_analysis_free(evo_lin_analysis* a);

#endif
