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
//  - GESCHAETZT: die Cluster selbst (k-means / Gap-Statistik, also Aehnlichkeit) und damit "Art"-Grenzen. Das ist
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

typedef struct evo_lineage{
    evo_lin_species sp[2];
    int rec_count;            // Protokoll-Epochen im Speicher (alle)
    int error;                // 0 = ok; 1 = Speicher voll/verweigert (Protokoll angehalten), 2 = Zuordnung der Agenten gescheitert
    int next_due;             // naechste Epoche, die protokolliert wird
    int last_epoch;           // letzte protokollierte Epoche (0 = keine)
} evo_lineage;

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

#endif
